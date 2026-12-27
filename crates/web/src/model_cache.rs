//! Model weight download with the browser Cache Storage API.
//!
//! On first load, streams the response body, reports the progress and computes the digest as it
//! goes, and stores an unread clone of the response in `caches`. On later loads, serves straight
//! from that cache with no network request.

use sha2::{Digest as _, Sha256};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{AbortSignal, Cache, CacheStorage, RequestInit, Response};

/// The browser's cache that holds the weights, each under its address at Hugging Face.
const CACHE_NAME: &str = "sd-x4-v1";

/// The repository of the weights at Hugging Face, at the revision this app was made for.
const REPOSITORY: &str = "https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler/resolve/572c99286543a273bfd17fac263db5a77be12c4c";

/// The weights of the model in one precision.
pub struct ModelWeights {
    pub unet: WeightFile,
    pub vae: WeightFile,
    pub half: bool,
}

/// A file of weights.
pub struct WeightFile {
    /// Its path in the repository.
    path: &'static str,
    /// Its name under a base URL of the user's own.
    name: &'static str,
    /// The SHA-256 of its content, in lowercase hex.
    sha256: &'static str,
}

pub static FP32: ModelWeights = ModelWeights {
    unet: WeightFile {
        path: "unet/diffusion_pytorch_model.safetensors",
        name: "unet.safetensors",
        sha256: "b6dc05aaae1ba43c230612932492a81e431126582481fd6c7d94c6b15f9ce584",
    },
    vae: WeightFile {
        path: "vae/diffusion_pytorch_model.safetensors",
        name: "vae.safetensors",
        sha256: "33478c297ec29218100f8ee86007b3ab4c2701896d5ca5c9e3a84fc29f678183",
    },
    half: false,
};

pub static FP16: ModelWeights = ModelWeights {
    unet: WeightFile {
        path: "unet/diffusion_pytorch_model.fp16.safetensors",
        name: "unet.fp16.safetensors",
        sha256: "473c61882010d657c0c3aa27f62ee85d4b8cd3b40a4877b19a05d05bb4df20bb",
    },
    vae: WeightFile {
        path: "vae/diffusion_pytorch_model.fp16.safetensors",
        name: "vae.fp16.safetensors",
        sha256: "68e6ec66e1d85ad6f5d017b1489626b36677522cdb568191ef9d5a2ee1df308d",
    },
    half: true,
};

#[derive(Clone, Debug)]
pub enum ModelStatus {
    CheckingCache,
    Downloading { received: u64, total: Option<u64> },
    Saving,
    Ready,
}

fn js_err(e: JsValue) -> String {
    e.as_string()
        .or_else(|| js_sys::Error::from(e.clone()).message().as_string())
        .unwrap_or_else(|| "unknown JS error".to_string())
}

async fn open_cache() -> Result<Cache, String> {
    let window = web_sys::window().ok_or("no window")?;
    let caches: CacheStorage = window.caches().map_err(js_err)?;
    let cache = JsFuture::from(caches.open(CACHE_NAME))
        .await
        .map_err(js_err)?;
    cache
        .dyn_into()
        .map_err(|_| "caches.open() did not resolve to a Cache".to_string())
}

/// Loads the weights of `file` from the browser's cache, or else from `base_url`, which is empty for
/// Hugging Face, and caches them.
///
/// Weights are cached and returned only when their digest is right.
/// `on_status` is called throughout so the caller can drive a progress UI, and ends the download with
/// an error of its own. `signal` aborts the request, also while the server sends nothing.
pub async fn load_weights<E: From<String>>(
    file: &WeightFile,
    base_url: &str,
    signal: &AbortSignal,
    on_status: impl Fn(ModelStatus) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    on_status(ModelStatus::CheckingCache)?;
    let cache = open_cache().await?;
    // The content is the same from either address, so it is cached under one.
    let pinned = format!("{REPOSITORY}/{}", file.path);

    let matched = JsFuture::from(cache.match_with_str(&pinned))
        .await
        .map_err(js_err)?;
    if !matched.is_undefined() {
        let resp: Response = matched
            .dyn_into()
            .map_err(|_| "cache match() did not resolve to a Response".to_string())?;
        let buf = JsFuture::from(resp.array_buffer().map_err(js_err)?)
            .await
            .map_err(js_err)?;
        on_status(ModelStatus::Ready)?;
        return Ok(js_sys::Uint8Array::new(&buf).to_vec());
    }

    let url = if base_url.is_empty() {
        pinned.clone()
    } else {
        format!("{}/{}", base_url.trim_end_matches('/'), file.name)
    };
    let window = web_sys::window().ok_or_else(|| "no window".to_string())?;
    let options = RequestInit::new();
    options.set_signal(Some(signal));
    let resp_val = JsFuture::from(window.fetch_with_str_and_init(&url, &options))
        .await
        .map_err(|err| format!("{}: {url}", js_err(err)))?;
    let resp: Response = resp_val
        .dyn_into()
        .map_err(|_| "fetch() did not resolve to a Response".to_string())?;
    if !resp.ok() {
        return Err(format!("HTTP {}: {url}", resp.status()).into());
    }

    let total = resp
        .headers()
        .get("content-length")
        .ok()
        .flatten()
        .and_then(|s| s.parse::<u64>().ok());

    // Clone *before* reading the body: Response bodies can only be consumed
    // once, so this tees the underlying stream — one copy we read here for
    // progress, one untouched copy we hand to `cache.put` below.
    let resp_for_cache = resp.clone().map_err(js_err)?;

    on_status(ModelStatus::Downloading { received: 0, total })?;
    let body = resp
        .body()
        .ok_or_else(|| "response has no body".to_string())?;
    let reader = body
        .get_reader()
        .dyn_into::<web_sys::ReadableStreamDefaultReader>()
        .map_err(|_| "getReader() did not resolve to a default reader".to_string())?;

    let mut received: u64 = 0;
    let mut bytes: Vec<u8> = Vec::with_capacity(total.unwrap_or(0) as usize);
    let mut digest = Sha256::new();
    loop {
        let chunk_result = JsFuture::from(reader.read()).await.map_err(js_err)?;
        let done = js_sys::Reflect::get(&chunk_result, &"done".into())
            .map_err(js_err)?
            .as_bool()
            .unwrap_or(true);
        if done {
            break;
        }
        let value = js_sys::Reflect::get(&chunk_result, &"value".into()).map_err(js_err)?;
        let chunk = js_sys::Uint8Array::new(&value).to_vec();
        received += chunk.len() as u64;
        digest.update(&chunk);
        bytes.extend_from_slice(&chunk);
        on_status(ModelStatus::Downloading { received, total })?;
    }

    // A server can also answer with a page of its own, or a file that is cut short, under status 200.
    let sha256 = format!("{:x}", digest.finalize());
    if sha256 != file.sha256 {
        return Err(format!(
            "the {received} bytes from {url} are not the weights this app was made for: their \
             SHA-256 is {sha256} instead of {}",
            file.sha256
        )
        .into());
    }

    // Caching is an optimization, not a requirement: some browsers reject a
    // single multi-hundred-MB `Cache.put` ("Unexpected internal error") even
    // with ample disk. If it fails, warn and carry on with the bytes we already
    // downloaded rather than failing the whole upscale — next run just
    // re-downloads instead of serving from cache.
    on_status(ModelStatus::Saving)?;
    if let Err(e) = JsFuture::from(cache.put_with_str(&pinned, &resp_for_cache)).await {
        web_sys::console::warn_1(
            &format!(
                "cache.put failed for {url} (continuing without caching): {}",
                js_err(e)
            )
            .into(),
        );
    }

    on_status(ModelStatus::Ready)?;
    Ok(bytes)
}
