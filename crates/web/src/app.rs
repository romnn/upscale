use std::ops::ControlFlow;
use std::sync::Arc;

use futures::channel::oneshot;
use futures::future::{AbortHandle, abortable};
use leptos::prelude::*;
use sd_upscale::pipeline::{UpscaleOptions, Upscaler};
use wasm_bindgen::JsCast;
use web_sys::{DragEvent, Event, HtmlInputElement};

use crate::gpu;
use crate::image_io::{self, Original, Picture};
use crate::model_cache::{self, ModelStatus};

const DEFAULT_MODEL_BASE_URL: &str = "/models";

/// Precomputed empty-prompt CLIP embedding (`[1, 77, 1024]`, ~315 KB) is small
/// and fixed for this model release, so unlike the multi-hundred-MB UNet/VAE
/// weights it's simplest to just bake it into the wasm binary rather than
/// give it its own fetch-and-cache round trip.
const EMPTY_PROMPT_EMBED: &[u8] = include_bytes!("../assets/empty_prompt_embed.safetensors");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelPart {
    Unet,
    Vae,
}

#[derive(Clone, Debug, Default)]
enum Status {
    #[default]
    Idle,
    CheckingGpu,
    LoadingModel(ModelPart, ModelStatus),
    BuildingPipeline,
    /// The part of the run that is done, from 0 to 1.
    Running(f32),
    Done,
    Error(String),
}

impl Status {
    fn is_busy(&self) -> bool {
        matches!(
            self,
            Self::CheckingGpu | Self::LoadingModel(..) | Self::BuildingPipeline | Self::Running(_)
        )
    }
}

/// The one thing the page does at a time: read an image or upscale it.
///
/// Starting another one ends it, so that a result always belongs to the image beside it.
#[derive(Clone, Copy)]
struct Task(StoredValue<Option<AbortHandle>>);

impl Task {
    fn start(self, task: impl Future<Output = ()> + 'static) {
        self.stop();
        let (task, handle) = abortable(task);
        self.0.set_value(Some(handle));
        leptos::task::spawn_local(async move {
            task.await.ok();
        });
    }

    fn stop(self) {
        if let Some(handle) = self.0.try_update_value(Option::take).flatten() {
            handle.abort();
        }
    }
}

fn file_from_input(input: &HtmlInputElement) -> Option<web_sys::File> {
    input.files()?.get(0)
}

fn file_from_drop(ev: &DragEvent) -> Option<web_sys::File> {
    ev.data_transfer()?.files()?.get(0)
}

async fn fetch_part(
    part: ModelPart,
    url: &str,
    status: RwSignal<Status>,
) -> Result<Vec<u8>, String> {
    model_cache::load_model_bytes(url, |s| {
        status.set(Status::LoadingModel(part, s));
    })
    .await
}

/// The pipeline built from downloaded weights, shared across repeated upscales.
type CachedUpscaler = StoredValue<Option<Arc<Upscaler>>>;

#[component]
pub fn App() -> impl IntoView {
    view! {
        <main>
            <header>
                <h1>"SD x4 Upscaler"</h1>
                <p>"On-device 4x image upscaling powered by Stable Diffusion, running entirely in your browser via WebGPU. Nothing is uploaded anywhere."</p>
            </header>

            // `navigator.gpu` doesn't change mid-session, so this branch is
            // decided once at mount with plain, non-reactive Rust control flow
            // rather than a `move ||` view closure.
            {if gpu::navigator_has_webgpu() {
                view! { <Workspace /> }.into_any()
            } else {
                view! {
                    <div class="notice error">
                        "This browser doesn't support WebGPU. Please use a recent Chrome or Edge (113+) with WebGPU enabled."
                    </div>
                }.into_any()
            }}

            <footer>
                "First run downloads the model weights (UNet + VAE, ~2 GB combined) and caches them in your browser via the Cache Storage API. Subsequent runs load from cache with no re-download."
            </footer>
        </main>
    }
}

/// The upscaler itself: model settings, image input, controls and results.
#[component]
fn Workspace() -> impl IntoView {
    let model_base_url = RwSignal::new(DEFAULT_MODEL_BASE_URL.to_string());
    let steps = RwSignal::new(20u32);
    let noise_level = RwSignal::new(20i64);
    // Opt-in fp16 weights: ~1 GB download instead of ~2 GB, up-converted to f32
    // on load, so inference runs in f32 on fp16-rounded weights. Off by default.
    let fp16 = RwSignal::new(false);

    let original: RwSignal<Option<Arc<Original>>> = RwSignal::new(None);
    let result: RwSignal<Option<Picture>> = RwSignal::new(None);
    let status: RwSignal<Status> = RwSignal::new(Status::Idle);
    let task = Task(StoredValue::new(None));
    let busy = move || status.with(Status::is_busy);

    // Non-reactive cache of the built pipeline, kept across repeated "Upscale"
    // clicks so the ~2 GB download + safetensors parse only happens once per
    // page load. The raw model bytes are deliberately *not* retained: they're
    // consumed by `load_full` and freed once the pipeline is built (holding them
    // too would double peak memory past the wasm32 4 GB limit), and the browser
    // Cache Storage already persists the download for a rebuild.
    //
    // A `StoredValue` (rather than a signal) because holding the constructed
    // `Upscaler` shouldn't trigger a re-render.
    // `Arc` so we can clone a handle out of the stored value and hold it across
    // the `.await` of the (async) upscale.
    let upscaler: CachedUpscaler = StoredValue::new(None);
    // Which precision the cached pipeline was built for, so toggling fp16
    // mid-session rebuilds with the right weights instead of reusing the wrong
    // ones.
    let loaded_half: StoredValue<Option<bool>, LocalStorage> = StoredValue::new_local(None);

    let on_upscale = move |_| {
        let Some(src) = original.get_untracked() else {
            return;
        };
        let weights = ModelWeights::at(&model_base_url.get_untracked(), fp16.get_untracked());
        let opts = UpscaleOptions {
            steps: steps.get_untracked() as usize,
            noise_level: noise_level.get_untracked(),
            // Another run of the same image gives another result.
            seed: (js_sys::Math::random() * u32::MAX as f64) as u64,
            ..UpscaleOptions::default()
        };

        // Switching precision means the cached pipeline is for the wrong weights
        // — drop it so it rebuilds (the browser cache keys the two precisions'
        // URLs separately, so each downloads at most once).
        if loaded_half.with_value(|h| *h != Some(weights.half)) {
            upscaler.set_value(None);
            loaded_half.set_value(Some(weights.half));
        }

        result.set(None);
        status.set(Status::CheckingGpu);
        task.start(async move {
            match run_upscale(src, &weights, opts, upscaler, status).await {
                Ok(upscaled) => {
                    result.set(Some(upscaled));
                    status.set(Status::Done);
                }
                Err(err) => status.set(Status::Error(err)),
            }
        });
    };
    let progress = move || match status.get() {
        Status::Running(done) => done,
        _ => 0.0,
    };
    let on_stop = move |_| {
        task.stop();
        status.set(Status::Idle);
    };

    view! {
        <ModelSettings model_base_url=model_base_url fp16=fp16 />
        <Dropzone original=original result=result status=status task=task />
        <div class="panel">
            <Sliders steps=steps noise_level=noise_level />

            // The work a run would be.
            {move || original.get().filter(|_| !busy()).map(|img| {
                let options = UpscaleOptions::default();
                let (width, height) = (img.picture.width as usize, img.picture.height as usize);
                let tiles = tiling::tiles(width, height, options.tile, options.overlap).len();
                view! { <div class="meta">{format!("{tiles} tiles of {} steps", steps.get())}</div> }
            })}

            {move || if busy() {
                view! { <button on:click=on_stop>"Stop"</button> }.into_any()
            } else {
                view! {
                    <button disabled=move || original.get().is_none() on:click=on_upscale>
                        "Upscale 4x"
                    </button>
                }.into_any()
            }}

            <StatusLine status=status />

            {move || busy().then(|| view! {
                <div class="progress-track">
                    <div class="progress-fill" style:width=move || format!("{}%", progress() * 100.0)></div>
                </div>
            })}
        </div>
        <Previews original=original result=result />
    }
}

/// Where the UNet and VAE weights of one precision are served.
struct ModelWeights {
    unet_url: String,
    vae_url: String,
    half: bool,
}

impl ModelWeights {
    fn at(base: &str, half: bool) -> Self {
        let suffix = if half {
            "fp16.safetensors"
        } else {
            "safetensors"
        };
        Self {
            unet_url: format!("{base}/unet.{suffix}"),
            vae_url: format!("{base}/vae.{suffix}"),
            half,
        }
    }
}

/// Upscale `src` ×4, building the pipeline first unless `upscaler` caches one.
///
/// Reports its stages through `status` and returns the error message to show when a stage fails.
async fn run_upscale(
    src: Arc<Original>,
    weights: &ModelWeights,
    opts: UpscaleOptions,
    upscaler: CachedUpscaler,
    status: RwSignal<Status>,
) -> Result<Picture, String> {
    let device = gpu::gpu_device()
        .await
        .map_err(|err| format!("WebGPU init failed: {err}"))?;

    // Only fetch + build when there's no cached pipeline. The fetched
    // bytes stay in local variables and are moved into `load_full`, which
    // consumes and frees them as it loads — so wasm never holds the raw
    // UNet buffer and a copy at the same time.
    let up = if let Some(up) = upscaler.get_value() {
        up
    } else {
        let unet = fetch_part(ModelPart::Unet, &weights.unet_url, status)
            .await
            .map_err(|err| format!("UNet download failed: {err}"))?;
        let vae = fetch_part(ModelPart::Vae, &weights.vae_url, status)
            .await
            .map_err(|err| format!("VAE download failed: {err}"))?;
        status.set(Status::BuildingPipeline);
        let up = Upscaler::load_full(unet, vae, EMPTY_PROMPT_EMBED, weights.half, device)
            .map_err(|err| format!("failed to build pipeline: {err}"))?;
        let up = Arc::new(up);
        upscaler.set_value(Some(Arc::clone(&up)));
        up
    };

    status.set(Status::Running(0.0));
    // This future may be dropped at any time, the pipeline's may not.
    // So the pipeline runs by itself, and ends after a tile once nobody waits for the result.
    let (sender, receiver) = oneshot::channel();
    leptos::task::spawn_local(async move {
        let (width, height) = (src.picture.width as usize, src.picture.height as usize);
        let result = up
            .upscale_rgba(&src.rgba, width, height, &opts, &mut |done| {
                if sender.is_canceled() {
                    return ControlFlow::Break(());
                }
                status.set(Status::Running(done));
                ControlFlow::Continue(())
            })
            .await;
        sender.send(result).ok();
    });
    let (rgba, ow, oh) = receiver
        .await
        .ok()
        .and_then(Result::transpose)
        .ok_or("the run ended early")??;
    image_io::encode_png(rgba, ow as u32, oh as u32)
        .await
        .map_err(|err| format!("failed to encode result: {err}"))
}

#[component]
fn ModelSettings(model_base_url: RwSignal<String>, fp16: RwSignal<bool>) -> impl IntoView {
    view! {
        <div class="panel model-url">
            <div class="field">
                <label for="model-url">"Model base URL (expects " <code>"unet.safetensors"</code> " and " <code>"vae.safetensors"</code> " under it — plus " <code>".fp16.safetensors"</code> " variants if fp16 is checked)"</label>
                <input
                    id="model-url"
                    type="text"
                    prop:value=move || model_base_url.get()
                    on:input=move |ev| model_base_url.set(event_target_value(&ev))
                />
            </div>
            <div class="field checkbox-field">
                <label>
                    <input
                        type="checkbox"
                        prop:checked=move || fp16.get()
                        on:change=move |ev| fp16.set(event_target_checked(&ev))
                    />
                    " Use fp16 weights (~1 GB download instead of ~2 GB; up-converted to f32 on load)"
                </label>
            </div>
        </div>
    }
}

/// The file picker and drop target that decodes a chosen image into `original`.
#[component]
fn Dropzone(
    original: RwSignal<Option<Arc<Original>>>,
    result: RwSignal<Option<Picture>>,
    status: RwSignal<Status>,
    task: Task,
) -> impl IntoView {
    let dragover = RwSignal::new(false);

    let load_file = move |file: web_sys::File| {
        status.set(Status::Idle);
        original.set(None);
        result.set(None);
        task.start(async move {
            match image_io::decode(&file).await {
                Ok(img) => original.set(Some(Arc::new(img))),
                Err(err) => status.set(Status::Error(err)),
            }
        });
    };

    let on_file_input = move |ev: Event| {
        let Some(input) = ev
            .target()
            .and_then(|t| t.dyn_into::<HtmlInputElement>().ok())
        else {
            return;
        };
        if let Some(file) = file_from_input(&input) {
            load_file(file);
        }
    };

    let on_drop = move |ev: DragEvent| {
        ev.prevent_default();
        dragover.set(false);
        if let Some(file) = file_from_drop(&ev) {
            load_file(file);
        }
    };

    let on_dragover = move |ev: DragEvent| {
        ev.prevent_default();
        dragover.set(true);
    };

    let on_dragleave = move |_: DragEvent| {
        dragover.set(false);
    };

    view! {
        <label
            class=move || if dragover.get() { "dropzone dragover" } else { "dropzone" }
            on:dragover=on_dragover
            on:dragleave=on_dragleave
            on:drop=on_drop
        >
            <input type="file" accept="image/*" on:change=on_file_input />
            {move || match original.get() {
                Some(_) => "Drop a new image here or click to replace it.",
                None => "Drop an image here, or click to choose a file.",
            }}
        </label>
    }
}

#[component]
fn Sliders(steps: RwSignal<u32>, noise_level: RwSignal<i64>) -> impl IntoView {
    view! {
        <div class="controls">
            <div class="field">
                <label for="steps">"Steps: " {move || steps.get()}</label>
                <input
                    id="steps"
                    type="range"
                    min="1"
                    max="50"
                    prop:value=move || steps.get().to_string()
                    on:input=move |ev| {
                        if let Ok(v) = event_target_value(&ev).parse::<u32>() {
                            steps.set(v);
                        }
                    }
                />
            </div>
            <div class="field">
                <label for="noise">"Noise level: " {move || noise_level.get()}</label>
                <input
                    id="noise"
                    type="range"
                    min="0"
                    max="350"
                    prop:value=move || noise_level.get().to_string()
                    on:input=move |ev| {
                        if let Ok(v) = event_target_value(&ev).parse::<i64>() {
                            noise_level.set(v);
                        }
                    }
                />
            </div>
        </div>
    }
}

#[component]
fn StatusLine(status: RwSignal<Status>) -> impl IntoView {
    let status_line = move || match status.get() {
        Status::Idle => String::new(),
        Status::CheckingGpu => "Initializing WebGPU device...".to_string(),
        Status::LoadingModel(part, model_status) => {
            let label = match part {
                ModelPart::Unet => "UNet",
                ModelPart::Vae => "VAE",
            };
            match model_status {
                ModelStatus::CheckingCache => format!("Checking local cache for {label}..."),
                ModelStatus::Downloading { received, total } => match total {
                    Some(total) if total > 0 => format!(
                        "Downloading {label}... {:.0} / {:.0} MB ({:.0}%)",
                        received as f64 / 1e6,
                        total as f64 / 1e6,
                        received as f64 / total as f64 * 100.0
                    ),
                    _ => format!("Downloading {label}... {:.0} MB", received as f64 / 1e6),
                },
                ModelStatus::Saving => format!("Saving {label} to browser cache..."),
                ModelStatus::Ready => format!("{label} loaded from cache."),
            }
        }
        Status::BuildingPipeline => "Building pipeline from downloaded weights...".to_string(),
        Status::Running(done) => format!("Upscaling... {:.0}%", done * 100.0),
        Status::Done => "Done.".to_string(),
        Status::Error(e) => format!("Error: {e}"),
    };

    let is_error = move || matches!(status.get(), Status::Error(_));

    view! {
        <div class=move || if is_error() { "status-line notice error" } else { "status-line" }>
            {status_line}
        </div>
    }
}

#[component]
fn Previews(
    original: RwSignal<Option<Arc<Original>>>,
    result: RwSignal<Option<Picture>>,
) -> impl IntoView {
    view! {
        <div class="previews">
            {move || original.get().map(|img| view! {
                <div class="preview">
                    <h3>"Original"</h3>
                    <img src=img.picture.url() alt="original" />
                    <div class="meta">{format!("{} x {}", img.picture.width, img.picture.height)}</div>
                </div>
            })}
            {move || result.with(|result| result.as_ref().map(|img| view! {
                <div class="preview">
                    <h3>"Upscaled (4x)"</h3>
                    <img src=img.url() alt="upscaled result" />
                    <div class="meta">{format!("{} x {}", img.width, img.height)}</div>
                    <br/>
                    <a
                        class="download-btn"
                        href=img.url()
                        download="upscaled-4x.png"
                    >
                        "Download PNG"
                    </a>
                </div>
            }))}
        </div>
    }
}
