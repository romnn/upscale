# web — SD x4 upscaler, in the browser

Leptos 0.8 (CSR) + WASM frontend for the `sd-upscale` crate. Upload an image,
pick a few options, and it's upscaled 4x **entirely on-device** via WebGPU —
nothing is ever sent to a server. The model weights are downloaded once and
cached in the browser (Cache Storage API), so subsequent visits skip the
download.

It is a member of the workspace that plain `cargo` commands leave out, because it compiles only for
`wasm32-unknown-unknown`.

## Requirements

- Browser: **Chrome or Edge 113+** (or another browser with WebGPU enabled).
  The app checks `navigator.gpu` on load and shows a clear message if WebGPU
  isn't available — everything else in the UI is gated behind that check.
- Rust target `wasm32-unknown-unknown` (`rustup target add wasm32-unknown-unknown`).
- [`trunk`](https://trunkrs.dev/) (tested with 0.21.x): installed by `mise install`
  (declared in the repo `mise.toml`), or `cargo install trunk`.

## Build

```bash
cd crates/web
trunk build            # dev profile, output in dist/
trunk build --release  # optimized + wasm-opt'd
```

Both succeed as of this writing. `trunk build` alone is enough to sanity-check
the crate; `--release` additionally runs `wasm-opt`, which is slow (a minute
or so) given burn/wgpu's size.

## Development

```bash
cd crates/web
trunk serve --open     # http://127.0.0.1:8788
```

[`micromux`](https://github.com/romnn/micromux) runs the same with the repo-root `micromux.yaml`.

## Weights

The app downloads the UNet and the VAE from Hugging Face at a fixed revision, 2.1 GB together or
1.1 GB with **"Use fp16 weights"**. It computes the SHA-256 of each file while the file streams in,
and uses and caches it only when that is right (`src/model_cache.rs`). From then on the weights come
from the browser's Cache Storage, also after the page is loaded again.

The full precision is the default because `crates/sd-upscale`'s parity tests are verified against
it. The third input of `Upscaler::load_full`, the embedding of the empty prompt, is small and part of
the wasm binary.

### Weights from your own disk

A new browser profile can take the files from a folder instead of downloading them again. The one
the CLI keeps its fp32 files in will do:

```bash
python3 -m http.server 8787 --directory "$(sd-upscale cache dir)"/models/sdx4/*/
```

Then enter `/models` as the address in the page: `trunk serve` forwards it to that port. The folder
holds `unet.safetensors` and `vae.safetensors`, or `unet.fp16.safetensors` and
`vae.fp16.safetensors`, with the content they have on Hugging Face.

## Layout

```
crates/web/
├── Cargo.toml       # deps on sd-upscale (wgpu feature)
├── Trunk.toml        # dist dir, dev server
├── index.html         # leptos CSR mount point + stylesheet link
├── assets/
│   ├── style.css
│   └── empty_prompt_embed.safetensors  # copied from crates/sd-upscale/assets/, include_bytes!'d
└── src/
    ├── main.rs         # mounts <App/> to <body>
    ├── app.rs           # the whole UI: upload, controls, progress, previews
    ├── gpu.rs            # navigator.gpu check + one-time async wgpu device init
    ├── image_io.rs        # File/Blob -> RGBA8 via canvas; RGBA8 -> PNG file
    └── model_cache.rs      # pinned weights: download, digest, Cache Storage API
```

## A note on `gpu.rs` (why it exists)

`burn`'s wgpu backend can set up its adapter/device either synchronously
(native) or asynchronously (`Device::wgpu_options().init_async()`, required on
wasm — requesting a WebGPU adapter from the browser is an inherently async
operation, and wasm can't block on it). If you skip the async init and just
call `Upscaler::load_full(..., Device::wgpu(DeviceKind::DefaultDevice))`
directly on a fresh page load, it panics deep in `cubecl` trying to
synchronously resolve a future that can't resolve synchronously on wasm.

`gpu::gpu_device()` runs that async init once, before the first model load,
and hands back the initialized device (later calls return the same device
immediately). `Upscaler::load_full` takes that device, so every tensor runs
on the already-registered client. A tile is computed and read back in one go,
which can block the page for a while; it reacts and shows its progress
between two tiles.
