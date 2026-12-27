use std::ops::ControlFlow;
use std::sync::Arc;

use futures::lock::Mutex;
use leptos::prelude::*;
use sd_upscale::pipeline::{UpscaleOptions, Upscaler};
use wasm_bindgen::JsCast;
use web_sys::{AbortController, AbortSignal, DragEvent, Event, HtmlInputElement};

use crate::image_io::{self, Original, Picture};
use crate::model_cache::{self, ModelStatus};
use crate::{crash, gpu};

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
    ReadingImage,
    Starting,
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
            Self::ReadingImage
                | Self::Starting
                | Self::LoadingModel(..)
                | Self::BuildingPipeline
                | Self::Running(_)
        )
    }
}

/// The one thing the page does at a time: read an image or upscale it.
#[derive(Clone, Copy)]
struct Work {
    /// Ends the turn that is on.
    turn: StoredValue<Option<AbortController>, LocalStorage>,
    status: RwSignal<Status>,
}

impl Work {
    /// Ends the turn that is on and begins another one with `status`.
    fn begin(self, status: Status) -> Turn {
        #[expect(
            clippy::expect_used,
            reason = "every browser with WebGPU has AbortController, whose constructor cannot fail"
        )]
        let turn = AbortController::new().expect("the browser has AbortController");
        let signal = turn.signal();
        let before = self.turn.try_update_value(|on| on.replace(turn));
        if let Some(before) = before.flatten() {
            before.abort();
        }
        self.status.set(status);
        Turn {
            signal,
            status: self.status,
        }
    }
}

/// The right to change the page, until another turn begins or the page crashes.
///
/// Work whose turn is over ends itself the next time it has something to show, and its download at
/// once. It is not dropped, because what the GPU and the browser are doing for it goes on, and uses
/// memory, all the same.
struct Turn {
    /// Aborted once the turn is over.
    signal: AbortSignal,
    status: RwSignal<Status>,
}

impl Turn {
    /// Shows `status`, or says that the turn is over.
    fn show(&self, status: Status) -> Result<(), End> {
        if self.signal.aborted() || crash::happened() {
            return Err(End::TurnIsOver);
        }
        self.status.set(status);
        Ok(())
    }
}

/// Why work ended before it was done.
enum End {
    TurnIsOver,
    Failed(String),
}

impl From<String> for End {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

fn file_from_input(input: &HtmlInputElement) -> Option<web_sys::File> {
    input.files()?.get(0)
}

fn file_from_drop(ev: &DragEvent) -> Option<web_sys::File> {
    ev.data_transfer()?.files()?.get(0)
}

async fn fetch_part(part: ModelPart, url: &str, turn: &Turn) -> Result<Vec<u8>, End> {
    let on_status = |status| turn.show(Status::LoadingModel(part, status));
    model_cache::load_model_bytes(url, &turn.signal, on_status).await
}

/// The model on the GPU.
///
/// A run holds the lock from the first byte it loads to the last it encodes, so that never two
/// models or two results have to fit into memory. The downloaded bytes are not kept, for the same
/// reason.
type Model = Arc<Mutex<Option<LoadedModel>>>;

struct LoadedModel {
    upscaler: Upscaler,
    half: bool,
}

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

    let original: RwSignal<Option<Original>> = RwSignal::new(None);
    let result: RwSignal<Option<Picture>> = RwSignal::new(None);
    let status: RwSignal<Status> = RwSignal::new(Status::Idle);
    let work = Work {
        turn: StoredValue::new_local(None),
        status,
    };
    let busy = move || status.with(Status::is_busy);

    let model: StoredValue<Model> = StoredValue::new(Model::default());

    let on_upscale = move |_| {
        let image = |original: &Option<Original>| {
            let original = original.as_ref()?;
            let (width, height) = (original.picture.width, original.picture.height);
            Some((Arc::clone(&original.rgba), width as usize, height as usize))
        };
        let Some((rgba, width, height)) = original.with_untracked(image) else {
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

        result.set(None);
        let turn = work.begin(Status::Starting);
        leptos::task::spawn_local(async move {
            let run = async {
                let model = model.get_value();
                let mut model = model.lock().await;
                // Another turn may have begun while this one waited.
                turn.show(Status::Starting)?;
                let model = load_model(&mut model, &weights, &turn).await?;
                let upscaled = model
                    .upscaler
                    .upscale_rgba(&rgba, width, height, &opts, &mut |done| {
                        if turn.show(Status::Running(done)).is_ok() {
                            ControlFlow::Continue(())
                        } else {
                            ControlFlow::Break(())
                        }
                    })
                    .await?;
                let Some((rgba, width, height)) = upscaled else {
                    return Err(End::TurnIsOver);
                };
                let picture = image_io::encode_png(rgba, width as u32, height as u32)
                    .await
                    .map_err(|err| format!("failed to encode result: {err}"))?;
                turn.show(Status::Done)?;
                result.set(Some(picture));
                Ok(())
            };
            if let Err(End::Failed(err)) = run.await {
                turn.show(Status::Error(err)).ok();
            }
        });
    };
    let progress = move || match status.get() {
        Status::Running(done) => done,
        _ => 0.0,
    };
    let on_stop = move |_| {
        work.begin(Status::Idle);
    };

    view! {
        <ModelSettings model_base_url=model_base_url fp16=fp16 />
        <Dropzone original=original result=result work=work />
        <div class="panel">
            <Sliders steps=steps noise_level=noise_level />

            // The work a run would be.
            {move || original.with(|img| img.as_ref().filter(|_| !busy()).map(|img| {
                let options = UpscaleOptions::default();
                let (width, height) = (img.picture.width as usize, img.picture.height as usize);
                let tiles = tiling::tiles(width, height, options.tile, options.overlap).len();
                let tiles = if tiles == 1 { "1 tile".to_string() } else { format!("{tiles} tiles") };
                view! { <div class="work">{format!("{tiles}, {} steps each", steps.get())}</div> }
            }))}

            {move || if busy() {
                view! { <button on:click=on_stop>"Stop"</button> }.into_any()
            } else {
                view! {
                    <button disabled=move || original.with(Option::is_none) on:click=on_upscale>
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

/// Loads the model into `slot`, unless it is there already.
async fn load_model<'a>(
    slot: &'a mut Option<LoadedModel>,
    weights: &ModelWeights,
    turn: &Turn,
) -> Result<&'a LoadedModel, End> {
    // A model in the other precision is freed first.
    if let Some(model) = slot.take().filter(|model| model.half == weights.half) {
        return Ok(slot.insert(model));
    }
    let device = gpu::gpu_device()
        .await
        .map_err(|err| format!("WebGPU init failed: {err}"))?;
    // `load_full` consumes the bytes and frees them as it loads, so that they and a copy are never
    // held at the same time.
    let unet = fetch_part(ModelPart::Unet, &weights.unet_url, turn).await?;
    let vae = fetch_part(ModelPart::Vae, &weights.vae_url, turn).await?;
    turn.show(Status::BuildingPipeline)?;
    let half = weights.half;
    let upscaler = Upscaler::load_full(unet, vae, EMPTY_PROMPT_EMBED, half, device)
        .map_err(|err| format!("failed to build pipeline: {err}"))?;
    Ok(slot.insert(LoadedModel { upscaler, half }))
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
    original: RwSignal<Option<Original>>,
    result: RwSignal<Option<Picture>>,
    work: Work,
) -> impl IntoView {
    let dragover = RwSignal::new(false);

    let load_file = move |file: web_sys::File| {
        let turn = work.begin(Status::ReadingImage);
        leptos::task::spawn_local(async move {
            match image_io::decode(&file).await {
                Ok(img) => {
                    if turn.show(Status::Idle).is_ok() {
                        original.set(Some(img));
                        result.set(None);
                    }
                }
                // The images on the page stay.
                Err(err) => {
                    turn.show(Status::Error(err)).ok();
                }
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
            {move || if original.with(Option::is_some) {
                "Drop a new image here or click to replace it."
            } else {
                "Drop an image here, or click to choose a file."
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
        Status::ReadingImage => "Reading the image...".to_string(),
        Status::Starting => "Starting...".to_string(),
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
    original: RwSignal<Option<Original>>,
    result: RwSignal<Option<Picture>>,
) -> impl IntoView {
    view! {
        <div class="previews">
            {move || original.with(|original| original.as_ref().map(|img| view! {
                <div class="preview">
                    <h3>"Original"</h3>
                    <img src=img.picture.url() alt="original" />
                    <div class="meta">{format!("{} x {}", img.picture.width, img.picture.height)}</div>
                </div>
            }))}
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
