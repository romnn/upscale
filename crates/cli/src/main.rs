//! Native, candle-only multi-model image upscaler.
//!
//! Loads a model by `--model` (or a `--preset` intent) and runs it on the
//! fastest available device (CUDA, else Metal, else CPU), upscaling a PNG/JPEG
//! with seam-blended tiling.
//!
//! ```text
//! cargo run --release -p cli -- -i in.png -o out.png --steps 20
//! cargo run --release -p cli -- -i in.png --model sdx4
//! ```

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use clap::Parser;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, ImageFormat, ImageReader, Rgb, RgbImage, Rgba,
    RgbaImage,
};
use indicatif::{HumanBytes, ProgressBar, ProgressStyle};

mod download;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum DtypeChoice {
    /// Full fp32 compute — matches the browser/reference output exactly.
    F32,
    /// bf16 compute — uses tensor cores for a large speedup, at some precision
    /// loss. bf16 (not fp16) keeps fp32's exponent range, which the x4-upscaler
    /// VAE needs to avoid overflow. Backend support varies (works on CUDA; wgpu
    /// may lack it).
    Bf16,
}

impl DtypeChoice {
    /// Short label for logs (`f32` / `bf16`).
    fn as_str(self) -> &'static str {
        match self {
            DtypeChoice::F32 => "f32",
            DtypeChoice::Bf16 => "bf16",
        }
    }
}

/// Which model runs the upscale. Maps to [`candle_upscale::ModelId`].
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum ModelChoice {
    /// Stable Diffusion x4 latent-diffusion upscaler.
    Sdx4,
    /// VOSR flow-matching latent upscaler.
    Vosr,
    /// TVT one-step latent upscaler.
    Tvt,
}

impl ModelChoice {
    /// The library model id this choice selects.
    fn model_id(self) -> candle_upscale::ModelId {
        match self {
            ModelChoice::Sdx4 => candle_upscale::ModelId::Sdx4,
            ModelChoice::Vosr => candle_upscale::ModelId::Vosr,
            ModelChoice::Tvt => candle_upscale::ModelId::Tvt,
        }
    }
}

/// A user-intent preset that maps to a model. Maps to [`candle_upscale::Preset`].
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum PresetChoice {
    /// Optimize for documents (text, line art, screenshots).
    Document,
    /// Optimize for photographic / natural images.
    Image,
}

impl PresetChoice {
    /// The library preset this choice selects.
    fn preset(self) -> candle_upscale::Preset {
        match self {
            PresetChoice::Document => candle_upscale::Preset::Document,
            PresetChoice::Image => candle_upscale::Preset::Image,
        }
    }
}

/// The model's fixed upscale factor. Baked into the VAE decoder's upsampling
/// stack (`[b,4,h,w]` latent → `[b,3,4h,4w]` image), so it is not a tunable — a
/// smaller net `--scale` is only reachable by shrinking around this pass.
const NATIVE_SCALE: f32 = 4.0;

/// Fixed seed for the noise, so a run is reproducible.
const SEED: u64 = 0x5D5C_A1E0;

/// Multi-model image upscaler (candle).
///
/// With no subcommand this upscales `--input`; the `cache` subcommand manages the
/// downloaded-weights cache instead.
#[derive(Parser)]
#[command(
    about = "Multi-model image upscaler (candle).",
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true
)]
struct Cli {
    /// Optional subcommand. Omit to run the upscaler (the default action).
    #[command(subcommand)]
    command: Option<Command>,
    /// The upscale arguments, used when no subcommand is given.
    #[command(flatten)]
    upscale: Args,
}

/// Top-level subcommands. Absent for the default upscale action.
#[derive(clap::Subcommand)]
enum Command {
    /// Inspect or clear the downloaded-weights cache.
    Cache {
        /// The cache action to perform.
        #[command(subcommand)]
        action: CacheAction,
    },
}

/// Actions for the `cache` subcommand.
#[derive(clap::Subcommand)]
enum CacheAction {
    /// Delete cached weights and report the bytes freed. With `--model`, only
    /// that model's weights are removed; otherwise the whole cache directory.
    Clean {
        /// Restrict the cleanup to a single model's weights.
        #[arg(long, value_enum)]
        model: Option<ModelChoice>,
    },
    /// Print the cache directory path, for manual inspection or removal.
    Dir,
}

/// Arguments for the default upscale action.
#[derive(clap::Args)]
struct Args {
    /// Input image (PNG or JPEG). Required for the upscale action — optional at
    /// the parse layer only so a bare `cache` subcommand does not demand it
    /// (clap's `subcommand_negates_reqs` does not reach `#[command(flatten)]`
    /// args), then validated by [`Args::input_path`].
    #[arg(short, long)]
    input: Option<PathBuf>,
    /// Output path. PNG or JPEG, chosen by the file extension.
    #[arg(short, long, default_value = "upscaled.png")]
    output: PathBuf,
    /// Model to run (mutually exclusive with `--preset`). With neither set, the
    /// `document` preset's model is used.
    #[arg(long, value_enum)]
    model: Option<ModelChoice>,
    /// Preset intent that selects a model (mutually exclusive with `--model`).
    #[arg(long, value_enum)]
    preset: Option<PresetChoice>,
    /// Compute precision. Defaults to `bf16` on a GPU (tensor cores, much faster,
    /// tiny accuracy cost) and to `f32`, which is exact but slower, on the CPU,
    /// which cannot compute in `bf16`.
    #[arg(long, value_enum)]
    dtype: Option<DtypeChoice>,
    /// Net output upscale factor, any value in `1 < scale ≤ 4`. The model runs a
    /// fixed ×4 pass, so a smaller factor is reached by shrinking by `4 / scale`:
    /// by default the *output* is shrunk after a full ×4 pass (full input detail,
    /// supersampled — so `--scale 2` costs the same as `--scale 4`); with `--fast`
    /// the *input* is shrunk first instead (fewer pixels, faster, some detail
    /// loss). At `--scale 4` there is no shrink either way.
    #[arg(long, default_value_t = 2.0, value_name = "FACTOR")]
    scale: f32,
    /// Reach a `--scale` below 4 by pre-shrinking the *input* before the ×4 pass
    /// — roughly `(4/scale)²`× fewer pixels through the model (e.g. ~4× faster at
    /// `--scale 2`), trading fine detail for speed — instead of the default of
    /// supersampling (full ×4 pass, then shrink the output). No effect at
    /// `--scale 4`; irrelevant for tiny inputs, where pre-shrinking only loses
    /// detail.
    #[arg(long)]
    fast: bool,
    /// Directory holding the model's weight files. When omitted, the weights are
    /// downloaded from Hugging Face to a per-model cache dir on first run (and
    /// reused after). Ignored for a part when its explicit `--unet` / `--vae`
    /// is set.
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// Explicit UNet safetensors path (overrides `--models-dir`).
    #[arg(long)]
    unet: Option<PathBuf>,
    /// Explicit VAE safetensors path (overrides `--models-dir`).
    #[arg(long)]
    vae: Option<PathBuf>,
    /// Sampler steps. Defaults to 4 for VOSR, 20 for SD-x4, and 1 for TVT.
    #[arg(long)]
    steps: Option<usize>,
    /// Low-res conditioning noise level (`0..=350`; lower = more faithful).
    #[arg(long, default_value_t = 20)]
    noise_level: i64,
    /// Tile size in pixels (the model is trained around 128). Lower values use
    /// less VRAM but produce more tiles; TVT's upstream low-memory profile uses
    /// `--tile 96 --overlap 32`.
    #[arg(long, default_value_t = 128)]
    tile: usize,
    /// Tile overlap in pixels (blended to hide seams).
    #[arg(long, default_value_t = 16)]
    overlap: usize,
    /// Tiles per model forward. Higher fills the GPU for a large speedup but needs
    /// proportionally more free VRAM. Defaults to 8 for VOSR and 1 for the other
    /// models. Lower `--batch` (or free GPU memory) if a batch runs out of memory.
    #[arg(long)]
    batch: Option<usize>,
    /// Center-crop the input to this many pixels before upscaling (handy for a
    /// quick single-tile benchmark).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    crop: Option<u32>,
    /// Suppress the progress bar and all informational logging, for programmatic
    /// use. Errors are still reported (and set a non-zero exit code).
    #[arg(short, long)]
    quiet: bool,
}

impl Args {
    /// Total linear shrink applied around the fixed ×4 pass to hit the requested
    /// net [`scale`](Self::scale). Always ≥ 1 (the model only upscales); `1.0` at
    /// `--scale 4`, `2.0` at `--scale 2`.
    fn shrink(&self) -> f32 {
        NATIVE_SCALE / self.scale
    }

    /// Shrink applied to the *input* before the ×4 pass — only under `--fast`.
    fn pre_shrink(&self) -> f32 {
        if self.fast { self.shrink() } else { 1.0 }
    }

    /// Shrink applied to the *output* after the ×4 pass — the default path.
    fn post_shrink(&self) -> f32 {
        if self.fast { 1.0 } else { self.shrink() }
    }

    /// The validated input path. `--input` is parsed as optional (see the field
    /// doc) so the `cache` subcommand need not supply it; the upscale action
    /// requires it, so a missing value is a clear error rather than a panic.
    fn input_path(&self) -> anyhow::Result<&Path> {
        self.input
            .as_deref()
            .ok_or_else(|| anyhow!("--input <INPUT> is required"))
    }
}

/// Resolve which model to load from `--model` / `--preset`.
///
/// The two flags are mutually exclusive; with neither set, the `Document`
/// preset's model is used.
fn resolve_model(args: &Args) -> anyhow::Result<candle_upscale::ModelId> {
    match (args.model, args.preset) {
        (Some(_), Some(_)) => {
            bail!("--model and --preset are mutually exclusive; pass at most one")
        }
        (Some(m), None) => Ok(m.model_id()),
        (None, Some(p)) => Ok(p.preset().model()),
        (None, None) => Ok(candle_upscale::Preset::Document.model()),
    }
}

/// The cache sub-directory name for a model's downloaded weights (also the label
/// in the download note). Stable across builds so the cache is reused.
fn model_dir_name(id: candle_upscale::ModelId) -> &'static str {
    match id {
        candle_upscale::ModelId::Sdx4 => "sdx4",
        candle_upscale::ModelId::Vosr => "vosr",
        candle_upscale::ModelId::Tvt => "tvt",
    }
}

/// Resolve the directory the model loads its weights from.
///
/// With `--models-dir` set, that directory is used as-is (the dev workflow, no
/// download). Without it, the model's [`manifest`](candle_upscale::ModelId::manifest)
/// weights are downloaded to (and reused from) a per-model cache dir; a model
/// with no manifest has no auto-download path and errors asking for `--models-dir`.
fn resolve_weights_root(id: candle_upscale::ModelId, args: &Args) -> anyhow::Result<PathBuf> {
    if let Some(dir) = &args.models_dir {
        return Ok(dir.clone());
    }
    match id.manifest() {
        Some(files) => download::ensure_weights(model_dir_name(id), files, args.quiet),
        None => bail!(
            "the {} model has no published weights; pass --models-dir <dir> with its \
             prepared weights",
            model_dir_name(id)
        ),
    }
}

/// Resize `dim` down by `shrink` (≥ 1), rounding to the nearest pixel and never
/// below 1. `shrink == 1.0` is returned unchanged.
fn shrink_dim(dim: u32, shrink: f32) -> u32 {
    if shrink <= 1.0 {
        return dim;
    }
    ((dim as f32 / shrink).round() as u32).max(1)
}

/// `"WxH → …"` description of the scale transform for model-input dims `w`×`h`,
/// naming the fixed ×4 pass and, on the supersample path, the post-shrink to the
/// requested net scale (e.g. `64x64 → 256x256 (×4), supersampled → 128x128`).
fn scale_desc(w: usize, h: usize, args: &Args) -> String {
    let native = NATIVE_SCALE as usize;
    let (mw, mh) = (w * native, h * native);
    let shrink = args.post_shrink();
    if shrink > 1.0 {
        let (fw, fh) = (
            shrink_dim(mw as u32, shrink) as usize,
            shrink_dim(mh as u32, shrink) as usize,
        );
        format!("{w}x{h} → {mw}x{mh} (×{native}), supersampled → {fw}x{fh}")
    } else {
        format!("{w}x{h} → {mw}x{mh}")
    }
}

fn center_crop(img: RgbaImage, crop: u32) -> RgbaImage {
    let (iw, ih) = (img.width(), img.height());
    let (cw, ch) = (crop.min(iw), crop.min(ih));
    let (cx, cy) = ((iw - cw) / 2, (ih - ch) / 2);
    image::imageops::crop_imm(&img, cx, cy, cw, ch).to_image()
}

/// Resolution of the tile-progress bar. The pipeline reports a `[0, 1]` fraction
/// (it owns the tile count), so we map that onto a fixed length for indicatif to
/// render the bar and derive an ETA from.
const PROGRESS_LEN: u64 = 1000;

/// Build the tile-progress bar, or `None` in `--quiet` mode.
///
/// Drawn to stderr, so stdout stays free for programmatic use. The steady tick
/// keeps the elapsed timer and bar refreshing during the slow first tile (kernel
/// compile / autotune), which otherwise looks hung.
fn progress_bar(quiet: bool) -> anyhow::Result<Option<ProgressBar>> {
    if quiet {
        return Ok(None);
    }
    let pb = ProgressBar::new(PROGRESS_LEN);
    pb.set_style(
        ProgressStyle::with_template(
            "  {bar:40.cyan/blue} {percent:>3}%  [{elapsed_precise}] eta {eta}",
        )
        .context("build progress-bar template")?
        .progress_chars("=>-"),
    );
    pb.enable_steady_tick(Duration::from_millis(120));
    Ok(Some(pb))
}

/// The image that goes into the model.
struct Input {
    image: RgbaImage,
    /// The color profile that says what the pixels mean, for the output to carry too.
    icc_profile: Option<Vec<u8>>,
}

/// Loads the input image as a viewer shows it, turned as its orientation tag says, and applies the
/// model-agnostic preprocessing: optional center-crop, then, only under `--fast`, an up-front
/// `4/scale`× downsample so the native ×4 pass lands at the requested net scale.
fn prepare_input(args: &Args) -> anyhow::Result<Input> {
    let input = args.input_path()?;
    let (img, icc_profile) =
        decode(input).with_context(|| format!("open input {}", input.display()))?;
    let img = img.into_rgba8();
    let img = match args.crop {
        Some(c) => center_crop(img, c),
        None => img,
    };
    let shrink = args.pre_shrink();
    let img = if shrink > 1.0 {
        let (iw, ih) = (img.width(), img.height());
        let (dw, dh) = (shrink_dim(iw, shrink), shrink_dim(ih, shrink));
        if !args.quiet {
            eprintln!("--fast: pre-downsampling input {iw}×{ih} → {dw}×{dh} before the ×4 pass");
        }
        image::imageops::resize(&img, dw, dh, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };
    Ok(Input {
        image: img,
        icc_profile,
    })
}

/// Reads an image upright, with its color profile where that describes RGB pixels.
///
/// The decoder turns gray and CMYK pixels into RGB, which their own profile does not describe.
fn decode(path: &Path) -> anyhow::Result<(DynamicImage, Option<Vec<u8>>)> {
    let mut decoder = ImageReader::open(path)?.into_decoder()?;
    // `image::open` refuses an image that takes too much memory in the same way.
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;
    let icc_profile = decoder
        .icc_profile()?
        .filter(|profile| profile.get(16..20) == Some(b"RGB "));
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    Ok((img, icc_profile))
}

/// The format `--output` names by its extension.
fn output_format(output: &Path) -> anyhow::Result<ImageFormat> {
    match ImageFormat::from_path(output) {
        Ok(format @ (ImageFormat::Png | ImageFormat::Jpeg)) => Ok(format),
        _ => bail!(
            "cannot write {}: the output name has to end in .png, .jpg or .jpeg",
            output.display()
        ),
    }
}

/// Fails where the output is a file that cannot be written, or new in a directory that cannot.
fn check_writable(output: &Path) -> anyhow::Result<()> {
    let checked = match std::fs::metadata(output) {
        Ok(found) if found.is_file() || found.is_dir() => {
            std::fs::File::options().write(true).open(output).map(drop)
        }
        // A pipe or a device is opened only once, for the image.
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let parent = output.parent().unwrap_or(output);
            // An empty path is the current directory.
            tempfile::tempfile_in(Path::new(".").join(parent)).map(drop)
        }
        Err(err) => Err(err),
    };
    checked.with_context(|| format!("cannot write {}", output.display()))
}

fn create_output_parent(output: &Path) -> anyhow::Result<()> {
    let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    else {
        return Ok(());
    };
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create output directory {}", parent.display()))
}

/// Write the upscaled RGBA8 buffer to `--output`, with the input's color profile.
///
/// On the default (non-`--fast`) path the model's full ×4 output is downsampled
/// by `4/scale` here so the saved image lands at the requested net `--scale` —
/// supersampling, which also anti-aliases. JPEG has no transparency, so its image is put on white.
fn write_output(
    args: &Args,
    format: ImageFormat,
    icc_profile: Option<Vec<u8>>,
    out: Vec<u8>,
    ow: usize,
    oh: usize,
) -> anyhow::Result<()> {
    let img = RgbaImage::from_raw(ow as u32, oh as u32, out).context("assemble output image")?;
    let shrink = args.post_shrink();
    let img = if shrink > 1.0 {
        let (dw, dh) = (shrink_dim(ow as u32, shrink), shrink_dim(oh as u32, shrink));
        if !args.quiet {
            eprintln!("supersample: downsampling output {ow}×{oh} → {dw}×{dh}");
        }
        resize(img, dw, dh)
    } else {
        img
    };
    let (ow, oh) = (img.width(), img.height());
    let mut bytes = Vec::new();
    if format == ImageFormat::Jpeg {
        let img = DynamicImage::ImageRgb8(on_white(&img));
        encode(&img, JpegEncoder::new(&mut bytes), icc_profile)?;
    } else {
        let img = DynamicImage::ImageRgba8(img);
        encode(&img, PngEncoder::new(&mut bytes), icc_profile)?;
    }
    std::fs::write(&args.output, bytes)
        .with_context(|| format!("write output {}", args.output.display()))?;
    if !args.quiet {
        eprintln!("wrote {} ({ow}×{oh})", args.output.display());
    }
    Ok(())
}

/// Resizes an image for viewing: the color of a pixel counts as much as the pixel is opaque.
fn resize(mut img: RgbaImage, width: u32, height: u32) -> RgbaImage {
    for Rgba([red, green, blue, alpha]) in img.pixels_mut() {
        for color in [red, green, blue] {
            *color = ((u32::from(*color) * u32::from(*alpha) + 127) / 255) as u8;
        }
    }
    let filter = image::imageops::FilterType::Lanczos3;
    let mut img = image::imageops::resize(&img, width, height, filter);
    for Rgba([red, green, blue, alpha]) in img.pixels_mut() {
        let alpha = u32::from(*alpha);
        for color in [red, green, blue] {
            let whole = (u32::from(*color) * 255 + alpha / 2).checked_div(alpha);
            *color = whole.unwrap_or(0).min(255) as u8;
        }
    }
    img
}

/// Puts an image on a white background.
fn on_white(img: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let Rgba([red, green, blue, alpha]) = *img.get_pixel(x, y);
        let alpha = u32::from(alpha);
        Rgb([red, green, blue]
            .map(|color| ((u32::from(color) * alpha + 255 * (255 - alpha) + 127) / 255) as u8))
    })
}

/// Encodes an image with the color profile its pixels are in.
fn encode(
    img: &DynamicImage,
    mut encoder: impl ImageEncoder,
    icc_profile: Option<Vec<u8>>,
) -> anyhow::Result<()> {
    if let Some(profile) = icc_profile {
        encoder.set_icc_profile(profile)?;
    }
    img.write_with_encoder(encoder)?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        None => run_upscale(cli.upscale),
        Some(Command::Cache { action }) => run_cache(action),
    }
}

/// Run the `cache` subcommand: print the cache path or clear cached weights.
fn run_cache(action: CacheAction) -> anyhow::Result<()> {
    match action {
        CacheAction::Dir => {
            println!("{}", download::cache_dir().display());
            Ok(())
        }
        CacheAction::Clean { model } => run_cache_clean(model),
    }
}

/// Remove cached weights (a single model's with `--model`, else the whole cache),
/// reporting the freed size. A not-yet-cached target is a no-op, not an error.
fn run_cache_clean(model: Option<ModelChoice>) -> anyhow::Result<()> {
    let target = match model {
        Some(m) => download::model_cache_dir(model_dir_name(m.model_id())),
        None => download::cache_dir(),
    };
    if !target.exists() {
        println!("nothing to clean: {} does not exist", target.display());
        return Ok(());
    }
    let freed = download::dir_size(&target);
    std::fs::remove_dir_all(&target).with_context(|| format!("remove {}", target.display()))?;
    println!("removed {} (freed {})", target.display(), HumanBytes(freed));
    Ok(())
}

/// Run the default upscale action for `args`.
fn run_upscale(args: Args) -> anyhow::Result<()> {
    let id = resolve_model(&args)?;
    let steps = args.steps.unwrap_or_else(|| id.default_steps());
    let batch = args.batch.unwrap_or_else(|| id.default_batch());

    // The shared upper bound keeps the value valid for SD-x4's 1000-entry
    // scheduler; every iterative model requires at least one step.
    if !(1..1000).contains(&steps) {
        bail!("--steps must be in 1..=999 (got {steps})");
    }
    if batch == 0 {
        bail!("--batch must be at least 1");
    }
    if !(0..=350).contains(&args.noise_level) {
        bail!(
            "--noise-level must be in 0..=350 (got {})",
            args.noise_level
        );
    }
    // The model only ever upscales ×4; a net factor at or below 1 is not an
    // upscale, and above 4 the model cannot reach. (`!(_ > 1.0 && …)` also rejects
    // a NaN `--scale`.)
    if !(args.scale > 1.0 && args.scale <= NATIVE_SCALE) {
        bail!(
            "--scale must be in 1 < scale ≤ {NATIVE_SCALE} (got {})",
            args.scale
        );
    }

    let quiet = args.quiet;
    let device = candle_upscale::select_device()?;
    let dtype_choice = args.dtype.unwrap_or(if device.is_cpu() {
        DtypeChoice::F32
    } else {
        DtypeChoice::Bf16
    });
    let dtype = match dtype_choice {
        DtypeChoice::F32 => candle_upscale::DType::F32,
        DtypeChoice::Bf16 if device.is_cpu() => {
            bail!("--dtype bf16 needs a GPU, and none was found; leave it out or pass f32")
        }
        DtypeChoice::Bf16 => candle_upscale::DType::BF16,
    };

    // Everything that can be wrong with the paths shows before the weights are downloaded.
    let format = output_format(&args.output)?;
    let input = prepare_input(&args)?;
    create_output_parent(&args.output)?;
    check_writable(&args.output)?;

    let weights_root = resolve_weights_root(id, &args)?;
    let cfg = candle_upscale::LoadConfig {
        device,
        dtype,
        weights_root,
        unet: args.unet.clone(),
        vae: args.vae.clone(),
    };
    if !quiet {
        eprintln!("loading {id:?} model ({})…", dtype_choice.as_str());
    }
    let t = Instant::now();
    let model = candle_upscale::load_model(id, &cfg).map_err(|e| anyhow!("load model: {e}"))?;
    if !quiet {
        eprintln!("  loaded in {:.1}s", t.elapsed().as_secs_f32());
    }

    let (w, h) = (input.image.width() as usize, input.image.height() as usize);
    let opts = candle_upscale::UpscaleOptions {
        steps,
        noise_level: args.noise_level,
        tile: args.tile,
        overlap: args.overlap,
        batch,
    };
    if !quiet {
        eprintln!(
            "upscaling {} ({} steps, noise {}, {})…",
            scale_desc(w, h, &args),
            steps,
            args.noise_level,
            dtype_choice.as_str(),
        );
    }

    let pb = progress_bar(quiet)?;
    let t = Instant::now();
    let (out, ow, oh) = model
        .upscale_rgba(&input.image, w, h, &opts, SEED, &mut |p| {
            if let Some(pb) = &pb {
                pb.set_position((p * PROGRESS_LEN as f32).round() as u64);
            }
        })
        .map_err(|e| anyhow!("upscale: {e}"))?;
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }
    if !quiet {
        eprintln!("  done in {:.1}s", t.elapsed().as_secs_f32());
    }
    write_output(&args, format, input.icc_profile, out, ow, oh)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser as _;
    use image::codecs::jpeg::JpegEncoder;
    use image::{DynamicImage, ImageEncoder as _, ImageFormat, Rgba, RgbaImage};

    use super::{
        Cli, check_writable, create_output_parent, decode, encode, output_format, write_output,
    };

    #[test]
    fn accepts_output_filename_without_parent() -> anyhow::Result<()> {
        create_output_parent(Path::new("output.png"))
    }

    #[test]
    fn the_output_name_picks_png_or_jpeg() -> anyhow::Result<()> {
        assert_eq!(output_format(Path::new("a/b.png"))?, ImageFormat::Png);
        assert_eq!(output_format(Path::new("b.JPG"))?, ImageFormat::Jpeg);
        assert_eq!(output_format(Path::new("b.jpeg"))?, ImageFormat::Jpeg);
        assert!(output_format(Path::new("b.webp")).is_err());
        assert!(output_format(Path::new("b")).is_err());
        Ok(())
    }

    #[test]
    fn a_check_of_the_output_leaves_no_file() -> anyhow::Result<()> {
        let folder = tempfile::tempdir()?;
        assert!(check_writable(folder.path()).is_err());
        assert!(check_writable(&folder.path().join("x".repeat(300))).is_err());
        let output = folder.path().join("out.png");
        check_writable(&output)?;
        assert!(!output.exists());
        std::fs::write(&output, "an earlier result")?;
        check_writable(&output)?;
        assert_eq!(std::fs::read(&output)?, b"an earlier result");
        Ok(())
    }

    /// What lies under transparent pixels does not show, also where the image is made smaller.
    #[test]
    fn transparent_pixels_have_no_color() -> anyhow::Result<()> {
        // White, black that is transparent, and black that is half transparent.
        let bands = [[255; 4], [0; 4], [0, 0, 0, 128]];
        let img = RgbaImage::from_fn(96, 32, |x, _| Rgba(bands[x as usize / 32]));
        let folder = tempfile::tempdir()?;
        let written = |name: &str, format| -> anyhow::Result<DynamicImage> {
            let output = folder.path().join(name);
            let mut args = Cli::try_parse_from(["upscale", "--scale", "2"])?.upscale;
            args.output.clone_from(&output);
            write_output(&args, format, None, img.to_vec(), 96, 32)?;
            Ok(image::open(output)?)
        };

        let png = written("out.png", ImageFormat::Png)?.into_rgba8();
        assert_eq!(png.dimensions(), (48, 16));
        for (x, _, &Rgba([red, _, _, alpha])) in png.enumerate_pixels() {
            assert!(x > 20 || alpha == 0 || red == 255, "{red} at {x}");
        }
        assert_eq!([8, 24, 40].map(|x| png.get_pixel(x, 8)[3]), [255, 0, 128]);

        let jpeg = written("out.jpg", ImageFormat::Jpeg)?.into_rgb8();
        for (x, white) in [(8, 255_u8), (24, 255), (40, 127)] {
            let [red, ..] = jpeg.get_pixel(x, 8).0;
            assert!(red.abs_diff(white) < 3, "{red} at {x}");
        }
        Ok(())
    }

    /// A JPEG of 40x24 pixels tagged to be turned by 90 degrees, with a color profile.
    fn phone_photo(profile: &[u8]) -> anyhow::Result<tempfile::NamedTempFile> {
        // One TIFF directory with one entry: tag 0x0112, a short, with the value 6.
        let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        let file = tempfile::Builder::new().suffix(".jpg").tempfile()?;
        let mut encoder = JpegEncoder::new(&file);
        encoder.set_exif_metadata(exif.to_vec())?;
        encode(
            &DynamicImage::new_rgb8(40, 24),
            encoder,
            Some(profile.to_vec()),
        )?;
        Ok(file)
    }

    #[test]
    fn a_photo_is_read_upright_with_its_color_profile() -> anyhow::Result<()> {
        let rgb = [&[0; 16][..], b"RGB ", &[0; 108]].concat();
        let photo = phone_photo(&rgb)?;
        let (img, profile) = decode(photo.path())?;
        assert_eq!((img.width(), img.height()), (24, 40));
        assert_eq!(profile, Some(rgb));

        // The profile of gray pixels does not describe the RGB they become.
        let gray = [&[0; 16][..], b"GRAY", &[0; 108]].concat();
        let (_, profile) = decode(phone_photo(&gray)?.path())?;
        assert_eq!(profile, None);
        Ok(())
    }
}
