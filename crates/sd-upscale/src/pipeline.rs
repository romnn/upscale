//! The upscale pipeline — the public entry point the frontend calls.
//!
//! Replicates `StableDiffusionUpscalePipeline` (guidance_scale=0, so no CFG):
//! preprocess low-res to `[-1,1]`, DDPM-noise it once at `noise_level`, then a
//! DDIM loop of `unet(cat[latents, image]) → step`, and finally
//! `vae.decode(latents / scaling_factor)` mapped back to `[0,1]`.

use std::ops::ControlFlow;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use tiling::{Batch, Canvas};

use crate::scheduler::{DdimScheduler, LowResNoiser};
use crate::unet::Unet;
use crate::vae::VaeDecoder;
use crate::weights::{load_embed_bytes, load_unet_bytes, load_vae_decoder_bytes};

/// VAE latent scaling factor for the x4 upscaler (`vae.config.scaling_factor`).
const SCALING_FACTOR: f64 = 0.08333;
/// How many times as wide and as high the result is.
pub const SCALE: usize = 4;

/// Tunables exposed to the UI. Defaults mirror the reference pipeline's fast path.
#[derive(Clone, Debug)]
pub struct UpscaleOptions {
    /// DDIM steps (more = slower, sharper). Reference default 20–40.
    pub steps: usize,
    /// Low-res conditioning noise level `0..=350`. Lower = more faithful.
    pub noise_level: i64,
    /// Low-res tile size in pixels (bounds GPU/VRAM per tile; the model is
    /// trained around 128px tiles).
    pub tile: usize,
    /// Tile overlap in pixels (blended to hide seams).
    pub overlap: usize,
    /// Tiles processed per UNet/VAE forward. A single 128px tile badly
    /// underutilizes a discrete GPU; batching stacks tiles on the batch
    /// dimension to fill it, trading VRAM for throughput. `1` runs one tile per
    /// forward.
    pub batch: usize,
    /// Picks the noise the image starts from. The same seed gives the same result.
    pub seed: u64,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            steps: 20,
            noise_level: 20,
            tile: 128,
            overlap: 16,
            batch: 1,
            seed: 0,
        }
    }
}

/// Loaded model + device, ready to upscale images.
pub struct Upscaler {
    vae: VaeDecoder,
    unet: Option<Unet>,
    /// Precomputed empty-prompt CLIP embedding `[1, 77, 1024]`.
    text_embed: Option<Tensor<3>>,
    device: Device,
}

impl Upscaler {
    /// Full pipeline from already-loaded components (used by tests and, once the
    /// browser wires in the UNet + embedding, by [`Self::upscale_rgba`]).
    pub fn new(unet: Unet, vae: VaeDecoder, text_embed: Tensor<3>, device: Device) -> Self {
        Self {
            vae,
            unet: Some(unet),
            text_embed: Some(text_embed),
            device,
        }
    }

    /// Full browser entry point: load the UNet, VAE, and precomputed empty-prompt
    /// embedding from fetched safetensors bytes. Enables real diffusion upscaling.
    ///
    /// Set `half = true` when the UNet/VAE bytes are `*.fp16.safetensors` (~half
    /// the download); they're up-converted to f32 on load, so inference runs in
    /// f32 on fp16-rounded weights. The embedding is always f32.
    ///
    /// Takes `unet_bytes`/`vae_bytes` by value and consumes them as it loads (the
    /// UNet first, so its ~1.76 GB frees before the VAE loads). This bounds peak
    /// wasm memory — a retained or copied UNet buffer overflows the wasm32 4 GB
    /// address space.
    pub fn load_full(
        unet_bytes: Vec<u8>,
        vae_bytes: Vec<u8>,
        embed_bytes: &[u8],
        half: bool,
        device: Device,
    ) -> Result<Self, String> {
        let unet = load_unet_bytes(unet_bytes, half, &device)?;
        let vae = load_vae_decoder_bytes(vae_bytes, half, &device)?;
        let embed = load_embed_bytes(embed_bytes, &device)?;
        Ok(Self::new(unet, vae, embed, device))
    }

    /// Placeholder loader: VAE only. `upscale_rgba` falls back to nearest ×4
    /// until the UNet + embedding are supplied via [`Self::load_full`]/[`Self::new`].
    /// Signature kept stable for the frontend.
    pub fn from_safetensors_bytes(vae_bytes: &[u8], device: Device) -> Result<Self, String> {
        let vae = load_vae_decoder_bytes(vae_bytes.to_vec(), false, &device)?;
        Ok(Self {
            vae,
            unet: None,
            text_embed: None,
            device,
        })
    }

    fn is_full(&self) -> bool {
        self.unet.is_some() && self.text_embed.is_some()
    }

    /// Cast the loaded UNet, VAE, and text-embedding tensors to `dtype`.
    ///
    /// Weights load at their on-disk precision (f32), whereas the pipeline's
    /// activations (the image, the noise, the embedding) follow the
    /// device's default float dtype.
    /// Running the device in bf16/f16 for tensor-core throughput therefore needs
    /// the weights brought to that same dtype, which this does in a single pass.
    ///
    /// A no-op when `dtype` already matches the weights (e.g. a device with the
    /// default f32 dtype casting to f32).
    #[must_use]
    pub fn cast_weights(mut self, dtype: FloatDType) -> Self {
        let mut caster = WeightCaster { dtype };
        self.unet = self.unet.map(|unet| unet.map(&mut caster));
        self.vae = self.vae.map(&mut caster);
        self.text_embed = self.text_embed.map(|embed| embed.cast(dtype));
        self
    }

    /// Run the DDIM denoising loop for one tile, returning the final latents.
    /// Deterministic: the caller supplies the initial latents and low-res noise,
    /// so this reproduces the reference pipeline exactly. `low_res01`: `[1,3,h,w]`
    /// in `[0,1]`; returns latents `[1,4,h,w]`.
    pub fn denoise(
        &self,
        low_res01: Tensor<4>,
        noise_level: i64,
        num_steps: usize,
        init_latents: Tensor<4>,
        low_res_noise: Tensor<4>,
    ) -> Tensor<4> {
        #[expect(
            clippy::expect_used,
            reason = "denoise requires a full pipeline (new/load_full); upscale_rgba guards this via is_full()"
        )]
        let unet = self.unet.as_ref().expect("unet not loaded");
        #[expect(clippy::expect_used, reason = "full pipeline invariant, as above")]
        let context = self.text_embed.clone().expect("text embed not loaded");
        // Cross-attention reshapes the context to the hidden state's batch, so
        // it must match. The empty-prompt embedding is identical for every tile,
        // so repeating it along the batch dim yields the expected shape.
        let context = context.repeat_dim(0, init_latents.dims()[0]);

        // preprocess to [-1,1], then DDPM-noise the conditioning image once.
        let image = low_res01.mul_scalar(2.0).sub_scalar(1.0);
        let image = LowResNoiser::new().add_noise(image, low_res_noise, noise_level);

        let mut ddim = DdimScheduler::new();
        ddim.set_timesteps(num_steps);

        let mut latents = init_latents;
        for t in ddim.timesteps().to_vec() {
            let model_input = Tensor::cat(vec![latents.clone(), image.clone()], 1);
            let noise_pred = unet.forward(
                model_input,
                t as f32,
                context.clone(),
                noise_level,
                &self.device,
            );
            latents = ddim.step(noise_pred, t, latents);
        }
        latents
    }

    /// VAE-decode latents to an image `[1, 3, 4h, 4w]` in `[0, 1]`.
    pub fn decode_latents(&self, latents: Tensor<4>) -> Tensor<4> {
        let decoded = self.vae.forward(latents.div_scalar(SCALING_FACTOR));
        decoded.mul_scalar(0.5).add_scalar(0.5).clamp(0.0, 1.0)
    }

    /// [`denoise`](Self::denoise) then [`decode_latents`](Self::decode_latents).
    pub fn denoise_decode(
        &self,
        low_res01: Tensor<4>,
        noise_level: i64,
        num_steps: usize,
        init_latents: Tensor<4>,
        low_res_noise: Tensor<4>,
    ) -> Tensor<4> {
        let latents = self.denoise(
            low_res01,
            noise_level,
            num_steps,
            init_latents,
            low_res_noise,
        );
        self.decode_latents(latents)
    }

    /// Upscale an RGBA8 image ×4, or return `None` if `on_progress` ended the run.
    ///
    /// `on_progress` receives the part that is done, from 0 to 1, after every batch of tiles, and
    /// decides whether the run goes on. That is the way to end one: a future dropped while it reads a tile
    /// leaves the GPU's staging buffer mapped, and the next run that gets the buffer fails.
    ///
    /// Full model: tiled diffusion. Without a UNet loaded: nearest-neighbour ×4
    /// placeholder.
    ///
    /// Async because the per-tile GPU→CPU readback must be `into_data_async` —
    /// WASM/WebGPU can't block on the readback future. On native backends the
    /// future resolves immediately; drive it with e.g. `pollster::block_on`.
    pub async fn upscale_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        opts: &UpscaleOptions,
        on_progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<Option<(Vec<u8>, usize, usize)>, String> {
        if rgba.len() != width * height * 4 {
            return Err(format!("rgba len {} != {width}x{height}x4", rgba.len()));
        }
        if !self.is_full() {
            return Ok(Some(nearest_x4(rgba, width, height)));
        }

        let (ow, oh) = (width * SCALE, height * SCALE);
        let mut canvas = Canvas::new(ow, oh);
        let tiles = tiling::tiles(width, height, opts.tile, opts.overlap);
        let mut done = 0;

        for batch in tiles.chunks(opts.batch.max(1)) {
            let Batch {
                image,
                latents,
                image_noise,
            } = Batch::new(batch, rgba, width, height, opts.seed);
            let tensor = |planes: Vec<f32>| {
                let (tiles, height, width) = (batch.len(), batch[0].height, batch[0].width);
                let channels = planes.len() / (tiles * height * width);
                let data = TensorData::new(planes, [tiles, channels, height, width]);
                Tensor::<4>::from_data(data, &self.device)
            };
            let decoded = self.denoise_decode(
                tensor(image),
                opts.noise_level,
                opts.steps,
                tensor(latents),
                tensor(image_noise),
            );

            let data = decoded
                .cast(FloatDType::F32)
                .into_data_async()
                .await
                .map_err(|e| format!("tile readback failed: {e:?}"))?;
            let colors = data
                .as_slice::<f32>()
                .map_err(|e| format!("tile readback: {e:?}"))?;
            let per_tile = colors.len() / batch.len();
            for (tile, colors) in batch.iter().zip(colors.chunks_exact(per_tile)) {
                canvas.add(tile.enlarged(SCALE), colors);
            }
            done += batch.len();
            if on_progress(done as f32 / tiles.len() as f32).is_break() {
                return Ok(None);
            }
        }

        let mut out = canvas.finish();
        tiling::keep_alpha(rgba, width, height, SCALE, &mut out);
        Ok(Some((out, ow, oh)))
    }
}

/// [`ModuleMapper`] that casts every float parameter to `dtype`, bringing
/// f32-loaded weights to a half-precision device's float dtype.
struct WeightCaster {
    dtype: FloatDType,
}

impl ModuleMapper for WeightCaster {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor.cast(self.dtype))
    }
}

fn nearest_x4(rgba: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
    let (ow, oh) = (width * SCALE, height * SCALE);
    let mut out = vec![0u8; ow * oh * 4];
    for y in 0..oh {
        let sy = y / SCALE;
        for x in 0..ow {
            let sx = x / SCALE;
            let si = (sy * width + sx) * 4;
            let di = (y * ow + x) * 4;
            out[di..di + 4].copy_from_slice(&rgba[si..si + 4]);
        }
    }
    (out, ow, oh)
}
