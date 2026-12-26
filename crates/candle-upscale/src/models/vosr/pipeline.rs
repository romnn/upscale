//! The VOSR upscale pipeline (candle port of `inference_vosr.py`'s
//! `tiled_latent_inference`).
//!
//! Bicubically upsample the low-res image ×4 to form the conditioning image,
//! encode it once to a latent, and run a CFG flow-matching Euler loop that tiles
//! the DiT forward in latent space — each tile conditioned on DINOv2 layer-8
//! features of the matching pixel region, its velocity predictions blended
//! across overlaps with a Gaussian mask. The denoised latent is decoded once by
//! the LightDecoder and mapped back to RGBA.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

use super::dino::{Dinov2, IMAGENET_MEAN, IMAGENET_STD, INPUT as DINO_INPUT};
use super::dit::Dit;
use super::profile::PhaseTimer;
use super::vae::{Encoder, LightDecoder};
use crate::common::noise::gaussian;
use crate::common::resize::bicubic_chw;
use crate::model::{UpscaleModel, UpscaleOptions};

/// SD2.1 VAE latent scaling factor (`vae.config.scaling_factor`).
const SCALING_FACTOR: f64 = 0.18215;
/// Classifier-free guidance scale (`vosr_model.cfg_scale`, from `args.json`).
const CFG_SCALE: f64 = 2.0;
/// Weak-conditioning interpolation strength toward zeros. The reference uses the
/// midpoint of `weak_cond_strength_aelq_list = [0.05, 0.25]`, i.e. 0.15.
const WEAK_COND_STRENGTH: f64 = 0.15;
/// Fixed integer upscale factor.
const SCALE: usize = 4;
/// Latent-to-pixel ratio of the SD2.1 autoencoder.
const AE_FACTOR: usize = 8;
/// Patch size the DiT/latent tiling aligns to.
const PATCH: usize = 2;
/// Variance of the Gaussian blend mask (`_gaussian_weights`).
const BLEND_VAR: f64 = 0.01;
/// Latent-space tile size for the VAE encode/decode, so their activations stay
/// bounded on large images instead of processing the full frame at once. `64`
/// latent = a 512×512 pixel tile (the autoencoder's comfortable size); tiles
/// overlap and are Gaussian-blended, so the stitched result is seam-free.
const VAE_LAT_TILE: usize = 64;
/// Latent-space overlap between adjacent VAE tiles.
const VAE_LAT_OVERLAP: usize = 8;
fn io_err(context: &str, e: std::io::Error) -> candle_core::Error {
    candle_core::Error::Msg(format!("{context}: {e}"))
}

/// Loaded VOSR model: the DiT, the SD2.1 encoder, the LightDecoder, and the
/// DINOv2 conditioning backbone, all on one device at one compute dtype.
pub struct Vosr {
    dit: Dit,
    encoder: Encoder,
    decoder: LightDecoder,
    dino: Dinov2,
    device: Device,
    dtype: DType,
}

impl Vosr {
    /// Load every component from its weight file.
    ///
    /// `dit_path` is safetensors (the EMA DiT); `encoder_path` is the SD2.1 VAE
    /// safetensors; `decoder_path` and `dino_path` are PyTorch `.pth` pickles
    /// candle reads directly.
    ///
    /// # Errors
    /// Fails if any weight file cannot be read or does not match the expected
    /// architecture.
    pub fn load(
        dit_path: &Path,
        encoder_path: &Path,
        decoder_path: &Path,
        dino_path: &Path,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let dit_bytes = std::fs::read(dit_path).map_err(|e| io_err("read DiT", e))?;
        let dit_vb = VarBuilder::from_buffered_safetensors(dit_bytes, dtype, &device)?;
        let dit = Dit::new(dit_vb, device.clone(), dtype)?;

        let enc_bytes = std::fs::read(encoder_path).map_err(|e| io_err("read VAE", e))?;
        let enc_vb = VarBuilder::from_buffered_safetensors(enc_bytes, dtype, &device)?;
        let encoder = Encoder::new(enc_vb)?;

        let dec_vb =
            VarBuilder::from_pth_with_state(decoder_path, dtype, "model_state_dict", &device)?;
        let decoder = LightDecoder::new(dec_vb)?;

        let dino_vb = VarBuilder::from_pth(dino_path, dtype, &device)?;
        let dino = Dinov2::new(dino_vb, &device, dtype)?;

        Ok(Self {
            dit,
            encoder,
            decoder,
            dino,
            device,
            dtype,
        })
    }

    /// The device the model lives on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The compute dtype (`F32` or `BF16`).
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// DINOv2 layer-8 features `[1, N, 768]` for an HR pixel crop `[0, 1]`
    /// (planar `[3, ch, cw]`): bicubic to 448², clamp, ImageNet-normalize.
    fn dino_features(&self, crop: &[f32], ch: usize, cw: usize) -> Result<Tensor> {
        let resized = bicubic_chw(crop, 3, ch, cw, DINO_INPUT, DINO_INPUT);
        let plane = DINO_INPUT * DINO_INPUT;
        let mut norm = vec![0f32; 3 * plane];
        for c in 0..3 {
            for i in 0..plane {
                let v = resized[c * plane + i].clamp(0.0, 1.0);
                norm[c * plane + i] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        let x = Tensor::from_vec(norm, (1, 3, DINO_INPUT, DINO_INPUT), &self.device)?
            .to_dtype(self.dtype)?;
        self.dino.forward(&x)
    }

    /// One CFG DiT forward for a batch of `n` tiles. Stacks the conditioned and
    /// weak inputs (`2n` on the batch dim, conds then weaks), runs the DiT once,
    /// and combines each tile's two velocity predictions with classifier-free
    /// guidance. `conds`/`weaks` are `[1, 8, lt, lt]`, `ctxs` and `weak_ctx`
    /// are projected `[1, N, 1024]` contexts; returns `[n, 4, lt, lt]`.
    fn tiles_velocity(
        &self,
        conds: &[Tensor],
        weaks: &[Tensor],
        ctxs: &[Tensor],
        weak_ctx: &Tensor,
        t_cur: f32,
    ) -> Result<Tensor> {
        let n = conds.len();
        let inputs: Vec<&Tensor> = conds.iter().chain(weaks.iter()).collect();
        let model_inp = Tensor::cat(&inputs, 0)?;
        // Real DINOv2 context for the conds, projected zero context for the weak
        // (CFG) branch.
        let ctx_refs: Vec<&Tensor> = ctxs.iter().collect();
        let ctx_cond = Tensor::cat(&ctx_refs, 0)?;
        let ctx_weak = weak_ctx.broadcast_as(ctx_cond.shape())?;
        let ctx = Tensor::cat(&[&ctx_cond, &ctx_weak], 0)?;
        let t = Tensor::from_vec(vec![t_cur; 2 * n], 2 * n, &self.device)?;

        let d_out = self.dit.forward(&model_inp, &t, &ctx)?;
        let d_cond = d_out.narrow(0, 0, n)?;
        let d_weak = d_out.narrow(0, n, n)?;
        d_weak.broadcast_add(&(d_cond.broadcast_sub(&d_weak)?.affine(CFG_SCALE, 0.0)?))
    }
}

/// Sorted, deduplicated tile start positions covering `length`
/// (`_make_tile_grid`).
fn tile_grid(length: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut pos: Vec<usize> = (0..=length - tile).step_by(stride).collect();
    if pos.last().is_some_and(|&p| p + tile < length) {
        pos.push(length - tile);
    }
    pos.dedup();
    pos
}

/// Gaussian blend mask `[1, channels, tile, tile]` peaked at the centre
/// (`_gaussian_weights`). Feathers overlapping tiles: the 4-channel latent in the
/// DiT loop and the VAE encode, the 3-channel image in the VAE decode.
fn gaussian_mask(tile: usize, channels: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    let mid = (tile as f64 - 1.0) / 2.0;
    let axis: Vec<f64> = (0..tile)
        .map(|i| (-((i as f64 - mid) / tile as f64).powi(2) / (2.0 * BLEND_VAR)).exp())
        .collect();
    let mut w = vec![0f32; tile * tile];
    for y in 0..tile {
        for x in 0..tile {
            w[y * tile + x] = (axis[y] * axis[x]) as f32;
        }
    }
    Tensor::from_vec(w, (1, 1, tile, tile), device)?
        .broadcast_as((1, channels, tile, tile))?
        .to_dtype(dtype)?
        .contiguous()
}

/// Converts an RGBA8 image of `width`x`height` to planar RGB in `[0, 1]` of `new_width`x`new_height`,
/// extended at its right and bottom edge by its last pixels.
fn extended_planes(
    rgba: &[u8],
    width: usize,
    height: usize,
    new_width: usize,
    new_height: usize,
) -> Vec<f32> {
    let mut planes = Vec::with_capacity(3 * new_width * new_height);
    for channel in 0..3 {
        for y in 0..new_height {
            for x in 0..new_width {
                let pixel = y.min(height - 1) * width + x.min(width - 1);
                planes.push(f32::from(rgba[pixel * 4 + channel]) / 255.0);
            }
        }
    }
    planes
}

/// Crop a planar `[c, h, w]` buffer to `[c, y1-y0, x1-x0]`.
fn crop_chw(
    src: &[f32],
    c: usize,
    h: usize,
    w: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<f32> {
    let (ch, cw) = (y1 - y0, x1 - x0);
    let mut out = vec![0f32; c * ch * cw];
    for ci in 0..c {
        for y in 0..ch {
            let src_row = ci * h * w + (y0 + y) * w + x0;
            let dst_row = ci * ch * cw + y * cw;
            out[dst_row..dst_row + cw].copy_from_slice(&src[src_row..src_row + cw]);
        }
    }
    out
}

impl Vosr {
    /// VAE-encode the HR conditioning image tile-by-tile so the encoder's
    /// activations stay bounded on large frames, returning the stitched mean
    /// latent `[1, 4, hh/8, ww/8]` (unscaled). Latent-aligned tiles overlap and
    /// are Gaussian-blended, so the result is seam-free.
    fn encode_tiled(&self, hr: &Tensor, hh: usize, ww: usize) -> Result<Tensor> {
        let (lh, lw) = (hh / AE_FACTOR, ww / AE_FACTOR);
        let lt = VAE_LAT_TILE.min(lh).min(lw).max(1);
        let lo = VAE_LAT_OVERLAP.min(lt.saturating_sub(1));
        let g = gaussian_mask(lt, 4, &self.device, self.dtype)?;
        let mut acc = Tensor::zeros((1, 4, lh, lw), self.dtype, &self.device)?;
        let mut wacc = acc.clone();
        for &ly in &tile_grid(lh, lt, lo) {
            for &lx in &tile_grid(lw, lt, lo) {
                let ptile = hr
                    .narrow(2, ly * AE_FACTOR, lt * AE_FACTOR)?
                    .narrow(3, lx * AE_FACTOR, lt * AE_FACTOR)?
                    .contiguous()?;
                let lat = self.encoder.encode_mean(&ptile)?;
                let (pr, pd) = (lh - ly - lt, lw - lx - lt);
                acc = (acc
                    + (lat * &g)?
                        .pad_with_zeros(2, ly, pr)?
                        .pad_with_zeros(3, lx, pd)?)?;
                wacc = (wacc + g.pad_with_zeros(2, ly, pr)?.pad_with_zeros(3, lx, pd)?)?;
            }
        }
        acc.div(&wacc)
    }

    /// VAE-decode the latent tile-by-tile through the LightDecoder so its
    /// activations stay bounded, returning the image `[1, 3, lh*8, lw*8]` in
    /// `[-1, 1]`. Tiles overlap and are Gaussian-blended in pixel space.
    fn decode_tiled(&self, latent: &Tensor, lh: usize, lw: usize) -> Result<Tensor> {
        let (hh, ww) = (lh * AE_FACTOR, lw * AE_FACTOR);
        let lt = VAE_LAT_TILE.min(lh).min(lw).max(1);
        let lo = VAE_LAT_OVERLAP.min(lt.saturating_sub(1));
        let pt = lt * AE_FACTOR;
        let g = gaussian_mask(pt, 3, &self.device, self.dtype)?;
        let mut acc = Tensor::zeros((1, 3, hh, ww), self.dtype, &self.device)?;
        let mut wacc = acc.clone();
        for &ly in &tile_grid(lh, lt, lo) {
            for &lx in &tile_grid(lw, lt, lo) {
                let ltile = latent.narrow(2, ly, lt)?.narrow(3, lx, lt)?.contiguous()?;
                let px = self.decoder.forward(&ltile)?;
                let (py, pxx) = (ly * AE_FACTOR, lx * AE_FACTOR);
                let (pr, pd) = (hh - py - pt, ww - pxx - pt);
                acc = (acc
                    + (px * &g)?
                        .pad_with_zeros(2, py, pr)?
                        .pad_with_zeros(3, pxx, pd)?)?;
                wacc = (wacc + g.pad_with_zeros(2, py, pr)?.pad_with_zeros(3, pxx, pd)?)?;
            }
        }
        acc.div(&wacc)
    }

    /// Run the full pipeline on an HR conditioning image (planar `[3, hh, ww]`
    /// in `[0, 1]`), returning the decoded image tensor `[1, 3, hh, ww]` in
    /// `[0, 1]`.
    fn run(
        &self,
        hr: &[f32],
        hh: usize,
        ww: usize,
        opts: &UpscaleOptions,
        seed: u64,
        on_progress: &mut dyn FnMut(f32),
    ) -> Result<Tensor> {
        let mut timer = PhaseTimer::start(&self.device, self.dit.attention_name())?;
        let lq: Vec<f32> = hr.iter().map(|v| v * 2.0 - 1.0).collect();
        let lq = Tensor::from_vec(lq, (1, 3, hh, ww), &self.device)?.to_dtype(self.dtype)?;
        let lq_latent = (self.encode_tiled(&lq, hh, ww)? * SCALING_FACTOR)?;
        let (_, _, lh, lw) = lq_latent.dims4()?;
        timer.finish("encode")?;

        // `opts.tile`/`opts.overlap` are low-res pixel sizes; the ×4 upscale makes
        // the HR tile `opts.tile * SCALE`, which the reference maps to a latent
        // tile of `(hr_tile / 8 / patch) * patch`. The default (128) yields a
        // 64-latent tile — patch grid 32, the DiT's training resolution — so the
        // model runs at native scale; a much smaller tile drops the grid far
        // below training and degrades quality, so guard the tile at one patch.
        let tile_px = (opts.tile * SCALE).max(PATCH * AE_FACTOR);
        let overlap_px = opts.overlap * SCALE;
        // The image may have an odd number of latents on a side, a tile may not.
        let lt = (tile_px / AE_FACTOR).min(lh).min(lw) / PATCH * PATCH;
        let lo = (overlap_px / AE_FACTOR)
            .max(lt / 8)
            .min(lt.saturating_sub(1));
        let h_pos = tile_grid(lh, lt, lo);
        let w_pos = tile_grid(lw, lt, lo);

        // DINOv2 features per tile from the matching HR pixel region.
        let mut feats: HashMap<(usize, usize), Tensor> = HashMap::new();
        let mut weak_ctx = None;
        for &hi in &h_pos {
            for &wi in &w_pos {
                let (y0, y1) = (hi * AE_FACTOR, ((hi + lt) * AE_FACTOR).min(hh));
                let (x0, x1) = (wi * AE_FACTOR, ((wi + lt) * AE_FACTOR).min(ww));
                let crop = crop_chw(hr, 3, hh, ww, y0, y1, x0, x1);
                let raw = self.dino_features(&crop, y1 - y0, x1 - x0)?;
                if weak_ctx.is_none() {
                    weak_ctx = Some(self.dit.project_context(&raw.zeros_like()?)?);
                }
                feats.insert((hi, wi), self.dit.project_context(&raw)?);
            }
        }
        let weak_ctx = weak_ctx
            .ok_or_else(|| candle_core::Error::Msg("VOSR tile grid is empty".to_owned()))?;
        timer.finish("dinov2")?;

        let lq_weak = (&lq_latent * WEAK_COND_STRENGTH)?;
        let g = gaussian_mask(lt, 4, &self.device, self.dtype)?;

        let noise = gaussian(seed, 4 * lh * lw);
        let mut z = Tensor::from_vec(noise, (1, 4, lh, lw), &self.device)?.to_dtype(self.dtype)?;

        // Flatten the tile grid so tiles run through the DiT in batches instead
        // of one forward per tile.
        let positions: Vec<(usize, usize)> = h_pos
            .iter()
            .flat_map(|&hi| w_pos.iter().map(move |&wi| (hi, wi)))
            .collect();

        let n_steps = opts.steps.max(1);
        on_progress(0.0);
        for step in 0..n_steps {
            let t_cur = 1.0 - step as f32 / n_steps as f32;
            let t_nxt = 1.0 - (step + 1) as f32 / n_steps as f32;
            let dt = f64::from(t_cur - t_nxt);

            let mut u_acc = Tensor::zeros((1, 4, lh, lw), self.dtype, &self.device)?;
            let mut w_acc = u_acc.clone();
            for chunk in positions.chunks(opts.batch.max(1)) {
                let mut conds = Vec::with_capacity(chunk.len());
                let mut weaks = Vec::with_capacity(chunk.len());
                let mut ctxs = Vec::with_capacity(chunk.len());
                for &(hi, wi) in chunk {
                    let z_t = z.narrow(2, hi, lt)?.narrow(3, wi, lt)?.contiguous()?;
                    let cond_lat = lq_latent
                        .narrow(2, hi, lt)?
                        .narrow(3, wi, lt)?
                        .contiguous()?;
                    let weak_lat = lq_weak.narrow(2, hi, lt)?.narrow(3, wi, lt)?.contiguous()?;
                    conds.push(Tensor::cat(&[&cond_lat, &z_t], 1)?);
                    weaks.push(Tensor::cat(&[&weak_lat, &z_t], 1)?);
                    ctxs.push(feats[&(hi, wi)].clone());
                }
                let u_batch = self.tiles_velocity(&conds, &weaks, &ctxs, &weak_ctx, t_cur)?;
                for (i, &(hi, wi)) in chunk.iter().enumerate() {
                    let u = u_batch.narrow(0, i, 1)?;
                    let contrib = (u * &g)?
                        .pad_with_zeros(2, hi, lh - hi - lt)?
                        .pad_with_zeros(3, wi, lw - wi - lt)?;
                    let wpad = g.pad_with_zeros(2, hi, lh - hi - lt)?.pad_with_zeros(
                        3,
                        wi,
                        lw - wi - lt,
                    )?;
                    u_acc = (u_acc + contrib)?;
                    w_acc = (w_acc + wpad)?;
                }
            }
            z = (z - (u_acc.div(&w_acc)?.affine(dt, 0.0))?)?;
            on_progress((step + 1) as f32 / n_steps as f32);
        }
        timer.finish("dit")?;

        let decoded = self
            .decode_tiled(&(z / SCALING_FACTOR)?, lh, lw)?
            .clamp(-1f32, 1f32)?;
        timer.finish("decode")?;
        decoded.affine(0.5, 0.5)
    }
}

/// Upscale by VOSR's fixed ×4 factor.
impl UpscaleModel for Vosr {
    fn native_scale(&self) -> usize {
        SCALE
    }

    fn upscale_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        opts: &UpscaleOptions,
        seed: u64,
        on_progress: &mut dyn FnMut(f32),
    ) -> Result<(Vec<u8>, usize, usize)> {
        if rgba.len() != width * height * 4 {
            return Err(candle_core::Error::Msg(format!(
                "rgba len {} != {width}x{height}x4",
                rgba.len()
            )));
        }

        // The autoencoder needs whole latents, and the DiT one patch of them on each side.
        let side = |length: usize| {
            let latent = AE_FACTOR / SCALE;
            length.next_multiple_of(latent).max(PATCH * latent)
        };
        let (pw, ph) = (side(width), side(height));

        // RGBA8 -> planar RGB [0,1], then bicubic ×4 to the HR conditioning image.
        let rgb = extended_planes(rgba, width, height, pw, ph);
        let (ww, hh) = (pw * SCALE, ph * SCALE);
        let hr = bicubic_chw(&rgb, 3, ph, pw, hh, ww);

        let img = self.run(&hr, hh, ww, opts, seed, on_progress)?;
        let vals = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

        // Back to RGBA8, without what the image was extended by.
        let plane = hh * ww;
        let (ow, oh) = (width * SCALE, height * SCALE);
        let mut out = Vec::with_capacity(ow * oh * 4);
        for y in 0..oh {
            for x in 0..ow {
                for c in 0..3 {
                    let v = vals[c * plane + y * ww + x].clamp(0.0, 1.0);
                    out.push((v * 255.0 + 0.5) as u8);
                }
                out.push(255);
            }
        }
        Ok((out, ow, oh))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result};
    use candle_nn::VarBuilder;

    use super::{Dinov2, Dit, Encoder, LightDecoder, Vosr, extended_planes};
    use crate::model::{UpscaleModel as _, UpscaleOptions};

    #[test]
    fn an_image_is_extended_by_its_last_pixels() {
        // Two columns and two rows, extended by one of each.
        let image = [
            [0, 51, 255, 9],
            [51, 102, 0, 9],
            [102, 153, 51, 9],
            [153, 204, 102, 9],
        ];
        let planes = extended_planes(image.as_flattened(), 2, 2, 3, 3);
        let expected = [
            [0.0, 0.2, 0.2, 0.4, 0.6, 0.6, 0.4, 0.6, 0.6],
            [0.2, 0.4, 0.4, 0.6, 0.8, 0.8, 0.6, 0.8, 0.8],
            [1.0, 0.0, 0.0, 0.2, 0.4, 0.4, 0.2, 0.4, 0.4],
        ];
        assert_eq!(planes, expected.as_flattened());
    }

    /// Zero weights are enough: a size the network cannot join fails whatever the weights are.
    #[test]
    fn odd_sides_need_no_whole_patches() -> Result<()> {
        let device = Device::Cpu;
        let weights = VarBuilder::zeros(DType::F32, &device);
        let model = Vosr {
            dit: Dit::new(weights.clone(), device.clone(), DType::F32)?,
            encoder: Encoder::new(weights.clone())?,
            decoder: LightDecoder::new(weights.clone())?,
            dino: Dinov2::new(weights, &device, DType::F32)?,
            device,
            dtype: DType::F32,
        };
        let opts = UpscaleOptions {
            steps: 1,
            overlap: 0,
            ..UpscaleOptions::default()
        };
        let (out, width, height) = model.upscale_rgba(&[0; 9 * 4], 1, 9, &opts, 0, &mut |_| {})?;
        assert_eq!((width, height), (4, 9 * 4));
        assert_eq!(out.len(), width * height * 4);
        Ok(())
    }
}
