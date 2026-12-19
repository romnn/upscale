//! Static description of each model's downloadable weight files.
//!
//! HTTP-free by design: this module only NAMES the upstream URL, the expected
//! SHA-256 and the cache-relative destination for each file. A caller (the CLI) owns the actual
//! downloading, so the library keeps no network or progress-bar dependency.
//! [`ModelId::manifest`] returns `None` for models whose weights are derived
//! locally and cannot be fetched.

use crate::model::ModelId;

/// One downloadable weight file: where to fetch it, what it must hash to, and
/// where it lands under the model's `weights_root`.
#[derive(Clone, Copy, Debug)]
pub struct WeightFile {
    /// The `https://` URL the file is fetched from — a Hugging Face `resolve`
    /// link pinned to a repo commit, which redirects to the LFS/CDN blob.
    pub url: &'static str,
    /// Destination path relative to the model's `weights_root`. Equals the exact
    /// sub-path the model's `load()` resolves, so a fetched cache is a drop-in
    /// `--models-dir`.
    pub dest: &'static str,
    /// Lowercase hex SHA-256 of the file's content.
    /// For an LFS file it is the Hub's LFS object id at the pinned commit.
    /// A download is kept only when its content hashes to this.
    pub sha256: &'static str,
}

/// SD-x4 upscaler weights, from the `stabilityai/stable-diffusion-x4-upscaler`
/// diffusers repo. These are the fp32 files the dev default (`crates/web/models`)
/// symlinks to, so a fetched cache reproduces its output byte-for-byte. The
/// dests match [`sdx4::load`](crate::models::sdx4)'s `unet.safetensors` /
/// `vae.safetensors`.
const SDX4: &[WeightFile] = &[
    WeightFile {
        url: "https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler/resolve/572c99286543a273bfd17fac263db5a77be12c4c/unet/diffusion_pytorch_model.safetensors",
        dest: "unet.safetensors",
        sha256: "b6dc05aaae1ba43c230612932492a81e431126582481fd6c7d94c6b15f9ce584",
    },
    WeightFile {
        url: "https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler/resolve/572c99286543a273bfd17fac263db5a77be12c4c/vae/diffusion_pytorch_model.safetensors",
        dest: "vae.safetensors",
        sha256: "33478c297ec29218100f8ee86007b3ab4c2701896d5ca5c9e3a84fc29f678183",
    },
];

/// VOSR weights, from the `CSWRY/VOSR` release repo. Its tree mirrors the
/// sub-paths [`vosr::load`](crate::models::vosr) resolves under `weights_root`,
/// so each `dest` equals the upstream repo path (keep these in sync with vosr's
/// `DIT_REL` / `VAE_REL` / `DECODER_REL` / `DINO_REL`). `args.json` is not read
/// at runtime — its values are baked into the port — but is fetched so the cache
/// is a faithful mirror of the published checkpoint.
const VOSR: &[WeightFile] = &[
    WeightFile {
        url: "https://huggingface.co/CSWRY/VOSR/resolve/f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3/VOSR_0.5B_ms/checkpoints/ema_model.safetensors",
        dest: "VOSR_0.5B_ms/checkpoints/ema_model.safetensors",
        sha256: "ec453a1ad84fee401494982f5079febb220f0a14311d8f00948e427251d5dbff",
    },
    WeightFile {
        url: "https://huggingface.co/CSWRY/VOSR/resolve/f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3/stable-diffusion-2-1-base/vae/diffusion_pytorch_model.safetensors",
        dest: "stable-diffusion-2-1-base/vae/diffusion_pytorch_model.safetensors",
        sha256: "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    },
    WeightFile {
        url: "https://huggingface.co/CSWRY/VOSR/resolve/f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3/sd21_lwdecoder.pth",
        dest: "sd21_lwdecoder.pth",
        sha256: "a326a5e5c4a2445ce970987695979f3d5e5413d39b98c73a2ddac0055d2cdf59",
    },
    WeightFile {
        url: "https://huggingface.co/CSWRY/VOSR/resolve/f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3/torch_cache/checkpoints/dinov2_vitb14_pretrain.pth",
        dest: "torch_cache/checkpoints/dinov2_vitb14_pretrain.pth",
        sha256: "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    },
    WeightFile {
        url: "https://huggingface.co/CSWRY/VOSR/resolve/f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3/VOSR_0.5B_ms/args.json",
        dest: "VOSR_0.5B_ms/args.json",
        sha256: "86471cbbffe2688e7309e9446351458f5c7c810137e817b19043b95208e2127f",
    },
];

/// TVT's runtime weights are pre-fused/converted (the TVT LoRA merged into the
/// SD2.1 UNet, plus the VAE-D4 as a plain safetensors) and hosted ready-to-load;
/// the dests match [`tvt::load`](crate::models::tvt)'s `ckp/…` sub-paths.
const TVT: &[WeightFile] = &[
    WeightFile {
        url: "https://huggingface.co/romnnn/tvtsr-fused/resolve/a1271acd50c9b2f5642ee62d7ee097b2772b18a4/fused_unet.safetensors",
        dest: "ckp/fused_unet.safetensors",
        sha256: "389cc785f1150fbf30c42fdd563635f66f8ad14fbfca3b6b1ee16af110898ebe",
    },
    WeightFile {
        url: "https://huggingface.co/romnnn/tvtsr-fused/resolve/a1271acd50c9b2f5642ee62d7ee097b2772b18a4/vae.safetensors",
        dest: "ckp/vae.safetensors",
        sha256: "fe533fb688e21632ff8c88a4a8ad4a2770a2b995432409a173aa6af721bcff35",
    },
];

impl ModelId {
    /// The set of weight files this model downloads on first run, or `None` for a
    /// model whose weights are derived locally and not published (the CLI then
    /// asks for `--models-dir`).
    ///
    /// The returned dests are relative to the model's `weights_root`, so writing
    /// each file to `<cache>/<dest>` yields a directory usable as `--models-dir`.
    pub fn manifest(self) -> Option<&'static [WeightFile]> {
        match self {
            ModelId::Sdx4 => Some(SDX4),
            ModelId::Vosr => Some(VOSR),
            ModelId::Tvt => Some(TVT),
        }
    }
}
