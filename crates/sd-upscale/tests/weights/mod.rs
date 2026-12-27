//! Where the parity tests find the pretrained weights.

/// The path of `file`, `unet.safetensors` or `vae.safetensors`, in the folder that `SD_X4_MODELS`
/// names.
pub fn path(file: &str) -> String {
    let folder = std::env::var("SD_X4_MODELS").expect("set SD_X4_MODELS, as the README says");
    format!("{folder}/{file}")
}
