//! The weights of overlapping tiles as tensors.

use candle_core::{DType, Device, Result, Tensor};

/// Returns the weights `[1, channels, height, width]` of a tile whose colors fade out towards its
/// edges.
pub(crate) fn fade_mask(
    height: usize,
    width: usize,
    channels: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let columns = tiling::fade(width);
    let mut mask = Vec::with_capacity(height * width);
    for row in tiling::fade(height) {
        mask.extend(columns.iter().map(|column| (row * column) as f32));
    }
    Tensor::from_vec(mask, (1, 1, height, width), device)?
        .broadcast_as((1, channels, height, width))?
        .to_dtype(dtype)?
        .contiguous()
}
