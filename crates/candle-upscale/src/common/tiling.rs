//! The weights of overlapping tiles as tensors.

use candle_core::{DType, Device, Result, Tensor};

/// Variance of the Gaussian that [`fade`] follows, for a tile of length 1.
const VARIANCE: f64 = 0.01;

/// Returns how much each pixel along one side of a tile counts.
fn fade(length: usize) -> Vec<f64> {
    let middle = (length as f64 - 1.0) / 2.0;
    (0..length)
        .map(|i| {
            let distance = (i as f64 - middle) / length as f64;
            (-distance.powi(2) / (2.0 * VARIANCE)).exp()
        })
        .collect()
}

/// Returns the weights `[1, channels, height, width]` of a tile whose colors fade out towards its
/// edges.
pub(crate) fn fade_mask(
    height: usize,
    width: usize,
    channels: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let columns = fade(width);
    let mut mask = Vec::with_capacity(height * width);
    for row in fade(height) {
        mask.extend(columns.iter().map(|column| (row * column) as f32));
    }
    Tensor::from_vec(mask, (1, 1, height, width), device)?
        .broadcast_as((1, channels, height, width))?
        .to_dtype(dtype)?
        .contiguous()
}
