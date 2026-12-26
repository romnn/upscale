//! Building blocks shared across the candle upscaler models: neural-net layers,
//! the DDIM/DDPM scheduler, resampling and the weights of overlapping tiles.

pub(crate) mod blocks;
#[cfg(any(feature = "tvt", feature = "vosr"))]
pub(crate) mod resize;
#[cfg(feature = "sdx4")]
pub(crate) mod scheduler;
#[cfg(any(feature = "tvt", feature = "vosr"))]
pub(crate) mod tiling;
