//! The pipeline upscales an image of any size.

use burn::tensor::{Device, Tensor};
use sd_upscale::pipeline::{UpscaleOptions, Upscaler};
use sd_upscale::unet::Unet;
use sd_upscale::vae::{VaeConfig, VaeDecoder};

/// Random weights are enough: a size the network cannot join fails whatever the weights are.
#[test]
fn odd_sides_need_no_multiple_of_eight() -> Result<(), String> {
    let device = Device::flex();
    let upscaler = Upscaler::new(
        Unet::new(&device),
        VaeDecoder::new(&VaeConfig::default(), &device),
        Tensor::zeros([1, 77, 1024], &device),
        device,
    );
    let options = UpscaleOptions {
        steps: 1,
        overlap: 0,
        ..UpscaleOptions::default()
    };
    let mut on_progress = |_| {};
    let run = upscaler.upscale_rgba(&[0; 9 * 4], 1, 9, &options, &mut on_progress);
    let (out, width, height) = pollster::block_on(run)?;
    assert_eq!((width, height), (4, 36));
    assert_eq!(out.len(), 4 * 36 * 4);
    assert!(out.iter().skip(3).step_by(4).all(|&alpha| alpha == 0));
    Ok(())
}
