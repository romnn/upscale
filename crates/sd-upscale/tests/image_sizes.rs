//! The pipeline upscales an image of any size.

use std::ops::ControlFlow;

use burn::tensor::{Device, Tensor};
use sd_upscale::pipeline::{UpscaleOptions, Upscaler};
use sd_upscale::unet::Unet;
use sd_upscale::vae::{VaeConfig, VaeDecoder};

/// The whole pipeline with random weights.
fn upscaler() -> Upscaler {
    let device = Device::flex();
    Upscaler::new(
        Unet::new(&device),
        VaeDecoder::new(&VaeConfig::default(), &device),
        Tensor::zeros([1, 77, 1024], &device),
        device,
    )
}

/// Random weights are enough: a size the network cannot join fails whatever the weights are.
#[test]
fn odd_sides_need_no_multiple_of_eight() -> Result<(), String> {
    let upscaler = upscaler();
    let options = UpscaleOptions {
        steps: 1,
        overlap: 0,
        ..UpscaleOptions::default()
    };
    let mut on_progress = |_| ControlFlow::Continue(());
    let run = upscaler.upscale_rgba(&[0; 9 * 4], 1, 9, &options, &mut on_progress);
    let (out, width, height) = pollster::block_on(run)?.ok_or("the run ended early")?;
    assert_eq!((width, height), (4, 36));
    assert_eq!(out.len(), 4 * 36 * 4);
    assert!(out.iter().skip(3).step_by(4).all(|&alpha| alpha == 0));
    Ok(())
}

#[test]
fn a_run_ends_between_two_tiles() -> Result<(), String> {
    let options = UpscaleOptions {
        steps: 1,
        tile: 8,
        overlap: 0,
        ..UpscaleOptions::default()
    };
    let mut progress = Vec::new();
    let mut on_progress = |done| {
        progress.push(done);
        ControlFlow::Break(())
    };
    let upscaler = upscaler();
    let run = upscaler.upscale_rgba(&[0; 8 * 16 * 4], 8, 16, &options, &mut on_progress);
    assert_eq!(pollster::block_on(run)?, None);
    assert_eq!(progress, [0.5]);
    Ok(())
}
