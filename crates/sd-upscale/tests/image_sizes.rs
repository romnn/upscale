//! The pipeline upscales an image of any size.

use std::ops::ControlFlow;

use burn::tensor::{Device, Tensor};
use sd_upscale::pipeline::{UpscaleOptions, Upscaler};
use sd_upscale::unet::Unet;
use sd_upscale::vae::{VaeConfig, VaeDecoder};

/// Random weights are enough: a size the network cannot join fails whatever the weights are.
#[test]
fn a_run_takes_odd_sides_and_ends_between_two_tiles() -> Result<(), String> {
    let device = Device::flex();
    let upscaler = Upscaler::new(
        Unet::new(&device),
        VaeDecoder::new(&VaeConfig::default(), &device),
        Tensor::zeros([1, 77, 1024], &device),
        device,
    );
    let options = |tile| UpscaleOptions {
        steps: 1,
        tile,
        overlap: 0,
        ..UpscaleOptions::default()
    };

    let mut on_progress = |_| ControlFlow::Continue(());
    let one_tile = options(128);
    let run = upscaler.upscale_rgba(&[0; 9 * 4], 1, 9, &one_tile, &mut on_progress);
    let (out, width, height) = pollster::block_on(run)?.ok_or("the run ended early")?;
    assert_eq!((width, height), (4, 36));
    assert_eq!(out.len(), 4 * 36 * 4);
    assert!(out.iter().skip(3).step_by(4).all(|&alpha| alpha == 0));

    let mut progress = Vec::new();
    let mut on_progress = |done| {
        progress.push(done);
        ControlFlow::Break(())
    };
    let two_tiles = options(8);
    let run = upscaler.upscale_rgba(&[0; 8 * 16 * 4], 8, 16, &two_tiles, &mut on_progress);
    assert_eq!(pollster::block_on(run)?, None);
    assert_eq!(progress, [0.5]);
    Ok(())
}
