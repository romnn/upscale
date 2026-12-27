//! Numerical-parity test: the burn VAE decoder must reproduce the reference
//! diffusers decoder stage by stage.
//!
//!     cargo test -p sd-upscale --features wgpu --test vae_parity -- --nocapture
//!
//! (drop `--features wgpu` for CPU, or use `--features cuda`). Requires the
//! pretrained VAE in the folder `SD_X4_MODELS` names, and the fixtures
//! from `python/dump_vae_fixture.py`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test/example code fails loudly by design"
)]
mod common;
mod weights;

use burn::tensor::Tensor;
use common::{rel_l2, tensor_from, test_device};
use safetensors::SafeTensors;
use sd_upscale::weights::load_vae_decoder;

#[ignore = "requires local model weights/fixtures + GPU; run with: cargo test --features wgpu -- --include-ignored"]
#[test]
fn vae_decoder_matches_diffusers() {
    let device = test_device();

    let fixture_bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/vae_decode.safetensors"
    ))
    .expect("run python/dump_vae_fixture.py first");
    let st = SafeTensors::deserialize(&fixture_bytes).unwrap();

    let vae =
        load_vae_decoder(&weights::path("vae.safetensors"), false, &device).expect("load vae");

    let z = tensor_from::<4>(&st, "decode_input", &device);
    let trace = vae.forward_trace(z);

    let stages: Vec<(&str, Tensor<4>)> = vec![
        ("out_conv_in", trace.out_conv_in),
        ("out_mid", trace.out_mid),
        ("out_up0", trace.out_up[0].clone()),
        ("out_up1", trace.out_up[1].clone()),
        ("out_up2", trace.out_up[2].clone()),
        ("out_norm", trace.out_norm),
        ("decode_output", trace.output),
    ];

    let mut worst = 0.0f32;
    for (name, actual) in stages {
        let expected = tensor_from::<4>(&st, name, &device);
        let err = rel_l2::<4>(actual, expected);
        worst = worst.max(err);
        println!("stage {name:14} rel_l2 = {err:.3e}");
        assert!(err < 2e-2, "stage {name} diverged: rel_l2 = {err:.3e}");
    }
    println!("worst stage rel_l2 = {worst:.3e}");
}
