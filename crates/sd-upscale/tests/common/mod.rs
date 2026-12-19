//! Shared parity-test support: a feature-selected device and fixture helpers.
//!
//! Default is CPU (Flex) so `cargo test` works everywhere; pass `--features
//! wgpu` (our deployment backend) or `--features cuda` to run the same tests on
//! the GPU — orders of magnitude faster than CPU conv, and for wgpu it also
//! proves the target backend actually supports every op we use.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test/example code fails loudly by design"
)]
use burn::tensor::{Device, Tensor, TensorData};
use safetensors::SafeTensors;

#[cfg(feature = "wgpu")]
pub fn test_device() -> Device {
    Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
}

#[cfg(all(feature = "cuda", not(feature = "wgpu")))]
pub fn test_device() -> Device {
    Device::cuda(0)
}

#[cfg(not(any(feature = "wgpu", feature = "cuda")))]
pub fn test_device() -> Device {
    Device::flex()
}

/// Read an f32 tensor from a fixture safetensors into a burn tensor.
pub fn tensor_from<const D: usize>(st: &SafeTensors, name: &str, device: &Device) -> Tensor<D> {
    let view = st
        .tensor(name)
        .unwrap_or_else(|_| panic!("fixture missing tensor {name}"));
    let shape: [usize; D] = view.shape().try_into().expect("rank mismatch");
    let data: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Tensor::<D>::from_data(TensorData::new(data, shape), device)
}

/// Relative L2: `||actual - expected|| / ||expected||`. Scale-invariant, which
/// matters because activations span many orders of magnitude across a deep stack.
pub fn rel_l2<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) -> f32 {
    let diff = (actual - expected.clone())
        .powi_scalar(2)
        .sum()
        .into_scalar::<f32>();
    let denom = expected.powi_scalar(2).sum().into_scalar::<f32>();
    (diff / denom.max(1e-20)).sqrt()
}
