//! WebGPU availability check + one-time async device init.
//!
//! `sd_upscale::pipeline::Upscaler::load_full` creates tensors on its device
//! the moment it's called. On native targets burn will lazily and
//! *synchronously* set up the wgpu adapter/device the first time a device is
//! used. On wasm that synchronous path is unavailable — requesting a WebGPU
//! adapter/device from the browser is inherently async — so `cubecl`/`burn`
//! panics if a wgpu op runs on a device that hasn't already been initialized
//! with `Device::wgpu_options()`.
//! [`gpu_device`] does that once, awaited, and hands every caller the same
//! initialized device.

use std::cell::OnceCell;

use burn::tensor::Device;

use crate::crash;

thread_local! {
    // A wgpu runtime initializes once per page; a second initialization fails.
    static DEVICE: OnceCell<Device> = const { OnceCell::new() };
}

/// Whether `navigator.gpu` exists, i.e. the browser implements the WebGPU API
/// at all. Doesn't guarantee an adapter/device can actually be obtained (that
/// can still fail, e.g. no compatible GPU, WebGPU disabled by flag), but it's
/// the same coarse check every "does my browser support WebGPU" guide uses.
pub fn navigator_has_webgpu() -> bool {
    let Some(window) = web_sys::window() else {
        return false;
    };
    let navigator = window.navigator();
    // Avoid pulling in the full (large, still-unstable-in-places) `web_sys::Gpu`
    // API surface just to check presence; a plain property lookup is enough.
    js_sys::Reflect::get(&navigator, &wasm_bindgen::JsValue::from_str("gpu"))
        .map(|v| !v.is_undefined())
        .unwrap_or(false)
}

/// Returns the WebGPU device, initializing it on the first call of a page load.
///
/// Later calls return a clone of the same device immediately.
pub async fn gpu_device() -> Result<Device, String> {
    if let Some(device) = DEVICE.with(|cell| cell.get().cloned()) {
        return Ok(device);
    }
    let (device, setup) = Device::wgpu_options()
        .init_with_setup_async()
        .await
        .map_err(|err| err.to_string())?;
    // The model lives on the device, and nothing can bring either back.
    setup.device.set_device_lost_callback(|_, message| {
        crash::show(&format!("The GPU was lost. {message}"));
    });
    Ok(DEVICE.with(|cell| cell.get_or_init(|| device).clone()))
}
