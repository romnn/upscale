//! Image <-> pixel-buffer plumbing via the `<canvas>` 2D API.
//!
//! Decoding: `File`/`Blob` -> `ImageBitmap` (browser-native decode of
//! whatever format the user uploaded) -> drawn onto an offscreen canvas ->
//! `getImageData` for raw RGBA8. Encoding for preview/download is the
//! reverse: RGBA8 -> `putImageData` -> `canvas.toBlob("image/png")`.

use std::sync::Arc;

use sd_upscale::pipeline::SCALE;
use wasm_bindgen::{Clamped, JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{Blob, CanvasRenderingContext2d, HtmlCanvasElement, ImageBitmap, ImageData, Url};

/// The most pixels, and the longest side, that an image may have.
///
/// The upscaled one has to fit into a canvas, which is at most 16384x16384 pixels large and 65535
/// long in Chrome and Edge.
const MAX_PIXELS: usize = (16_384 / SCALE) * (16_384 / SCALE);
const MAX_SIDE: usize = 65_535 / SCALE;

/// An image file that the page shows, freed with this value.
pub struct Picture {
    url: String,
    pub width: u32,
    pub height: u32,
}

impl Picture {
    fn new(blob: &Blob, width: u32, height: u32) -> Result<Self, String> {
        let url = Url::create_object_url_with_blob(blob).map_err(js_err)?;
        Ok(Self { url, width, height })
    }

    /// The address of the image file within this page.
    pub fn url(&self) -> String {
        self.url.clone()
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        Url::revoke_object_url(&self.url).ok();
    }
}

/// The image to upscale and its pixels.
pub struct Original {
    pub picture: Picture,
    pub rgba: Arc<Vec<u8>>,
}

fn js_err(e: JsValue) -> String {
    e.as_string()
        .or_else(|| js_sys::Error::from(e.clone()).message().as_string())
        .unwrap_or_else(|| "unknown JS error".to_string())
}

fn new_canvas(
    width: u32,
    height: u32,
) -> Result<(HtmlCanvasElement, CanvasRenderingContext2d), String> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas: HtmlCanvasElement = document
        .create_element("canvas")
        .map_err(js_err)?
        .dyn_into()
        .map_err(|_| "created element is not a canvas".to_string())?;
    canvas.set_width(width);
    canvas.set_height(height);
    let ctx: CanvasRenderingContext2d = canvas
        .get_context("2d")
        .map_err(js_err)?
        .ok_or("no 2d context")?
        .dyn_into()
        .map_err(|_| "context is not CanvasRenderingContext2d".to_string())?;
    Ok((canvas, ctx))
}

/// Decode an uploaded file (any format the browser understands) into RGBA8.
///
/// Refuses an image that is too large to show once it is upscaled.
pub async fn decode(blob: &Blob) -> Result<Original, String> {
    let window = web_sys::window().ok_or("no window")?;
    let bitmap_promise = window.create_image_bitmap_with_blob(blob).map_err(js_err)?;
    let bitmap: ImageBitmap = JsFuture::from(bitmap_promise)
        .await
        .map_err(|err| format!("failed to decode image: {}", js_err(err)))?
        .dyn_into()
        .map_err(|_| "createImageBitmap did not resolve to an ImageBitmap".to_string())?;

    let width = bitmap.width();
    let height = bitmap.height();
    let pixels = width as usize * height as usize;
    if pixels > MAX_PIXELS || width.max(height) as usize > MAX_SIDE {
        bitmap.close();
        return Err(format!(
            "an image of {width} x {height} pixels is too large. The limit is {MAX_PIXELS} pixels, \
             as in 4096 x 4096, and {MAX_SIDE} on one side"
        ));
    }
    let (_canvas, ctx) = new_canvas(width, height)?;
    ctx.draw_image_with_image_bitmap(&bitmap, 0.0, 0.0)
        .map_err(js_err)?;
    bitmap.close();

    let image_data = ctx
        .get_image_data(0.0, 0.0, width as f64, height as f64)
        .map_err(js_err)?;
    Ok(Original {
        picture: Picture::new(blob, width, height)?,
        rgba: Arc::new(image_data.data().0),
    })
}

/// Encode raw RGBA8 as a PNG file.
pub async fn encode_png(rgba: Vec<u8>, width: u32, height: u32) -> Result<Picture, String> {
    let (canvas, ctx) = new_canvas(width, height)?;
    let image_data = ImageData::new_with_u8_clamped_array_and_sh(Clamped(&rgba), width, height)
        .map_err(js_err)?;
    ctx.put_image_data(&image_data, 0.0, 0.0).map_err(js_err)?;
    // `image_data` is a view of `rgba`, and the canvas has its own copy from here on.
    drop(image_data);
    drop(rgba);
    let encoded = js_sys::Promise::new(&mut |resolve, reject| {
        if let Err(err) = canvas.to_blob(&resolve) {
            reject.call1(&JsValue::NULL, &err).ok();
        }
    });
    let blob: Blob = JsFuture::from(encoded)
        .await
        .map_err(js_err)?
        .dyn_into()
        .map_err(|_| "the browser could not encode the image".to_string())?;
    Picture::new(&blob, width, height)
}
