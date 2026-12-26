//! Browser frontend: a Leptos app that runs the SD x4 upscaler on WebGPU.

mod app;
mod crash;
mod gpu;
mod image_io;
mod model_cache;

use app::App;

fn main() {
    std::panic::set_hook(Box::new(|info| {
        crash::show(&info.to_string());
        console_error_panic_hook::hook(info);
    }));
    let _ = console_log::init_with_level(log::Level::Info);
    leptos::mount::mount_to_body(App);
}
