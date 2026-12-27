//! The page's final state, after a failure that no further run can recover from.

use std::cell::Cell;

thread_local! {
    static HAPPENED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the page is in that state.
pub fn happened() -> bool {
    HAPPENED.get()
}

/// Puts `message` and a link that loads the page again in place of the page's controls.
///
/// A finished image stays, with its download. Only the first failure shows, since others follow from
/// it. This uses the document alone, because it is called after panics too, when nothing that belongs
/// to the app can be trusted.
pub fn show(message: &str) {
    if HAPPENED.replace(true) {
        return;
    }
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Some(body) = document.body() else {
        return;
    };
    // The style sheet hides the controls of a crashed page.
    body.set_class_name("crashed");
    body.insert_adjacent_html(
        "afterbegin",
        "<main><div class='notice error'><p>The upscaler stopped working, for example because the \
         GPU ran out of memory or was reset.</p><p id='crash'></p><p><a href=''>Load the page \
         again</a> to go on.</p></div></main>",
    )
    .ok();
    if let Some(details) = document.get_element_by_id("crash") {
        details.set_text_content(Some(message));
    }
}
