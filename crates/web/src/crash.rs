//! The page's final state, after a failure that no further run can recover from.

/// Replaces the page with `message` and a link that loads it again.
///
/// Uses the document alone, because it is called after panics too, when nothing that belongs to the
/// app can be trusted.
pub fn show(message: &str) {
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Some(body) = document.body() else {
        return;
    };
    body.set_inner_html(
        "<main><div class='notice error'><p>The upscaler stopped working, for example because the \
         GPU ran out of memory or was reset.</p><p id='crash'></p><p><a href=''>Load the page \
         again</a> to go on. The downloaded model stays cached.</p></div></main>",
    );
    if let Some(details) = document.get_element_by_id("crash") {
        details.set_text_content(Some(message));
    }
}
