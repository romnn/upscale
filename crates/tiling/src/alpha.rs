//! Transparency, which the models do not know.

/// Gives an upscaled image the transparency of the image it was made from.
///
/// `rgba` is the RGBA8 image of `width`x`height`, and `upscaled` the one `factor` times as large,
/// whose alpha is replaced by that of `rgba`, enlarged bilinearly.
pub fn keep_alpha(rgba: &[u8], width: usize, height: usize, factor: usize, upscaled: &mut [u8]) {
    let alpha = |x: usize, y: usize| f32::from(rgba[(y * width + x) * 4 + 3]);
    // The two pixels of the image that pixel `i` of the upscaled one lies between, and how far it is
    // from the first.
    let between = |i: usize, length: usize| {
        let position = ((i as f32 + 0.5) / factor as f32 - 0.5).max(0.0);
        let first = position as usize;
        (first, (first + 1).min(length - 1), position - first as f32)
    };
    for (y, row) in upscaled.chunks_exact_mut(width * factor * 4).enumerate() {
        let (top, bottom, down) = between(y, height);
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (left, right, across) = between(x, width);
            let mix = |y: usize| alpha(left, y) * (1.0 - across) + alpha(right, y) * across;
            pixel[3] = (mix(top) * (1.0 - down) + mix(bottom) * down + 0.5) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::keep_alpha;

    #[test]
    fn the_alpha_is_enlarged_and_the_colors_stay() {
        // Two pixels, one opaque and one transparent.
        let rgba = [9, 9, 9, 255, 9, 9, 9, 0];
        let mut upscaled = [7; 8 * 4 * 4];
        keep_alpha(&rgba, 2, 1, 4, &mut upscaled);
        for row in upscaled.as_chunks::<{ 8 * 4 }>().0 {
            let alphas: Vec<u8> = row.iter().skip(3).step_by(4).copied().collect();
            assert_eq!(alphas, [255, 255, 223, 159, 96, 32, 0, 0]);
            let (pixels, _) = row.as_chunks::<4>();
            assert!(pixels.iter().all(|pixel| pixel[..3] == [7; 3]));
        }
    }

    #[test]
    fn an_opaque_image_stays_opaque() {
        let mut upscaled = [0; 12 * 8 * 4];
        keep_alpha(&[255; 3 * 2 * 4], 3, 2, 4, &mut upscaled);
        assert!(
            upscaled
                .iter()
                .skip(3)
                .step_by(4)
                .all(|&alpha| alpha == 255)
        );
    }
}
