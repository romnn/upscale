//! Putting upscaled tiles together.

use crate::{Tile, fade};

/// The upscaled image, put together from tiles that arrive row by row.
///
/// Sums are kept only for the rows that a later tile may still change, so an image costs its four
/// bytes a pixel and the sums of one row of tiles.
pub struct Canvas {
    width: usize,
    /// The rows no tile changes any more, as RGBA8.
    finished: Vec<u8>,
    /// Red, green, blue and the weight they are summed with, for each pixel of the rows below.
    sums: Vec<[f32; 4]>,
}

impl Canvas {
    /// Makes an empty canvas for an image of `width`x`height`.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            finished: Vec::with_capacity(width * height * 4),
            sums: Vec::new(),
        }
    }

    /// Adds a tile's planar RGB colors in `[0, 1]`, which fade out towards its edges.
    ///
    /// Tiles have to come in the order of [`tiles`](crate::tiles).
    pub fn add(&mut self, tile: Tile, rgb: &[f32]) {
        self.finish_rows(tile.y);
        self.sums
            .resize(self.sums.len().max(tile.height * self.width), [0.0; 4]);
        let columns = fade(tile.width);
        let plane = tile.width * tile.height;
        for (y, row_weight) in fade(tile.height).into_iter().enumerate() {
            let row = &mut self.sums[y * self.width + tile.x..][..tile.width];
            for (x, (sum, column_weight)) in row.iter_mut().zip(&columns).enumerate() {
                let weight = (row_weight * column_weight) as f32;
                for channel in 0..3 {
                    sum[channel] += weight * rgb[channel * plane + y * tile.width + x];
                }
                sum[3] += weight;
            }
        }
    }

    /// Returns the image as opaque RGBA8.
    pub fn finish(mut self) -> Vec<u8> {
        let rows = self.finished.len() / 4 + self.sums.len();
        self.finish_rows(rows / self.width.max(1));
        self.finished
    }

    /// Turns the sums above row `end` into colors.
    fn finish_rows(&mut self, end: usize) {
        let pixels = end * self.width - self.finished.len() / 4;
        for [red, green, blue, weight] in self.sums.drain(..pixels) {
            let byte = |sum: f32| ((sum / weight).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            self.finished
                .extend([byte(red), byte(green), byte(blue), 255]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Canvas;
    use crate::tiles;

    /// Puts an image together whose tiles have one brightness each, and returns its red bytes.
    fn stitched(width: usize, height: usize, brightness: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut canvas = Canvas::new(width, height);
        for (i, tile) in tiles(width, height, 32, 8).into_iter().enumerate() {
            canvas.add(tile, &vec![brightness(i); 3 * tile.width * tile.height]);
        }
        let rgba = canvas.finish();
        assert_eq!(rgba.len(), width * height * 4);
        rgba.into_iter().step_by(4).collect()
    }

    #[test]
    fn tiles_that_agree_leave_no_trace() {
        assert_eq!(stitched(77, 50, |_| 0.4), [102; 77 * 50]);
    }

    #[test]
    fn tiles_that_differ_fade_into_each_other() {
        // Two tiles of 32 pixels that share 8 of the 56 columns.
        let row = stitched(56, 32, |i| if i == 0 { 0.4 } else { 0.6 });
        let row = &row[..56];
        assert_eq!((row[23], row[32]), (102, 153));
        assert!(row.is_sorted());
        let steps = row.windows(2).map(|pair| pair[1] - pair[0]);
        assert!(steps.max().is_some_and(|step| step < 30), "{row:?}");
    }
}
