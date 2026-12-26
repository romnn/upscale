//! Cuts an image into overlapping tiles and puts the upscaled tiles together again.
//!
//! Plain Rust on host memory, so that the candle and the burn port of a model share it.

mod canvas;
mod noise;

pub use canvas::Canvas;
pub use noise::{gaussian, gaussian_tile};

/// Variance of the Gaussian that [`fade`] follows, for a tile of length 1.
const FADE_VARIANCE: f64 = 0.01;

/// A part of an image, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// The left column.
    pub x: usize,
    /// The top row.
    pub y: usize,
    /// The number of columns.
    pub width: usize,
    /// The number of rows.
    pub height: usize,
}

impl Tile {
    /// Returns the part of an image enlarged by `factor` that this tile becomes.
    #[must_use]
    pub fn enlarged(self, factor: usize) -> Self {
        Self {
            x: self.x * factor,
            y: self.y * factor,
            width: self.width * factor,
            height: self.height * factor,
        }
    }

    /// Returns the tile's colors in the RGBA8 image `rgba` of `image_width` columns, as planar RGB
    /// in `[0, 1]`.
    pub fn rgb(self, rgba: &[u8], image_width: usize) -> Vec<f32> {
        let mut planes = Vec::with_capacity(3 * self.width * self.height);
        for channel in 0..3 {
            for y in self.y..self.y + self.height {
                let row = y * image_width + self.x;
                planes.extend(
                    (row..row + self.width).map(|i| f32::from(rgba[i * 4 + channel]) / 255.0),
                );
            }
        }
        planes
    }
}

/// Returns the tiles that cover an image, row by row and all of one size.
///
/// A tile has `side` pixels on each side, 8 at least, or fewer where the image is smaller.
/// Neighbors share `overlap` pixels, half a tile at most, and more at the right and the bottom
/// edge, where the last tile ends with the image.
pub fn tiles(width: usize, height: usize, side: usize, overlap: usize) -> Vec<Tile> {
    let side = side.max(8);
    let overlap = overlap.min(side / 2);
    let columns = positions(width, side, overlap);
    positions(height, side, overlap)
        .into_iter()
        .flat_map(|y| {
            columns.iter().map(move |&x| Tile {
                x,
                y,
                width: side.min(width),
                height: side.min(height),
            })
        })
        .collect()
}

/// Returns where the tiles of length `side` that cover `length` start, each once.
pub fn positions(length: usize, side: usize, overlap: usize) -> Vec<usize> {
    let last = length.saturating_sub(side);
    let stride = side.saturating_sub(overlap).max(1);
    (0..last).step_by(stride).chain([last]).collect()
}

/// Returns how much each pixel along one side of a tile counts where tiles overlap: a Gaussian that
/// leaves next to nothing at the edges, so that no edge shows in the image.
pub fn fade(length: usize) -> Vec<f64> {
    let middle = (length as f64 - 1.0) / 2.0;
    (0..length)
        .map(|i| {
            let distance = (i as f64 - middle) / length as f64;
            (-distance.powi(2) / (2.0 * FADE_VARIANCE)).exp()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Tile, positions, tiles};

    #[test]
    fn no_tile_is_cut_twice() {
        assert_eq!(positions(64, 128, 16), [0]);
        assert_eq!(positions(128, 128, 16), [0]);
        assert_eq!(positions(129, 128, 16), [0, 1]);
        assert_eq!(positions(240, 128, 16), [0, 112]);
        assert_eq!(positions(300, 128, 16), [0, 112, 172]);
        assert_eq!(tiles(1920, 1080, 128, 16).len(), 170);
    }

    #[test]
    fn a_small_image_is_one_tile() {
        let whole = Tile {
            x: 0,
            y: 0,
            width: 40,
            height: 3,
        };
        assert_eq!(tiles(40, 3, 128, 16), [whole]);
    }

    #[test]
    fn a_tile_reads_its_colors_plane_by_plane() {
        // Three columns and two rows, whose bytes count up.
        let rgba: Vec<u8> = (0..24).collect();
        let tile = Tile {
            x: 1,
            y: 1,
            width: 2,
            height: 1,
        };
        let bytes: Vec<f32> = tile
            .rgb(&rgba, 3)
            .iter()
            .map(|c| (c * 255.0).round())
            .collect();
        assert_eq!(bytes, [16.0, 20.0, 17.0, 21.0, 18.0, 22.0]);
    }
}
