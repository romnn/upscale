//! Cuts an image into overlapping tiles and puts the upscaled tiles together again.
//!
//! Plain Rust on host memory, so that the candle and the burn port of a model share it.

mod alpha;
mod batch;
mod canvas;
mod noise;

pub use alpha::keep_alpha;
pub use batch::Batch;
pub use canvas::Canvas;
pub use noise::gaussian;

/// A part of an image, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile {
    /// The left column.
    pub x: usize,
    /// The top row.
    pub y: usize,
    /// The number of columns.
    pub width: usize,
    /// The number of rows.
    pub height: usize,
    /// The columns shared with the tile to the left.
    pub left: usize,
    /// The columns shared with the tile to the right.
    pub right: usize,
    /// The rows shared with the tile above.
    pub above: usize,
    /// The rows shared with the tile below.
    pub below: usize,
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
            left: self.left * factor,
            right: self.right * factor,
            above: self.above * factor,
            below: self.below * factor,
        }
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
    let xs = positions(width, side, overlap);
    let ys = positions(height, side, overlap);
    // How much the tiles that start at one position and at the next share.
    let shared = |starts: &[usize], i: usize| {
        starts
            .get(i)
            .zip(starts.get(i + 1))
            .map_or(0, |(start, next)| start + side - next)
    };
    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for (row, &y) in ys.iter().enumerate() {
        for (column, &x) in xs.iter().enumerate() {
            tiles.push(Tile {
                x,
                y,
                width: side.min(width),
                height: side.min(height),
                left: column.checked_sub(1).map_or(0, |i| shared(&xs, i)),
                right: shared(&xs, column),
                above: row.checked_sub(1).map_or(0, |i| shared(&ys, i)),
                below: shared(&ys, row),
            });
        }
    }
    tiles
}

/// Returns where the tiles of length `side` that cover `length` start, each once.
pub fn positions(length: usize, side: usize, overlap: usize) -> Vec<usize> {
    let last = length.saturating_sub(side);
    let stride = side.saturating_sub(overlap).max(1);
    (0..last).step_by(stride).chain([last]).collect()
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
            width: 40,
            height: 3,
            ..Tile::default()
        };
        assert_eq!(tiles(40, 3, 128, 16), [whole]);
    }

    #[test]
    fn a_tile_knows_what_its_neighbors_share() {
        let shared: Vec<_> = tiles(300, 129, 128, 16)
            .iter()
            .map(|tile| (tile.left, tile.right, tile.above, tile.below))
            .collect();
        assert_eq!(
            shared,
            [
                (0, 16, 0, 127),
                (16, 68, 0, 127),
                (68, 0, 0, 127),
                (0, 16, 127, 0),
                (16, 68, 127, 0),
                (68, 0, 127, 0),
            ]
        );
    }
}
