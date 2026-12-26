//! What SD x4 needs to run tiles.

use crate::{Tile, noise::gaussian_tile};

/// The input of SD x4 for tiles of one size: for each tile, its planes one after another.
///
/// Both ports take it from here, so that they give the same image.
pub struct Batch {
    /// The red, green and blue plane, in `[0, 1]`.
    pub image: Vec<f32>,
    /// The noise that the four planes of the latents start from.
    pub latents: Vec<f32>,
    /// The noise that is added to the three planes of the image.
    pub image_noise: Vec<f32>,
}

impl Batch {
    /// Cuts `tiles` from the RGBA8 image `rgba` of `width`x`height`.
    ///
    /// Every tile reads its part of the same noise, so that neighbors agree where they overlap.
    pub fn new(tiles: &[Tile], rgba: &[u8], width: usize, height: usize, seed: u64) -> Self {
        let noise = |channels: usize, seed: u64| {
            tiles
                .iter()
                .flat_map(|&tile| gaussian_tile(seed, channels, width, height, tile))
                .collect()
        };
        Self {
            image: tiles
                .iter()
                .flat_map(|&tile| colors(tile, rgba, width))
                .collect(),
            latents: noise(4, seed),
            image_noise: noise(3, seed ^ 0xA5A5_A5A5),
        }
    }
}

/// Returns the red, green and blue plane of a tile of the RGBA8 image `rgba` of `width` columns.
fn colors(tile: Tile, rgba: &[u8], width: usize) -> Vec<f32> {
    let mut planes = Vec::with_capacity(3 * tile.width * tile.height);
    for channel in 0..3 {
        for y in tile.y..tile.y + tile.height {
            let row = y * width + tile.x;
            let pixels = row..row + tile.width;
            planes.extend(pixels.map(|i| f32::from(rgba[i * 4 + channel]) / 255.0));
        }
    }
    planes
}

#[cfg(test)]
mod tests {
    use super::Batch;
    use crate::Tile;

    #[test]
    fn tiles_are_cut_plane_by_plane() {
        // Three columns and two rows, whose bytes count up.
        let rgba: Vec<u8> = (0..24).collect();
        let tile = |x: usize, y: usize| Tile {
            x,
            y,
            width: 2,
            height: 1,
            ..Tile::default()
        };
        let batch = Batch::new(&[tile(1, 1), tile(0, 0)], &rgba, 3, 2, 0);
        let bytes: Vec<f32> = batch.image.iter().map(|c| (c * 255.0).round()).collect();
        assert_eq!(
            bytes,
            [16, 20, 17, 21, 18, 22, 0, 4, 1, 5, 2, 6].map(|byte| byte as f32)
        );
        // The two tiles cover different pixels, so their noise differs.
        assert_ne!(batch.latents[..8], batch.latents[8..]);
        assert_eq!(batch.image_noise.len(), 12);
    }
}
