//! Deterministic Gaussian noise that can be read at any position.
//!
//! Tiles that overlap have to start from the same noise where they do, whatever order they run in.
//! Both ports of a model read the same noise as well, since every framework's own `randn` differs.
//! Box-Muller over a splitmix64 stream gives a portable N(0, 1).

use std::f64::consts::TAU;

use crate::Tile;

/// Returns word `index` of the splitmix64 stream that starts at `seed`.
fn splitmix64(seed: u64, index: u64) -> u64 {
    let state = seed.wrapping_add((index + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform `[0, 1)` from the top 53 bits of a 64-bit word.
fn uniform(bits: u64) -> f64 {
    (bits >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

/// Returns sample `index` of the noise of `seed`. Two neighbors share the pair of words that
/// Box-Muller turns into two samples.
fn sample(seed: u64, index: usize) -> f32 {
    let first = index as u64 & !1;
    // Guard the log against an exact 0 draw.
    let u1 = uniform(splitmix64(seed, first)).max(f64::MIN_POSITIVE);
    let angle = TAU * uniform(splitmix64(seed, first + 1));
    let side = if index % 2 == 0 {
        angle.cos()
    } else {
        angle.sin()
    };
    ((-2.0 * u1.ln()).sqrt() * side) as f32
}

/// Returns `n` standard-normal samples that depend on `seed` alone.
pub fn gaussian(seed: u64, n: usize) -> Vec<f32> {
    (0..n).map(|index| sample(seed, index)).collect()
}

/// Returns the part `tile` covers of `channels` planes of [`gaussian`] noise, each as large as an
/// image of `width`x`height`.
pub(crate) fn gaussian_tile(
    seed: u64,
    channels: usize,
    width: usize,
    height: usize,
    tile: Tile,
) -> Vec<f32> {
    let mut noise = Vec::with_capacity(channels * tile.width * tile.height);
    for channel in 0..channels {
        for y in tile.y..tile.y + tile.height {
            let row = (channel * height + y) * width + tile.x;
            noise.extend((row..row + tile.width).map(|index| sample(seed, index)));
        }
    }
    noise
}

#[cfg(test)]
mod tests {
    use super::{gaussian, gaussian_tile};
    use crate::Tile;

    #[test]
    fn a_tile_reads_its_part_of_the_noise() {
        let (width, height) = (5, 4);
        let whole = gaussian(7, 2 * width * height);
        let tile = Tile {
            x: 1,
            y: 2,
            width: 3,
            height: 2,
            ..Tile::default()
        };
        let expected: Vec<f32> = [11, 16, 31, 36]
            .into_iter()
            .flat_map(|start| whole[start..start + 3].to_vec())
            .collect();
        assert_eq!(gaussian_tile(7, 2, width, height, tile), expected);
    }

    #[test]
    fn the_noise_is_standard_normal() {
        let noise = gaussian(1, 100_000);
        let mean = noise.iter().sum::<f32>() / noise.len() as f32;
        let variance = noise.iter().map(|x| x * x).sum::<f32>() / noise.len() as f32;
        assert!(mean.abs() < 0.01, "{mean}");
        assert!((variance - 1.0).abs() < 0.02, "{variance}");
    }
}
