use bevy_color::Srgba;
use std::sync::LazyLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MaterialMip {
    Srgb,
    TangentNormal,
    Linear,
}

static DECODE: LazyLock<[f32; 256]> =
    LazyLock::new(|| core::array::from_fn(|i| Srgba::gamma_function(i as f32 / 255.0)));

impl MaterialMip {
    pub fn downsample(self, rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
        assert!(width > 0 && height > 0);
        assert_eq!(
            width.checked_mul(height).and_then(|n| n.checked_mul(4)),
            Some(rgba.len())
        );
        let w = (width / 2).max(1);
        let h = (height / 2).max(1);
        let mut out = Vec::with_capacity(w * h * 4);
        let decode = &*DECODE;
        let footprint = |i: usize, src: usize, dst: usize| {
            let a = i * src;
            let b = a + src;
            (a / dst..b.div_ceil(dst)).map(move |j| {
                let area = b.min((j + 1) * dst) - a.max(j * dst);
                (j, area as f32 / src as f32)
            })
        };
        for y in 0..h {
            for x in 0..w {
                let mut rgb = [0.0; 3];
                let mut alpha = 0.0;
                for (iy, wy) in footprint(y, height, h) {
                    for (ix, wx) in footprint(x, width, w) {
                        let offset = (iy * width + ix) * 4;
                        let p = &rgba[offset..offset + 4];
                        let weight = wy * wx;
                        let a = weight * p[3] as f32;
                        alpha += a;
                        for k in 0..3 {
                            rgb[k] += match self {
                                Self::Srgb => decode[p[k] as usize] * a,
                                Self::TangentNormal => (p[k] as f32 - 127.5) * weight,
                                Self::Linear => p[k] as f32 * weight,
                            };
                        }
                    }
                }
                match self {
                    Self::Srgb if alpha > 0.0 => {
                        rgb = rgb.map(|c| Srgba::gamma_function_inverse(c / alpha) * 255.0);
                    }
                    Self::TangentNormal => {
                        let length = rgb.iter().map(|c| c * c).sum::<f32>().sqrt();
                        rgb = if length > 1.0 {
                            rgb.map(|c| (c / length + 1.0) * 127.5)
                        } else {
                            [128.0, 128.0, 255.0]
                        };
                    }
                    _ => {}
                }
                out.extend(rgb.map(|c| c.round() as u8));
                out.push(alpha.round() as u8);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_keeps_one_flat_colour() {
        // Four Srgb pixels of (128, 128, 128) with full alpha: the decode of 128 and its
        // inverse cancel, so the mean of the four is the same byte again.
        let src = [128u8; 16];
        let out = MaterialMip::Srgb.downsample(&src, 2, 2);
        assert_eq!(out.len(), 4);
        for channel in out {
            assert!((channel as i32 - 128).abs() <= 1, "{}", channel);
        }
    }

    #[test]
    fn downsample_averages_odd_widths_and_keeps_one_pixel_sides() {
        // Width 3 halves to 1: each source column gets an equal 1/3 of the footprint.
        let src = [
            0u8, 0, 0, 255, //
            100, 100, 100, 255, //
            200, 200, 200, 255,
        ];
        let out = MaterialMip::Linear.downsample(&src, 3, 1);
        // Linear mean: (0 + 100 + 200) / 3 = 100, alpha (255 * 3) / 3 = 255.
        assert_eq!(out, [100, 100, 100, 255]);
        // A 1x1 image halves to itself, byte for byte.
        let one = [7u8, 8, 9, 255];
        assert_eq!(MaterialMip::Linear.downsample(&one, 1, 1), one);
    }
}
