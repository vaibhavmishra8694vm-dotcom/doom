//! Deterministic math, noise, RNG, and packed RGB color helpers.

use core::f32::consts::{PI, TAU};

/// SplitMix64 fast deterministic pseudo-random number generator.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Returns a float in [0.0, 1.0).
    #[inline]
    pub fn f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.f32()
    }

    #[inline]
    pub fn range_i32(&mut self, min: i32, max_exclusive: i32) -> i32 {
        let span = (max_exclusive - min).max(1) as u32;
        min + (self.next_u32() % span) as i32
    }

    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }
}

/// Stateless 2D coordinate hash -> u64.
#[inline]
pub fn hash2d(x: i32, y: i32, seed: u64) -> u64 {
    let mut h = seed
        ^ (x as i64 as u64).wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ (y as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
pub fn hash2d_f32(x: i32, y: i32, seed: u64) -> f32 {
    ((hash2d(x, y, seed) >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
pub fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn clamp(x: f32, min: f32, max: f32) -> f32 {
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

/// Tileable-free smooth 2D value noise in [0.0, 1.0].
pub fn value_noise_2d(x: f32, y: f32, seed: u64) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = smoothstep(x - xi as f32);
    let yf = smoothstep(y - yi as f32);

    let n00 = hash2d_f32(xi, yi, seed);
    let n10 = hash2d_f32(xi + 1, yi, seed);
    let n01 = hash2d_f32(xi, yi + 1, seed);
    let n11 = hash2d_f32(xi + 1, yi + 1, seed);

    let nx0 = lerp(n00, n10, xf);
    let nx1 = lerp(n01, n11, xf);
    lerp(nx0, nx1, yf)
}

/// Multi-octave fractal Brownian motion in [0.0, 1.0].
pub fn fbm_2d(x: f32, y: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for i in 0..octaves {
        sum += amp * value_noise_2d(x * freq, y * freq, seed.wrapping_add(i as u64 * 1013));
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Normalize angle to [-PI, PI].
#[inline]
pub fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Pack 0x00RRGGBB color.
#[inline]
pub const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// Pack RGBA for Canvas ImageData (0xAABBGGRR little-endian byte order).
#[inline]
pub const fn rgb_to_abgr(c: u32) -> u32 {
    let r = (c >> 16) & 0xFF;
    let g = (c >> 8) & 0xFF;
    let b = c & 0xFF;
    0xFF00_0000 | (b << 16) | (g << 8) | r
}

#[inline]
pub const fn cr(c: u32) -> u8 {
    ((c >> 16) & 0xFF) as u8
}

#[inline]
pub const fn cg(c: u32) -> u8 {
    ((c >> 8) & 0xFF) as u8
}

#[inline]
pub const fn cb(c: u32) -> u8 {
    (c & 0xFF) as u8
}

/// Multiply color by RGB float tint/shade, clamped to 255.
#[inline]
pub fn tint_rgb(c: u32, r_mul: f32, g_mul: f32, b_mul: f32) -> u32 {
    let r = ((cr(c) as f32) * r_mul).min(255.0).max(0.0) as u8;
    let g = ((cg(c) as f32) * g_mul).min(255.0).max(0.0) as u8;
    let b = ((cb(c) as f32) * b_mul).min(255.0).max(0.0) as u8;
    rgb(r, g, b)
}

/// Scale brightness uniformly.
#[inline]
pub fn shade(c: u32, factor: f32) -> u32 {
    let f = factor.max(0.0);
    let r = ((cr(c) as f32) * f).min(255.0) as u8;
    let g = ((cg(c) as f32) * f).min(255.0) as u8;
    let b = ((cb(c) as f32) * f).min(255.0) as u8;
    rgb(r, g, b)
}

/// Fast integer blend between two colors, t in 0..=255.
#[inline]
pub fn blend_u8(a: u32, b: u32, t: u32) -> u32 {
    let inv = 255 - t;
    let r = ((cr(a) as u32) * inv + (cr(b) as u32) * t) / 255;
    let g = ((cg(a) as u32) * inv + (cg(b) as u32) * t) / 255;
    let bl = ((cb(a) as u32) * inv + (cb(b) as u32) * t) / 255;
    rgb(r as u8, g as u8, bl as u8)
}

#[inline]
pub fn blend(a: u32, b: u32, t: f32) -> u32 {
    let ti = (clamp(t, 0.0, 1.0) * 255.0) as u32;
    blend_u8(a, b, ti)
}

/// Additive RGB glow (clamped).
#[inline]
pub fn add_color(a: u32, r_add: i32, g_add: i32, b_add: i32) -> u32 {
    let r = (cr(a) as i32 + r_add).clamp(0, 255) as u8;
    let g = (cg(a) as i32 + g_add).clamp(0, 255) as u8;
    let b = (cb(a) as i32 + b_add).clamp(0, 255) as u8;
    rgb(r, g, b)
}

/// Apply dynamic light tint and distance fog in a single pass.
#[inline]
pub fn apply_light_and_fog(
    base: u32,
    light_r: f32,
    light_g: f32,
    light_b: f32,
    fog_color: u32,
    fog_t: f32,
) -> u32 {
    let lit = tint_rgb(base, light_r, light_g, light_b);
    blend(lit, fog_color, fog_t)
}
