//! Procedural per-biome HDR Image-Based Lighting (IBL):
//! - Diffuse irradiance cubemap (16x16x6, cosine-weighted hemisphere convolution)
//! - Prefiltered specular environment cubemap (32x32x6, 5 roughness mip levels)
//! - BRDF integration LUT (64x64, Rgba8Unorm for universal Vulkan + GLES3 filtering)
//!
//! Zero external asset files required; works identically on Vulkan and GLES3
//! (no `texture_cube_array` dependency).

use std::f32::consts::{PI, TAU};

use crate::world::Biome;

pub const ALL_BIOMES: [Biome; 5] = [
    Biome::Ashlands,
    Biome::CrimsonRuins,
    Biome::IronWastes,
    Biome::BlightedForest,
    Biome::ObsidianCitadel,
];

pub const IRRADIANCE_SIZE: u32 = 16;
pub const PREFILTER_SIZE: u32 = 32;
pub const PREFILTER_MIPS: u32 = 5;
pub const BRDF_LUT_SIZE: u32 = 64;

#[inline]
pub fn srgb_u32_to_linear(c: u32) -> [f32; 3] {
    let conv = |v: u32| -> f32 {
        let s = (v as f32) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [
        conv((c >> 16) & 0xFF),
        conv((c >> 8) & 0xFF),
        conv(c & 0xFF),
    ]
}

#[inline]
pub fn biome_index(b: Biome) -> usize {
    b as usize
}

pub fn biome_exposure(b: Biome) -> f32 {
    match b {
        Biome::Ashlands => 1.05,
        Biome::CrimsonRuins => 1.10,
        Biome::IronWastes => 1.12,
        Biome::BlightedForest => 1.18,
        Biome::ObsidianCitadel => 1.15,
    }
}

pub fn biome_sun_dir(b: Biome) -> [f32; 3] {
    let v = match b {
        Biome::Ashlands => [0.58, 0.44, -0.68],
        Biome::CrimsonRuins => [0.64, 0.36, -0.68],
        Biome::IronWastes => [0.36, 0.72, -0.59],
        Biome::BlightedForest => [-0.42, 0.62, -0.66],
        Biome::ObsidianCitadel => [0.50, 0.52, -0.69],
    };
    normalize3(v)
}

pub fn biome_sun_color(b: Biome) -> [f32; 3] {
    match b {
        Biome::Ashlands => [4.2, 2.2, 1.1],
        Biome::CrimsonRuins => [4.6, 1.5, 0.9],
        Biome::IronWastes => [3.2, 3.4, 3.8],
        Biome::BlightedForest => [2.6, 3.4, 2.2],
        Biome::ObsidianCitadel => [3.8, 1.6, 3.6],
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Convert cubemap face index (0..6: +X, -X, +Y, -Y, +Z, -Z) and UV in [-1, 1]
/// to a normalized 3D direction following WebGPU/Vulkan cubemap conventions.
pub fn cube_dir(face: u32, u: f32, v: f32) -> [f32; 3] {
    let raw = match face {
        0 => [1.0, -v, -u],  // +X
        1 => [-1.0, -v, u],  // -X
        2 => [u, 1.0, v],    // +Y
        3 => [u, -1.0, -v],  // -Y
        4 => [u, -v, 1.0],   // +Z
        _ => [-u, -v, -1.0], // -Z
    };
    normalize3(raw)
}

/// Procedural HDR sky + horizon + sun disc + ground bounce radiance for a biome.
pub fn biome_env_radiance(biome: Biome, dir: [f32; 3]) -> [f32; 3] {
    let top = srgb_u32_to_linear(biome.sky_top());
    let hor = srgb_u32_to_linear(biome.sky_horizon());
    let fog = srgb_u32_to_linear(biome.fog_color());
    let sun_dir = biome_sun_dir(biome);
    let sun_col = biome_sun_color(biome);

    let y = dir[1];
    let mut rgb = if y >= 0.0 {
        let t = (1.0 - y).powf(2.2);
        let sky = lerp3(top, hor, t);
        // Subtle atmospheric horizon boost
        let band = (1.0 - y * 4.0).clamp(0.0, 1.0).powf(2.0) * 0.45;
        [
            sky[0] + hor[0] * band,
            sky[1] + hor[1] * band,
            sky[2] + hor[2] * band,
        ]
    } else {
        // Dark biome ground bounce so downward normals aren't pure black
        let g = (-y).clamp(0.0, 1.0);
        let base = [fog[0] * 0.42, fog[1] * 0.36, fog[2] * 0.34];
        lerp3(hor, base, g.powf(0.45))
    };

    // Fiery under-horizon glow in Ashlands / Crimson Ruins / Obsidian Citadel
    if matches!(biome, Biome::Ashlands | Biome::CrimsonRuins | Biome::ObsidianCitadel) && y < 0.05 {
        let lava_w = (1.0 - (y + 0.25).abs() * 2.2).clamp(0.0, 1.0) * 0.16;
        rgb[0] += lava_w * 1.4;
        rgb[1] += lava_w * 0.28;
        rgb[2] += lava_w * 0.05;
    }

    // Bright HDR sun disc + soft scattering corona (feeds bloom naturally!)
    let sd = dot3(dir, sun_dir).max(0.0);
    let corona = sd.powf(18.0) * 0.45;
    let disc = if sd > 0.9965 {
        ((sd - 0.9965) / 0.0020).clamp(0.0, 1.0) * 2.6
    } else {
        0.0
    };
    rgb[0] += sun_col[0] * (corona + disc);
    rgb[1] += sun_col[1] * (corona + disc);
    rgb[2] += sun_col[2] * (corona + disc);

    rgb
}

/// Pure Rust IEEE-754 float32 -> float16 encoder (round-to-nearest-even safe for HDR >= 0).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf / NaN
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite f16 (65504)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    sign | ((new_exp as u16) << 10) | ((frac + 0x0000_1000) >> 13) as u16
}

fn pack_rgba(rgb: [f32; 3], use_f16: bool) -> [u8; 8] {
    if use_f16 {
        let r = f32_to_f16(rgb[0].clamp(0.0, 64.0)).to_le_bytes();
        let g = f32_to_f16(rgb[1].clamp(0.0, 64.0)).to_le_bytes();
        let b = f32_to_f16(rgb[2].clamp(0.0, 64.0)).to_le_bytes();
        let a = f32_to_f16(1.0).to_le_bytes();
        [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]]
    } else {
        // Fallback Rgba8Unorm packing (compressed into [0, 1] range)
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        [to_u8(rgb[0]), to_u8(rgb[1]), to_u8(rgb[2]), 255, 0, 0, 0, 0]
    }
}

fn build_tangent_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[1].abs() < 0.99 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize3([
        up[1] * n[2] - up[2] * n[1],
        up[2] * n[0] - up[0] * n[2],
        up[0] * n[1] - up[1] * n[0],
    ]);
    let b = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    (t, b)
}

fn hammersley(i: u32, n: u32) -> (f32, f32) {
    let mut bits = i;
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    let rdi = (bits as f32) * 2.328_306_4e-10;
    ((i as f32) / (n as f32), rdi)
}

fn sample_ggx_half(xi: (f32, f32), n: [f32; 3], roughness: f32) -> [f32; 3] {
    let a = roughness * roughness;
    let phi = TAU * xi.0;
    let cos_theta = ((1.0 - xi.1) / (1.0 + (a * a - 1.0) * xi.1)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let hx = phi.cos() * sin_theta;
    let hy = phi.sin() * sin_theta;
    let hz = cos_theta;
    let (t, b) = build_tangent_basis(n);
    normalize3([
        t[0] * hx + b[0] * hy + n[0] * hz,
        t[1] * hx + b[1] * hy + n[1] * hz,
        t[2] * hx + b[2] * hy + n[2] * hz,
    ])
}

/// Generate diffuse irradiance cubemap bytes for one biome.
pub fn generate_irradiance_bytes(biome: Biome, use_f16: bool) -> Vec<u8> {
    let bpp = if use_f16 { 8 } else { 4 };
    let face_bytes = (IRRADIANCE_SIZE * IRRADIANCE_SIZE) as usize * bpp;
    let mut out = vec![0u8; face_bytes * 6];
    let n_phi = 16u32;
    let n_theta = 6u32;

    for face in 0..6u32 {
        for y in 0..IRRADIANCE_SIZE {
            let v = (y as f32 + 0.5) / IRRADIANCE_SIZE as f32 * 2.0 - 1.0;
            for x in 0..IRRADIANCE_SIZE {
                let u = (x as f32 + 0.5) / IRRADIANCE_SIZE as f32 * 2.0 - 1.0;
                let normal = cube_dir(face, u, v);
                let (tangent, bitangent) = build_tangent_basis(normal);
                let mut acc = [0.0f32; 3];
                let mut weight = 0.0f32;

                for ip in 0..n_phi {
                    let phi = (ip as f32 + 0.5) / n_phi as f32 * TAU;
                    let cp = phi.cos();
                    let sp = phi.sin();
                    for it in 0..n_theta {
                        let theta = (it as f32 + 0.5) / n_theta as f32 * (PI * 0.5);
                        let ct = theta.cos();
                        let st = theta.sin();
                        let sx = st * cp;
                        let sy = st * sp;
                        let sz = ct;
                        let sample_dir = [
                            tangent[0] * sx + bitangent[0] * sy + normal[0] * sz,
                            tangent[1] * sx + bitangent[1] * sy + normal[1] * sz,
                            tangent[2] * sx + bitangent[2] * sy + normal[2] * sz,
                        ];
                        let rad = biome_env_radiance(biome, sample_dir);
                        let w = ct * st;
                        acc[0] += rad[0] * w;
                        acc[1] += rad[1] * w;
                        acc[2] += rad[2] * w;
                        weight += w;
                    }
                }
                let inv = if weight > 1e-5 { 1.0 / weight } else { 1.0 };
                let irr = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                let dst = (face as usize) * face_bytes + ((y * IRRADIANCE_SIZE + x) as usize) * bpp;
                let packed = pack_rgba(irr, use_f16);
                out[dst..dst + bpp].copy_from_slice(&packed[..bpp]);
            }
        }
    }
    out
}

/// Generate prefiltered specular cubemap mip bytes for one biome.
pub fn generate_prefiltered_mip_bytes(biome: Biome, mip: u32, use_f16: bool) -> (u32, Vec<u8>) {
    let size = (PREFILTER_SIZE >> mip).max(1);
    let roughness = (mip as f32) / ((PREFILTER_MIPS - 1) as f32);
    let samples = if mip == 0 { 1u32 } else { 20u32 };
    let bpp = if use_f16 { 8 } else { 4 };
    let face_bytes = (size * size) as usize * bpp;
    let mut out = vec![0u8; face_bytes * 6];

    for face in 0..6u32 {
        for y in 0..size {
            let v = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            for x in 0..size {
                let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                let n = cube_dir(face, u, v);
                let col = if mip == 0 {
                    biome_env_radiance(biome, n)
                } else {
                    let mut acc = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    for s in 0..samples {
                        let xi = hammersley(s, samples);
                        let h = sample_ggx_half(xi, n, roughness.max(0.04));
                        let ndoth = dot3(n, h).max(0.0);
                        let l = normalize3([
                            2.0 * ndoth * h[0] - n[0],
                            2.0 * ndoth * h[1] - n[1],
                            2.0 * ndoth * h[2] - n[2],
                        ]);
                        let ndotl = dot3(n, l).max(0.0);
                        if ndotl > 0.0 {
                            let rad = biome_env_radiance(biome, l);
                            acc[0] += rad[0] * ndotl;
                            acc[1] += rad[1] * ndotl;
                            acc[2] += rad[2] * ndotl;
                            wsum += ndotl;
                        }
                    }
                    let inv = if wsum > 1e-5 { 1.0 / wsum } else { 1.0 };
                    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                };
                let dst = (face as usize) * face_bytes + ((y * size + x) as usize) * bpp;
                let packed = pack_rgba(col, use_f16);
                out[dst..dst + bpp].copy_from_slice(&packed[..bpp]);
            }
        }
    }
    (size, out)
}

/// Generate GGX split-sum BRDF integration LUT in Rgba8Unorm (scale in R, bias in G).
pub fn generate_brdf_lut_bytes() -> Vec<u8> {
    let mut out = vec![0u8; (BRDF_LUT_SIZE * BRDF_LUT_SIZE * 4) as usize];
    let samples = 32u32;

    for y in 0..BRDF_LUT_SIZE {
        let roughness = ((y as f32 + 0.5) / BRDF_LUT_SIZE as f32).max(0.04);
        let k = (roughness * roughness) * 0.5;
        for x in 0..BRDF_LUT_SIZE {
            let ndotv = ((x as f32 + 0.5) / BRDF_LUT_SIZE as f32).max(0.001);
            let v = [(1.0 - ndotv * ndotv).max(0.0).sqrt(), 0.0, ndotv];
            let n = [0.0, 0.0, 1.0];

            let mut a = 0.0f32;
            let mut b = 0.0f32;
            for i in 0..samples {
                let xi = hammersley(i, samples);
                let h = sample_ggx_half(xi, n, roughness);
                let vdoth = dot3(v, h).max(0.0);
                let l = normalize3([
                    2.0 * vdoth * h[0] - v[0],
                    2.0 * vdoth * h[1] - v[1],
                    2.0 * vdoth * h[2] - v[2],
                ]);
                let ndotl = l[2].max(0.0);
                let ndoth = h[2].max(0.0);
                if ndotl > 0.0 {
                    let gv = ndotv / (ndotv * (1.0 - k) + k);
                    let gl = ndotl / (ndotl * (1.0 - k) + k);
                    let g = gv * gl;
                    let g_vis = (g * vdoth) / (ndoth * ndotv).max(1e-4);
                    let fc = (1.0 - vdoth).powi(5);
                    a += (1.0 - fc) * g_vis;
                    b += fc * g_vis;
                }
            }
            a = (a / samples as f32).clamp(0.0, 1.0);
            b = (b / samples as f32).clamp(0.0, 1.0);
            let idx = ((y * BRDF_LUT_SIZE + x) * 4) as usize;
            out[idx] = (a * 255.0) as u8;
            out[idx + 1] = (b * 255.0) as u8;
            out[idx + 2] = 0;
            out[idx + 3] = 255;
        }
    }
    out
}

pub struct IblSet {
    pub bgl: wgpu::BindGroupLayout,
    pub biome_groups: [wgpu::BindGroup; 5],
}

impl IblSet {
    pub fn generate(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        use_f16: bool,
        can_filter_f16: bool,
    ) -> Self {
        let cube_format = if use_f16 {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let bpp = if use_f16 { 8u32 } else { 4u32 };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-ibl-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: !use_f16 || can_filter_f16,
                        },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: !use_f16 || can_filter_f16,
                        },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(if !use_f16 || can_filter_f16 {
                        wgpu::SamplerBindingType::Filtering
                    } else {
                        wgpu::SamplerBindingType::NonFiltering
                    }),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let cube_filter = if !use_f16 || can_filter_f16 {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-env-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: cube_filter,
            min_filter: cube_filter,
            mipmap_filter: cube_filter,
            ..Default::default()
        });
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-lut-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Shared BRDF integration LUT (Rgba8Unorm is universally filterable on Vulkan & GLES3)
        let lut_bytes = generate_brdf_lut_bytes();
        let lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("doom-brdf-lut"),
            size: wgpu::Extent3d {
                width: BRDF_LUT_SIZE,
                height: BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &lut_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BRDF_LUT_SIZE * 4),
                rows_per_image: Some(BRDF_LUT_SIZE),
            },
            wgpu::Extent3d {
                width: BRDF_LUT_SIZE,
                height: BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
        );
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut groups = Vec::with_capacity(5);
        for biome in ALL_BIOMES {
            // Irradiance cubemap
            let irr_bytes = generate_irradiance_bytes(biome, use_f16);
            let irr_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("doom-ibl-irradiance"),
                size: wgpu::Extent3d {
                    width: IRRADIANCE_SIZE,
                    height: IRRADIANCE_SIZE,
                    depth_or_array_layers: 6,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: cube_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &irr_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &irr_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(IRRADIANCE_SIZE * bpp),
                    rows_per_image: Some(IRRADIANCE_SIZE),
                },
                wgpu::Extent3d {
                    width: IRRADIANCE_SIZE,
                    height: IRRADIANCE_SIZE,
                    depth_or_array_layers: 6,
                },
            );
            let irr_view = irr_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });

            // Prefiltered specular cubemap with 5 mip levels
            let pref_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("doom-ibl-prefiltered"),
                size: wgpu::Extent3d {
                    width: PREFILTER_SIZE,
                    height: PREFILTER_SIZE,
                    depth_or_array_layers: 6,
                },
                mip_level_count: PREFILTER_MIPS,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: cube_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for mip in 0..PREFILTER_MIPS {
                let (sz, bytes) = generate_prefiltered_mip_bytes(biome, mip, use_f16);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &pref_tex,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(sz * bpp),
                        rows_per_image: Some(sz),
                    },
                    wgpu::Extent3d {
                        width: sz,
                        height: sz,
                        depth_or_array_layers: 6,
                    },
                );
            }
            let pref_view = pref_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("doom-ibl-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pref_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&env_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&lut_sampler),
                    },
                ],
            });
            groups.push(bg);
        }

        let biome_groups = groups
            .try_into()
            .unwrap_or_else(|_| panic!("expected 5 biome IBL groups"));
        Self { bgl, biome_groups }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_encoder_handles_hdr_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(100000.0), 0x7BFF);
    }

    #[test]
    fn ibl_generators_produce_valid_sizes_and_nonzero_energy() {
        let irr = generate_irradiance_bytes(Biome::Ashlands, true);
        assert_eq!(irr.len(), (IRRADIANCE_SIZE * IRRADIANCE_SIZE * 6 * 8) as usize);
        let (sz0, pref0) = generate_prefiltered_mip_bytes(Biome::Ashlands, 0, true);
        assert_eq!(sz0, PREFILTER_SIZE);
        assert_eq!(pref0.len(), (PREFILTER_SIZE * PREFILTER_SIZE * 6 * 8) as usize);
        let lut = generate_brdf_lut_bytes();
        assert_eq!(lut.len(), (BRDF_LUT_SIZE * BRDF_LUT_SIZE * 4) as usize);
        assert!(lut.iter().step_by(4).any(|&r| r > 120), "BRDF LUT scale should have energy");
    }
}
