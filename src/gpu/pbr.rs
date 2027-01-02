//! Runtime PBR texture-array loader for `ground`, `concrete`, `brick`, and `metal`.
//!
//! - Uses **ASTC 4x4** compressed full mip chains (`DPBR` / `.pbmip`) when supported by the GPU.
//! - Falls back cleanly to uncompressed `Rgba8UnormSrgb` / `Rgba8Unorm` with CPU-generated
//!   mipmaps (and normal renormalization) when ASTC is unavailable or invalid.
//! - Color (`albedo`) maps are loaded as **sRGB**; data (`normal`, `roughness`, `ao`) as **linear**.
//! - **Low** quality uploads starting from mip level 1 (`256x256`), cutting GPU VRAM & bandwidth 4x.
//! - Any missing or corrupt texture logs its exact name and displays an obvious **magenta checker**.

pub const MAT_GROUND: u32 = 0;
pub const MAT_CONCRETE: u32 = 1;
pub const MAT_BRICK: u32 = 2;
pub const MAT_METAL: u32 = 3;
pub const MAT_COUNT: u32 = 4;

pub const ASTC_BLOCK_W: u32 = 4;
pub const ASTC_BLOCK_H: u32 = 4;
pub const ASTC_BLOCK_BYTES: u32 = 16;

pub const MATERIAL_NAMES: [&str; MAT_COUNT as usize] = ["ground", "concrete", "brick", "metal"];
pub const MAP_NAMES: [&str; 4] = ["albedo", "normal", "roughness", "ao"];

pub const SLOT_ALBEDO: usize = 0;
pub const SLOT_NORMAL: usize = 1;
pub const SLOT_ROUGHNESS: usize = 2;
pub const SLOT_AO: usize = 3;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialView {
    Final = 0,
    BaseColor = 1,
    Normal = 2,
    Roughness = 3,
    Ao = 4,
}

impl MaterialView {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => MaterialView::BaseColor,
            2 => MaterialView::Normal,
            3 => MaterialView::Roughness,
            4 => MaterialView::Ao,
            _ => MaterialView::Final,
        }
    }

    pub fn next(self) -> Self {
        match self {
            MaterialView::Final => MaterialView::BaseColor,
            MaterialView::BaseColor => MaterialView::Normal,
            MaterialView::Normal => MaterialView::Roughness,
            MaterialView::Roughness => MaterialView::Ao,
            MaterialView::Ao => MaterialView::Final,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            MaterialView::Final => "FIN",
            MaterialView::BaseColor => "CLR",
            MaterialView::Normal => "NRM",
            MaterialView::Roughness => "RGH",
            MaterialView::Ao => "AO",
        }
    }
}

/// Decoded `DPBR` container (ASTC 4x4 mip chain).
#[derive(Clone, Debug)]
pub struct AstcMipChain {
    pub is_srgb: bool,
    pub block_w: u8,
    pub block_h: u8,
    pub width: u16,
    pub height: u16,
    pub mips: Vec<Vec<u8>>,
}

/// Raw texture source handed in from Android `AssetManager` (via JNI) or desktop disk.
#[derive(Clone, Debug)]
pub enum RawTextureSource {
    /// Compressed `DPBR` ASTC 4x4 mip chain bytes.
    AstcPbmip(Vec<u8>),
    /// Uncompressed tightly-packed RGBA8 top-level pixels (`width * height * 4`).
    Rgba8 { width: u32, height: u32, pixels: Vec<u8> },
    /// Missing/failed load (logs error name and substitutes obvious magenta checker).
    Missing,
}

/// Parsed DPBR file validator.
pub fn parse_dpbr(bytes: &[u8]) -> Result<AstcMipChain, String> {
    if bytes.len() < 16 {
        return Err("file too short for DPBR header".to_string());
    }
    if &bytes[0..4] != b"DPBR" {
        return Err("invalid DPBR magic".to_string());
    }
    let version = bytes[4];
    if version != 1 {
        return Err(format!("unsupported DPBR version {version}"));
    }
    let is_srgb = bytes[5] != 0;
    let block_w = bytes[6];
    let block_h = bytes[7];
    let width = u16::from_le_bytes([bytes[8], bytes[9]]);
    let height = u16::from_le_bytes([bytes[10], bytes[11]]);
    let mip_count = bytes[12] as usize;
    if block_w != ASTC_BLOCK_W as u8
        || block_h != ASTC_BLOCK_H as u8
        || width == 0
        || height == 0
        || mip_count == 0
    {
        return Err(format!(
            "unsupported DPBR params ({width}x{height}, {block_w}x{block_h}, {mip_count} mips; expected {ASTC_BLOCK_W}x{ASTC_BLOCK_H})"
        ));
    }
    if (width as u32) % ASTC_BLOCK_W != 0 || (height as u32) % ASTC_BLOCK_H != 0 {
        return Err(format!(
            "DPBR base dimensions {width}x{height} are not a multiple of ASTC {ASTC_BLOCK_W}x{ASTC_BLOCK_H} block"
        ));
    }
    let mut max_mips = 1usize;
    let (mut tw, mut th) = (width as u32, height as u32);
    while tw > 1 || th > 1 {
        tw = (tw / 2).max(1);
        th = (th / 2).max(1);
        max_mips += 1;
    }
    if mip_count > max_mips {
        return Err(format!(
            "invalid DPBR mip count {mip_count} for {width}x{height} (max {max_mips})"
        ));
    }

    let mut offset = 16usize;
    let mut mips = Vec::with_capacity(mip_count);
    for m in 0..mip_count {
        if offset + 4 > bytes.len() {
            return Err(format!("truncated length prefix at mip {m}"));
        }
        let len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        offset += 4;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("length overflow at mip {m}"))?;
        if end > bytes.len() {
            return Err(format!("truncated payload at mip {m}"));
        }
        let mw = (width as u32 >> m).max(1);
        let mh = (height as u32 >> m).max(1);
        let bx = mw.div_ceil(block_w as u32);
        let by = mh.div_ceil(block_h as u32);
        let expected = (bx as usize)
            .checked_mul(by as usize)
            .and_then(|n| n.checked_mul(ASTC_BLOCK_BYTES as usize))
            .ok_or_else(|| format!("expected size overflow at mip {m}"))?;
        if len != expected {
            return Err(format!("mip {m} size mismatch: got {len}, expected {expected}"));
        }
        mips.push(bytes[offset..end].to_vec());
        offset = end;
    }
    if offset != bytes.len() {
        return Err(format!(
            "trailing bytes in DPBR: got {}, expected {offset}",
            bytes.len()
        ));
    }

    Ok(AstcMipChain {
        is_srgb,
        block_w,
        block_h,
        width,
        height,
        mips,
    })
}

/// High-contrast 8x8 magenta/black checker for missing or corrupt textures.
pub fn generate_magenta_checker_rgba(size: u32) -> Vec<u8> {
    let cell = (size / 8).max(1);
    let mut out = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let magenta = ((x / cell) + (y / cell)) % 2 == 0;
            if magenta {
                out[idx] = 255;
                out[idx + 1] = 0;
                out[idx + 2] = 255;
                out[idx + 3] = 255;
            } else {
                out[idx] = 0;
                out[idx + 1] = 0;
                out[idx + 2] = 0;
                out[idx + 3] = 255;
            }
        }
    }
    out
}

/// Generate a full RGBA8 mip chain with optional tangent-space normal renormalization.
pub fn generate_rgba_mip_chain(
    base_w: u32,
    base_h: u32,
    base_pixels: &[u8],
    is_normal: bool,
) -> Vec<(u32, u32, Vec<u8>)> {
    let mut chain = Vec::new();
    let mut cur_w = base_w.max(1);
    let mut cur_h = base_h.max(1);
    let mut cur = base_pixels.to_vec();
    chain.push((cur_w, cur_h, cur.clone()));

    while cur_w > 1 || cur_h > 1 {
        let nw = (cur_w / 2).max(1);
        let nh = (cur_h / 2).max(1);
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                let mut sum = [0f32; 4];
                let mut count = 0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(cur_w - 1);
                        let sy = (y * 2 + dy).min(cur_h - 1);
                        let si = ((sy * cur_w + sx) * 4) as usize;
                        if is_normal {
                            sum[0] += (cur[si] as f32 / 255.0) * 2.0 - 1.0;
                            sum[1] += (cur[si + 1] as f32 / 255.0) * 2.0 - 1.0;
                            sum[2] += (cur[si + 2] as f32 / 255.0) * 2.0 - 1.0;
                            sum[3] += cur[si + 3] as f32 / 255.0;
                        } else {
                            sum[0] += cur[si] as f32;
                            sum[1] += cur[si + 1] as f32;
                            sum[2] += cur[si + 2] as f32;
                            sum[3] += cur[si + 3] as f32;
                        }
                        count += 1.0;
                    }
                }
                let di = ((y * nw + x) * 4) as usize;
                if is_normal {
                    let nx = sum[0] / count;
                    let ny = sum[1] / count;
                    let nz = sum[2] / count;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let (nx, ny, nz) = if len < 1e-5 {
                        (0.0, 0.0, 1.0)
                    } else {
                        (nx / len, ny / len, nz / len)
                    };
                    next[di] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    next[di + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    next[di + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    next[di + 3] = 255;
                } else {
                    next[di] = (sum[0] / count).round().clamp(0.0, 255.0) as u8;
                    next[di + 1] = (sum[1] / count).round().clamp(0.0, 255.0) as u8;
                    next[di + 2] = (sum[2] / count).round().clamp(0.0, 255.0) as u8;
                    next[di + 3] = (sum[3] / count).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        cur_w = nw;
        cur_h = nh;
        cur = next;
        chain.push((cur_w, cur_h, cur.clone()));
    }
    chain
}

fn log_pbr(msg: &str) {
    #[cfg(target_os = "android")]
    {
        use std::ffi::CString;
        extern "C" {
            fn __android_log_write(
                prio: i32,
                tag: *const std::ffi::c_char,
                text: *const std::ffi::c_char,
            ) -> i32;
        }
        if let Ok(cmsg) = CString::new(msg.replace('\0', " ")) {
            unsafe {
                __android_log_write(5, b"DOOM-PBR\0".as_ptr().cast(), cmsg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[DOOM-PBR] {msg}");
    }
}

/// Embedded ASTC magenta-checker fallbacks (generated by `scripts/build-pbr-textures.py`).
const MISSING_SRGB_PBMIP: &[u8] = include_bytes!("../../app/src/main/assets/pbr/missing_srgb.pbmip");
const MISSING_LINEAR_PBMIP: &[u8] =
    include_bytes!("../../app/src/main/assets/pbr/missing_linear.pbmip");

/// Holds the 4 `texture_2d_array<f32>` maps (`albedo`, `normal`, `roughness`, `ao`)
/// plus bind group (`@group(2)`), keeping total fragment texture count at 7 (GLES3 limit is 16).
pub struct MaterialTextureSet {
    pub bgl: wgpu::BindGroupLayout,
    pub bind_group: wgpu::BindGroup,
    pub sampler: wgpu::Sampler,
    pub using_astc: bool,
    /// `[material][slot]` cached source bytes so Low/Med/High can rebuild GPU textures cleanly.
    sources: [[RawTextureSource; 4]; 4],
    textures: Vec<wgpu::Texture>,
    pub missing_count: u32,
}

impl Drop for MaterialTextureSet {
    fn drop(&mut self) {
        for tex in self.textures.drain(..) {
            tex.destroy();
        }
    }
}

impl MaterialTextureSet {
    pub fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-pbr-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        })
    }

    pub fn new_empty(device: &wgpu::Device, queue: &wgpu::Queue, using_astc: bool, start_mip: usize) -> Self {
        let bgl = Self::layout(device);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-pbr-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sources: [[RawTextureSource; 4]; 4] = std::array::from_fn(|_| {
            std::array::from_fn(|_| RawTextureSource::Missing)
        });
        let (bind_group, textures, missing_count, used_astc) =
            Self::build_gpu_arrays(device, queue, &bgl, &sampler, &sources, using_astc, start_mip);
        Self {
            bgl,
            bind_group,
            sampler,
            using_astc: used_astc,
            sources,
            textures,
            missing_count,
        }
    }

    /// Replace one texture slot (0..4 mat, 0..4 map) before or after attaching a surface.
    pub fn set_source(&mut self, mat: usize, slot: usize, source: RawTextureSource) {
        if mat < MAT_COUNT as usize && slot < 4 {
            self.sources[mat][slot] = source;
        }
    }

    /// Load textures from disk relative to `app/src/main/assets/pbr` (desktop helper).
    pub fn load_from_disk(&mut self, base_dir: &std::path::Path) {
        for (mi, mat) in MATERIAL_NAMES.iter().enumerate() {
            for (si, map) in MAP_NAMES.iter().enumerate() {
                if self.using_astc {
                    let path = base_dir.join(mat).join(format!("{map}.pbmip"));
                    match std::fs::read(&path) {
                        Ok(bytes) => {
                            self.sources[mi][si] = RawTextureSource::AstcPbmip(bytes);
                        }
                        Err(e) => {
                            log_pbr(&format!("Missing texture {}: {e}", path.display()));
                            self.sources[mi][si] = RawTextureSource::Missing;
                        }
                    }
                } else {
                    // Desktop fallback: try .pbmip only if ASTC supported; otherwise mark Missing
                    // (caller can populate RGBA8 decoded from .jpg via Android BitmapFactory or desktop decoder).
                    let path = base_dir.join(mat).join(format!("{map}.jpg"));
                    log_pbr(&format!(
                        "ASTC unsupported; RGBA8 fallback not decoded for {} (showing magenta checker)",
                        path.display()
                    ));
                    self.sources[mi][si] = RawTextureSource::Missing;
                }
            }
        }
    }

    /// Rebuild all 4 GPU texture arrays, explicitly destroying old textures first to avoid VRAM growth.
    pub fn rebuild(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, start_mip: usize) {
        // Flush any pending queue.write_texture copies targeting the old textures
        // before calling Texture::destroy(); otherwise the next Queue::submit fails
        // with "Texture ... has been destroyed".
        queue.submit(std::iter::empty());
        for tex in self.textures.drain(..) {
            tex.destroy();
        }
        let (bg, textures, missing, used_astc) = Self::build_gpu_arrays(
            device,
            queue,
            &self.bgl,
            &self.sampler,
            &self.sources,
            self.using_astc,
            start_mip,
        );
        self.bind_group = bg;
        self.textures = textures;
        self.missing_count = missing;
        self.using_astc = used_astc;
    }

    fn build_gpu_arrays(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sources: &[[RawTextureSource; 4]; 4],
        using_astc: bool,
        start_mip: usize,
    ) -> (wgpu::BindGroup, Vec<wgpu::Texture>, u32, bool) {
        let mut all_astc =
            using_astc && device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        if using_astc && !all_astc {
            log_pbr(
                "Device does not have TEXTURE_COMPRESSION_ASTC enabled — falling back to RGBA8/magenta checker",
            );
        }

        let mut missing_count = 0u32;
        let mut textures = Vec::with_capacity(4);
        let views: [wgpu::TextureView; 4] = std::array::from_fn(|slot| {
            let is_srgb = slot == SLOT_ALBEDO;
            let is_normal = slot == SLOT_NORMAL;
            let (tex, view, missed) = if all_astc {
                match upload_astc_array(device, queue, sources, slot, is_srgb, start_mip) {
                    Ok(res) => res,
                    Err(e) => {
                        log_pbr(&format!(
                            "ASTC upload failed for slot '{}' ({e}) — falling back to RGBA8/magenta checker",
                            MAP_NAMES[slot]
                        ));
                        all_astc = false;
                        upload_rgba_array(
                            device, queue, sources, slot, is_srgb, is_normal, start_mip,
                        )
                    }
                }
            } else {
                upload_rgba_array(device, queue, sources, slot, is_srgb, is_normal, start_mip)
            };
            textures.push(tex);
            missing_count += missed;
            view
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doom-pbr-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (bg, textures, missing_count, all_astc)
    }
}

fn upload_astc_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sources: &[[RawTextureSource; 4]; 4],
    slot: usize,
    is_srgb: bool,
    start_mip: usize,
) -> Result<(wgpu::Texture, wgpu::TextureView, u32), String> {
    let fallback_bytes = if is_srgb {
        MISSING_SRGB_PBMIP
    } else {
        MISSING_LINEAR_PBMIP
    };
    let fallback_chain = parse_dpbr(fallback_bytes)
        .map_err(|e| format!("embedded magenta checker DPBR invalid: {e}"))?;
    if fallback_chain.is_srgb != is_srgb
        || fallback_chain.block_w != ASTC_BLOCK_W as u8
        || fallback_chain.block_h != ASTC_BLOCK_H as u8
    {
        return Err(format!(
            "embedded magenta checker DPBR params mismatch (srgb={}, block={}x{})",
            fallback_chain.is_srgb, fallback_chain.block_w, fallback_chain.block_h
        ));
    }

    // Clamp start_mip so the base uploaded level stays an exact multiple of the ASTC 4x4 block.
    let mut skip = start_mip.min(fallback_chain.mips.len().saturating_sub(1));
    while skip > 0 {
        let w = (fallback_chain.width as u32 >> skip).max(1);
        let h = (fallback_chain.height as u32 >> skip).max(1);
        if w % ASTC_BLOCK_W == 0 && h % ASTC_BLOCK_H == 0 {
            break;
        }
        skip -= 1;
    }
    let target_w = (fallback_chain.width as u32 >> skip).max(1);
    let target_h = (fallback_chain.height as u32 >> skip).max(1);
    if target_w % ASTC_BLOCK_W != 0 || target_h % ASTC_BLOCK_H != 0 {
        return Err(format!(
            "dimensions {target_w}x{target_h} are not a multiple of ASTC {ASTC_BLOCK_W}x{ASTC_BLOCK_H} block"
        ));
    }
    let mip_count = (fallback_chain.mips.len() - skip) as u32;
    if mip_count == 0 {
        return Err("empty ASTC mip chain".to_string());
    }

    let format = wgpu::TextureFormat::Astc {
        block: wgpu::AstcBlock::B4x4,
        channel: if is_srgb {
            wgpu::AstcChannel::UnormSrgb
        } else {
            wgpu::AstcChannel::Unorm
        },
    };
    let label = format!("doom-pbr-astc-{}", MAP_NAMES[slot]);

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&label),
        size: wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: MAT_COUNT,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(format!("create_texture failed for '{label}': {err}"));
    }

    let mut missing = 0u32;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    for mat in 0..MAT_COUNT as usize {
        let parsed = match &sources[mat][slot] {
            RawTextureSource::AstcPbmip(bytes) => match parse_dpbr(bytes) {
                Ok(chain)
                    if chain.block_w == ASTC_BLOCK_W as u8
                        && chain.block_h == ASTC_BLOCK_H as u8
                        && chain.width == fallback_chain.width
                        && chain.height == fallback_chain.height
                        && chain.mips.len() == fallback_chain.mips.len()
                        && chain.is_srgb == is_srgb =>
                {
                    Some(chain)
                }
                Ok(chain) => {
                    log_pbr(&format!(
                        "Texture {}/{}.pbmip mismatch ({}x{} block={}x{} mips={} srgb={}) — using magenta checker",
                        MATERIAL_NAMES[mat],
                        MAP_NAMES[slot],
                        chain.width,
                        chain.height,
                        chain.block_w,
                        chain.block_h,
                        chain.mips.len(),
                        chain.is_srgb
                    ));
                    None
                }
                Err(e) => {
                    log_pbr(&format!(
                        "Failed to parse {}/{}.pbmip ({e}) — using magenta checker",
                        MATERIAL_NAMES[mat], MAP_NAMES[slot]
                    ));
                    None
                }
            },
            RawTextureSource::Rgba8 { .. } => {
                log_pbr(&format!(
                    "Unexpected RGBA8 source for ASTC slot {}/{} — using magenta checker",
                    MATERIAL_NAMES[mat], MAP_NAMES[slot]
                ));
                None
            }
            RawTextureSource::Missing => {
                log_pbr(&format!(
                    "Texture failed to load: {}/{}.pbmip — using magenta checker",
                    MATERIAL_NAMES[mat], MAP_NAMES[slot]
                ));
                None
            }
        };

        let mut mat_missing = parsed.is_none();
        let chain = parsed.as_ref().unwrap_or(&fallback_chain);

        for dst_mip in 0..mip_count {
            let src_mip = skip + dst_mip as usize;
            let mw = (target_w >> dst_mip).max(1);
            let mh = (target_h >> dst_mip).max(1);
            let bx = mw.div_ceil(ASTC_BLOCK_W);
            let by = mh.div_ceil(ASTC_BLOCK_H);
            // wgpu requires physical block-multiple extent on compressed uploads
            let upload_w = bx * ASTC_BLOCK_W;
            let upload_h = by * ASTC_BLOCK_H;
            let bpr = bx * ASTC_BLOCK_BYTES;
            let expected_bytes = (bx * by * ASTC_BLOCK_BYTES) as usize;
            let data = match chain.mips.get(src_mip) {
                Some(d) if d.len() == expected_bytes => d.as_slice(),
                _ => match fallback_chain.mips.get(src_mip) {
                    Some(fd) if fd.len() == expected_bytes => {
                        if !mat_missing {
                            log_pbr(&format!(
                                "Texture {}/{}.pbmip mip {src_mip} ({mw}x{mh}) invalid length — using magenta checker",
                                MATERIAL_NAMES[mat], MAP_NAMES[slot]
                            ));
                            mat_missing = true;
                        }
                        fd.as_slice()
                    }
                    _ => {
                        let _ = pollster::block_on(device.pop_error_scope());
                        return Err(format!(
                            "ASTC mip {src_mip} ({mw}x{mh}) data missing or wrong length (expected {expected_bytes})"
                        ));
                    }
                },
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: dst_mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: mat as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(by),
                },
                wgpu::Extent3d {
                    width: upload_w,
                    height: upload_h,
                    depth_or_array_layers: 1,
                },
            );
        }

        if mat_missing {
            missing += 1;
        }
    }
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(format!("write_texture failed for '{label}': {err}"));
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    Ok((tex, view, missing))
}

fn upload_rgba_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sources: &[[RawTextureSource; 4]; 4],
    slot: usize,
    is_srgb: bool,
    is_normal: bool,
    start_mip: usize,
) -> (wgpu::Texture, wgpu::TextureView, u32) {
    const BASE: u32 = 512;
    let skip = start_mip.min(1); // 0 -> 512x512, 1 -> 256x256
    let target_size = (BASE >> skip).max(1);
    let checker_base = generate_magenta_checker_rgba(BASE);
    let checker_mips = generate_rgba_mip_chain(BASE, BASE, &checker_base, false);
    let mip_count = (checker_mips.len() - skip) as u32;

    let format = if is_srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("doom-pbr-rgba-{}", MAP_NAMES[slot])),
        size: wgpu::Extent3d {
            width: target_size,
            height: target_size,
            depth_or_array_layers: MAT_COUNT,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut missing = 0u32;
    for mat in 0..MAT_COUNT as usize {
        let maybe_chain = match &sources[mat][slot] {
            RawTextureSource::Rgba8 {
                width,
                height,
                pixels,
            } if *width == BASE && *height == BASE && pixels.len() == (BASE * BASE * 4) as usize => {
                Some(generate_rgba_mip_chain(*width, *height, pixels, is_normal))
            }
            RawTextureSource::Rgba8 { width, height, .. } => {
                log_pbr(&format!(
                    "Texture {}/{}.jpg wrong size ({}x{}, expected {}x{}) — using magenta checker",
                    MATERIAL_NAMES[mat], MAP_NAMES[slot], width, height, BASE, BASE
                ));
                None
            }
            RawTextureSource::AstcPbmip(_) => {
                log_pbr(&format!(
                    "Texture {}/{} provided as ASTC on non-ASTC GPU — using magenta checker",
                    MATERIAL_NAMES[mat], MAP_NAMES[slot]
                ));
                None
            }
            RawTextureSource::Missing => {
                log_pbr(&format!(
                    "Texture failed to load: {}/{}.jpg — using magenta checker",
                    MATERIAL_NAMES[mat], MAP_NAMES[slot]
                ));
                None
            }
        };

        let mips = if let Some(c) = maybe_chain.as_ref() {
            c
        } else {
            missing += 1;
            &checker_mips
        };

        for dst_mip in 0..mip_count {
            let (mw, mh, ref data) = mips[skip + dst_mip as usize];
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: dst_mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: mat as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(mh),
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view, missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_magenta_checkers_parse_cleanly() {
        let srgb = parse_dpbr(MISSING_SRGB_PBMIP).expect("missing_srgb.pbmip valid");
        assert!(srgb.is_srgb);
        assert_eq!(srgb.width, 512);
        assert_eq!(srgb.height, 512);
        assert_eq!(srgb.mips.len(), 10);

        let lin = parse_dpbr(MISSING_LINEAR_PBMIP).expect("missing_linear.pbmip valid");
        assert!(!lin.is_srgb);
        assert_eq!(lin.mips.len(), 10);
    }

    #[test]
    fn corrupt_dpbr_is_rejected() {
        assert!(parse_dpbr(b"NOPE").is_err());
        assert!(parse_dpbr(b"DPBR\x02\x01\x06\x06\x00\x02\x00\x02\x0a\x00\x00\x00").is_err());
    }

    #[test]
    fn rgba_mip_chain_and_normal_renormalization_work() {
        let checker = generate_magenta_checker_rgba(16);
        assert_eq!(checker.len(), 16 * 16 * 4);
        assert_eq!(&checker[0..4], &[255, 0, 255, 255]);

        let mips = generate_rgba_mip_chain(16, 16, &checker, false);
        assert_eq!(mips.len(), 5); // 16, 8, 4, 2, 1
        assert_eq!(mips.last().unwrap().0, 1);

        // Tilted normals average & stay unit length
        let mut nrm = vec![0u8; 4 * 4 * 4];
        for p in nrm.chunks_exact_mut(4) {
            p.copy_from_slice(&[200, 128, 220, 255]);
        }
        let n_mips = generate_rgba_mip_chain(4, 4, &nrm, true);
        let p = &n_mips[1].2[0..4];
        let nx = (p[0] as f32 / 255.0) * 2.0 - 1.0;
        let ny = (p[1] as f32 / 255.0) * 2.0 - 1.0;
        let nz = (p[2] as f32 / 255.0) * 2.0 - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.02, "expected unit normal, len={len}");
    }
}
