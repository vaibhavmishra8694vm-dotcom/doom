//! `wgpu` 3D renderer — **HDR Lighting Stage**:
//! - Android: Vulkan primary, GLES3 fallback
//! - Desktop: Primary native backend (Vulkan/Metal/DX12) with GLES fallback
//! - Scene rendered to `Rgba16Float` HDR target (safe fallback if unsupported on GPU)
//! - Per-biome Image-Based Lighting (irradiance cubemap, 5-mip prefiltered env cubemap, BRDF LUT)
//! - Matching HDR skybox pass
//! - Selective separable Gaussian bloom (disabled on Low, quarter-res on Medium, half-res on High)
//! - Exposure + ACES filmic tone mapping (manual linear->sRGB only if surface is non-sRGB)
//! - HUD is strictly composited *after* tone mapping

pub mod buildings;
pub mod character;
pub mod ibl;
pub mod mat4;
pub mod mesh;
pub mod pbr;
pub mod shadows;

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::entities::WeaponKind;
use crate::game::Game;
use crate::types::ScreenMode;
use character::CharacterRenderer;
use ibl::{biome_exposure, biome_index, biome_sun_color, biome_sun_dir, srgb_u32_to_linear, IblSet};
use mat4::{select_lod_with_hysteresis, Frustum, Mat4, Vec3};
use mesh::{
    build_chunk_mesh_lod, build_dynamic_mesh_culled, build_instanced_rooftop_unit_mesh,
    BuildingInstance, CullContext, Vertex, BUILDING_LOD_DIST, BUILDING_LOD_HYSTERESIS,
};
use pbr::{MaterialTextureSet, MaterialView, RawTextureSource};
use shadows::{ShadowMode, ShadowSystem};

/// Single source of truth for every per-quality-preset rendering parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualitySpec {
    pub render_scale: f32,
    pub shadow_cascades: usize,
    pub shadow_resolution: u32,
    pub shadow_far_splits: [f32; 3],
    /// Starting mip level uploaded for PBR arrays (`0` = 512x512, `1` = 256x256).
    pub pbr_start_mip: usize,
    pub bloom_enabled: bool,
    pub bloom_divisor: u32,
    pub bloom_strength: f32,
    pub draw_distance: f32,
    pub fog_start: f32,
    pub fog_end: f32,
    /// Maximum dynamic point lights evaluated (e.g. muzzle flash).
    pub max_dynamic_lights: u32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    Low = 0,
    Medium = 1,
    High = 2,
}

impl QualityPreset {
    pub const DEFAULT: QualityPreset = QualityPreset::Medium;

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => QualityPreset::Low,
            2 => QualityPreset::High,
            _ => QualityPreset::Medium,
        }
    }

    /// Parses a persisted preference string safely; any corrupt or unknown value falls back to `Medium`.
    pub fn parse_saved(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "low" => QualityPreset::Low,
            "1" | "med" | "medium" => QualityPreset::Medium,
            "2" | "high" => QualityPreset::High,
            _ => QualityPreset::DEFAULT,
        }
    }

    pub fn as_saved_str(self) -> &'static str {
        match self {
            QualityPreset::Low => "low",
            QualityPreset::Medium => "medium",
            QualityPreset::High => "high",
        }
    }

    pub fn next(self) -> Self {
        match self {
            QualityPreset::Low => QualityPreset::Medium,
            QualityPreset::Medium => QualityPreset::High,
            QualityPreset::High => QualityPreset::Low,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            QualityPreset::Low => "LOW",
            QualityPreset::Medium => "MED",
            QualityPreset::High => "HIGH",
        }
    }

    /// Single source of truth for all preset tuning values.
    pub const fn spec(self) -> QualitySpec {
        match self {
            QualityPreset::Low => QualitySpec {
                render_scale: 0.65,
                shadow_cascades: 1,
                shadow_resolution: 512,
                shadow_far_splits: [22.0, 22.0, 22.0],
                pbr_start_mip: 1, // 256x256
                bloom_enabled: false,
                bloom_divisor: 4,
                bloom_strength: 0.0,
                draw_distance: 38.0,
                fog_start: 9.0,
                fog_end: 32.0,
                max_dynamic_lights: 0,
            },
            QualityPreset::Medium => QualitySpec {
                render_scale: 0.85,
                shadow_cascades: 2,
                shadow_resolution: 1024,
                shadow_far_splits: [14.0, 38.0, 38.0],
                pbr_start_mip: 0, // 512x512
                bloom_enabled: true,
                bloom_divisor: 4,
                bloom_strength: 0.24,
                draw_distance: 56.0,
                fog_start: 14.0,
                fog_end: 44.0,
                max_dynamic_lights: 1,
            },
            QualityPreset::High => QualitySpec {
                render_scale: 1.00,
                shadow_cascades: 3,
                shadow_resolution: 2048,
                shadow_far_splits: [9.0, 24.0, 52.0],
                pbr_start_mip: 0, // 512x512
                bloom_enabled: true,
                bloom_divisor: 2,
                bloom_strength: 0.34,
                draw_distance: 76.0,
                fog_start: 18.0,
                fog_end: 60.0,
                max_dynamic_lights: 2,
            },
        }
    }

    pub fn render_scale(self) -> f32 {
        self.spec().render_scale
    }

    pub fn bloom_enabled(self) -> bool {
        self.spec().bloom_enabled
    }

    pub fn bloom_divisor(self) -> u32 {
        self.spec().bloom_divisor
    }

    pub fn bloom_strength(self) -> f32 {
        self.spec().bloom_strength
    }

    /// Low quality uploads from mip 1 (`256x256`); Medium/High upload full `512x512`.
    pub fn pbr_start_mip(self) -> usize {
        self.spec().pbr_start_mip
    }

    pub fn draw_distance(self) -> f32 {
        self.spec().draw_distance
    }

    pub fn fog_start(self) -> f32 {
        self.spec().fog_start
    }

    pub fn fog_end(self) -> f32 {
        self.spec().fog_end
    }

    pub fn max_dynamic_lights(self) -> u32 {
        self.spec().max_dynamic_lights
    }
}

/// Parses a persisted FPS cap flag; defaults safely to `false` (uncapped/60 FPS target) for corrupt values.
pub fn parse_fps_cap(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "30" | "true" | "1")
}

/// Computes the scaled 3D scene render target dimensions, always clamped to at least 1x1.
pub fn scene_dimensions_for_scale(swap_w: u32, swap_h: u32, scale: f32) -> (u32, u32) {
    let s = scale.clamp(0.25, 1.0);
    let w = ((swap_w.max(1) as f32) * s).round().max(1.0) as u32;
    let h = ((swap_h.max(1) as f32) * s).round().max(1.0) as u32;
    (w, h)
}

/// Returns true if any point of chunk `(cx, cy)` lies within `max_dist` of `(cam_x, cam_z)`.
pub fn chunk_within_draw_distance(cx: i32, cy: i32, cam_x: f32, cam_z: f32, max_dist: f32) -> bool {
    let cs = crate::world::CHUNK_SIZE as f32;
    let min_x = (cx as f32) * cs;
    let min_z = (cy as f32) * cs;
    let max_x = min_x + cs;
    let max_z = min_z + cs;
    let near_x = cam_x.clamp(min_x, max_x);
    let near_z = cam_z.clamp(min_z, max_z);
    let dx = near_x - cam_x;
    let dz = near_z - cam_z;
    dx * dx + dz * dz <= max_dist * max_dist
}

/// Returns shortest horizontal distance from chunk `(cx, cy)` bounds to `(cam_x, cam_z)`.
#[inline]
pub fn chunk_dist_to_cam(cx: i32, cy: i32, cam_x: f32, cam_z: f32) -> f32 {
    let cs = crate::world::CHUNK_SIZE as f32;
    let min_x = (cx as f32) * cs;
    let min_z = (cy as f32) * cs;
    let near_x = cam_x.clamp(min_x, min_x + cs);
    let near_z = cam_z.clamp(min_z, min_z + cs);
    (near_x - cam_x).hypot(near_z - cam_z)
}

/// Conservative world-space AABB for chunk `(cx, cy)` including tallest buildings/hills.
#[inline]
pub fn chunk_aabb(cx: i32, cy: i32) -> ([f32; 3], [f32; 3]) {
    let cs = crate::world::CHUNK_SIZE as f32;
    let min_x = (cx as f32) * cs;
    let min_z = (cy as f32) * cs;
    ([min_x - 0.15, -0.5, min_z - 0.15], [min_x + cs + 0.15, 5.5, min_z + cs + 0.15])
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GlobalsUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    fog_color: [f32; 4],
    fog_params: [f32; 4],
    muzzle_light: [f32; 4],
    muzzle_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PostParamsUniform {
    texel_size: [f32; 2],
    exposure: f32,
    bloom_strength: f32,
    threshold: f32,
    knee: f32,
    output_is_srgb: f32,
    _pad: f32,
}

struct GpuChunk {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    lod1_vertex_buf: wgpu::Buffer,
    lod1_index_buf: wgpu::Buffer,
    lod1_index_count: u32,
    instances: Vec<BuildingInstance>,
    last_lod: u8,
}

struct DepthTarget {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Drop for DepthTarget {
    fn drop(&mut self) {
        self.tex.destroy();
    }
}

struct HdrTargets {
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    scene_w: u32,
    scene_h: u32,
    bloom_w: u32,
    bloom_h: u32,
    bright_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    tonemap_bloom_bg: wgpu::BindGroup,
    tonemap_nobloom_bg: wgpu::BindGroup,
}

impl Drop for HdrTargets {
    fn drop(&mut self) {
        self.hdr_tex.destroy();
        self.bloom_a_tex.destroy();
        self.bloom_b_tex.destroy();
    }
}

fn create_depth_target(device: &wgpu::Device, width: u32, height: u32) -> DepthTarget {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("doom-depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    DepthTarget { tex, view }
}

fn create_color_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn log_gpu_error(msg: &str) {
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
                __android_log_write(6, b"DOOM-WGPU\0".as_ptr().cast(), cmsg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[DOOM-WGPU] {msg}");
    }
}

#[derive(Default)]
struct GpuDiagnostics {
    active_context: String,
    first_error: Option<String>,
}

impl GpuDiagnostics {
    fn new(initial: &str) -> Self {
        Self {
            active_context: initial.to_string(),
            first_error: None,
        }
    }

    fn set_context(&mut self, ctx: impl Into<String>) {
        self.active_context = ctx.into();
    }

    /// Always logs every error, but stores only the FIRST error so later secondary failures
    /// never mask the root cause.
    fn record_error(&mut self, detail: String) {
        if self.first_error.is_none() {
            let full = format!("[ctx={}] {}", self.active_context, detail);
            log_gpu_error(&format!("FIRST GPU ERROR: {full}"));
            self.first_error = Some(full);
        } else {
            log_gpu_error(&format!(
                "SECONDARY GPU ERROR [ctx={}]: {}",
                self.active_context, detail
            ));
        }
    }
}

fn set_diag_ctx(diag: &Arc<Mutex<GpuDiagnostics>>, ctx: impl Into<String>) {
    if let Ok(mut d) = diag.lock() {
        d.set_context(ctx);
    } else if let Err(p) = diag.lock() {
        p.into_inner().set_context(ctx);
    }
}

fn record_diag_err(diag: &Arc<Mutex<GpuDiagnostics>>, detail: String) {
    let mut d = diag.lock().unwrap_or_else(|e| e.into_inner());
    d.record_error(detail);
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

pub struct GpuRenderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    diag: Arc<Mutex<GpuDiagnostics>>,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    depth_target: Option<DepthTarget>,
    hdr_enabled: bool,
    hdr_format: wgpu::TextureFormat,
    hdr_filterable: bool,
    quality: QualityPreset,
    scene_size: (u32, u32),
    hdr_targets: Option<HdrTargets>,
    /// Persistent 1x1 zeroed dummy texture shared across HDR target rebuilds.
    /// Declared after `hdr_targets` so bind groups drop before this texture/view.
    #[allow(dead_code)]
    black_tex: wgpu::Texture,
    black_view: wgpu::TextureView,
    scene_pipeline: wgpu::RenderPipeline,
    instanced_pipeline: wgpu::RenderPipeline,
    rooftop_vb: wgpu::Buffer,
    rooftop_ib: wgpu::Buffer,
    rooftop_index_count: u32,
    rooftop_inst_buf: Option<wgpu::Buffer>,
    rooftop_inst_cap: usize,
    visible_rooftop_instances: Vec<BuildingInstance>,
    sky_pipeline: wgpu::RenderPipeline,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    ibl: IblSet,
    pbr: MaterialTextureSet,
    material_view: MaterialView,
    shadows: ShadowSystem,
    character: CharacterRenderer,
    post_bgl: wgpu::BindGroupLayout,
    post_sampler: wgpu::Sampler,
    bright_buf: wgpu::Buffer,
    blur_h_buf: wgpu::Buffer,
    blur_v_buf: wgpu::Buffer,
    tonemap_buf: wgpu::Buffer,
    bright_pipeline: wgpu::RenderPipeline,
    blur_h_pipeline: wgpu::RenderPipeline,
    blur_v_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    chunks: HashMap<(i32, i32), GpuChunk>,
    dyn_verts: Vec<Vertex>,
    dyn_indices: Vec<u32>,
    dyn_vertex_buf: Option<wgpu::Buffer>,
    dyn_index_buf: Option<wgpu::Buffer>,
    dyn_vertex_cap: usize,
    dyn_index_cap: usize,
    backend: wgpu::Backend,
    last_draw_calls: u32,
    last_triangles: u32,
}

impl GpuRenderer {
    /// Initialize `wgpu` for an existing surface target.
    /// On Android, strictly prefers Vulkan and falls back to GLES3 if Vulkan fails.
    pub fn new_with_surface<T>(
        surface_target: T,
        width: u32,
        height: u32,
    ) -> Result<Self, String>
    where
        T: Into<wgpu::SurfaceTarget<'static>> + Clone,
    {
        let candidates: &[wgpu::Backends] = if cfg!(target_os = "android") {
            &[wgpu::Backends::VULKAN, wgpu::Backends::GL]
        } else {
            &[wgpu::Backends::PRIMARY, wgpu::Backends::GL]
        };

        let mut last_err = String::from("No wgpu backend succeeded");
        for &backends in candidates {
            match Self::try_init(backends, surface_target.clone().into(), width, height) {
                Ok(r) => return Ok(r),
                Err(e) => {
                    last_err = format!("{backends:?}: {e}");
                    eprintln!("[doom-wgpu] Backend attempt failed: {last_err}");
                }
            }
        }
        Err(last_err)
    }

    /// Initialize `wgpu` specifically from an unsafe raw surface target creator (used by Android JNI).
    /// Tries Vulkan first, then falls back to GLES3 cleanly.
    ///
    /// # Safety
    /// Caller guarantees the raw window handle outlives the returned `Surface` (until `detach_surface`).
    pub unsafe fn new_from_unsafe_target<F>(
        make_target: F,
        width: u32,
        height: u32,
    ) -> Result<Self, String>
    where
        F: Fn() -> wgpu::SurfaceTargetUnsafe,
    {
        let candidates: &[wgpu::Backends] = if cfg!(target_os = "android") {
            &[wgpu::Backends::VULKAN, wgpu::Backends::GL]
        } else {
            &[wgpu::Backends::PRIMARY, wgpu::Backends::GL]
        };

        let mut last_err = String::from("No wgpu backend succeeded");
        for &backends in candidates {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let surface = match instance.create_surface_unsafe(make_target()) {
                Ok(s) => s,
                Err(e) => {
                    last_err = format!("{backends:?} create_surface_unsafe: {e}");
                    continue;
                }
            };
            match Self::finish_init(instance, surface, width, height) {
                Ok(r) => return Ok(r),
                Err(e) => {
                    last_err = format!("{backends:?}: {e}");
                }
            }
        }
        Err(last_err)
    }

    fn try_init(
        backends: wgpu::Backends,
        target: wgpu::SurfaceTarget<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let surface = instance
            .create_surface(target)
            .map_err(|e| format!("create_surface: {e}"))?;
        Self::finish_init(instance, surface, width, height)
    }

    fn finish_init(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "request_adapter returned None".to_string())?;

        let info = adapter.get_info();
        let backend = info.backend;
        eprintln!("[doom-wgpu] Selected adapter: {} ({:?})", info.name, backend);

        let limits = if backend == wgpu::Backend::Gl {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
        } else {
            wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits())
        };

        let astc_supported = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        let astc_formats_ok = if astc_supported {
            let req_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let srgb_feats = adapter.get_texture_format_features(wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::UnormSrgb,
            });
            let lin_feats = adapter.get_texture_format_features(wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            });
            srgb_feats.allowed_usages.contains(req_usage)
                && srgb_feats
                    .flags
                    .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
                && lin_feats.allowed_usages.contains(req_usage)
                && lin_feats
                    .flags
                    .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
        } else {
            false
        };
        let using_astc = astc_supported && astc_formats_ok;
        let required_features = if using_astc {
            wgpu::Features::TEXTURE_COMPRESSION_ASTC
        } else {
            wgpu::Features::empty()
        };
        eprintln!(
            "[doom-wgpu] ASTC 4x4 texture compression supported={using_astc} (feature={astc_supported}, formats_ok={astc_formats_ok})"
        );

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("doom-device"),
                required_features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device: {e}"))?;

        let diag = Arc::new(Mutex::new(GpuDiagnostics::new("init:surface-configure")));
        let diag_cb = Arc::clone(&diag);
        device.on_uncaptured_error(Box::new(move |err| {
            record_diag_err(&diag_cb, format!("wgpu uncaptured error: {err}"));
        }));

        let caps = surface.get_capabilities(&adapter);
        let swapchain_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface has no supported formats".to_string())?;

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: swapchain_format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Safely detect Rgba16Float HDR render & filter support on this GPU
        let f16_feats = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let hdr_enabled = f16_feats
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let hdr_filterable =
            hdr_enabled && f16_feats.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE);
        let hdr_format = if hdr_enabled {
            wgpu::TextureFormat::Rgba16Float
        } else {
            swapchain_format
        };
        eprintln!(
            "[doom-wgpu] HDR Rgba16Float: enabled={} filterable={}",
            hdr_enabled, hdr_filterable
        );

        let quality = QualityPreset::DEFAULT;
        let scene_size = if hdr_enabled {
            scene_dimensions_for_scale(config.width, config.height, quality.render_scale())
        } else {
            (config.width.max(1), config.height.max(1))
        };
        let depth_target = create_depth_target(&device, scene_size.0, scene_size.1);

        // Build per-biome IBL cubemaps + universal BRDF LUT
        let ibl = IblSet::generate(&device, &queue, hdr_enabled, hdr_filterable);

        // Build PBR texture arrays (magenta checker until Android AssetManager or disk loader fills them)
        #[cfg_attr(target_os = "android", allow(unused_mut))]
        let mut pbr = MaterialTextureSet::new_empty(
            &device,
            &queue,
            using_astc,
            quality.pbr_start_mip(),
        );
        #[cfg(not(target_os = "android"))]
        {
            let dir = std::path::Path::new("app/src/main/assets/pbr");
            if dir.is_dir() {
                pbr.load_from_disk(dir);
                pbr.rebuild(&device, &queue, quality.pbr_start_mip());
            }
        }

        // Build Cascaded Shadow Maps (safely disables & logs if GPU cannot allocate)
        let shadows = ShadowSystem::new(&adapter, &device, quality);

        // Globals uniform
        let init_globals = GlobalsUniform {
            view_proj: Mat4::identity().0,
            inv_view_proj: Mat4::identity().0,
            cam_pos: [0.0; 4],
            sun_dir: [0.58, 0.44, -0.68, 0.0],
            sun_color: [4.2, 2.2, 1.1, 1.0],
            fog_color: [0.1, 0.05, 0.05, 1.0],
            fog_params: [quality.fog_start(), quality.fog_end(), 0.0, 0.0],
            muzzle_light: [0.0; 4],
            muzzle_color: [1.0, 0.6, 0.2, 1.0],
        };
        let globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-globals"),
            contents: bytemuck::bytes_of(&init_globals),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-globals-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doom-globals-bg"),
            layout: &globals_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buf.as_entire_binding(),
            }],
        });

        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doom-hdr-scene-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("doom-scene-pipeline-layout"),
            bind_group_layouts: &[&globals_bgl, &ibl.bgl, &pbr.bgl, &shadows.scene_bgl],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-sky-pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &scene_shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-hdr-scene-pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &scene_shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-instanced-building-pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &scene_shader,
                entry_point: Some("vs_instanced"),
                buffers: &[Vertex::layout(), BuildingInstance::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (rv, ri) = build_instanced_rooftop_unit_mesh();
        let rooftop_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-rooftop-unit-vb"),
            contents: bytemuck::cast_slice(&rv),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let rooftop_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-rooftop-unit-ib"),
            contents: bytemuck::cast_slice(&ri),
            usage: wgpu::BufferUsages::INDEX,
        });
        let rooftop_index_count = ri.len() as u32;

        // Post-processing pipelines (bright extract, blur H, blur V, ACES tonemap)
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doom-post-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });

        let post_filter = if hdr_enabled && hdr_filterable {
            wgpu::FilterMode::Linear
        } else if hdr_enabled {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        };
        let post_sample_filterable = !hdr_enabled || hdr_filterable;

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-post-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: post_sample_filterable,
                        },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(if post_sample_filterable {
                        wgpu::SamplerBindingType::Filtering
                    } else {
                        wgpu::SamplerBindingType::NonFiltering
                    }),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: post_sample_filterable,
                        },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: post_filter,
            min_filter: post_filter,
            ..Default::default()
        });

        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("doom-post-pipeline-layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let mk_post_pipeline = |label: &str, entry: &str, target_fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_layout),
                vertex: wgpu::VertexState {
                    module: &post_shader,
                    entry_point: Some("vs_fs"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let bright_pipeline = mk_post_pipeline("doom-bloom-bright", "fs_bright", hdr_format);
        let blur_h_pipeline = mk_post_pipeline("doom-bloom-blur-h", "fs_blur_h", hdr_format);
        let blur_v_pipeline = mk_post_pipeline("doom-bloom-blur-v", "fs_blur_v", hdr_format);
        let tonemap_pipeline = mk_post_pipeline("doom-aces-tonemap", "fs_tonemap", swapchain_format);

        let default_post = PostParamsUniform {
            texel_size: [1.0, 1.0],
            exposure: 1.05,
            bloom_strength: 0.24,
            threshold: 1.05,
            knee: 0.45,
            output_is_srgb: if swapchain_format.is_srgb() { 1.0 } else { 0.0 },
            _pad: 0.0,
        };
        let mk_post_buf = |label: &str| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&default_post),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let bright_buf = mk_post_buf("doom-post-bright-u");
        let blur_h_buf = mk_post_buf("doom-post-blur-h-u");
        let blur_v_buf = mk_post_buf("doom-post-blur-v-u");
        let tonemap_buf = mk_post_buf("doom-post-tonemap-u");

        let (black_tex, black_view) = Self::create_black_1x1_texture(&device, &queue, hdr_format);

        let hdr_targets = if hdr_enabled {
            Some(Self::build_hdr_targets(
                &device,
                &post_bgl,
                &post_sampler,
                &bright_buf,
                &blur_h_buf,
                &blur_v_buf,
                &tonemap_buf,
                &black_view,
                hdr_format,
                scene_size.0,
                scene_size.1,
                quality,
            ))
        } else {
            None
        };

        let initial_char = {
            #[cfg(not(target_os = "android"))]
            {
                match std::fs::read("assets/characters/player_soldier.glb") {
                    Ok(glb) => match character::load_character_glb(&glb, None) {
                        Ok(asset) => asset,
                        Err(e) => character::placeholder_character(&e),
                    },
                    Err(e) => character::placeholder_character(&format!(
                        "missing assets/characters/player_soldier.glb: {e}"
                    )),
                }
            }
            #[cfg(target_os = "android")]
            {
                character::placeholder_character("waiting for Android asset load")
            }
        };
        let character = CharacterRenderer::new(
            &device,
            &queue,
            &globals_bgl,
            &ibl.bgl,
            &shadows.scene_bgl,
            shadows.depth_format(),
            hdr_format,
            initial_char,
        );

        // Flush all initial queue.write_texture uploads (IBL, PBR, black_1x1, character)
        // so immediate set_quality/resize/asset replacement cannot destroy a texture
        // referenced by pending writes on the first Queue::submit.
        queue.submit(std::iter::empty());

        set_diag_ctx(&diag, "init:complete");

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            diag,
            surface: Some(surface),
            config: Some(config),
            depth_target: Some(depth_target),
            hdr_enabled,
            hdr_format,
            hdr_filterable,
            quality,
            scene_size,
            hdr_targets,
            black_tex,
            black_view,
            scene_pipeline,
            instanced_pipeline,
            rooftop_vb,
            rooftop_ib,
            rooftop_index_count,
            rooftop_inst_buf: None,
            rooftop_inst_cap: 0,
            visible_rooftop_instances: Vec::with_capacity(256),
            sky_pipeline,
            globals_buf,
            globals_bg,
            ibl,
            pbr,
            material_view: MaterialView::Final,
            shadows,
            character,
            post_bgl,
            post_sampler,
            bright_buf,
            blur_h_buf,
            blur_v_buf,
            tonemap_buf,
            bright_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            tonemap_pipeline,
            chunks: HashMap::new(),
            dyn_verts: Vec::with_capacity(2048),
            dyn_indices: Vec::with_capacity(3072),
            dyn_vertex_buf: None,
            dyn_index_buf: None,
            dyn_vertex_cap: 0,
            dyn_index_cap: 0,
            backend,
            last_draw_calls: 0,
            last_triangles: 0,
        })
    }

    fn create_black_1x1_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("doom-black-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let bpp = format.block_copy_size(None).unwrap_or(8);
        let zero_bytes = vec![0u8; bpp as usize];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zero_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpp),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_hdr_targets(
        device: &wgpu::Device,
        post_bgl: &wgpu::BindGroupLayout,
        post_sampler: &wgpu::Sampler,
        bright_buf: &wgpu::Buffer,
        blur_h_buf: &wgpu::Buffer,
        blur_v_buf: &wgpu::Buffer,
        tonemap_buf: &wgpu::Buffer,
        black_view: &wgpu::TextureView,
        hdr_format: wgpu::TextureFormat,
        scene_w: u32,
        scene_h: u32,
        quality: QualityPreset,
    ) -> HdrTargets {
        let div = quality.bloom_divisor();
        let bloom_w = (scene_w / div).max(1);
        let bloom_h = (scene_h / div).max(1);

        let (hdr_tex, hdr_view) = create_color_target(device, "doom-hdr-scene", scene_w, scene_h, hdr_format);
        let (bloom_a_tex, bloom_a_view) = create_color_target(device, "doom-bloom-a", bloom_w, bloom_h, hdr_format);
        let (bloom_b_tex, bloom_b_view) = create_color_target(device, "doom-bloom-b", bloom_w, bloom_h, hdr_format);

        let mk_bg = |label: &str, buf: &wgpu::Buffer, src: &wgpu::TextureView, bloom: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: post_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(post_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(bloom),
                    },
                ],
            })
        };

        let bright_bg = mk_bg("doom-bright-bg", bright_buf, &hdr_view, black_view);
        let blur_h_bg = mk_bg("doom-blur-h-bg", blur_h_buf, &bloom_a_view, black_view);
        let blur_v_bg = mk_bg("doom-blur-v-bg", blur_v_buf, &bloom_b_view, black_view);
        let tonemap_bloom_bg = mk_bg("doom-tonemap-bloom-bg", tonemap_buf, &hdr_view, &bloom_a_view);
        let tonemap_nobloom_bg = mk_bg("doom-tonemap-nobloom-bg", tonemap_buf, &hdr_view, black_view);

        HdrTargets {
            hdr_tex,
            hdr_view,
            bloom_a_tex,
            bloom_a_view,
            bloom_b_tex,
            bloom_b_view,
            scene_w,
            scene_h,
            bloom_w,
            bloom_h,
            bright_bg,
            blur_h_bg,
            blur_v_bg,
            tonemap_bloom_bg,
            tonemap_nobloom_bg,
        }
    }

    fn rebuild_size_targets(&mut self, swap_width: u32, swap_height: u32) {
        // Flush any pending queue writes before destroying old targets, and drop old targets
        // before allocating new buffers (prevents peak VRAM doubling across preset switches).
        self.queue.submit(std::iter::empty());
        self.hdr_targets = None;
        self.depth_target = None;
        self.device.poll(wgpu::Maintain::Poll);

        let scene_size = if self.hdr_enabled {
            scene_dimensions_for_scale(swap_width, swap_height, self.quality.render_scale())
        } else {
            (swap_width.max(1), swap_height.max(1))
        };
        self.scene_size = scene_size;

        set_diag_ctx(
            &self.diag,
            format!(
                "targets:depth({}x{},q={})",
                scene_size.0,
                scene_size.1,
                self.quality.short_name()
            ),
        );
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let depth = create_depth_target(&self.device, scene_size.0, scene_size.1);
        let depth_val_err = pollster::block_on(self.device.pop_error_scope());
        let depth_oom_err = pollster::block_on(self.device.pop_error_scope());
        if let Some(err) = depth_val_err.or(depth_oom_err) {
            record_diag_err(
                &self.diag,
                format!("depth target allocation failed ({}x{}): {err}", scene_size.0, scene_size.1),
            );
            drop(depth);
            self.depth_target = None;
            return;
        }
        self.depth_target = Some(depth);

        if self.hdr_enabled {
            let div = self.quality.bloom_divisor();
            let bw = (scene_size.0 / div).max(1);
            let bh = (scene_size.1 / div).max(1);
            set_diag_ctx(
                &self.diag,
                format!(
                    "targets:hdr({}x{},bloom={}x{},fmt={:?},q={})",
                    scene_size.0,
                    scene_size.1,
                    bw,
                    bh,
                    self.hdr_format,
                    self.quality.short_name()
                ),
            );
            self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let ht = Self::build_hdr_targets(
                &self.device,
                &self.post_bgl,
                &self.post_sampler,
                &self.bright_buf,
                &self.blur_h_buf,
                &self.blur_v_buf,
                &self.tonemap_buf,
                &self.black_view,
                self.hdr_format,
                scene_size.0,
                scene_size.1,
                self.quality,
            );
            let hdr_val_err = pollster::block_on(self.device.pop_error_scope());
            let hdr_oom_err = pollster::block_on(self.device.pop_error_scope());
            if let Some(err) = hdr_val_err.or(hdr_oom_err) {
                record_diag_err(
                    &self.diag,
                    format!(
                        "HDR target allocation failed ({}x{}, bloom={}x{}): {err}",
                        scene_size.0, scene_size.1, bw, bh
                    ),
                );
                drop(ht);
                self.hdr_targets = None;
                return;
            }
            self.hdr_targets = Some(ht);
        }
        set_diag_ctx(&self.diag, format!("targets:ready(q={})", self.quality.short_name()));
    }

    pub fn debug_context(&self) -> String {
        let active = self
            .diag
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_context
            .clone();
        format!(
            "ctx={active} backend={} q={} scene={}x{} hdr={} shadows={}(c={},res={}) char={} pbr={}",
            self.backend_name(),
            self.quality.short_name(),
            self.scene_size.0,
            self.scene_size.1,
            self.hdr_status_name(),
            self.shadows.status_name(),
            self.shadows.spec.count,
            self.shadows.spec.resolution,
            self.character.status_name(),
            self.pbr_status_name(),
        )
    }

    pub fn first_gpu_error(&self) -> Option<String> {
        self.diag
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .first_error
            .clone()
    }

    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Gl => "GLES",
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Dx12 => "DX12",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Empty => "Empty",
        }
    }

    pub fn hdr_status_name(&self) -> &'static str {
        if !self.hdr_enabled {
            "OFF"
        } else if self.hdr_filterable {
            "F16"
        } else {
            "F16-NF"
        }
    }

    pub fn quality(&self) -> QualityPreset {
        self.quality
    }

    pub fn last_draw_calls(&self) -> u32 {
        self.last_draw_calls
    }

    pub fn last_triangles(&self) -> u32 {
        self.last_triangles
    }

    pub fn material_view(&self) -> MaterialView {
        self.material_view
    }

    pub fn set_material_view(&mut self, view: MaterialView) {
        self.material_view = view;
    }

    pub fn using_astc(&self) -> bool {
        self.pbr.using_astc
    }

    pub fn pbr_status_name(&self) -> &'static str {
        if self.pbr.missing_count > 0 {
            "CHK"
        } else if self.pbr.using_astc {
            "ASTC"
        } else {
            "RGBA"
        }
    }

    pub fn set_pbr_source(&mut self, mat: usize, slot: usize, source: RawTextureSource) {
        self.pbr.set_source(mat, slot, source);
    }

    pub fn rebuild_pbr_textures(&mut self) {
        set_diag_ctx(&self.diag, format!("pbr:rebuild(mip={})", self.quality.pbr_start_mip()));
        self.pbr
            .rebuild(&self.device, &self.queue, self.quality.pbr_start_mip());
    }

    pub fn shadow_mode(&self) -> ShadowMode {
        self.shadows.mode
    }

    pub fn set_shadow_mode(&mut self, mode: ShadowMode) {
        self.shadows.mode = mode;
    }

    pub fn shadow_status_name(&self) -> &'static str {
        self.shadows.status_name()
    }

    pub fn load_character_bytes(&mut self, glb_bytes: &[u8], tex_png: Option<&[u8]>) -> Result<(), String> {
        set_diag_ctx(&self.diag, "character:load_glb");
        match character::load_character_glb(glb_bytes, tex_png) {
            Ok(asset) => {
                self.character.set_asset(&self.device, &self.queue, asset);
                Ok(())
            }
            Err(e) => {
                self.character
                    .set_asset(&self.device, &self.queue, character::placeholder_character(&e));
                Err(e)
            }
        }
    }

    pub fn set_character_placeholder(&mut self, reason: &str) {
        self.character
            .set_asset(&self.device, &self.queue, character::placeholder_character(reason));
    }

    pub fn character_status_name(&self) -> &'static str {
        self.character.status_name()
    }

    pub fn set_quality(&mut self, preset: QualityPreset) {
        if self.quality != preset {
            let old = self.quality;
            let old_mip = old.pbr_start_mip();
            set_diag_ctx(
                &self.diag,
                format!("set_quality:{}->{}", old.short_name(), preset.short_name()),
            );
            self.quality = preset;
            if preset.pbr_start_mip() != old_mip {
                set_diag_ctx(
                    &self.diag,
                    format!("set_quality:pbr(mip={})", preset.pbr_start_mip()),
                );
                self.pbr
                    .rebuild(&self.device, &self.queue, preset.pbr_start_mip());
            }
            let spec = preset.spec();
            set_diag_ctx(
                &self.diag,
                format!(
                    "set_quality:shadows({}x{}x{})",
                    spec.shadow_cascades, spec.shadow_resolution, spec.shadow_resolution
                ),
            );
            self.shadows.set_quality(&self.device, preset);
            if let Some(c) = &self.config {
                let (w, h) = (c.width, c.height);
                self.rebuild_size_targets(w, h);
            }
            self.device.poll(wgpu::Maintain::Poll);
        }
    }

    /// Re-attach a new Android surface after background/resume without destroying cached chunk meshes.
    ///
    /// # Safety
    /// Caller guarantees the raw window handle outlives the surface until the next `detach_surface`.
    pub unsafe fn reattach_unsafe_surface(
        &mut self,
        target: wgpu::SurfaceTargetUnsafe,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.detach_surface();
        let surface = self
            .instance
            .create_surface_unsafe(target)
            .map_err(|e| format!("reattach create_surface_unsafe: {e}"))?;
        let caps = surface.get_capabilities(&self.adapter);
        let format = self
            .config
            .as_ref()
            .map(|c| c.format)
            .filter(|f| caps.formats.contains(f))
            .or_else(|| caps.formats.iter().copied().find(|f| f.is_srgb()))
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "reattached surface has no compatible format".to_string())?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&self.device, &config);
        self.config = Some(config);
        self.surface = Some(surface);
        self.rebuild_size_targets(width.max(1), height.max(1));
        Ok(())
    }

    pub fn detach_surface(&mut self) {
        self.hdr_targets = None;
        self.depth_target = None;
        self.surface = None;
        self.device.poll(wgpu::Maintain::Poll);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let (Some(surface), Some(config)) = (&self.surface, &mut self.config) {
            config.width = width;
            config.height = height;
            surface.configure(&self.device, config);
        }
        self.rebuild_size_targets(width, height);
    }

    pub fn clear_chunk_cache(&mut self) {
        self.chunks.clear();
    }

    fn sync_chunks(&mut self, game: &Game) {
        // Free GPU vertex/index buffers for chunks unloaded from World.
        self.chunks.retain(|k, _| game.world.chunks.contains_key(k));

        // Upload at most MAX_CHUNK_UPLOADS_PER_FRAME nearest new chunks per frame to avoid stutter.
        const MAX_CHUNK_UPLOADS_PER_FRAME: usize = 2;
        let pcx = (game.player.x.floor() as i32).div_euclid(crate::world::CHUNK_SIZE);
        let pcy = (game.player.y.floor() as i32).div_euclid(crate::world::CHUNK_SIZE);
        let mut pending: Vec<(i32, (i32, i32))> = game
            .world
            .chunks
            .keys()
            .copied()
            .filter(|k| !self.chunks.contains_key(k))
            .map(|(cx, cy)| {
                let dx = cx - pcx;
                let dy = cy - pcy;
                (dx * dx + dy * dy, (cx, cy))
            })
            .collect();
        pending.sort_by_key(|(d2, _)| *d2);

        for (_, (cx, cy)) in pending.into_iter().take(MAX_CHUNK_UPLOADS_PER_FRAME) {
            let (verts, indices, instances) = build_chunk_mesh_lod(&game.world, cx, cy, 0);
            if indices.is_empty() {
                continue;
            }
            let (v1, i1, _) = build_chunk_mesh_lod(&game.world, cx, cy, 1);
            let vertex_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("doom-chunk-vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("doom-chunk-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let lod1_vertex_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("doom-chunk-lod1-vb"),
                contents: bytemuck::cast_slice(&v1),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let lod1_index_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("doom-chunk-lod1-ib"),
                contents: bytemuck::cast_slice(&i1),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.chunks.insert(
                (cx, cy),
                GpuChunk {
                    vertex_buf,
                    index_buf,
                    index_count: indices.len() as u32,
                    lod1_vertex_buf,
                    lod1_index_buf,
                    lod1_index_count: i1.len() as u32,
                    instances,
                    last_lod: 0,
                },
            );
        }
    }

    fn sync_dynamic(&mut self, game: &Game, cull: Option<&CullContext>) {
        build_dynamic_mesh_culled(game, cull, &mut self.dyn_verts, &mut self.dyn_indices);
        if self.dyn_indices.is_empty() {
            return;
        }
        let v_bytes = bytemuck::cast_slice(&self.dyn_verts);
        if self.dyn_verts.len() > self.dyn_vertex_cap || self.dyn_vertex_buf.is_none() {
            let cap = (self.dyn_verts.len().next_power_of_two()).max(1024);
            self.dyn_vertex_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("doom-dyn-vb"),
                size: (cap * std::mem::size_of::<Vertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.dyn_vertex_cap = cap;
        }
        let i_bytes = bytemuck::cast_slice(&self.dyn_indices);
        if self.dyn_indices.len() > self.dyn_index_cap || self.dyn_index_buf.is_none() {
            let cap = (self.dyn_indices.len().next_power_of_two()).max(1536);
            self.dyn_index_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("doom-dyn-ib"),
                size: (cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.dyn_index_cap = cap;
        }
        if let Some(vb) = &self.dyn_vertex_buf {
            self.queue.write_buffer(vb, 0, v_bytes);
        }
        if let Some(ib) = &self.dyn_index_buf {
            self.queue.write_buffer(ib, 0, i_bytes);
        }
    }

    pub fn render_frame(&mut self, game: &Game) -> Result<(), String> {
        let (width, height, output_is_srgb) = match self.config.as_ref() {
            Some(c) => (c.width, c.height, if c.format.is_srgb() { 1.0 } else { 0.0 }),
            None => return Ok(()),
        };
        if self.surface.is_none() || self.depth_target.is_none() || width == 0 || height == 0 {
            return Ok(());
        }

        set_diag_ctx(&self.diag, format!("render:sync_meshes(q={})", self.quality.short_name()));
        self.sync_chunks(game);

        let spec = self.quality.spec();
        let (scene_w, scene_h) = self.scene_size;

        let (eye, fwd, cam_x, cam_z) = if game.screen_mode == ScreenMode::Title {
            let sway_yaw = game.player.angle + (game.time * 0.28).sin() * 0.34;
            let mut title_state = crate::camera::CameraState::default();
            crate::camera::update_third_person_camera(
                &mut title_state,
                game.camera_config,
                &game.world,
                game.player.x,
                game.player.y,
                0.0,
                sway_yaw,
                -0.08 + (game.time * 0.35).sin() * 0.03,
                0.016,
            );
            (
                Vec3::new(title_state.eye[0], title_state.eye[1], title_state.eye[2]),
                Vec3::new(title_state.fwd[0], title_state.fwd[1], title_state.fwd[2]),
                title_state.eye[0],
                title_state.eye[2],
            )
        } else {
            let cs = &game.camera_state;
            (
                Vec3::new(cs.eye[0], cs.eye[1], cs.eye[2]),
                Vec3::new(cs.fwd[0], cs.fwd[1], cs.fwd[2]),
                cs.eye[0],
                cs.eye[2],
            )
        };

        let view = Mat4::look_to_rh(eye, fwd, Vec3::new(0.0, 1.0, 0.0));
        let aspect = (width as f32) / (height as f32);
        let proj = Mat4::perspective_rh_zo(68.0_f32.to_radians(), aspect, 0.12, spec.draw_distance);
        let vp = proj.mul(view);
        let inv_vp = vp.inverse();
        let cam_frustum = Frustum::from_vp(vp);

        let biome = game.world.biome_at(cam_x, cam_z);
        let fog_lin = srgb_u32_to_linear(biome.fog_color());
        let sun_dir = biome_sun_dir(biome);
        let sun_col = biome_sun_color(biome);

        // Dynamic HDR muzzle flash point light positioned near the player character's weapon
        let muzzle_intensity = if spec.max_dynamic_lights > 0 && game.screen_mode == ScreenMode::Playing {
            game.player.muzzle_flash * 1.8
        } else {
            0.0
        };
        let muzzle_col = match game.player.weapon {
            WeaponKind::Plasma => [0.25, 1.2, 2.2, 1.0],
            _ => [2.2, 1.05, 0.32, 1.0],
        };
        let p_yaw = game.player.angle;
        let muzzle_x = game.player.x + p_yaw.cos() * 0.62;
        let muzzle_y = 0.62 + game.player.jump_z * 0.42;
        let muzzle_z = game.player.y + p_yaw.sin() * 0.62;

        // Night factor matches src/renderer.rs time-of-day cycle (0 = day, 1 = night).
        let tod = (game.time * 0.025).sin() * 0.5 + 0.5;
        let night_factor = 1.0 - tod;

        let globals = GlobalsUniform {
            view_proj: vp.0,
            inv_view_proj: inv_vp.0,
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
            sun_color: [sun_col[0], sun_col[1], sun_col[2], 1.0],
            fog_color: [fog_lin[0], fog_lin[1], fog_lin[2], 1.0],
            fog_params: [spec.fog_start, spec.fog_end, self.material_view as u8 as f32, night_factor],
            muzzle_light: [muzzle_x, muzzle_y, muzzle_z, muzzle_intensity],
            muzzle_color: muzzle_col,
        };
        set_diag_ctx(&self.diag, "render:write_globals");
        self.queue
            .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

        // Update chunk LOD states with hysteresis and gather frustum-visible rooftop HVAC instances.
        let cull_dist_pre = spec.draw_distance + 8.0;
        self.visible_rooftop_instances.clear();
        for (&(cx, cy), chunk) in &mut self.chunks {
            let d = chunk_dist_to_cam(cx, cy, cam_x, cam_z);
            chunk.last_lod = select_lod_with_hysteresis(
                chunk.last_lod,
                d,
                BUILDING_LOD_DIST,
                BUILDING_LOD_HYSTERESIS,
            );
            if chunk.last_lod == 0 && !chunk.instances.is_empty() && d <= cull_dist_pre {
                let (cmin, cmax) = chunk_aabb(cx, cy);
                if cam_frustum.intersects_aabb(cmin, cmax) {
                    for inst in &chunk.instances {
                        let p = [inst.pos_scale[0], inst.pos_scale[1] + 0.12, inst.pos_scale[2]];
                        if cam_frustum.intersects_sphere(p, 0.55 * inst.pos_scale[3]) {
                            self.visible_rooftop_instances.push(*inst);
                        }
                    }
                }
            }
        }
        let rooftop_inst_count = self.visible_rooftop_instances.len() as u32;
        if rooftop_inst_count > 0 {
            let need = self.visible_rooftop_instances.len();
            if need > self.rooftop_inst_cap || self.rooftop_inst_buf.is_none() {
                let cap = need.next_power_of_two().max(64);
                self.rooftop_inst_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("doom-rooftop-inst-buf"),
                    size: (cap * std::mem::size_of::<BuildingInstance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.rooftop_inst_cap = cap;
            }
            if let Some(ibuf) = &self.rooftop_inst_buf {
                self.queue.write_buffer(ibuf, 0, bytemuck::cast_slice(&self.visible_rooftop_instances));
            }
        }

        set_diag_ctx(&self.diag, "render:acquire_surface_texture");
        let surface = match self.surface.as_ref() {
            Some(s) => s,
            None => return Ok(()),
        };
        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                if let Some(c) = &self.config {
                    surface.configure(&self.device, c);
                }
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(wgpu::SurfaceError::OutOfMemory) => {
                let msg = "Surface get_current_texture OutOfMemory".to_string();
                record_diag_err(&self.diag, msg.clone());
                return Err(format!("{msg} | {}", self.debug_context()));
            }
            Err(e) => {
                let msg = format!("Surface get_current_texture error: {e}");
                record_diag_err(&self.diag, msg.clone());
                return Ok(());
            }
        };

        // Wrap frame encoding & submission in wgpu error scopes AND catch_unwind so any error
        // reports the exact failing pass/resource and never leaks an acquired SurfaceTexture.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let diag = Arc::clone(&self.diag);
        let encode_res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            set_diag_ctx(&diag, "render:create_swap_view");
            let swap_view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("doom-hdr-encoder"),
                });

            set_diag_ctx(
                &diag,
                format!(
                    "render:shadows_prepare(c={},res={})",
                    self.shadows.spec.count, self.shadows.spec.resolution
                ),
            );
            let render_shadows = self.shadows.prepare(
                &self.queue,
                eye,
                fwd,
                68.0_f32.to_radians(),
                aspect,
                0.12,
                sun_dir,
                self.material_view == MaterialView::Final,
            );

            set_diag_ctx(&diag, "render:character_prepare");
            let render_char = self.character.prepare_animated(
                &self.queue,
                game.time,
                game.player.x,
                game.player.jump_z * 0.42,
                game.player.jump_vz,
                game.player.y,
                game.camera_state.char_yaw,
            );

            let outer_shadow_frustum = if render_shadows && self.shadows.spec.count > 0 {
                Some(Frustum::from_vp(self.shadows.cascade_vp(self.shadows.spec.count - 1)))
            } else {
                None
            };
            let cull_ctx = CullContext {
                cam_frustum,
                shadow_frustum: outer_shadow_frustum,
                max_dist: spec.draw_distance,
            };
            set_diag_ctx(&diag, "render:sync_dynamic");
            self.sync_dynamic(game, Some(&cull_ctx));

            let ibl_bg = &self.ibl.biome_groups[biome_index(biome)];
            let depth_view = match self.depth_target.as_ref() {
                Some(dt) => &dt.view,
                None => return Err("depth_target missing during render_frame".to_string()),
            };
            let cull_dist = spec.draw_distance + 8.0;
            let mut draw_calls: u32 = 0;
            let mut triangles: u32 = 0;

            // 0. Cascaded directional sun/moon shadow depth passes (culled by light frustum so
            //    off-screen casters whose shadows are still visible are NEVER culled).
            if render_shadows {
                if let Some(shadow_pipe) = self.shadows.pipeline() {
                    let sres = self.shadows.spec.resolution;
                    for ci in 0..self.shadows.spec.count {
                        let shadow_frustum = Frustum::from_vp(self.shadows.cascade_vp(ci));
                        set_diag_ctx(&diag, format!("render:shadow-cascade-{ci}({sres}x{sres}):begin"));
                        let (layer_view, vp_bg) = self.shadows.cascade_pass_info(ci);
                        let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("doom-shadow-cascade-pass"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: layer_view,
                                depth_ops: Some(wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(1.0),
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: None,
                            }),
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                        spass.set_pipeline(shadow_pipe);
                        spass.set_bind_group(0, vp_bg, &[]);

                        set_diag_ctx(&diag, format!("render:shadow-cascade-{ci}({sres}x{sres}):chunks"));
                        for (&(cx, cy), chunk) in &self.chunks {
                            if !chunk_within_draw_distance(cx, cy, cam_x, cam_z, cull_dist) {
                                continue;
                            }
                            let (cmin, cmax) = chunk_aabb(cx, cy);
                            if !shadow_frustum.intersects_aabb(cmin, cmax) {
                                continue;
                            }
                            if chunk.last_lod == 0 {
                                spass.set_vertex_buffer(0, chunk.vertex_buf.slice(..));
                                spass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                                spass.draw_indexed(0..chunk.index_count, 0, 0..1);
                                triangles += chunk.index_count / 3;
                            } else {
                                spass.set_vertex_buffer(0, chunk.lod1_vertex_buf.slice(..));
                                spass.set_index_buffer(chunk.lod1_index_buf.slice(..), wgpu::IndexFormat::Uint32);
                                spass.draw_indexed(0..chunk.lod1_index_count, 0, 0..1);
                                triangles += chunk.lod1_index_count / 3;
                            }
                            draw_calls += 1;
                        }
                        if !self.dyn_indices.is_empty() {
                            if let (Some(vb), Some(ib)) = (&self.dyn_vertex_buf, &self.dyn_index_buf) {
                                set_diag_ctx(&diag, format!("render:shadow-cascade-{ci}({sres}x{sres}):dyn"));
                                spass.set_vertex_buffer(0, vb.slice(..));
                                spass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                                spass.draw_indexed(0..self.dyn_indices.len() as u32, 0, 0..1);
                                draw_calls += 1;
                                triangles += self.dyn_indices.len() as u32 / 3;
                            }
                        }
                        if render_char {
                            set_diag_ctx(&diag, format!("render:shadow-cascade-{ci}({sres}x{sres}):char"));
                            draw_calls += self.character.draw_shadow(&mut spass, vp_bg);
                            triangles += self.character.triangle_count();
                        }
                    }
                }
            }

            // 1. Render Skybox + 3D World into scaled HDR target (or directly to swapchain fallback)
            let scene_target = if let Some(ht) = &self.hdr_targets {
                &ht.hdr_view
            } else {
                &swap_view
            };

            {
                set_diag_ctx(
                    &diag,
                    format!("render:hdr-scene({scene_w}x{scene_h},hdr={}):begin", self.hdr_targets.is_some()),
                );
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("doom-hdr-scene-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: scene_target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: fog_lin[0] as f64,
                                g: fog_lin[1] as f64,
                                b: fog_lin[2] as f64,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });

                // Skybox pass (fullscreen triangle at z = 1.0, depth write OFF)
                set_diag_ctx(&diag, format!("render:hdr-scene({scene_w}x{scene_h}):sky"));
                rpass.set_pipeline(&self.sky_pipeline);
                rpass.set_bind_group(0, &self.globals_bg, &[]);
                rpass.set_bind_group(1, ibl_bg, &[]);
                rpass.set_bind_group(2, &self.pbr.bind_group, &[]);
                rpass.set_bind_group(3, &self.shadows.scene_bg, &[]);
                rpass.draw(0..3, 0..1);
                draw_calls += 1;
                triangles += 1;

                // Real 3D scene pass (camera frustum culled, distance culled by preset, hysteresis LOD)
                set_diag_ctx(&diag, format!("render:hdr-scene({scene_w}x{scene_h}):chunks"));
                rpass.set_pipeline(&self.scene_pipeline);
                rpass.set_bind_group(0, &self.globals_bg, &[]);
                rpass.set_bind_group(1, ibl_bg, &[]);
                rpass.set_bind_group(2, &self.pbr.bind_group, &[]);
                rpass.set_bind_group(3, &self.shadows.scene_bg, &[]);

                for (&(cx, cy), chunk) in &self.chunks {
                    if !chunk_within_draw_distance(cx, cy, cam_x, cam_z, cull_dist) {
                        continue;
                    }
                    let (cmin, cmax) = chunk_aabb(cx, cy);
                    if !cam_frustum.intersects_aabb(cmin, cmax) {
                        continue;
                    }
                    if chunk.last_lod == 0 {
                        rpass.set_vertex_buffer(0, chunk.vertex_buf.slice(..));
                        rpass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..chunk.index_count, 0, 0..1);
                        triangles += chunk.index_count / 3;
                    } else {
                        rpass.set_vertex_buffer(0, chunk.lod1_vertex_buf.slice(..));
                        rpass.set_index_buffer(chunk.lod1_index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..chunk.lod1_index_count, 0, 0..1);
                        triangles += chunk.lod1_index_count / 3;
                    }
                    draw_calls += 1;
                }

                // Single hardware-instanced draw call reusing one rooftop HVAC mesh across all near buildings.
                if rooftop_inst_count > 0 {
                    if let Some(ibuf) = &self.rooftop_inst_buf {
                        set_diag_ctx(&diag, format!("render:hdr-scene({scene_w}x{scene_h}):rooftop-inst"));
                        rpass.set_pipeline(&self.instanced_pipeline);
                        rpass.set_bind_group(0, &self.globals_bg, &[]);
                        rpass.set_bind_group(1, ibl_bg, &[]);
                        rpass.set_bind_group(2, &self.pbr.bind_group, &[]);
                        rpass.set_bind_group(3, &self.shadows.scene_bg, &[]);
                        rpass.set_vertex_buffer(0, self.rooftop_vb.slice(..));
                        rpass.set_vertex_buffer(1, ibuf.slice(..));
                        rpass.set_index_buffer(self.rooftop_ib.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..self.rooftop_index_count, 0, 0..rooftop_inst_count);
                        draw_calls += 1;
                        triangles += (self.rooftop_index_count / 3) * rooftop_inst_count;
                        rpass.set_pipeline(&self.scene_pipeline);
                    }
                }

                if !self.dyn_indices.is_empty() {
                    if let (Some(vb), Some(ib)) = (&self.dyn_vertex_buf, &self.dyn_index_buf) {
                        set_diag_ctx(&diag, format!("render:hdr-scene({scene_w}x{scene_h}):dyn"));
                        rpass.set_vertex_buffer(0, vb.slice(..));
                        rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..self.dyn_indices.len() as u32, 0, 0..1);
                        draw_calls += 1;
                        triangles += self.dyn_indices.len() as u32 / 3;
                    }
                }

                if render_char && !game.camera_state.should_hide_body() {
                    set_diag_ctx(&diag, format!("render:hdr-scene({scene_w}x{scene_h}):character"));
                    draw_calls += self.character.draw_scene(
                        &mut rpass,
                        &self.globals_bg,
                        ibl_bg,
                        &self.shadows.scene_bg,
                    );
                    triangles += self.character.triangle_count();
                }

                self.last_draw_calls = draw_calls;
                self.last_triangles = triangles;
            }

            // 2. Bloom (Medium/High) + Exposure + ACES Tone Mapping -> native-res Swapchain
            //    (bilinearly upscales the scaled HDR scene; Android HUD overlays at native resolution)
            if let Some(ht) = &self.hdr_targets {
                let exposure = biome_exposure(biome);
                let use_bloom = spec.bloom_enabled;
                let bloom_strength = spec.bloom_strength;
                let scene_texel = [1.0 / ht.scene_w.max(scene_w).max(1) as f32, 1.0 / ht.scene_h.max(scene_h).max(1) as f32];

                if use_bloom {
                    let bright_u = PostParamsUniform {
                        texel_size: scene_texel,
                        exposure,
                        bloom_strength,
                        threshold: 1.05,
                        knee: 0.45,
                        output_is_srgb,
                        _pad: 0.0,
                    };
                    self.queue
                        .write_buffer(&self.bright_buf, 0, bytemuck::bytes_of(&bright_u));

                    let blur_u = PostParamsUniform {
                        texel_size: [1.0 / ht.bloom_w as f32, 1.0 / ht.bloom_h as f32],
                        exposure,
                        bloom_strength,
                        threshold: 1.05,
                        knee: 0.45,
                        output_is_srgb,
                        _pad: 0.0,
                    };
                    self.queue
                        .write_buffer(&self.blur_h_buf, 0, bytemuck::bytes_of(&blur_u));
                    self.queue
                        .write_buffer(&self.blur_v_buf, 0, bytemuck::bytes_of(&blur_u));

                    // Bright extract -> bloom_a
                    {
                        set_diag_ctx(&diag, format!("render:bloom-bright({}x{})", ht.bloom_w, ht.bloom_h));
                        let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("doom-bloom-bright-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &ht.bloom_a_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.bright_pipeline);
                        p.set_bind_group(0, &ht.bright_bg, &[]);
                        p.draw(0..3, 0..1);
                        self.last_draw_calls += 1;
                    }

                    // Blur H: bloom_a -> bloom_b
                    {
                        set_diag_ctx(&diag, format!("render:bloom-blur-h({}x{})", ht.bloom_w, ht.bloom_h));
                        let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("doom-bloom-blur-h-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &ht.bloom_b_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.blur_h_pipeline);
                        p.set_bind_group(0, &ht.blur_h_bg, &[]);
                        p.draw(0..3, 0..1);
                        self.last_draw_calls += 1;
                    }

                    // Blur V: bloom_b -> bloom_a
                    {
                        set_diag_ctx(&diag, format!("render:bloom-blur-v({}x{})", ht.bloom_w, ht.bloom_h));
                        let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("doom-bloom-blur-v-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &ht.bloom_a_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.blur_v_pipeline);
                        p.set_bind_group(0, &ht.blur_v_bg, &[]);
                        p.draw(0..3, 0..1);
                        self.last_draw_calls += 1;
                    }
                }

                let tm_u = PostParamsUniform {
                    texel_size: scene_texel,
                    exposure,
                    bloom_strength,
                    threshold: 1.05,
                    knee: 0.45,
                    output_is_srgb,
                    _pad: 0.0,
                };
                self.queue
                    .write_buffer(&self.tonemap_buf, 0, bytemuck::bytes_of(&tm_u));

                // Composite bloom + ACES filmic tone map -> native-resolution swapchain (HUD drawn AFTER this!)
                set_diag_ctx(&diag, format!("render:aces-tonemap({width}x{height},bloom={use_bloom})"));
                let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("doom-aces-tonemap-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &swap_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                p.set_pipeline(&self.tonemap_pipeline);
                p.set_bind_group(
                    0,
                    if use_bloom {
                        &ht.tonemap_bloom_bg
                    } else {
                        &ht.tonemap_nobloom_bg
                    },
                    &[],
                );
                p.draw(0..3, 0..1);
                self.last_draw_calls += 1;
            }

            set_diag_ctx(&diag, "render:encoder-finish");
            let cmd_buf = encoder.finish();
            set_diag_ctx(&diag, "render:queue-submit");
            self.queue.submit(std::iter::once(cmd_buf));
            Ok(())
        }));

        let val_err = pollster::block_on(self.device.pop_error_scope());
        let oom_err = pollster::block_on(self.device.pop_error_scope());

        if let Some(err) = val_err.or(oom_err) {
            let msg = format!("wgpu frame error: {err}");
            record_diag_err(&self.diag, msg.clone());
            // Drop frame explicitly rather than presenting potentially invalid commands
            drop(frame);
            return Err(format!("{msg} | {}", self.debug_context()));
        }

        match encode_res {
            Ok(Ok(())) => {
                set_diag_ctx(&self.diag, "render:frame-present");
                frame.present();
                Ok(())
            }
            Ok(Err(msg)) => {
                record_diag_err(&self.diag, msg.clone());
                drop(frame);
                Err(format!("{msg} | {}", self.debug_context()))
            }
            Err(payload) => {
                let panic_msg = format_panic_payload(payload);
                record_diag_err(&self.diag, format!("panic inside render_frame: {panic_msg}"));
                drop(frame);
                Err(format!("panic inside render_frame: {panic_msg} | {}", self.debug_context()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_specs_are_consistent_and_ordered() {
        let low = QualityPreset::Low.spec();
        let med = QualityPreset::Medium.spec();
        let high = QualityPreset::High.spec();

        // Default must be Medium
        assert_eq!(QualityPreset::DEFAULT, QualityPreset::Medium);

        // Render scale strictly increases
        assert!(low.render_scale < med.render_scale && med.render_scale < high.render_scale);
        assert!(low.render_scale > 0.0 && high.render_scale <= 1.0);

        // Shadow cascades and resolution strictly increase
        assert!(low.shadow_cascades < med.shadow_cascades && med.shadow_cascades < high.shadow_cascades);
        assert!(low.shadow_resolution < med.shadow_resolution && med.shadow_resolution < high.shadow_resolution);
        assert_eq!((low.shadow_cascades, low.shadow_resolution), (1, 512));
        assert_eq!((med.shadow_cascades, med.shadow_resolution), (2, 1024));
        assert_eq!((high.shadow_cascades, high.shadow_resolution), (3, 2048));

        // Texture mip: Low skips mip 0 (256x256), Med/High upload mip 0 (512x512)
        assert_eq!(low.pbr_start_mip, 1);
        assert_eq!(med.pbr_start_mip, 0);
        assert_eq!(high.pbr_start_mip, 0);

        // Bloom off on Low, increasing on Med/High
        assert!(!low.bloom_enabled && low.bloom_strength == 0.0);
        assert!(med.bloom_enabled && high.bloom_enabled);
        assert!(med.bloom_strength < high.bloom_strength);
        assert!(med.bloom_divisor >= high.bloom_divisor);

        // Draw distance and fog strictly expand with valid start < end < draw_distance
        assert!(low.draw_distance < med.draw_distance && med.draw_distance < high.draw_distance);
        assert!(low.fog_start < med.fog_start && med.fog_start < high.fog_start);
        assert!(low.fog_end < med.fog_end && med.fog_end < high.fog_end);
        for spec in [low, med, high] {
            assert!(spec.fog_start > 0.0 && spec.fog_start < spec.fog_end);
            assert!(spec.fog_end < spec.draw_distance);
        }

        // Dynamic light budget strictly increases
        assert!(low.max_dynamic_lights < med.max_dynamic_lights && med.max_dynamic_lights < high.max_dynamic_lights);
    }

    #[test]
    fn parse_saved_handles_valid_and_corrupt_values() {
        assert_eq!(QualityPreset::parse_saved("low"), QualityPreset::Low);
        assert_eq!(QualityPreset::parse_saved(" LOW "), QualityPreset::Low);
        assert_eq!(QualityPreset::parse_saved("0"), QualityPreset::Low);

        assert_eq!(QualityPreset::parse_saved("medium"), QualityPreset::Medium);
        assert_eq!(QualityPreset::parse_saved("Med"), QualityPreset::Medium);
        assert_eq!(QualityPreset::parse_saved("1"), QualityPreset::Medium);

        assert_eq!(QualityPreset::parse_saved("high"), QualityPreset::High);
        assert_eq!(QualityPreset::parse_saved("  HIGH\n"), QualityPreset::High);
        assert_eq!(QualityPreset::parse_saved("2"), QualityPreset::High);

        // Corrupt, empty, out-of-range, or unexpected saved strings fall back safely to Medium
        for corrupt in ["", "   ", "-1", "3", "999", "ultra", "null", "true", "\0\x01", "NaN", "low;drop"] {
            assert_eq!(
                QualityPreset::parse_saved(corrupt),
                QualityPreset::Medium,
                "corrupt input {corrupt:?} should fall back to Medium"
            );
        }

        // Round-trip saved strings
        for preset in [QualityPreset::Low, QualityPreset::Medium, QualityPreset::High] {
            assert_eq!(QualityPreset::parse_saved(preset.as_saved_str()), preset);
        }
    }

    #[test]
    fn parse_fps_cap_handles_valid_and_corrupt_values() {
        assert!(parse_fps_cap("30"));
        assert!(parse_fps_cap("true"));
        assert!(parse_fps_cap(" 1 "));
        assert!(!parse_fps_cap("60"));
        assert!(!parse_fps_cap("false"));
        assert!(!parse_fps_cap("0"));
        assert!(!parse_fps_cap(""));
        assert!(!parse_fps_cap("garbage"));
        assert!(!parse_fps_cap("120"));
    }

    #[test]
    fn scene_dimensions_scale_and_clamp_safely() {
        assert_eq!(scene_dimensions_for_scale(2400, 1080, 0.65), (1560, 702));
        assert_eq!(scene_dimensions_for_scale(2400, 1080, 0.85), (2040, 918));
        assert_eq!(scene_dimensions_for_scale(2400, 1080, 1.00), (2400, 1080));
        assert_eq!(scene_dimensions_for_scale(0, 0, 0.65), (1, 1));
        assert_eq!(scene_dimensions_for_scale(100, 100, 0.0), (25, 25));
        assert_eq!(scene_dimensions_for_scale(100, 100, 2.0), (100, 100));
    }

    #[test]
    fn chunk_culling_respects_draw_distance() {
        assert!(chunk_within_draw_distance(0, 0, 8.0, 8.0, 38.0));
        assert!(chunk_within_draw_distance(2, 0, 8.0, 8.0, 38.0));
        assert!(!chunk_within_draw_distance(5, 0, 8.0, 8.0, 38.0));
        assert!(chunk_within_draw_distance(5, 0, 8.0, 8.0, 76.0));
    }

    #[test]
    fn diagnostics_keeps_first_error_and_ignores_secondary() {
        let mut d = GpuDiagnostics::new("render:shadow-cascade-2(2048x2048):char");
        d.record_error("OOM allocating shadow map".to_string());
        d.set_context("render:acquire_surface_texture");
        d.record_error("Surface image is already acquired".to_string());
        let first = d.first_error.expect("first error must be recorded");
        assert!(first.contains("shadow-cascade-2"), "lost context: {first}");
        assert!(first.contains("OOM allocating shadow map"), "wrong message: {first}");
        assert!(!first.contains("already acquired"), "secondary error overwrote first: {first}");
    }

    #[test]
    fn lod_and_frustum_reduce_chunk_triangles_and_draws() {
        let world = crate::world::World::new(42);
        let spec = QualityPreset::Medium.spec();
        let eye = Vec3::new(3.5, 1.0, 8.5);
        let view = Mat4::look_to_rh(eye, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let proj = Mat4::perspective_rh_zo(68.0_f32.to_radians(), 16.0 / 9.0, 0.12, spec.draw_distance);
        let fr = Frustum::from_vp(proj.mul(view));

        let mut before_draws = 0u32;
        let mut before_tris = 0u32;
        let mut after_draws = 0u32;
        let mut after_tris = 0u32;
        let cull_dist = spec.draw_distance + 8.0;

        for &(cx, cy) in world.chunks.keys() {
            let (_, i0, _) = build_chunk_mesh_lod(&world, cx, cy, 0);
            let (_, i1, _) = build_chunk_mesh_lod(&world, cx, cy, 1);
            if chunk_within_draw_distance(cx, cy, eye.x, eye.z, cull_dist) {
                before_draws += 1;
                before_tris += (i0.len() / 3) as u32;
                let (cmin, cmax) = chunk_aabb(cx, cy);
                if fr.intersects_aabb(cmin, cmax) {
                    let lod = select_lod_with_hysteresis(
                        0,
                        chunk_dist_to_cam(cx, cy, eye.x, eye.z),
                        BUILDING_LOD_DIST,
                        BUILDING_LOD_HYSTERESIS,
                    );
                    after_draws += 1;
                    after_tris += ((if lod == 0 { i0.len() } else { i1.len() }) / 3) as u32;
                }
            }
        }
        eprintln!(
            "STEP15_METRICS: draws {before_draws} -> {after_draws}, tris {before_tris} -> {after_tris}"
        );
        assert!(after_draws < before_draws, "frustum culling must drop draw calls ({before_draws} -> {after_draws})");
        assert!(after_tris < before_tris, "culling + LOD must drop triangles ({before_tris} -> {after_tris})");
    }
}
