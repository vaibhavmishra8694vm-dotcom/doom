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
pub mod ibl;
pub mod mat4;
pub mod mesh;
pub mod pbr;
pub mod shadows;

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::entities::WeaponKind;
use crate::game::Game;
use crate::types::ScreenMode;
use ibl::{biome_exposure, biome_index, biome_sun_color, biome_sun_dir, srgb_u32_to_linear, IblSet};
use mat4::{Mat4, Vec3};
use mesh::{build_chunk_mesh, build_dynamic_mesh, Vertex};
use pbr::{MaterialTextureSet, MaterialView, RawTextureSource};
use shadows::{ShadowMode, ShadowSystem};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    Low = 0,
    Medium = 1,
    High = 2,
}

impl QualityPreset {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => QualityPreset::Low,
            2 => QualityPreset::High,
            _ => QualityPreset::Medium,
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

    pub fn bloom_enabled(self) -> bool {
        !matches!(self, QualityPreset::Low)
    }

    pub fn bloom_divisor(self) -> u32 {
        match self {
            QualityPreset::High => 2,
            _ => 4,
        }
    }

    pub fn bloom_strength(self) -> f32 {
        match self {
            QualityPreset::Low => 0.0,
            QualityPreset::Medium => 0.24,
            QualityPreset::High => 0.34,
        }
    }

    /// Low quality uploads from mip 1 (`256x256`); Medium/High upload full `512x512`.
    pub fn pbr_start_mip(self) -> usize {
        match self {
            QualityPreset::Low => 1,
            _ => 0,
        }
    }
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
}

struct HdrTargets {
    hdr_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    bloom_w: u32,
    bloom_h: u32,
    bright_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    tonemap_bloom_bg: wgpu::BindGroup,
    tonemap_nobloom_bg: wgpu::BindGroup,
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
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
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_color_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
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
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub struct GpuRenderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    depth_view: Option<wgpu::TextureView>,
    hdr_enabled: bool,
    hdr_format: wgpu::TextureFormat,
    hdr_filterable: bool,
    quality: QualityPreset,
    hdr_targets: Option<HdrTargets>,
    scene_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    ibl: IblSet,
    pbr: MaterialTextureSet,
    material_view: MaterialView,
    shadows: ShadowSystem,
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

        let depth_view = create_depth_view(&device, config.width, config.height);

        // Build per-biome IBL cubemaps + universal BRDF LUT
        let ibl = IblSet::generate(&device, &queue, hdr_enabled, hdr_filterable);

        // Build PBR texture arrays (magenta checker until Android AssetManager or disk loader fills them)
        #[cfg_attr(target_os = "android", allow(unused_mut))]
        let mut pbr = MaterialTextureSet::new_empty(
            &device,
            &queue,
            using_astc,
            QualityPreset::Medium.pbr_start_mip(),
        );
        #[cfg(not(target_os = "android"))]
        {
            let dir = std::path::Path::new("app/src/main/assets/pbr");
            if dir.is_dir() {
                pbr.load_from_disk(dir);
                pbr.rebuild(&device, &queue, QualityPreset::Medium.pbr_start_mip());
            }
        }

        // Build Cascaded Shadow Maps (safely disables & logs if GPU cannot allocate)
        let shadows = ShadowSystem::new(&adapter, &device, QualityPreset::Medium);

        // Globals uniform
        let init_globals = GlobalsUniform {
            view_proj: Mat4::identity().0,
            inv_view_proj: Mat4::identity().0,
            cam_pos: [0.0; 4],
            sun_dir: [0.58, 0.44, -0.68, 0.0],
            sun_color: [4.2, 2.2, 1.1, 1.0],
            fog_color: [0.1, 0.05, 0.05, 1.0],
            fog_params: [14.0, 44.0, 0.0, 0.0],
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

        let quality = QualityPreset::Medium;
        let hdr_targets = if hdr_enabled {
            Some(Self::build_hdr_targets(
                &device,
                &queue,
                &post_bgl,
                &post_sampler,
                &bright_buf,
                &blur_h_buf,
                &blur_v_buf,
                &tonemap_buf,
                hdr_format,
                config.width,
                config.height,
                quality,
            ))
        } else {
            None
        };

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            surface: Some(surface),
            config: Some(config),
            depth_view: Some(depth_view),
            hdr_enabled,
            hdr_format,
            hdr_filterable,
            quality,
            hdr_targets,
            scene_pipeline,
            sky_pipeline,
            globals_buf,
            globals_bg,
            ibl,
            pbr,
            material_view: MaterialView::Final,
            shadows,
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
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_hdr_targets(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        post_bgl: &wgpu::BindGroupLayout,
        post_sampler: &wgpu::Sampler,
        bright_buf: &wgpu::Buffer,
        blur_h_buf: &wgpu::Buffer,
        blur_v_buf: &wgpu::Buffer,
        tonemap_buf: &wgpu::Buffer,
        hdr_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        quality: QualityPreset,
    ) -> HdrTargets {
        let div = quality.bloom_divisor();
        let bloom_w = (width / div).max(1);
        let bloom_h = (height / div).max(1);

        let hdr_view = create_color_target(device, "doom-hdr-scene", width, height, hdr_format);
        let bloom_a_view = create_color_target(device, "doom-bloom-a", bloom_w, bloom_h, hdr_format);
        let bloom_b_view = create_color_target(device, "doom-bloom-b", bloom_w, bloom_h, hdr_format);

        // 1x1 black dummy texture for Low quality (avoids NaN or uninitialized reads)
        let black_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("doom-black-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero_bytes = [0u8; 8];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &black_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zero_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let black_view = black_tex.create_view(&wgpu::TextureViewDescriptor::default());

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

        let bright_bg = mk_bg("doom-bright-bg", bright_buf, &hdr_view, &black_view);
        let blur_h_bg = mk_bg("doom-blur-h-bg", blur_h_buf, &bloom_a_view, &black_view);
        let blur_v_bg = mk_bg("doom-blur-v-bg", blur_v_buf, &bloom_b_view, &black_view);
        let tonemap_bloom_bg = mk_bg("doom-tonemap-bloom-bg", tonemap_buf, &hdr_view, &bloom_a_view);
        let tonemap_nobloom_bg = mk_bg("doom-tonemap-nobloom-bg", tonemap_buf, &hdr_view, &black_view);

        HdrTargets {
            hdr_view,
            bloom_a_view,
            bloom_b_view,
            bloom_w,
            bloom_h,
            bright_bg,
            blur_h_bg,
            blur_v_bg,
            tonemap_bloom_bg,
            tonemap_nobloom_bg,
        }
    }

    fn rebuild_size_targets(&mut self, width: u32, height: u32) {
        self.depth_view = Some(create_depth_view(&self.device, width, height));
        if self.hdr_enabled {
            self.hdr_targets = Some(Self::build_hdr_targets(
                &self.device,
                &self.queue,
                &self.post_bgl,
                &self.post_sampler,
                &self.bright_buf,
                &self.blur_h_buf,
                &self.blur_v_buf,
                &self.tonemap_buf,
                self.hdr_format,
                width,
                height,
                self.quality,
            ));
        }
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

    pub fn set_quality(&mut self, preset: QualityPreset) {
        if self.quality != preset {
            let old_mip = self.quality.pbr_start_mip();
            self.quality = preset;
            if preset.pbr_start_mip() != old_mip {
                self.pbr
                    .rebuild(&self.device, &self.queue, preset.pbr_start_mip());
            }
            self.shadows.set_quality(&self.device, preset);
            if let Some(c) = &self.config {
                let (w, h) = (c.width, c.height);
                self.rebuild_size_targets(w, h);
            }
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
        self.depth_view = None;
        self.surface = None;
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
        for &(cx, cy) in game.world.chunks.keys() {
            if !self.chunks.contains_key(&(cx, cy)) {
                let (verts, indices) = build_chunk_mesh(&game.world, cx, cy);
                if indices.is_empty() {
                    continue;
                }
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
                self.chunks.insert(
                    (cx, cy),
                    GpuChunk {
                        vertex_buf,
                        index_buf,
                        index_count: indices.len() as u32,
                    },
                );
            }
        }
    }

    fn sync_dynamic(&mut self, game: &Game) {
        build_dynamic_mesh(game, &mut self.dyn_verts, &mut self.dyn_indices);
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

    pub fn render_frame(&mut self, game: &Game) {
        if self.surface.is_none() || self.config.is_none() || self.depth_view.is_none() {
            return;
        }
        self.sync_chunks(game);
        self.sync_dynamic(game);

        let (width, height, output_is_srgb) = {
            let c = self.config.as_ref().unwrap();
            (c.width, c.height, if c.format.is_srgb() { 1.0 } else { 0.0 })
        };
        if width == 0 || height == 0 {
            return;
        }

        let (cam_x, cam_z, yaw, pitch, eye_y) = if game.screen_mode == ScreenMode::Title {
            let sway = (game.time * 0.28).sin() * 0.34;
            (
                3.6 + (game.time * 0.18).sin() * 0.4,
                8.5 + (game.time * 0.14).cos() * 0.5,
                sway,
                -0.06,
                0.78 + (game.time * 0.4).sin() * 0.05,
            )
        } else {
            let p = &game.player;
            let bob_y = p.bob_phase.sin() * p.bob_amount * 0.04;
            (
                p.x,
                p.y,
                p.angle,
                (p.pitch_offset * 0.012).clamp(-0.65, 0.65),
                0.58 + p.jump_z * 0.42 + bob_y,
            )
        };

        let cos_p = pitch.cos();
        let fwd = Vec3::new(yaw.cos() * cos_p, pitch.sin(), yaw.sin() * cos_p);
        let eye = Vec3::new(cam_x, eye_y, cam_z);
        let view = Mat4::look_to_rh(eye, fwd, Vec3::new(0.0, 1.0, 0.0));
        let aspect = (width as f32) / (height as f32);
        let proj = Mat4::perspective_rh_zo(68.0_f32.to_radians(), aspect, 0.12, 72.0);
        let vp = proj.mul(view);
        let inv_vp = vp.inverse();

        let biome = game.world.biome_at(cam_x, cam_z);
        let fog_lin = srgb_u32_to_linear(biome.fog_color());
        let sun_dir = biome_sun_dir(biome);
        let sun_col = biome_sun_color(biome);

        // Dynamic HDR muzzle flash point light
        let muzzle_intensity = if game.screen_mode == ScreenMode::Playing {
            game.player.muzzle_flash * 1.8
        } else {
            0.0
        };
        let muzzle_col = match game.player.weapon {
            WeaponKind::Plasma => [0.25, 1.2, 2.2, 1.0],
            _ => [2.2, 1.05, 0.32, 1.0],
        };

        let globals = GlobalsUniform {
            view_proj: vp.0,
            inv_view_proj: inv_vp.0,
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
            sun_color: [sun_col[0], sun_col[1], sun_col[2], 1.0],
            fog_color: [fog_lin[0], fog_lin[1], fog_lin[2], 1.0],
            fog_params: [14.0, 44.0, self.material_view as u8 as f32, 0.0],
            muzzle_light: [
                eye.x + fwd.x * 0.65,
                eye.y - 0.12,
                eye.z + fwd.z * 0.65,
                muzzle_intensity,
            ],
            muzzle_color: muzzle_col,
        };
        self.queue
            .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

        let surface = self.surface.as_ref().unwrap();
        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                if let Some(c) = &self.config {
                    surface.configure(&self.device, c);
                }
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(wgpu::SurfaceError::OutOfMemory) => {
                eprintln!("[doom-wgpu] Surface out of memory");
                return;
            }
            Err(e) => {
                eprintln!("[doom-wgpu] Surface error: {e}");
                return;
            }
        };

        let swap_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("doom-hdr-encoder"),
            });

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

        let ibl_bg = &self.ibl.biome_groups[biome_index(biome)];
        let depth_view = self.depth_view.as_ref().unwrap();
        let mut draw_calls: u32 = 0;

        // 0. Cascaded directional sun/moon shadow depth passes (buildings, doors, props, barrels, trees, enemies)
        if render_shadows {
            if let Some(shadow_pipe) = self.shadows.pipeline() {
                for ci in 0..self.shadows.spec.count {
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

                    for chunk in self.chunks.values() {
                        spass.set_vertex_buffer(0, chunk.vertex_buf.slice(..));
                        spass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        spass.draw_indexed(0..chunk.index_count, 0, 0..1);
                        draw_calls += 1;
                    }
                    if !self.dyn_indices.is_empty() {
                        if let (Some(vb), Some(ib)) = (&self.dyn_vertex_buf, &self.dyn_index_buf) {
                            spass.set_vertex_buffer(0, vb.slice(..));
                            spass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                            spass.draw_indexed(0..self.dyn_indices.len() as u32, 0, 0..1);
                            draw_calls += 1;
                        }
                    }
                }
            }
        }

        // 1. Render Skybox + 3D World into HDR target (or directly to swapchain fallback)
        let scene_target = if let Some(ht) = &self.hdr_targets {
            &ht.hdr_view
        } else {
            &swap_view
        };

        {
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
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.globals_bg, &[]);
            rpass.set_bind_group(1, ibl_bg, &[]);
            rpass.set_bind_group(2, &self.pbr.bind_group, &[]);
            rpass.set_bind_group(3, &self.shadows.scene_bg, &[]);
            rpass.draw(0..3, 0..1);
            draw_calls += 1;

            // Real 3D scene pass
            rpass.set_pipeline(&self.scene_pipeline);
            rpass.set_bind_group(0, &self.globals_bg, &[]);
            rpass.set_bind_group(1, ibl_bg, &[]);
            rpass.set_bind_group(2, &self.pbr.bind_group, &[]);
            rpass.set_bind_group(3, &self.shadows.scene_bg, &[]);

            for chunk in self.chunks.values() {
                rpass.set_vertex_buffer(0, chunk.vertex_buf.slice(..));
                rpass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..chunk.index_count, 0, 0..1);
                draw_calls += 1;
            }

            if !self.dyn_indices.is_empty() {
                if let (Some(vb), Some(ib)) = (&self.dyn_vertex_buf, &self.dyn_index_buf) {
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.dyn_indices.len() as u32, 0, 0..1);
                    draw_calls += 1;
                }
            }

            self.last_draw_calls = draw_calls;
        }

        // 2. Bloom (Medium/High) + Exposure + ACES Tone Mapping -> Swapchain
        if let Some(ht) = &self.hdr_targets {
            let exposure = biome_exposure(biome);
            let use_bloom = self.quality.bloom_enabled();
            let bloom_strength = self.quality.bloom_strength();

            if use_bloom {
                let bright_u = PostParamsUniform {
                    texel_size: [1.0 / width as f32, 1.0 / height as f32],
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
                texel_size: [1.0 / width as f32, 1.0 / height as f32],
                exposure,
                bloom_strength,
                threshold: 1.05,
                knee: 0.45,
                output_is_srgb,
                _pad: 0.0,
            };
            self.queue
                .write_buffer(&self.tonemap_buf, 0, bytemuck::bytes_of(&tm_u));

            // Composite bloom + ACES filmic tone map -> swapchain (HUD drawn AFTER this!)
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

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}
