//! Phase 1 `wgpu` 3D renderer:
//! - Android: Vulkan primary, GLES fallback
//! - Desktop: Primary native backend (Vulkan/Metal/DX12) with GLES fallback
//! - Chunk-cached real 3D world geometry + sliding doors + Phase 1 placeholder props/enemies

pub mod mat4;
pub mod mesh;

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::game::Game;
use crate::types::ScreenMode;
use mat4::{Mat4, Vec3};
use mesh::{build_chunk_mesh, build_dynamic_mesh, Vertex};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GlobalsUniform {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    fog_color: [f32; 4],
    fog_params: [f32; 4],
}

struct GpuChunk {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
}

#[inline]
fn rgb_u32_to_linear(c: u32) -> [f32; 3] {
    let srgb_to_lin = |v: u32| -> f32 {
        let s = (v as f32) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [
        srgb_to_lin((c >> 16) & 0xFF),
        srgb_to_lin((c >> 8) & 0xFF),
        srgb_to_lin(c & 0xFF),
    ]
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

pub struct GpuRenderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    depth_view: Option<wgpu::TextureView>,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    chunks: HashMap<(i32, i32), GpuChunk>,
    dyn_verts: Vec<Vertex>,
    dyn_indices: Vec<u32>,
    dyn_vertex_buf: Option<wgpu::Buffer>,
    dyn_index_buf: Option<wgpu::Buffer>,
    dyn_vertex_cap: usize,
    dyn_index_cap: usize,
    backend: wgpu::Backend,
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

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("doom-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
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
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let depth_view = create_depth_view(&device, config.width, config.height);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doom-phase1-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let init_uniform = GlobalsUniform {
            view_proj: Mat4::identity().0,
            cam_pos: [0.0; 4],
            sun_dir: [0.45, 0.78, 0.42, 0.0],
            fog_color: [0.1, 0.05, 0.05, 1.0],
            fog_params: [14.0, 44.0, 0.0, 0.0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-globals"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doom-globals-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("doom-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-phase1-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            surface: Some(surface),
            config: Some(config),
            depth_view: Some(depth_view),
            pipeline,
            uniform_buf,
            bind_group,
            chunks: HashMap::new(),
            dyn_verts: Vec::with_capacity(2048),
            dyn_indices: Vec::with_capacity(3072),
            dyn_vertex_buf: None,
            dyn_index_buf: None,
            dyn_vertex_cap: 0,
            dyn_index_cap: 0,
            backend,
        })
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
        self.depth_view = Some(create_depth_view(&self.device, config.width, config.height));
        self.config = Some(config);
        self.surface = Some(surface);
        Ok(())
    }

    pub fn detach_surface(&mut self) {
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
            self.depth_view = Some(create_depth_view(&self.device, width, height));
        }
    }

    pub fn clear_chunk_cache(&mut self) {
        self.chunks.clear();
    }

    fn sync_chunks(&mut self, game: &Game) {
        // Upload any newly streamed chunk around the player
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

        let (width, height) = {
            let c = self.config.as_ref().unwrap();
            (c.width, c.height)
        };
        if width == 0 || height == 0 {
            return;
        }

        let (cam_x, cam_z, yaw, pitch, eye_y) = if game.screen_mode == ScreenMode::Title {
            // Cinematic sweeping preview of the real 3D spawn valley & archway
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

        let biome = game.world.biome_at(cam_x, cam_z);
        let fog_lin = rgb_u32_to_linear(biome.fog_color());
        let sky_lin = rgb_u32_to_linear(biome.sky_horizon());

        let globals = GlobalsUniform {
            view_proj: vp.0,
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [0.42, 0.78, -0.46, 0.0],
            fog_color: [fog_lin[0], fog_lin[1], fog_lin[2], 1.0],
            fog_params: [14.0, 42.0, 0.0, 0.0],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&globals));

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

        let view_tex = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("doom-encoder"),
            });

        {
            let depth_view = self.depth_view.as_ref().unwrap();
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("doom-phase1-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view_tex,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: sky_lin[0] as f64,
                            g: sky_lin[1] as f64,
                            b: sky_lin[2] as f64,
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

            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, &self.bind_group, &[]);

            for chunk in self.chunks.values() {
                rpass.set_vertex_buffer(0, chunk.vertex_buf.slice(..));
                rpass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..chunk.index_count, 0, 0..1);
            }

            if !self.dyn_indices.is_empty() {
                if let (Some(vb), Some(ib)) = (&self.dyn_vertex_buf, &self.dyn_index_buf) {
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.dyn_indices.len() as u32, 0, 0..1);
                }
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}
