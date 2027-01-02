//! Cascaded directional sun/moon shadow maps (CSM) with texel snapping and safe fallback.
//!
//! Quality tiers:
//! - Low:    1 cascade  @  512x512
//! - Medium: 2 cascades @ 1024x1024
//! - High:   3 cascades @ 2048x2048
//!
//! Uses a single `texture_depth_2d_array` + linear `sampler_comparison` at `@group(3)`
//! (total fragment sampled textures = 8, safely within GLES3's 16-texture limit).
//! If the GPU cannot allocate or support shadow resources, shadows are safely disabled
//! and logged without crashing.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::mat4::{Mat4, Vec3};
use super::mesh::Vertex;
use super::QualityPreset;

pub const MAX_CASCADES: usize = 3;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowMode {
    On = 0,
    CascadeColors = 1,
    Off = 2,
}

impl ShadowMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => ShadowMode::CascadeColors,
            2 => ShadowMode::Off,
            _ => ShadowMode::On,
        }
    }

    pub fn next(self) -> Self {
        match self {
            ShadowMode::On => ShadowMode::CascadeColors,
            ShadowMode::CascadeColors => ShadowMode::Off,
            ShadowMode::Off => ShadowMode::On,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            ShadowMode::On => "ON",
            ShadowMode::CascadeColors => "CSC",
            ShadowMode::Off => "OFF",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CascadeSpec {
    pub count: usize,
    pub resolution: u32,
    pub far_splits: [f32; MAX_CASCADES],
}

pub fn cascade_spec(quality: QualityPreset) -> CascadeSpec {
    let s = quality.spec();
    CascadeSpec {
        count: s.shadow_cascades,
        resolution: s.shadow_resolution,
        far_splits: s.shadow_far_splits,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShadowUniform {
    pub light_vp: [[[f32; 4]; 4]; MAX_CASCADES],
    /// View-space far split distances for cascades 0, 1, 2 (`.w` = max distance).
    pub splits: [f32; 4],
    /// `x = cascade_count, y = resolution, z = enabled (1/0), w = show_cascades (1/0)`
    pub params: [f32; 4],
}

impl ShadowUniform {
    pub fn disabled() -> Self {
        Self {
            light_vp: [Mat4::identity().0; MAX_CASCADES],
            splits: [1.0, 1.0, 1.0, 1.0],
            params: [1.0, 1.0, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LightVpUniform {
    mat: [[f32; 4]; 4],
}

/// Compute texel-snapped orthographic light view-projection matrix for one frustum slice.
/// Uses the frustum slice's bounding sphere so projection scale stays invariant under
/// camera rotation (eliminating shimmering while turning and walking).
pub fn compute_cascade_matrix(
    cam_eye: Vec3,
    cam_fwd: Vec3,
    cam_fov_y_rad: f32,
    cam_aspect: f32,
    slice_near: f32,
    slice_far: f32,
    sun_dir_to_light: [f32; 3],
    resolution: u32,
) -> Mat4 {
    let view = Mat4::look_to_rh(cam_eye, cam_fwd, Vec3::new(0.0, 1.0, 0.0));
    let proj = Mat4::perspective_rh_zo(cam_fov_y_rad, cam_aspect, slice_near, slice_far);
    let inv_vp = proj.mul(view).inverse();

    let mut corners = [Vec3::new(0.0, 0.0, 0.0); 8];
    let mut center = Vec3::new(0.0, 0.0, 0.0);
    let mut idx = 0;
    for &z in &[0.0f32, 1.0f32] {
        for &y in &[-1.0f32, 1.0f32] {
            for &x in &[-1.0f32, 1.0f32] {
                let h = inv_vp.transform_point(Vec3::new(x, y, z));
                let w = if h[3].abs() > 1e-6 { h[3] } else { 1.0 };
                let p = Vec3::new(h[0] / w, h[1] / w, h[2] / w);
                corners[idx] = p;
                center = center.add(p);
                idx += 1;
            }
        }
    }
    center = center.scale(1.0 / 8.0);

    let mut radius = 0.0f32;
    for c in &corners {
        let d = c.sub(center).len();
        if d > radius {
            radius = d;
        }
    }
    // Round radius slightly upward for extra stability across frames
    radius = (radius * 16.0).ceil().max(16.0) / 16.0;

    // sun_dir points TOWARD the light; light ray points opposite (-sun_dir).
    let to_light = Vec3::new(sun_dir_to_light[0], sun_dir_to_light[1], sun_dir_to_light[2]).normalize();
    let light_fwd = to_light.scale(-1.0);
    let up = if light_fwd.y.abs() > 0.99 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };

    // Pull light camera back enough so tall buildings behind the player still cast shadows in view
    let dist_back = radius + 24.0;
    let light_eye = center.sub(light_fwd.scale(dist_back));
    let mut light_view = Mat4::look_to_rh(light_eye, light_fwd, up);

    // Snap world origin projected into light-view XY to integer texel increments
    let texel_size = (radius * 2.0) / (resolution.max(1) as f32);
    let orig_ls = light_view.transform_point(Vec3::new(0.0, 0.0, 0.0));
    let snap_x = (orig_ls[0] / texel_size).round() * texel_size - orig_ls[0];
    let snap_y = (orig_ls[1] / texel_size).round() * texel_size - orig_ls[1];
    light_view.0[3][0] += snap_x;
    light_view.0[3][1] += snap_y;

    let light_proj = Mat4::ortho_rh_zo(-radius, radius, -radius, radius, 0.0, dist_back + radius + 16.0);
    light_proj.mul(light_view)
}

fn log_shadow(msg: &str) {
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
                __android_log_write(5, b"DOOM-SHADOW\0".as_ptr().cast(), cmsg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[DOOM-SHADOW] {msg}");
    }
}

pub struct ShadowSystem {
    pub scene_bgl: wgpu::BindGroupLayout,
    pub scene_bg: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    depth_sampler: wgpu::Sampler,
    depth_format: Option<wgpu::TextureFormat>,
    depth_pipeline: Option<wgpu::RenderPipeline>,
    cascade_vp_bufs: Vec<wgpu::Buffer>,
    cascade_vp_bgs: Vec<wgpu::BindGroup>,
    cascade_views: Vec<wgpu::TextureView>,
    depth_tex: Option<wgpu::Texture>,
    pub spec: CascadeSpec,
    pub available: bool,
    pub mode: ShadowMode,
    last_light_vps: [Mat4; MAX_CASCADES],
}

impl Drop for ShadowSystem {
    fn drop(&mut self) {
        if let Some(tex) = self.depth_tex.take() {
            tex.destroy();
        }
    }
}

impl ShadowSystem {
    pub fn new(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        quality: QualityPreset,
    ) -> Self {
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-shadow-scene-bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-shadow-uniform"),
            contents: bytemuck::bytes_of(&ShadowUniform::disabled()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Pick a depth format guaranteed usable as both render attachment and sampled depth texture
        let required_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let depth_format = [
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureFormat::Depth24Plus,
        ]
        .into_iter()
        .find(|&fmt| {
            adapter
                .get_texture_format_features(fmt)
                .allowed_usages
                .contains(required_usage)
        });

        let max_dim = device.limits().max_texture_dimension_2d;
        let desired = cascade_spec(quality);
        let safe_spec = if desired.resolution > max_dim {
            let clamped = max_dim.min(1024).max(256);
            log_shadow(&format!(
                "Shadow map {} exceeds max_texture_dimension_2d={}; clamping to {}",
                desired.resolution, max_dim, clamped
            ));
            CascadeSpec {
                resolution: clamped,
                ..desired
            }
        } else {
            desired
        };

        let Some(fmt) = depth_format else {
            log_shadow("No supported depth texture format for shadows; disabling shadows safely.");
            let (dummy_tex, dummy_view) = create_dummy_depth_array(device, wgpu::TextureFormat::Depth32Float);
            let scene_bg = create_scene_bg(device, &scene_bgl, &uniform_buf, &dummy_view, &depth_sampler);
            return Self {
                scene_bgl,
                scene_bg,
                uniform_buf,
                depth_sampler,
                depth_format: None,
                depth_pipeline: None,
                cascade_vp_bufs: Vec::new(),
                cascade_vp_bgs: Vec::new(),
                cascade_views: Vec::new(),
                depth_tex: Some(dummy_tex),
                spec: safe_spec,
                available: false,
                mode: ShadowMode::On,
                last_light_vps: [Mat4::identity(); MAX_CASCADES],
            };
        };

        // Build depth-only pipeline with modest hardware bias to eliminate shadow acne without peter-panning
        let pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-shadow-pass-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mut cascade_vp_bufs = Vec::with_capacity(MAX_CASCADES);
        let mut cascade_vp_bgs = Vec::with_capacity(MAX_CASCADES);
        let init_vp = LightVpUniform {
            mat: Mat4::identity().0,
        };
        for i in 0..MAX_CASCADES {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("doom-shadow-vp-{i}")),
                contents: bytemuck::bytes_of(&init_vp),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("doom-shadow-vp-bg-{i}")),
                layout: &pass_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            cascade_vp_bufs.push(buf);
            cascade_vp_bgs.push(bg);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doom-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shadow.wgsl").into()),
        });
        let pass_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("doom-shadow-pass-layout"),
            bind_group_layouts: &[&pass_bgl],
            push_constant_ranges: &[],
        });

        let vertex_pos_only = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            }],
        };

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-shadow-pipeline"),
            layout: Some(&pass_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[vertex_pos_only],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: fmt,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 1,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            log_shadow(&format!("Shadow pipeline creation failed ({err}); disabling shadows safely."));
            let (dummy_tex, dummy_view) = create_dummy_depth_array(device, fmt);
            let scene_bg = create_scene_bg(device, &scene_bgl, &uniform_buf, &dummy_view, &depth_sampler);
            return Self {
                scene_bgl,
                scene_bg,
                uniform_buf,
                depth_sampler,
                depth_format: None,
                depth_pipeline: None,
                cascade_vp_bufs,
                cascade_vp_bgs,
                cascade_views: Vec::new(),
                depth_tex: Some(dummy_tex),
                spec: safe_spec,
                available: false,
                mode: ShadowMode::On,
                last_light_vps: [Mat4::identity(); MAX_CASCADES],
            };
        }

        let (depth_tex, cascade_views, scene_bg, ok) = Self::allocate_targets(
            device,
            &scene_bgl,
            &uniform_buf,
            &depth_sampler,
            fmt,
            safe_spec,
        );

        Self {
            scene_bgl,
            scene_bg,
            uniform_buf,
            depth_sampler,
            depth_format: Some(fmt),
            depth_pipeline: Some(depth_pipeline),
            cascade_vp_bufs,
            cascade_vp_bgs,
            cascade_views,
            depth_tex: Some(depth_tex),
            spec: safe_spec,
            available: ok,
            mode: ShadowMode::On,
                last_light_vps: [Mat4::identity(); MAX_CASCADES],
        }
    }

    fn allocate_targets(
        device: &wgpu::Device,
        scene_bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        depth_sampler: &wgpu::Sampler,
        fmt: wgpu::TextureFormat,
        spec: CascadeSpec,
    ) -> (wgpu::Texture, Vec<wgpu::TextureView>, wgpu::BindGroup, bool) {
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("doom-shadow-csm"),
            size: wgpu::Extent3d {
                width: spec.resolution.max(1),
                height: spec.resolution.max(1),
                depth_or_array_layers: spec.count as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let val_err = pollster::block_on(device.pop_error_scope());
        let oom_err = pollster::block_on(device.pop_error_scope());
        if let Some(err) = val_err.or(oom_err) {
            tex.destroy();
            log_shadow(&format!(
                "Shadow texture allocation failed ({}x{}x{}: {err}); disabling shadows safely.",
                spec.resolution, spec.resolution, spec.count
            ));
            let (dummy_tex, dummy_view) = create_dummy_depth_array(device, fmt);
            let bg = create_scene_bg(device, scene_bgl, uniform_buf, &dummy_view, depth_sampler);
            return (dummy_tex, Vec::new(), bg, false);
        }

        let array_view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let cascade_views = (0..spec.count)
            .map(|i| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("doom-shadow-layer-{i}")),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let scene_bg = create_scene_bg(device, scene_bgl, uniform_buf, &array_view, depth_sampler);
        log_shadow(&format!(
            "Shadow CSM ready: {} cascade(s) @ {}x{} ({:?})",
            spec.count, spec.resolution, spec.resolution, fmt
        ));
        (tex, cascade_views, scene_bg, true)
    }

    pub fn set_quality(&mut self, device: &wgpu::Device, quality: QualityPreset) {
        let Some(fmt) = self.depth_format else {
            return;
        };
        if self.depth_pipeline.is_none() {
            return;
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        let mut desired = cascade_spec(quality);
        if desired.resolution > max_dim {
            desired.resolution = max_dim.min(1024).max(256);
        }
        if let Some(old) = self.depth_tex.take() {
            old.destroy();
        }
        let (tex, views, bg, ok) = Self::allocate_targets(
            device,
            &self.scene_bgl,
            &self.uniform_buf,
            &self.depth_sampler,
            fmt,
            desired,
        );
        self.spec = desired;
        self.depth_tex = Some(tex);
        self.cascade_views = views;
        self.scene_bg = bg;
        self.available = ok;
    }

    pub fn is_active(&self) -> bool {
        self.available && self.depth_pipeline.is_some() && self.mode != ShadowMode::Off
    }

    pub fn status_name(&self) -> &'static str {
        if !self.available {
            "ERR"
        } else {
            self.mode.short_name()
        }
    }

    /// Update cascade uniforms and return the active pipeline + view slice for rendering.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        cam_eye: Vec3,
        cam_fwd: Vec3,
        cam_fov_y_rad: f32,
        cam_aspect: f32,
        cam_near: f32,
        sun_dir_to_light: [f32; 3],
        render_shadows: bool,
    ) -> bool {
        let active = render_shadows && self.is_active();
        if !active {
            let disabled = ShadowUniform::disabled();
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&disabled));
            return false;
        }

        let mut mats = [Mat4::identity().0; MAX_CASCADES];
        let mut prev_near = cam_near;
        for i in 0..self.spec.count {
            let far = self.spec.far_splits[i];
            let m = compute_cascade_matrix(
                cam_eye,
                cam_fwd,
                cam_fov_y_rad,
                cam_aspect,
                prev_near,
                far,
                sun_dir_to_light,
                self.spec.resolution,
            );
            mats[i] = m.0;
            self.last_light_vps[i] = m;
            let vp_u = LightVpUniform { mat: m.0 };
            queue.write_buffer(&self.cascade_vp_bufs[i], 0, bytemuck::bytes_of(&vp_u));
            prev_near = far;
        }

        let u = ShadowUniform {
            light_vp: mats,
            splits: [
                self.spec.far_splits[0],
                self.spec.far_splits[1],
                self.spec.far_splits[2],
                self.spec.far_splits[self.spec.count - 1],
            ],
            params: [
                self.spec.count as f32,
                self.spec.resolution as f32,
                1.0,
                if self.mode == ShadowMode::CascadeColors {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        true
    }

    pub fn pipeline(&self) -> Option<&wgpu::RenderPipeline> {
        self.depth_pipeline.as_ref()
    }

    pub fn depth_format(&self) -> Option<wgpu::TextureFormat> {
        self.depth_format
    }

    pub fn cascade_pass_info(&self, idx: usize) -> (&wgpu::TextureView, &wgpu::BindGroup) {
        (&self.cascade_views[idx], &self.cascade_vp_bgs[idx])
    }

    #[inline]
    pub fn cascade_vp(&self, idx: usize) -> Mat4 {
        self.last_light_vps[idx.min(MAX_CASCADES - 1)]
    }
}

fn create_dummy_depth_array(device: &wgpu::Device, fmt: wgpu::TextureFormat) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("doom-shadow-dummy"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

fn create_scene_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("doom-shadow-scene-bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tiers_match_requested_cascade_counts_and_sizes() {
        let low = cascade_spec(QualityPreset::Low);
        assert_eq!(low.count, 1);
        assert_eq!(low.resolution, 512);

        let med = cascade_spec(QualityPreset::Medium);
        assert_eq!(med.count, 2);
        assert_eq!(med.resolution, 1024);

        let high = cascade_spec(QualityPreset::High);
        assert_eq!(high.count, 3);
        assert_eq!(high.resolution, 2048);
    }

    #[test]
    fn ortho_maps_center_and_depth_into_01() {
        let m = Mat4::ortho_rh_zo(-10.0, 10.0, -10.0, 10.0, 0.0, 40.0);
        let p_near = m.transform_point(Vec3::new(0.0, 0.0, 0.0));
        let p_far = m.transform_point(Vec3::new(0.0, 0.0, -40.0));
        assert!(p_near[0].abs() < 1e-5 && p_near[1].abs() < 1e-5);
        assert!((p_near[2] - 0.0).abs() < 1e-5, "near={}", p_near[2]);
        assert!((p_far[2] - 1.0).abs() < 1e-5, "far={}", p_far[2]);
    }

    #[test]
    fn cascade_matrix_is_finite_and_texel_snapped_across_subtexel_shift() {
        let sun = [0.58, 0.44, -0.68];
        let fwd = Vec3::new(1.0, 0.0, 0.0);
        let m0 = compute_cascade_matrix(Vec3::new(3.0, 0.6, 8.0), fwd, 1.18, 16.0 / 9.0, 0.12, 14.0, sun, 1024);
        let m1 = compute_cascade_matrix(Vec3::new(3.005, 0.6, 8.005), fwd, 1.18, 16.0 / 9.0, 0.12, 14.0, sun, 1024);

        for c in 0..4 {
            for r in 0..4 {
                assert!(m0.0[c][r].is_finite() && m1.0[c][r].is_finite());
            }
        }
        // Origin projected to light NDC should lie on exact texel grid (steps of 2.0 / 1024)
        let o0 = m0.transform_point(Vec3::new(0.0, 0.0, 0.0));
        let o1 = m1.transform_point(Vec3::new(0.0, 0.0, 0.0));
        let ndc_texel = 2.0 / 1024.0;
        let dx_texels = (o1[0] - o0[0]) / ndc_texel;
        let dy_texels = (o1[1] - o0[1]) / ndc_texel;
        assert!((dx_texels - dx_texels.round()).abs() < 1e-3, "dx_texels={dx_texels}");
        assert!((dy_texels - dy_texels.round()).abs() < 1e-3, "dy_texels={dy_texels}");

        // Scale must remain identical when rotating the camera (bounding sphere invariance)
        let m_rot = compute_cascade_matrix(
            Vec3::new(3.0, 0.6, 8.0),
            Vec3::new(0.4, 0.0, 0.916).normalize(),
            1.18,
            16.0 / 9.0,
            0.12,
            14.0,
            sun,
            1024,
        );
        assert!((m0.0[0][0] - m_rot.0[0][0]).abs() < 1e-4, "scale shifted under rotation");
    }
}
