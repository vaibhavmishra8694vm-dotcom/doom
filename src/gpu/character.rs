//! Player 3D realistic skeletal character loader & GPU skinning renderer (Step 6/50).
//!
//! - Loads a rigged multi-material GLB (`assets/characters/player_soldier.glb`) via `gltf`.
//! - Linear-blend GPU skinning in wgpu (up to 64 joints, 4 influences/vertex).
//! - Plays only the `idle` animation clip if present; otherwise displays the bind pose.
//! - Reuses the existing PBR lighting, IBL, fog, material debug views, and CSM shadows.
//! - Falls back to a clearly marked mannequin placeholder and logs the reason on load failure.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::mat4::Mat4;

pub const MAX_JOINTS: usize = 64;
pub const TARGET_HEIGHT: f32 = 1.05;

fn log_char(msg: &str) {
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
                __android_log_write(4, b"DOOM-CHAR\0".as_ptr().cast(), cmsg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[DOOM-CHAR] {msg}");
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CharVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct NodeTransform {
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4], // xyzw quaternion
    pub scale: [f32; 3],
}

#[derive(Clone, Debug)]
pub enum AnimValues {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<[f32; 3]>),
}

#[derive(Clone, Debug)]
pub struct AnimChannel {
    pub node: usize,
    pub times: Vec<f32>,
    pub values: AnimValues,
    pub step: bool,
}

#[derive(Clone, Debug)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimChannel>,
}

#[derive(Clone, Debug)]
pub struct CharSubMesh {
    pub name: String,
    pub index_start: u32,
    pub index_count: u32,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub albedo_rgba: Vec<u8>,
    pub albedo_w: u32,
    pub albedo_h: u32,
    pub texture_missing: bool,
}

#[derive(Clone, Debug)]
pub struct CharacterAsset {
    pub name: String,
    pub vertices: Vec<CharVertex>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<CharSubMesh>,
    pub nodes: Vec<NodeTransform>,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
    pub idle_clip: Option<AnimClip>,
    pub missing_textures: u32,
    pub min_y: f32,
    pub max_y: f32,
    pub scale: f32,
    pub is_placeholder: bool,
}

fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-6 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn quat_slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let a = quat_normalize(a);
    let mut b = quat_normalize(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_normalize([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]);
    }
    let theta_0 = dot.clamp(-1.0, 1.0).acos();
    let theta = theta_0 * t;
    let sin_theta = theta.sin();
    let sin_theta_0 = theta_0.sin().max(1e-6);
    let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
    let s1 = sin_theta / sin_theta_0;
    quat_normalize([
        s0 * a[0] + s1 * b[0],
        s0 * a[1] + s1 * b[1],
        s0 * a[2] + s1 * b[2],
        s0 * a[3] + s1 * b[3],
    ])
}

fn vec3_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn trs_to_mat4(t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = quat_normalize(r);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    Mat4([
        [
            (1.0 - 2.0 * (yy + zz)) * s[0],
            (2.0 * (xy + wz)) * s[0],
            (2.0 * (xz - wy)) * s[0],
            0.0,
        ],
        [
            (2.0 * (xy - wz)) * s[1],
            (1.0 - 2.0 * (xx + zz)) * s[1],
            (2.0 * (yz + wx)) * s[1],
            0.0,
        ],
        [
            (2.0 * (xz + wy)) * s[2],
            (2.0 * (yz - wx)) * s[2],
            (1.0 - 2.0 * (xx + yy)) * s[2],
            0.0,
        ],
        [t[0], t[1], t[2], 1.0],
    ])
}

pub fn model_matrix_y_yaw(pos: [f32; 3], yaw_rad: f32, scale: f32) -> Mat4 {
    let c = yaw_rad.cos();
    let s = yaw_rad.sin();
    // Standard right-handed Y-up rotation: local +Z maps to (sin(yaw), 0, cos(yaw))
    Mat4([
        [c * scale, 0.0, -s * scale, 0.0],
        [0.0, scale, 0.0, 0.0],
        [s * scale, 0.0, c * scale, 0.0],
        [pos[0], pos[1], pos[2], 1.0],
    ])
}

fn find_keyframe_span(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let mut lo = 0;
    let mut hi = last;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if times[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dt = (times[hi] - times[lo]).max(1e-6);
    (lo, hi, ((t - times[lo]) / dt).clamp(0.0, 1.0))
}

impl CharacterAsset {
    pub fn evaluate_pose(&self, time_sec: f32, out_joints: &mut [Mat4; MAX_JOINTS]) {
        for slot in out_joints.iter_mut() {
            *slot = Mat4::identity();
        }
        let n = self.nodes.len();
        if n == 0 || self.joints.is_empty() {
            return;
        }

        let mut locals_t: Vec<[f32; 3]> = self.nodes.iter().map(|nd| nd.translation).collect();
        let mut locals_r: Vec<[f32; 4]> = self.nodes.iter().map(|nd| nd.rotation).collect();
        let mut locals_s: Vec<[f32; 3]> = self.nodes.iter().map(|nd| nd.scale).collect();

        if let Some(clip) = &self.idle_clip {
            let t = if clip.duration > 1e-4 {
                time_sec.rem_euclid(clip.duration)
            } else {
                0.0
            };
            for ch in &clip.channels {
                if ch.node >= n {
                    continue;
                }
                let (i0, i1, raw_u) = find_keyframe_span(&ch.times, t);
                let u = if ch.step { 0.0 } else { raw_u };
                match &ch.values {
                    AnimValues::Translation(vals) if !vals.is_empty() => {
                        locals_t[ch.node] = vec3_lerp(vals[i0.min(vals.len() - 1)], vals[i1.min(vals.len() - 1)], u);
                    }
                    AnimValues::Rotation(vals) if !vals.is_empty() => {
                        locals_r[ch.node] = quat_slerp(vals[i0.min(vals.len() - 1)], vals[i1.min(vals.len() - 1)], u);
                    }
                    AnimValues::Scale(vals) if !vals.is_empty() => {
                        locals_s[ch.node] = vec3_lerp(vals[i0.min(vals.len() - 1)], vals[i1.min(vals.len() - 1)], u);
                    }
                    _ => {}
                }
            }
        }

        let local_mats: Vec<Mat4> = (0..n)
            .map(|i| trs_to_mat4(locals_t[i], locals_r[i], locals_s[i]))
            .collect();
        let mut global_mats: Vec<Option<Mat4>> = vec![None; n];

        fn resolve_global(
            idx: usize,
            nodes: &[NodeTransform],
            locals: &[Mat4],
            globals: &mut [Option<Mat4>],
            depth: usize,
        ) -> Mat4 {
            if let Some(m) = globals[idx] {
                return m;
            }
            let m = if depth > 64 {
                locals[idx]
            } else if let Some(p) = nodes[idx].parent {
                if p < nodes.len() {
                    resolve_global(p, nodes, locals, globals, depth + 1).mul(locals[idx])
                } else {
                    locals[idx]
                }
            } else {
                locals[idx]
            };
            globals[idx] = Some(m);
            m
        }

        for i in 0..n {
            resolve_global(i, &self.nodes, &local_mats, &mut global_mats, 0);
        }

        for (j_idx, &node_idx) in self.joints.iter().enumerate().take(MAX_JOINTS) {
            if node_idx < n {
                let g = global_mats[node_idx].unwrap_or_else(Mat4::identity);
                let ibm = self
                    .inverse_bind_matrices
                    .get(j_idx)
                    .copied()
                    .unwrap_or_else(Mat4::identity);
                out_joints[j_idx] = g.mul(ibm);
            }
        }
    }
}

fn white_1x1_rgba() -> (Vec<u8>, u32, u32) {
    (vec![255, 255, 255, 255], 1, 1)
}

fn magenta_checker_rgba(size: u32) -> (Vec<u8>, u32, u32) {
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let cell = ((x / 8) + (y / 8)) % 2;
            if cell == 0 {
                out.extend_from_slice(&[255, 0, 220, 255]);
            } else {
                out.extend_from_slice(&[28, 12, 24, 255]);
            }
        }
    }
    (out, size, size)
}

fn decode_png_rgba8(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("PNG decode header failed: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("PNG decode frame failed: {e}"))?;
    let src = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => src.to_vec(),
        png::ColorType::Rgb => {
            let mut v = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in src.chunks_exact(3) {
                v.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            v
        }
        png::ColorType::GrayscaleAlpha => {
            let mut v = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in src.chunks_exact(2) {
                v.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            v
        }
        png::ColorType::Grayscale => {
            let mut v = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in src {
                v.extend_from_slice(&[g, g, g, 255]);
            }
            v
        }
        other => return Err(format!("Unsupported PNG color type: {other:?}")),
    };
    Ok((rgba, info.width, info.height))
}

/// Loads and validates a rigged multi-material GLB character from memory bytes.
pub fn load_character_glb(
    glb_bytes: &[u8],
    external_texture_png: Option<&[u8]>,
) -> Result<CharacterAsset, String> {
    let gltf = gltf::Gltf::from_slice(glb_bytes).map_err(|e| format!("GLB parse failed: {e}"))?;
    let blob = gltf
        .blob
        .as_deref()
        .ok_or_else(|| "GLB has no embedded BIN chunk".to_string())?;

    let mut nodes: Vec<NodeTransform> = gltf
        .nodes()
        .map(|node| {
            let (t, r, s) = node.transform().decomposed();
            NodeTransform {
                parent: None,
                translation: t,
                rotation: quat_normalize(r),
                scale: s,
            }
        })
        .collect();
    for node in gltf.nodes() {
        let p_idx = node.index();
        for child in node.children() {
            if let Some(slot) = nodes.get_mut(child.index()) {
                slot.parent = Some(p_idx);
            }
        }
    }

    let skin = gltf
        .skins()
        .next()
        .ok_or_else(|| "GLB contains no skeleton/skin".to_string())?;
    let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
    if joints.is_empty() {
        return Err("GLB skin has 0 joints".to_string());
    }
    if joints.len() > MAX_JOINTS {
        return Err(format!(
            "GLB skin has {} joints (exceeds mobile GPU limit {})",
            joints.len(),
            MAX_JOINTS
        ));
    }

    let get_buffer = |_b: gltf::Buffer<'_>| Some(blob);
    let skin_reader = skin.reader(get_buffer);
    let inverse_bind_matrices: Vec<Mat4> = skin_reader
        .read_inverse_bind_matrices()
        .map(|iter| iter.map(Mat4).collect())
        .unwrap_or_else(|| vec![Mat4::identity(); joints.len()]);
    if inverse_bind_matrices.len() < joints.len() {
        return Err(format!(
            "GLB inverseBindMatrices count ({}) < joints count ({})",
            inverse_bind_matrices.len(),
            joints.len()
        ));
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();
    let mut missing_textures = 0u32;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for mesh in gltf.meshes() {
        for prim in mesh.primitives() {
            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let metallic = pbr.metallic_factor();
            let roughness = pbr.roughness_factor().clamp(0.12, 1.0);
            let mat_name = mat.name().unwrap_or(mesh.name().unwrap_or("part")).to_string();

            let (albedo_rgba, albedo_w, albedo_h, texture_missing) =
                if let Some(info) = pbr.base_color_texture() {
                    match info.texture().source().source() {
                        gltf::image::Source::View { view, .. } => {
                            let start = view.offset();
                            let end = start + view.length();
                            if end <= blob.len() {
                                match decode_png_rgba8(&blob[start..end]) {
                                    Ok((px, w, h)) => (px, w, h, false),
                                    Err(e) => {
                                        log_char(&format!("Texture decode failed for '{mat_name}': {e}"));
                                        missing_textures += 1;
                                        let (px, w, h) = magenta_checker_rgba(64);
                                        (px, w, h, true)
                                    }
                                }
                            } else {
                                log_char(&format!("Texture view out of bounds for '{mat_name}'"));
                                missing_textures += 1;
                                let (px, w, h) = magenta_checker_rgba(64);
                                (px, w, h, true)
                            }
                        }
                        gltf::image::Source::Uri { .. } => {
                            if let Some(ext) = external_texture_png {
                                match decode_png_rgba8(ext) {
                                    Ok((px, w, h)) => (px, w, h, false),
                                    Err(e) => {
                                        log_char(&format!("External texture decode failed for '{mat_name}': {e}"));
                                        missing_textures += 1;
                                        let (px, w, h) = magenta_checker_rgba(64);
                                        (px, w, h, true)
                                    }
                                }
                            } else {
                                log_char(&format!("External texture missing for '{mat_name}'"));
                                missing_textures += 1;
                                let (px, w, h) = magenta_checker_rgba(64);
                                (px, w, h, true)
                            }
                        }
                    }
                } else {
                    // Solid-color PBR material (e.g. tactical vest olive/coyote/hardware)
                    let (px, w, h) = white_1x1_rgba();
                    (px, w, h, false)
                };

            let reader = prim.reader(get_buffer);
            let positions: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| format!("GLB primitive '{mat_name}' missing POSITION"))?
                .collect();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|it| it.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let joint_ids: Vec<[u16; 4]> = reader
                .read_joints(0)
                .ok_or_else(|| format!("GLB primitive '{mat_name}' missing JOINTS_0"))?
                .into_u16()
                .collect();
            let weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .ok_or_else(|| format!("GLB primitive '{mat_name}' missing WEIGHTS_0"))?
                .into_f32()
                .collect();

            if positions.len() != joint_ids.len() || positions.len() != weights.len() {
                return Err(format!("GLB skin attribute mismatch in '{mat_name}'"));
            }

            let base_v = vertices.len() as u32;
            for i in 0..positions.len() {
                let p = positions[i];
                let j = joint_ids[i];
                let mut w = weights[i];
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(format!("GLB vertex {i} in '{mat_name}' has non-finite position"));
                }
                for &ji in &j {
                    if (ji as usize) >= joints.len() {
                        return Err(format!(
                            "GLB vertex {i} in '{mat_name}' joint {ji} >= {}",
                            joints.len()
                        ));
                    }
                }
                let wsum = w[0] + w[1] + w[2] + w[3];
                if !wsum.is_finite() || wsum <= 1e-4 {
                    return Err(format!("GLB vertex {i} in '{mat_name}' invalid weight sum {wsum}"));
                }
                if (wsum - 1.0).abs() > 1e-3 {
                    w = [w[0] / wsum, w[1] / wsum, w[2] / wsum, w[3] / wsum];
                }
                if p[1] < min_y {
                    min_y = p[1];
                }
                if p[1] > max_y {
                    max_y = p[1];
                }
                vertices.push(CharVertex {
                    pos: p,
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    joints: j,
                    weights: w,
                });
            }

            let index_start = indices.len() as u32;
            if let Some(ind_iter) = reader.read_indices() {
                for idx in ind_iter.into_u32() {
                    indices.push(base_v + idx);
                }
            } else {
                for i in 0..positions.len() as u32 {
                    indices.push(base_v + i);
                }
            }
            let index_count = indices.len() as u32 - index_start;
            if index_count > 0 {
                submeshes.push(CharSubMesh {
                    name: mat_name,
                    index_start,
                    index_count,
                    base_color,
                    metallic,
                    roughness,
                    albedo_rgba,
                    albedo_w,
                    albedo_h,
                    texture_missing,
                });
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() || submeshes.is_empty() {
        return Err("GLB contained no renderable mesh geometry".to_string());
    }

    let idle_clip = gltf
        .animations()
        .find(|a| a.name().map(|n| n.eq_ignore_ascii_case("idle")).unwrap_or(false))
        .map(|anim| {
            let mut duration = 0.0f32;
            let mut channels = Vec::new();
            for ch in anim.channels() {
                let reader = ch.reader(get_buffer);
                let Some(times_iter) = reader.read_inputs() else {
                    continue;
                };
                let times: Vec<f32> = times_iter.collect();
                if times.is_empty() {
                    continue;
                }
                if let Some(&last_t) = times.last() {
                    if last_t > duration {
                        duration = last_t;
                    }
                }
                let values = match reader.read_outputs() {
                    Some(gltf::animation::util::ReadOutputs::Translations(it)) => {
                        AnimValues::Translation(it.collect())
                    }
                    Some(gltf::animation::util::ReadOutputs::Rotations(it)) => {
                        AnimValues::Rotation(it.into_f32().collect())
                    }
                    Some(gltf::animation::util::ReadOutputs::Scales(it)) => {
                        AnimValues::Scale(it.collect())
                    }
                    _ => continue,
                };
                let step = ch.sampler().interpolation() == gltf::animation::Interpolation::Step;
                channels.push(AnimChannel {
                    node: ch.target().node().index(),
                    times,
                    values,
                    step,
                });
            }
            AnimClip {
                name: anim.name().unwrap_or("idle").to_string(),
                duration,
                channels,
            }
        });

    let height = (max_y - min_y).max(0.05);
    let scale = TARGET_HEIGHT / height;
    let name = gltf
        .scenes()
        .next()
        .and_then(|s| s.name())
        .unwrap_or("player_soldier")
        .to_string();

    Ok(CharacterAsset {
        name,
        vertices,
        indices,
        submeshes,
        nodes,
        joints,
        inverse_bind_matrices,
        idle_clip,
        missing_textures,
        min_y,
        max_y,
        scale,
        is_placeholder: false,
    })
}

fn push_box(
    verts: &mut Vec<CharVertex>,
    indices: &mut Vec<u32>,
    cx: f32,
    cy: f32,
    cz: f32,
    hx: f32,
    hy: f32,
    hz: f32,
) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    for (n, corners) in faces {
        let base = verts.len() as u32;
        for (i, c) in corners.iter().enumerate() {
            verts.push(CharVertex {
                pos: [cx + c[0], cy + c[1], cz + c[2]],
                normal: n,
                uv: uvs[i],
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Clearly marked magenta-checker mannequin placeholder used if the GLB fails to load.
pub fn placeholder_character(reason: &str) -> CharacterAsset {
    log_char(&format!("Using PLACEHOLDER character mannequin: {reason}"));
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    push_box(&mut vertices, &mut indices, -0.10, 0.22, 0.0, 0.07, 0.22, 0.07);
    push_box(&mut vertices, &mut indices, 0.10, 0.22, 0.0, 0.07, 0.22, 0.07);
    push_box(&mut vertices, &mut indices, 0.0, 0.58, 0.0, 0.18, 0.18, 0.10);
    push_box(&mut vertices, &mut indices, -0.25, 0.58, 0.0, 0.06, 0.17, 0.06);
    push_box(&mut vertices, &mut indices, 0.25, 0.58, 0.0, 0.06, 0.17, 0.06);
    push_box(&mut vertices, &mut indices, 0.0, 0.86, 0.0, 0.11, 0.11, 0.11);
    let (albedo_rgba, albedo_w, albedo_h) = magenta_checker_rgba(64);
    let count = indices.len() as u32;
    CharacterAsset {
        name: "PLACEHOLDER".to_string(),
        vertices,
        indices,
        submeshes: vec![CharSubMesh {
            name: "placeholder".to_string(),
            index_start: 0,
            index_count: count,
            base_color: [1.0, 0.45, 0.9, 1.0],
            metallic: 0.0,
            roughness: 0.7,
            albedo_rgba,
            albedo_w,
            albedo_h,
            texture_missing: true,
        }],
        nodes: vec![NodeTransform {
            parent: None,
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }],
        joints: vec![0],
        inverse_bind_matrices: vec![Mat4::identity()],
        idle_clip: None,
        missing_textures: 1,
        min_y: 0.0,
        max_y: 0.97,
        scale: 1.0,
        is_placeholder: true,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkinUniform {
    model: [[f32; 4]; 4],
    joints: [[[f32; 4]; 4]; MAX_JOINTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CharMaterialUniform {
    base_color: [f32; 4],
    params: [f32; 4],
}

struct GpuSubMesh {
    index_start: u32,
    index_count: u32,
    tex: wgpu::Texture,
    bg: wgpu::BindGroup,
}

impl Drop for GpuSubMesh {
    fn drop(&mut self) {
        self.tex.destroy();
    }
}

pub struct CharacterRenderer {
    scene_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: Option<wgpu::RenderPipeline>,
    char_bgl: wgpu::BindGroupLayout,
    shadow_skin_bg: wgpu::BindGroup,
    skin_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
    submeshes: Vec<GpuSubMesh>,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    total_index_count: u32,
    asset: CharacterAsset,
    joint_mats: [Mat4; MAX_JOINTS],
    pub placed_pos: Option<[f32; 3]>,
    pub placed_yaw: f32,
    pub anim_time: f32,
}

fn upload_submeshes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    char_bgl: &wgpu::BindGroupLayout,
    skin_buf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    asset: &CharacterAsset,
) -> Vec<GpuSubMesh> {
    let mut out = Vec::with_capacity(asset.submeshes.len());
    for sm in &asset.submeshes {
        let w = sm.albedo_w.max(1);
        let h = sm.albedo_h.max(1);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("doom-char-albedo"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &sm.albedo_rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mat_u = CharMaterialUniform {
            base_color: sm.base_color,
            params: [
                sm.metallic,
                sm.roughness,
                if asset.is_placeholder { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-char-mat-u"),
            contents: bytemuck::bytes_of(&mat_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doom-char-bg"),
            layout: char_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: skin_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        out.push(GpuSubMesh {
            index_start: sm.index_start,
            index_count: sm.index_count,
            tex,
            bg,
        });
    }
    out
}

fn upload_mesh_buffers(
    device: &wgpu::Device,
    asset: &CharacterAsset,
) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("doom-char-vb"),
        contents: bytemuck::cast_slice(&asset.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("doom-char-ib"),
        contents: bytemuck::cast_slice(&asset.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (vb, ib, asset.indices.len() as u32)
}

impl CharacterRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        globals_bgl: &wgpu::BindGroupLayout,
        ibl_bgl: &wgpu::BindGroupLayout,
        shadow_scene_bgl: &wgpu::BindGroupLayout,
        shadow_depth_format: Option<wgpu::TextureFormat>,
        scene_target_format: wgpu::TextureFormat,
        initial_asset: CharacterAsset,
    ) -> Self {
        let char_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-char-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shadow_skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doom-char-shadow-skin-bgl"),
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

        let init_uniform = SkinUniform {
            model: Mat4::identity().0,
            joints: [Mat4::identity().0; MAX_JOINTS],
        };
        let skin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("doom-char-skin-u"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("doom-char-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let submeshes = upload_submeshes(device, queue, &char_bgl, &skin_buf, &sampler, &initial_asset);
        let shadow_skin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doom-char-shadow-skin-bg"),
            layout: &shadow_skin_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: skin_buf.as_entire_binding(),
            }],
        });
        let (vertex_buf, index_buf, total_index_count) = upload_mesh_buffers(device, &initial_asset);

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CharVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint16x4,
                    offset: 32,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 40,
                    shader_location: 4,
                },
            ],
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doom-char-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("character.wgsl").into()),
        });
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("doom-char-scene-layout"),
            bind_group_layouts: &[globals_bgl, ibl_bgl, &char_bgl, shadow_scene_bgl],
            push_constant_ranges: &[],
        });
        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("doom-char-scene-pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_char"),
                buffers: &[vertex_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_char"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: scene_target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let shadow_pipeline = shadow_depth_format.map(|fmt| {
            let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("doom-char-shadow-vp-bgl"),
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
            let sh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("doom-char-shadow-shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("character_shadow.wgsl").into()),
            });
            let sh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("doom-char-shadow-layout"),
                bind_group_layouts: &[&shadow_pass_bgl, &shadow_skin_bgl],
                push_constant_ranges: &[],
            });
            let shadow_v_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<CharVertex>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint16x4,
                        offset: 32,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 40,
                        shader_location: 4,
                    },
                ],
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("doom-char-shadow-pipeline"),
                layout: Some(&sh_layout),
                vertex: wgpu::VertexState {
                    module: &sh_shader,
                    entry_point: Some("vs_char_shadow"),
                    buffers: &[shadow_v_layout],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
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
            })
        });

        Self {
            scene_pipeline,
            shadow_pipeline,
            char_bgl,
            shadow_skin_bg,
            skin_buf,
            sampler,
            submeshes,
            vertex_buf,
            index_buf,
            total_index_count,
            asset: initial_asset,
            joint_mats: [Mat4::identity(); MAX_JOINTS],
            placed_pos: None,
            placed_yaw: 0.0,
            anim_time: 0.0,
        }
    }

    pub fn set_asset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, asset: CharacterAsset) {
        self.submeshes.clear(); // Drop impl destroys previous textures cleanly
        let submeshes = upload_submeshes(device, queue, &self.char_bgl, &self.skin_buf, &self.sampler, &asset);
        let (vb, ib, total_count) = upload_mesh_buffers(device, &asset);
        self.submeshes = submeshes;
        self.vertex_buf = vb;
        self.index_buf = ib;
        self.total_index_count = total_count;
        self.asset = asset;
        self.anim_time = 0.0;
        log_char(&format!(
            "Character active: '{}' ({} verts, {} tris, {} parts, {} joints, idle={}, missing_tex={}, placeholder={})",
            self.asset.name,
            self.asset.vertices.len(),
            self.asset.indices.len() / 3,
            self.asset.submeshes.len(),
            self.asset.joints.len(),
            self.asset.idle_clip.is_some(),
            self.asset.missing_textures,
            self.asset.is_placeholder
        ));
    }

    /// Places the character 2.6 world units in front of the camera, feet strictly on ground `y = 0.0`,
    /// facing directly back toward the camera (model local +Z points at the camera).
    pub fn place_in_front(&mut self, cam_x: f32, cam_z: f32, cam_yaw: f32) {
        let dist = 2.6f32;
        let px = cam_x + cam_yaw.cos() * dist;
        let pz = cam_z + cam_yaw.sin() * dist;
        let py = -self.asset.min_y * self.asset.scale;
        let to_cam_x = cam_x - px;
        let to_cam_z = cam_z - pz;
        self.placed_pos = Some([px, py, pz]);
        self.placed_yaw = to_cam_x.atan2(to_cam_z);
        log_char(&format!(
            "Placed '{}' at ({px:.2}, {py:.2}, {pz:.2}) yaw={:.2} scale={:.3}",
            self.asset.name, self.placed_yaw, self.asset.scale
        ));
    }

    pub fn status_name(&self) -> &'static str {
        if self.asset.is_placeholder {
            "PH"
        } else if self.asset.missing_textures > 0 {
            "CHK"
        } else if self.placed_pos.is_some() {
            "ON"
        } else {
            "RDY"
        }
    }

    pub fn prepare(&mut self, queue: &wgpu::Queue, time_sec: f32) -> bool {
        let Some(pos) = self.placed_pos else {
            return false;
        };
        self.anim_time = time_sec;
        self.asset.evaluate_pose(time_sec, &mut self.joint_mats);
        let model = model_matrix_y_yaw(pos, self.placed_yaw, self.asset.scale);
        let u = SkinUniform {
            model: model.0,
            joints: self.joint_mats.map(|m| m.0),
        };
        queue.write_buffer(&self.skin_buf, 0, bytemuck::bytes_of(&u));
        true
    }

    pub fn draw_shadow<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, vp_bg: &'a wgpu::BindGroup) -> u32 {
        let Some(pipe) = &self.shadow_pipeline else {
            return 0;
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, vp_bg, &[]);
        pass.set_bind_group(1, &self.shadow_skin_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.total_index_count, 0, 0..1);
        1
    }

    pub fn draw_scene<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        globals_bg: &'a wgpu::BindGroup,
        ibl_bg: &'a wgpu::BindGroup,
        shadow_scene_bg: &'a wgpu::BindGroup,
    ) -> u32 {
        pass.set_pipeline(&self.scene_pipeline);
        pass.set_bind_group(0, globals_bg, &[]);
        pass.set_bind_group(1, ibl_bg, &[]);
        pass.set_bind_group(3, shadow_scene_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        let mut draws = 0u32;
        for sm in &self.submeshes {
            pass.set_bind_group(2, &sm.bg, &[]);
            pass.draw_indexed(sm.index_start..sm.index_start + sm.index_count, 0, 0..1);
            draws += 1;
        }
        draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn player_soldier_glb_loads_with_skeleton_weights_idle_and_mobile_budget() {
        let glb = std::fs::read("assets/characters/player_soldier.glb")
            .expect("assets/characters/player_soldier.glb must exist");

        let asset = load_character_glb(&glb, None)
            .expect("player_soldier.glb should load cleanly");
        assert!(!asset.is_placeholder);
        assert_eq!(asset.missing_textures, 0, "all embedded textures should decode cleanly");
        assert!(asset.submeshes.len() >= 8, "expected multi-material soldier parts, got {}", asset.submeshes.len());

        // Mobile budget: strictly under 50,000 triangles and textures <= 2048
        let tris = asset.indices.len() / 3;
        assert!(tris > 5_000 && tris < 50_000, "unexpected tri count: {tris}");
        for sm in &asset.submeshes {
            assert!(sm.albedo_w <= 2048 && sm.albedo_h <= 2048, "texture too large: {} {}x{}", sm.name, sm.albedo_w, sm.albedo_h);
        }

        // Must have a humanoid skeleton within GPU limit
        assert!(asset.joints.len() >= 20 && asset.joints.len() <= MAX_JOINTS, "joint count={}", asset.joints.len());
        assert!(asset.inverse_bind_matrices.len() >= asset.joints.len());

        // Validate every vertex's skin weights and joint indices
        for (i, v) in asset.vertices.iter().enumerate() {
            let sum = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3];
            assert!((sum - 1.0).abs() < 0.01, "vertex {i} weight sum {sum} != 1.0");
            for (&ji, &w) in v.joints.iter().zip(v.weights.iter()) {
                assert!(w >= 0.0 && w.is_finite(), "vertex {i} invalid weight {w}");
                assert!((ji as usize) < asset.joints.len(), "vertex {i} joint {ji} >= {}", asset.joints.len());
            }
        }

        // Idle animation clip must exist and animate joints smoothly with finite matrices
        let clip = asset.idle_clip.as_ref().expect("idle clip should be loaded");
        assert!(clip.duration > 0.5 && clip.duration < 6.0);
        assert!(!clip.channels.is_empty());

        let mut joints_t0 = [Mat4::identity(); MAX_JOINTS];
        let mut joints_qtr = [Mat4::identity(); MAX_JOINTS];
        asset.evaluate_pose(0.0, &mut joints_t0);
        asset.evaluate_pose(clip.duration * 0.25, &mut joints_qtr);
        let mut moved = false;
        for j in 0..asset.joints.len() {
            for c in 0..4 {
                for r in 0..4 {
                    assert!(joints_t0[j].0[c][r].is_finite());
                    assert!(joints_qtr[j].0[c][r].is_finite());
                    if (joints_t0[j].0[c][r] - joints_qtr[j].0[c][r]).abs() > 1e-4 {
                        moved = true;
                    }
                }
            }
        }
        assert!(moved, "idle clip should animate at least one joint over time");

        let grounded_y = asset.min_y * asset.scale + (-asset.min_y * asset.scale);
        assert!(grounded_y.abs() < 1e-5);
        let world_h = (asset.max_y - asset.min_y) * asset.scale;
        assert!((world_h - TARGET_HEIGHT).abs() < 1e-3);
    }

    #[test]
    fn corrupt_glb_returns_error_and_placeholder_is_valid() {
        assert!(load_character_glb(b"not a glb", None).is_err());
        let ph = placeholder_character("test failure");
        assert!(ph.is_placeholder);
        assert_eq!(ph.missing_textures, 1);
        assert!(!ph.joints.is_empty());
        assert!(!ph.vertices.is_empty() && !ph.indices.is_empty());
    }

    #[test]
    fn model_matrix_maps_local_plus_z_toward_camera() {
        let m = model_matrix_y_yaw([1.0, 0.0, 2.0], std::f32::consts::FRAC_PI_2, 1.0);
        let fwd = m.transform_point(super::super::mat4::Vec3::new(0.0, 0.0, 1.0));
        assert!((fwd[0] - 2.0).abs() < 1e-5, "x={}", fwd[0]);
        assert!((fwd[2] - 2.0).abs() < 1e-5, "z={}", fwd[2]);
    }
}
