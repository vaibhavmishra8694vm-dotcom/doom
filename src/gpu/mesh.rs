//! Phase 1 real 3D world geometry mesher for wgpu.
//!
//! Converts `world::World` chunks into indexed 3D triangle meshes with:
//! - Extruded variable-height walls with hidden-face culling against neighbors
//! - Real wall top caps (visible when jumping or looking past low cover)
//! - Recessed lava channels with trench lip faces
//! - Sliding 3D doors
//! - Clearly marked Phase 1 geometric placeholder volumes for props/enemies
//!   (to be replaced by rigged, animated glTF models in Phase 4)
//!
//! Coordinate mapping from 2D game world `(wx, wy)` to right-handed Y-up 3D:
//! - `X = wx` (East)
//! - `Y = height` (Up)
//! - `Z = wy` (South)

use bytemuck::{Pod, Zeroable};

use crate::entities::{EnemyKind, ProjKind, PropKind};
use crate::game::Game;
use crate::textures::{FloorTex, WallTex};
use crate::world::{district_style, TileKind, World, CHUNK_SIZE};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Linear-ish RGB color tint + material flag in `.w` (1.0 = standard lit, 0.25 = night-glow window, 0.0 = always emissive)
    pub color: [f32; 4],
    /// Unit tangent along +U in `.xyz`; handedness (+1/-1) for OpenGL `nor_gl` bitangent in `.w`
    pub tangent: [f32; 4],
    /// PBR texture array layer (`0=ground, 1=concrete, 2=brick, 3=metal`)
    pub mat_id: u32,
}

impl Vertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32x4,
            4 => Float32x4,
            5 => Uint32,
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        }
    }
}

pub const LAVA_DEPTH: f32 = -0.14;
/// World-space UV density: 1 full 512x512 texture tile per 2 world units.
pub const UV_WORLD_SCALE: f32 = 0.5;
/// Distance threshold switching buildings from full modular detail (`lod=0`) to low-poly (`lod=1`).
pub const BUILDING_LOD_DIST: f32 = 24.0;
/// Hysteresis band preventing LOD popping at `BUILDING_LOD_DIST`.
pub const BUILDING_LOD_HYSTERESIS: f32 = 3.0;
/// Distance threshold switching props, trees, and distant enemies to low-poly silhouettes.
pub const PROP_LOD_DIST: f32 = 16.0;
/// Hysteresis band for prop/tree/character LOD switches.
pub const PROP_LOD_HYSTERESIS: f32 = 2.5;

/// Frustum + shadow-aware culling parameters shared between dynamic mesh builder and renderer.
#[derive(Clone, Copy, Debug)]
pub struct CullContext {
    pub cam_frustum: super::mat4::Frustum,
    pub shadow_frustum: Option<super::mat4::Frustum>,
    pub max_dist: f32,
}

impl CullContext {
    /// Returns `true` if the sphere is visible directly OR still inside the shadow frustum.
    #[inline]
    pub fn is_visible_or_casts_shadow(&self, center: [f32; 3], radius: f32) -> bool {
        if self.cam_frustum.intersects_sphere(center, radius) {
            return true;
        }
        if let Some(sf) = &self.shadow_frustum {
            if sf.intersects_sphere(center, radius) {
                return true;
            }
        }
        false
    }
}

pub use super::buildings::{build_instanced_rooftop_unit_mesh, BuildingInstance};
use super::buildings::{
    emit_barrel, emit_building_face, emit_door_frame, emit_pine_tree, emit_roof_details,
    emit_street_lamp, push_box_closed, push_octahedron, push_prism, Face,
};
use super::pbr::{MAT_BRICK, MAT_CONCRETE, MAT_GROUND, MAT_METAL};

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-6 {
        [1.0, 0.0, 0.0]
    } else {
        [v[0] / l, v[1] / l, v[2] / l]
    }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Compute orthogonal unit tangent along `+U` and handedness (`+1/-1`) so
/// `B_up = cross(N, T) * tangent.w` aligns with OpenGL `nor_gl` `+Y` (which is `-V`).
#[inline]
pub(crate) fn compute_tangent(
    p0: [f32; 3],
    p1: [f32; 3],
    p3: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv3: [f32; 2],
    normal: [f32; 3],
) -> [f32; 4] {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    let du1 = uv1[0] - uv0[0];
    let dv1 = -(uv1[1] - uv0[1]); // OpenGL image +Y is -V
    let du2 = uv3[0] - uv0[0];
    let dv2 = -(uv3[1] - uv0[1]);
    let det = du1 * dv2 - du2 * dv1;
    let (raw_t, raw_b) = if det.abs() > 1e-8 {
        let inv = 1.0 / det;
        (
            [
                (dv2 * e1[0] - dv1 * e2[0]) * inv,
                (dv2 * e1[1] - dv1 * e2[1]) * inv,
                (dv2 * e1[2] - dv1 * e2[2]) * inv,
            ],
            [
                (-du2 * e1[0] + du1 * e2[0]) * inv,
                (-du2 * e1[1] + du1 * e2[1]) * inv,
                (-du2 * e1[2] + du1 * e2[2]) * inv,
            ],
        )
    } else {
        let fallback_t = if normal[1].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            cross3([0.0, 1.0, 0.0], normal)
        };
        (fallback_t, cross3(normal, fallback_t))
    };
    let n = normalize3(normal);
    let ndt = dot3(n, raw_t);
    let ortho_t = normalize3([
        raw_t[0] - n[0] * ndt,
        raw_t[1] - n[1] * ndt,
        raw_t[2] - n[2] * ndt,
    ]);
    let handed = if dot3(cross3(n, ortho_t), raw_b) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    [ortho_t[0], ortho_t[1], ortho_t[2], handed]
}

/// Tag all vertices emitted since `start` with a specific PBR material array layer.
#[inline]
pub(crate) fn tag_mat_range(verts: &mut [Vertex], start: usize, mat_id: u32) {
    for v in &mut verts[start..] {
        v.mat_id = mat_id;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_quad_uv(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    uv3: [f32; 2],
    color: [f32; 4],
    mat_id: u32,
) {
    let tangent = compute_tangent(p0, p1, p3, uv0, uv1, uv3, normal);
    let base = verts.len() as u32;
    verts.push(Vertex { pos: p0, normal, uv: uv0, color, tangent, mat_id });
    verts.push(Vertex { pos: p1, normal, uv: uv1, color, tangent, mat_id });
    verts.push(Vertex { pos: p2, normal, uv: uv2, color, tangent, mat_id });
    verts.push(Vertex { pos: p3, normal, uv: uv3, color, tangent, mat_id });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_quad(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    uv_max: [f32; 2],
    color: [f32; 4],
) {
    push_quad_uv(
        verts,
        indices,
        p0,
        p1,
        p2,
        p3,
        normal,
        [0.0, uv_max[1]],
        [uv_max[0], uv_max[1]],
        [uv_max[0], 0.0],
        [0.0, 0.0],
        color,
        MAT_CONCRETE,
    );
}

/// Push an axis-aligned 3D box `[x0..x1, y0..y1, z0..z1]` with world-scaled UVs.
pub fn push_box(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    z1: f32,
    color: [f32; 4],
) {
    let w = ((x1 - x0).max(0.01)) * UV_WORLD_SCALE;
    let h = ((y1 - y0).max(0.01)) * UV_WORLD_SCALE;
    let d = ((z1 - z0).max(0.01)) * UV_WORLD_SCALE;
    // +Y top
    push_quad(verts, indices, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0.0, 1.0, 0.0], [w, d], color);
    // -Z north
    push_quad(verts, indices, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0.0, 0.0, -1.0], [w, h], color);
    // +Z south
    push_quad(verts, indices, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0.0, 0.0, 1.0], [w, h], color);
    // -X west
    push_quad(verts, indices, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1.0, 0.0, 0.0], [d, h], color);
    // +X east
    push_quad(verts, indices, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1.0, 0.0, 0.0], [d, h], color);
}

#[inline]
pub(crate) fn floor_mat_id(floor: FloorTex) -> u32 {
    match floor {
        FloorTex::SteelGrate => MAT_METAL,
        _ => MAT_GROUND,
    }
}

#[inline]
pub(crate) fn wall_mat_id(tex: WallTex) -> u32 {
    match tex {
        WallTex::CrimsonBrick | WallTex::MossyRuin => MAT_BRICK,
        WallTex::SteelBunker | WallTex::DoorSteel => MAT_METAL,
        _ => MAT_CONCRETE,
    }
}

/// Light albedo tint multipliers preserving real PBR texture color & detail.
#[inline]
fn floor_color(floor: FloorTex) -> [f32; 4] {
    match floor {
        FloorTex::AshGround => [0.82, 0.78, 0.78, 1.0],
        FloorTex::DirtRoad => [0.76, 0.78, 0.82, 1.0],
        FloorTex::CrimsonFlagstone => [0.92, 0.62, 0.58, 1.0],
        FloorTex::SteelGrate => [0.88, 0.92, 0.98, 1.0],
        FloorTex::MossSoil => [0.58, 0.78, 0.56, 1.0],
        FloorTex::LavaPool => [1.0, 0.36, 0.06, 0.0], // unlit/emissive lava
    }
}

#[inline]
fn wall_color(tex: WallTex) -> [f32; 4] {
    match tex {
        WallTex::CrimsonBrick => [0.95, 0.72, 0.66, 1.0],
        WallTex::ObsidianStone => [0.46, 0.44, 0.56, 1.0],
        WallTex::SteelBunker => [0.92, 0.96, 1.0, 1.0],
        WallTex::MossyRuin => [0.72, 0.84, 0.68, 1.0],
        WallTex::CrackedConcrete => [0.90, 0.89, 0.88, 1.0],
        WallTex::DoorSteel => [1.0, 0.86, 0.66, 1.0],
        WallTex::WoodCrate => [0.96, 0.68, 0.40, 1.0],
        WallTex::RunePillar => [0.58, 0.38, 0.52, 1.0],
    }
}

#[inline]
fn tile_surface_height(kind: TileKind) -> f32 {
    match kind {
        TileKind::Wall { height, .. } => height,
        TileKind::Lava => LAVA_DEPTH,
        TileKind::Empty | TileKind::Door { .. } => 0.0,
    }
}

/// Build static 3D world geometry for one `16x16` chunk using modular 3D buildings,
/// recessed windows, doors, balconies, roof edges/parapets, sidewalk curbs, and street props.
pub fn build_chunk_mesh(world: &World, cx: i32, cy: i32) -> (Vec<Vertex>, Vec<u32>) {
    let (verts, indices, _) = build_chunk_mesh_lod(world, cx, cy, 0);
    (verts, indices)
}

/// Build static 3D world geometry at the requested LOD (`0` = near modular detail, `1` = far low-poly).
/// Returns `(vertices, indices, rooftop_instances)` where `rooftop_instances` reuse a single shared mesh.
pub fn build_chunk_mesh_lod(
    world: &World,
    cx: i32,
    cy: i32,
    lod: u8,
) -> (Vec<Vertex>, Vec<u32>, Vec<BuildingInstance>) {
    let mut verts = Vec::with_capacity(if lod == 0 { 2048 } else { 768 });
    let mut indices = Vec::with_capacity(if lod == 0 { 3072 } else { 1024 });
    let mut instances = Vec::new();

    for ly in 0..CHUNK_SIZE {
        for lx in 0..CHUNK_SIZE {
            let wx = cx * CHUNK_SIZE + lx;
            let wy = cy * CHUNK_SIZE + ly;
            let tile = world.tile_at(wx, wy);

            let x0 = wx as f32;
            let x1 = (wx + 1) as f32;
            let z0 = wy as f32;
            let z1 = (wy + 1) as f32;

            match tile.kind {
                TileKind::Wall { tex, height } => {
                    let col = wall_color(tex);
                    let mat = wall_mat_id(tex);
                    let style = district_style(world.seed, wx, wy);
                    let s = UV_WORLD_SCALE;
                    let start = verts.len();
                    if let Some(inst) = emit_roof_details(
                        &mut verts, &mut indices, world.seed, wx, wy, tex, height, col, style, lod,
                    ) {
                        instances.push(inst);
                    }
                    tag_mat_range(&mut verts, start, mat);

                    // Emit side faces with continuous world-space UVs (no stretching on large/tall walls)
                    let h_n = tile_surface_height(world.tile_at(wx, wy - 1).kind);
                    if h_n < height {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x1, h_n, z0], [x0, h_n, z0], [x0, height, z0], [x1, height, z0],
                            [0.0, 0.0, -1.0],
                            [x1 * s, -h_n * s], [x0 * s, -h_n * s], [x0 * s, -height * s], [x1 * s, -height * s],
                            col, mat,
                        );
                        let fs = verts.len();
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_n, Face::North, style, lod);
                        tag_mat_range(&mut verts, fs, mat);
                    }
                    let h_s = tile_surface_height(world.tile_at(wx, wy + 1).kind);
                    if h_s < height {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x0, h_s, z1], [x1, h_s, z1], [x1, height, z1], [x0, height, z1],
                            [0.0, 0.0, 1.0],
                            [x0 * s, -h_s * s], [x1 * s, -h_s * s], [x1 * s, -height * s], [x0 * s, -height * s],
                            col, mat,
                        );
                        let fs = verts.len();
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_s, Face::South, style, lod);
                        tag_mat_range(&mut verts, fs, mat);
                    }
                    let h_w = tile_surface_height(world.tile_at(wx - 1, wy).kind);
                    if h_w < height {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x0, h_w, z0], [x0, h_w, z1], [x0, height, z1], [x0, height, z0],
                            [-1.0, 0.0, 0.0],
                            [z0 * s, -h_w * s], [z1 * s, -h_w * s], [z1 * s, -height * s], [z0 * s, -height * s],
                            col, mat,
                        );
                        let fs = verts.len();
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_w, Face::West, style, lod);
                        tag_mat_range(&mut verts, fs, mat);
                    }
                    let h_e = tile_surface_height(world.tile_at(wx + 1, wy).kind);
                    if h_e < height {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x1, h_e, z1], [x1, h_e, z0], [x1, height, z0], [x1, height, z1],
                            [1.0, 0.0, 0.0],
                            [z1 * s, -h_e * s], [z0 * s, -h_e * s], [z0 * s, -height * s], [z1 * s, -height * s],
                            col, mat,
                        );
                        let fs = verts.len();
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_e, Face::East, style, lod);
                        tag_mat_range(&mut verts, fs, mat);
                    }
                }
                TileKind::Lava => {
                    let col = floor_color(FloorTex::LavaPool);
                    let s = UV_WORLD_SCALE;
                    push_quad_uv(
                        &mut verts, &mut indices,
                        [x0, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z0],
                        [0.0, 1.0, 0.0],
                        [x0 * s, z1 * s], [x1 * s, z1 * s], [x1 * s, z0 * s], [x0 * s, z0 * s],
                        col, MAT_GROUND,
                    );
                }
                TileKind::Empty | TileKind::Door { .. } => {
                    let mut col = floor_color(tile.floor);
                    if ((wx + wy) & 1) == 0 {
                        col[0] *= 0.94;
                        col[1] *= 0.94;
                        col[2] *= 0.94;
                    }
                    let mat = floor_mat_id(tile.floor);
                    let s = UV_WORLD_SCALE;
                    let h00 = world.terrain_height(x0, z0);
                    let h10 = world.terrain_height(x1, z0);
                    let h11 = world.terrain_height(x1, z1);
                    let h01 = world.terrain_height(x0, z1);
                    if h00 == 0.0 && h10 == 0.0 && h11 == 0.0 && h01 == 0.0 {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x0, 0.0, z1], [x1, 0.0, z1], [x1, 0.0, z0], [x0, 0.0, z0],
                            [0.0, 1.0, 0.0],
                            [x0 * s, z1 * s], [x1 * s, z1 * s], [x1 * s, z0 * s], [x0 * s, z0 * s],
                            col, mat,
                        );
                    } else {
                        let p0 = [x0, h01, z1];
                        let p1 = [x1, h11, z1];
                        let p2 = [x1, h10, z0];
                        let p3 = [x0, h00, z0];
                        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                        let e2 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
                        let n = normalize3(cross3(e1, e2));
                        push_quad_uv(
                            &mut verts, &mut indices,
                            p0, p1, p2, p3,
                            n,
                            [x0 * s, z1 * s], [x1 * s, z1 * s], [x1 * s, z0 * s], [x0 * s, z0 * s],
                            col, mat,
                        );
                    }

                    // Trench lip walls down to recessed lava neighbors
                    let lip_col = [0.48, 0.36, 0.32, 1.0];
                    if matches!(world.tile_at(wx, wy - 1).kind, TileKind::Lava) {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x1, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z0], [x0, 0.0, z0], [x1, 0.0, z0],
                            [0.0, 0.0, -1.0],
                            [x1 * s, -LAVA_DEPTH * s], [x0 * s, -LAVA_DEPTH * s], [x0 * s, 0.0], [x1 * s, 0.0],
                            lip_col, MAT_CONCRETE,
                        );
                    }
                    if matches!(world.tile_at(wx, wy + 1).kind, TileKind::Lava) {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x0, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z1], [x1, 0.0, z1], [x0, 0.0, z1],
                            [0.0, 0.0, 1.0],
                            [x0 * s, -LAVA_DEPTH * s], [x1 * s, -LAVA_DEPTH * s], [x1 * s, 0.0], [x0 * s, 0.0],
                            lip_col, MAT_CONCRETE,
                        );
                    }
                    if matches!(world.tile_at(wx - 1, wy).kind, TileKind::Lava) {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x0, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z1], [x0, 0.0, z1], [x0, 0.0, z0],
                            [-1.0, 0.0, 0.0],
                            [z0 * s, -LAVA_DEPTH * s], [z1 * s, -LAVA_DEPTH * s], [z1 * s, 0.0], [z0 * s, 0.0],
                            lip_col, MAT_CONCRETE,
                        );
                    }
                    if matches!(world.tile_at(wx + 1, wy).kind, TileKind::Lava) {
                        push_quad_uv(
                            &mut verts, &mut indices,
                            [x1, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z0], [x1, 0.0, z0], [x1, 0.0, z1],
                            [1.0, 0.0, 0.0],
                            [z1 * s, -LAVA_DEPTH * s], [z0 * s, -LAVA_DEPTH * s], [z0 * s, 0.0], [z1 * s, 0.0],
                            lip_col, MAT_CONCRETE,
                        );
                    }
                }
            }
        }
    }

    // Emit flat painted lane markings, zebra crossings, raised footpaths & curbs from RoadGraph.
    emit_road_surfaces(&mut verts, &mut indices, world, cx, cy);

    (verts, indices, instances)
}

fn emit_road_surfaces(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    world: &World,
    cx: i32,
    cy: i32,
) {
    let min_x = (cx * CHUNK_SIZE) as f32;
    let max_x = min_x + CHUNK_SIZE as f32;
    let min_z = (cy * CHUNK_SIZE) as f32;
    let max_z = min_z + CHUNK_SIZE as f32;
    let y = crate::roads::LANE_MARK_Y;
    let ch = crate::roads::CURB_HEIGHT;
    let fw = crate::roads::FOOTPATH_WIDTH;
    let s = UV_WORLD_SCALE;

    let dash_col = [0.95, 0.78, 0.18, 1.0];
    let edge_col = [0.88, 0.89, 0.86, 1.0];
    let path_col = [0.68, 0.69, 0.72, 1.0];
    let curb_col = [0.56, 0.57, 0.60, 1.0];
    let half_w = 0.055f32;
    let edge_hw = 0.045f32;

    let emit_flat = |vs: &mut Vec<Vertex>, is: &mut Vec<u32>, x0: f32, z0: f32, x1: f32, z1: f32, py: f32, col: [f32; 4]| {
        let cx0 = x0.max(min_x);
        let cx1 = x1.min(max_x);
        let cz0 = z0.max(min_z);
        let cz1 = z1.min(max_z);
        if cx1 <= cx0 || cz1 <= cz0 {
            return;
        }
        push_quad_uv(
            vs, is,
            [cx0, py, cz1], [cx1, py, cz1], [cx1, py, cz0], [cx0, py, cz0],
            [0.0, 1.0, 0.0],
            [cx0 * s, cz1 * s], [cx1 * s, cz1 * s], [cx1 * s, cz0 * s], [cx0 * s, cz0 * s],
            col, MAT_CONCRETE,
        );
    };

    let emit_curb_wall = |vs: &mut Vec<Vertex>, is: &mut Vec<u32>, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3]| {
        push_quad_uv(
            vs, is, p0, p1, p2, p3, n,
            [0.0, 0.0], [1.0, 0.0], [1.0, 0.15], [0.0, 0.15],
            curb_col, MAT_CONCRETE,
        );
    };

    for e in &world.roads.edges {
        let (Some(a), Some(b)) = (world.roads.node(e.from), world.roads.node(e.to)) else {
            continue;
        };
        let hw = e.width * 0.5;
        let nhw_a = world.roads.node_half_width(e.from);
        let nhw_b = world.roads.node_half_width(e.to);

        if (a.y - b.y).abs() < 1e-3 {
            let (left_n, right_n, nhw_l, nhw_r) = if a.x <= b.x { (a, b, nhw_a, nhw_b) } else { (b, a, nhw_b, nhw_a) };
            let span_x0 = left_n.x + nhw_l;
            let span_x1 = right_n.x - nhw_r;
            let edge_z_off = (hw - 0.16).max(0.2);

            // Solid white edge lines
            emit_flat(verts, indices, span_x0, a.y - edge_z_off - edge_hw, span_x1, a.y - edge_z_off + edge_hw, y, edge_col);
            emit_flat(verts, indices, span_x0, a.y + edge_z_off - edge_hw, span_x1, a.y + edge_z_off + edge_hw, y, edge_col);

            // Zebra crossings at each junction approach
            for (zx0, zx1) in [(span_x0 + 0.12, span_x0 + 0.72), (span_x1 - 0.72, span_x1 - 0.12)] {
                if zx1 > zx0 {
                    let stripe_n = 5;
                    let step = (e.width - 0.40) / stripe_n as f32;
                    for si in 0..stripe_n {
                        let sz = a.y - hw + 0.20 + si as f32 * step;
                        emit_flat(verts, indices, zx0, sz, zx1, sz + step * 0.52, y, edge_col);
                    }
                }
            }

            // Dashed yellow centerline (stops before zebra crossings)
            let mut t = span_x0 + 1.1;
            while t + 1.1 <= span_x1 - 1.1 {
                emit_flat(verts, indices, t, a.y - half_w, t + 1.1, a.y + half_w, y, dash_col);
                t += 2.2;
            }

            // Raised footpaths + curb walls along north & south edges
            let cx0 = span_x0.max(min_x);
            let cx1 = span_x1.min(max_x);
            if cx1 > cx0 {
                // North footpath (z in [a.y - hw - fw, a.y - hw])
                emit_flat(verts, indices, span_x0, a.y - hw - fw, span_x1, a.y - hw, ch, path_col);
                if a.y - hw >= min_z && a.y - hw <= max_z {
                    emit_curb_wall(verts, indices, [cx0, 0.0, a.y - hw], [cx1, 0.0, a.y - hw], [cx1, ch, a.y - hw], [cx0, ch, a.y - hw], [0.0, 0.0, 1.0]);
                }
                // South footpath (z in [a.y + hw, a.y + hw + fw])
                emit_flat(verts, indices, span_x0, a.y + hw, span_x1, a.y + hw + fw, ch, path_col);
                if a.y + hw >= min_z && a.y + hw <= max_z {
                    emit_curb_wall(verts, indices, [cx1, 0.0, a.y + hw], [cx0, 0.0, a.y + hw], [cx0, ch, a.y + hw], [cx1, ch, a.y + hw], [0.0, 0.0, -1.0]);
                }
            }
        } else if (a.x - b.x).abs() < 1e-3 {
            let (top_n, bot_n, nhw_t, nhw_b) = if a.y <= b.y { (a, b, nhw_a, nhw_b) } else { (b, a, nhw_b, nhw_a) };
            let span_z0 = top_n.y + nhw_t;
            let span_z1 = bot_n.y - nhw_b;
            let edge_x_off = (hw - 0.16).max(0.2);

            emit_flat(verts, indices, a.x - edge_x_off - edge_hw, span_z0, a.x - edge_x_off + edge_hw, span_z1, y, edge_col);
            emit_flat(verts, indices, a.x + edge_x_off - edge_hw, span_z0, a.x + edge_x_off + edge_hw, span_z1, y, edge_col);

            // Zebra crossings
            for (zz0, zz1) in [(span_z0 + 0.12, span_z0 + 0.72), (span_z1 - 0.72, span_z1 - 0.12)] {
                if zz1 > zz0 {
                    let stripe_n = 5;
                    let step = (e.width - 0.40) / stripe_n as f32;
                    for si in 0..stripe_n {
                        let sx = a.x - hw + 0.20 + si as f32 * step;
                        emit_flat(verts, indices, sx, zz0, sx + step * 0.52, zz1, y, edge_col);
                    }
                }
            }

            let mut t = span_z0 + 1.1;
            while t + 1.1 <= span_z1 - 1.1 {
                emit_flat(verts, indices, a.x - half_w, t, a.x + half_w, t + 1.1, y, dash_col);
                t += 2.2;
            }

            let cz0 = span_z0.max(min_z);
            let cz1 = span_z1.min(max_z);
            if cz1 > cz0 {
                // West footpath
                emit_flat(verts, indices, a.x - hw - fw, span_z0, a.x - hw, span_z1, ch, path_col);
                if a.x - hw >= min_x && a.x - hw <= max_x {
                    emit_curb_wall(verts, indices, [a.x - hw, 0.0, cz1], [a.x - hw, 0.0, cz0], [a.x - hw, ch, cz0], [a.x - hw, ch, cz1], [1.0, 0.0, 0.0]);
                }
                // East footpath
                emit_flat(verts, indices, a.x + hw, span_z0, a.x + hw + fw, span_z1, ch, path_col);
                if a.x + hw >= min_x && a.x + hw <= max_x {
                    emit_curb_wall(verts, indices, [a.x + hw, 0.0, cz0], [a.x + hw, 0.0, cz1], [a.x + hw, ch, cz1], [a.x + hw, ch, cz0], [-1.0, 0.0, 0.0]);
                }
            }
        }
    }

    // 4 non-overlapping raised footpath corner pads at every intersection node
    for n in &world.roads.nodes {
        let hw = world.roads.node_half_width(n.id);
        for sx in [-1.0f32, 1.0f32] {
            for sz in [-1.0f32, 1.0f32] {
                let x0 = if sx < 0.0 { n.x - hw - fw } else { n.x + hw };
                let x1 = x0 + fw;
                let z0 = if sz < 0.0 { n.y - hw - fw } else { n.y + hw };
                let z1 = z0 + fw;
                emit_flat(verts, indices, x0, z0, x1, z1, ch, path_col);
            }
        }
    }
}

/// Build dynamic 3D geometry: framed sliding doors, modular street props,
/// pickups, and clearly marked placeholder silhouettes for enemies/corpses/projectiles
/// (to be replaced with rigged glTF models in a later phase).
pub fn build_dynamic_mesh(game: &Game, verts: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    build_dynamic_mesh_culled(game, None, verts, indices);
}

/// Builds dynamic 3D geometry with optional camera+shadow frustum culling, quality-preset
/// distance culling, and low-poly distant LODs for trees, props, traffic signals, and characters.
pub fn build_dynamic_mesh_culled(
    game: &Game,
    cull: Option<&CullContext>,
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    verts.clear();
    indices.clear();

    let px = game.player.x;
    let py = game.player.y;
    let max_d = cull.map_or(42.0, |c| c.max_dist);
    let cull_d2 = max_d * max_d;
    let lod_d2 = (PROP_LOD_DIST + PROP_LOD_HYSTERESIS).powi(2);

    let keep = |x: f32, y_h: f32, z: f32, r: f32| -> bool {
        if let Some(c) = cull {
            c.is_visible_or_casts_shadow([x, y_h, z], r)
        } else {
            true
        }
    };

    // 1. Real 3D sliding doors near player with stepped steel frames & beacons
    let ptx = px.floor() as i32;
    let pty = py.floor() as i32;
    let door_r = (max_d.ceil() as i32).clamp(8, 36);
    for dy in -door_r..=door_r {
        for dx in -door_r..=door_r {
            let wx = ptx + dx;
            let wy = pty + dy;
            if let TileKind::Door { open } = game.world.tile_at(wx, wy).kind {
                if !keep(wx as f32 + 0.5, 0.7, wy as f32 + 0.5, 1.3) {
                    continue;
                }
                let slide = open.clamp(0.0, 1.0) * 0.92;
                let ns_walls = matches!(game.world.tile_at(wx, wy - 1).kind, TileKind::Wall { .. })
                    || matches!(game.world.tile_at(wx, wy + 1).kind, TileKind::Wall { .. });
                let ds = verts.len();
                emit_door_frame(verts, indices, wx as f32, wy as f32, ns_walls);
                let door_col = wall_color(WallTex::DoorSteel);
                if ns_walls {
                    let x0 = wx as f32 + 0.42;
                    let x1 = wx as f32 + 0.58;
                    let z0 = wy as f32 + slide;
                    let z1 = z0 + (1.0 - slide).max(0.08);
                    push_box_closed(verts, indices, x0, x1, 0.0, 1.2, z0, z1, door_col);
                } else {
                    let z0 = wy as f32 + 0.42;
                    let z1 = wy as f32 + 0.58;
                    let x0 = wx as f32 + slide;
                    let x1 = x0 + (1.0 - slide).max(0.08);
                    push_box_closed(verts, indices, x0, x1, 0.0, 1.2, z0, z1, door_col);
                }
                tag_mat_range(verts, ds, MAT_METAL);
            }
        }
    }

    // 2. Modular procedural 3D street props & pickups (frustum+shadow culled, LOD near/far)
    for prop in &game.props {
        if !prop.active {
            continue;
        }
        let d2 = (prop.x - px).powi(2) + (prop.y - py).powi(2);
        if d2 > cull_d2 {
            continue;
        }
        let bound_r = match prop.kind {
            PropKind::PineTree | PropKind::Portal => 1.8,
            _ => 0.9,
        };
        if !keep(prop.x, 0.7, prop.y, bound_r) {
            continue;
        }
        let far_lod = d2 > lod_d2;
        let x = prop.x;
        let z = prop.y;
        let bob = (game.time * 3.2 + prop.bob_seed).sin() * 0.06;
        let ps = verts.len();
        match prop.kind {
            PropKind::Barrel => {
                if far_lod {
                    push_prism(verts, indices, x, z, 0.0, 0.68, 0.23, 0.23, 5, [0.76, 0.14, 0.12, 1.0], true);
                } else {
                    emit_barrel(verts, indices, x, z);
                }
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::Torch => {
                let pulse = 0.90 + (game.time * 6.0 + prop.bob_seed).sin() * 0.12;
                if far_lod {
                    push_box_closed(verts, indices, x - 0.04, x + 0.04, 0.0, 1.22, z - 0.04, z + 0.04, [0.12, 0.13, 0.16, 1.0]);
                    push_box_closed(verts, indices, x - 0.09, x + 0.09, 1.22, 1.40, z - 0.09, z + 0.09, [1.0 * pulse, 0.62 * pulse, 0.22 * pulse, 0.0]);
                } else {
                    emit_street_lamp(verts, indices, x, z, pulse);
                }
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::Portal => {
                let obs = [0.42, 0.34, 0.52, 1.0];
                let trim = [0.68, 0.58, 0.78, 1.0];
                push_box_closed(verts, indices, x - 0.80, x - 0.44, 0.0, 0.18, z - 0.26, z + 0.26, trim);
                push_box_closed(verts, indices, x + 0.44, x + 0.80, 0.0, 0.18, z - 0.26, z + 0.26, trim);
                push_box_closed(verts, indices, x - 0.72, x - 0.50, 0.18, 1.72, z - 0.20, z + 0.20, obs);
                push_box_closed(verts, indices, x + 0.50, x + 0.72, 0.18, 1.72, z - 0.20, z + 0.20, obs);
                push_box_closed(verts, indices, x - 0.78, x - 0.44, 1.62, 1.76, z - 0.24, z + 0.24, trim);
                push_box_closed(verts, indices, x + 0.44, x + 0.78, 1.62, 1.76, z - 0.24, z + 0.24, trim);
                push_box_closed(verts, indices, x - 0.82, x + 0.82, 1.76, 1.98, z - 0.25, z + 0.25, obs);
                push_box_closed(verts, indices, x - 0.18, x + 0.18, 1.70, 2.08, z - 0.28, z + 0.28, trim);
                let pulse = 0.85 + (game.time * 4.5).sin() * 0.18;
                push_box_closed(
                    verts, indices,
                    x - 0.50, x + 0.50, 0.08, 1.72, z - 0.04, z + 0.04,
                    [0.95 * pulse, 0.16, 0.60 * pulse, 0.0],
                );
                tag_mat_range(verts, ps, MAT_CONCRETE);
            }
            PropKind::Shrine => {
                push_prism(verts, indices, x, z, 0.0, 0.18, 0.36, 0.32, if far_lod { 5 } else { 8 }, [0.76, 0.78, 0.82, 1.0], true);
                push_prism(verts, indices, x, z, 0.18, 0.44, 0.26, 0.22, if far_lod { 5 } else { 8 }, [0.88, 0.90, 0.94, 1.0], true);
                push_octahedron(verts, indices, x, 0.82 + bob, z, 0.18, 0.30, [0.18, 0.95, 0.54, 0.0]);
                tag_mat_range(verts, ps, MAT_CONCRETE);
            }
            PropKind::PineTree => {
                if far_lod {
                    // Low-poly distant tree: trunk box + 4-sided pyramid canopy
                    push_box_closed(verts, indices, x - 0.10, x + 0.10, 0.0, 0.82, z - 0.10, z + 0.10, [0.24, 0.15, 0.10, 1.0]);
                    push_prism(verts, indices, x, z, 0.70, 2.28, 0.66, 0.04, 4, [0.13, 0.28, 0.16, 1.0], true);
                } else {
                    emit_pine_tree(verts, indices, x, z);
                }
                tag_mat_range(verts, ps, MAT_GROUND);
            }
            PropKind::Medkit => {
                push_box_closed(verts, indices, x - 0.22, x + 0.22, 0.18 + bob, 0.42 + bob, z - 0.15, z + 0.15, [0.95, 0.96, 0.98, 1.0]);
                push_box_closed(verts, indices, x - 0.04, x + 0.04, 0.22 + bob, 0.38 + bob, z - 0.17, z + 0.17, [0.92, 0.12, 0.12, 0.0]);
                push_box_closed(verts, indices, x - 0.10, x + 0.10, 0.27 + bob, 0.33 + bob, z - 0.17, z + 0.17, [0.92, 0.12, 0.12, 0.0]);
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::AmmoBox => {
                push_box_closed(verts, indices, x - 0.22, x + 0.22, 0.16 + bob, 0.40 + bob, z - 0.16, z + 0.16, [0.64, 0.78, 0.48, 1.0]);
                push_box_closed(verts, indices, x - 0.24, x + 0.24, 0.38 + bob, 0.44 + bob, z - 0.18, z + 0.18, [0.54, 0.68, 0.40, 1.0]);
                push_box_closed(verts, indices, x - 0.06, x + 0.06, 0.26 + bob, 0.38 + bob, z - 0.19, z + 0.19, [0.95, 0.78, 0.30, 1.0]);
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::ArmorShard => {
                push_octahedron(verts, indices, x, 0.38 + bob, z, 0.17, 0.24, [0.20, 0.72, 1.0, 0.0]);
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::PlasmaCell => {
                let segs = if far_lod { 5 } else { 8 };
                push_prism(verts, indices, x, z, 0.18 + bob, 0.24 + bob, 0.15, 0.15, segs, [0.76, 0.80, 0.88, 1.0], true);
                push_prism(verts, indices, x, z, 0.24 + bob, 0.48 + bob, 0.12, 0.12, segs, [0.16, 0.92, 1.0, 0.0], false);
                push_prism(verts, indices, x, z, 0.48 + bob, 0.54 + bob, 0.15, 0.15, segs, [0.76, 0.80, 0.88, 1.0], true);
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::HellCore => {
                push_octahedron(verts, indices, x, 0.52 + bob, z, 0.22, 0.30, [1.0, 0.78, 0.22, 0.0]);
                tag_mat_range(verts, ps, MAT_METAL);
            }
            PropKind::Corpse => {
                push_prism(verts, indices, x, z, 0.0, 0.09, 0.34, 0.26, 6, [0.68, 0.18, 0.18, 1.0], true);
                tag_mat_range(verts, ps, MAT_GROUND);
            }
        }
    }

    // 2b. Traffic signals at 3-way/4-way junctions (high-detail near, low-poly LOD far)
    for pole in game.world.roads.signal_poles() {
        let d2 = (pole.x - px).powi(2) + (pole.y - py).powi(2);
        if d2 > cull_d2 || !keep(pole.x, 1.1, pole.y, 1.5) {
            continue;
        }
        let color = game.world.roads.pole_color_at(pole, game.time);
        let base_y = crate::roads::CURB_HEIGHT;
        let top_y = crate::roads::SIGNAL_POLE_HEIGHT;
        let pole_col = [0.22, 0.24, 0.27, 1.0];
        let house_col = [0.10, 0.11, 0.13, 1.0];
        let dim = [0.12, 0.10, 0.10, 1.0];
        let red_c = if color == crate::roads::SignalColor::Red { [1.0, 0.16, 0.10, 0.0] } else { dim };
        let yel_c = if color == crate::roads::SignalColor::Yellow { [1.0, 0.78, 0.12, 0.0] } else { dim };
        let grn_c = if color == crate::roads::SignalColor::Green { [0.14, 1.0, 0.34, 0.0] } else { dim };

        let ss = verts.len();
        if d2 <= crate::roads::SIGNAL_LOD_DIST * crate::roads::SIGNAL_LOD_DIST {
            push_prism(verts, indices, pole.x, pole.y, base_y, top_y, 0.065, 0.055, 6, pole_col, true);
            let hx = pole.x + pole.dir_x * 0.26;
            let hz = pole.y + pole.dir_y * 0.26;
            let ax0 = pole.x.min(hx) - 0.03;
            let ax1 = pole.x.max(hx) + 0.03;
            let az0 = pole.y.min(hz) - 0.03;
            let az1 = pole.y.max(hz) + 0.03;
            push_box_closed(verts, indices, ax0, ax1, top_y - 0.12, top_y - 0.05, az0, az1, pole_col);
            push_box_closed(verts, indices, hx - 0.09, hx + 0.09, top_y - 0.56, top_y - 0.02, hz - 0.09, hz + 0.09, house_col);
            tag_mat_range(verts, ss, MAT_METAL);

            let ls = verts.len();
            push_box_closed(verts, indices, hx - 0.06, hx + 0.06, top_y - 0.18, top_y - 0.08, hz - 0.105, hz + 0.105, red_c);
            push_box_closed(verts, indices, hx - 0.06, hx + 0.06, top_y - 0.34, top_y - 0.24, hz - 0.105, hz + 0.105, yel_c);
            push_box_closed(verts, indices, hx - 0.06, hx + 0.06, top_y - 0.50, top_y - 0.40, hz - 0.105, hz + 0.105, grn_c);
            tag_mat_range(verts, ls, MAT_METAL);
        } else {
            push_box_closed(verts, indices, pole.x - 0.055, pole.x + 0.055, base_y, top_y - 0.22, pole.y - 0.055, pole.y + 0.055, pole_col);
            let active_c = match color {
                crate::roads::SignalColor::Red => red_c,
                crate::roads::SignalColor::Yellow => yel_c,
                crate::roads::SignalColor::Green => grn_c,
            };
            push_box_closed(verts, indices, pole.x - 0.10, pole.x + 0.10, top_y - 0.26, top_y, pole.y - 0.10, pole.y + 0.10, active_c);
            tag_mat_range(verts, ss, MAT_METAL);
        }
    }

    // 3. Enemies (frustum+shadow culled; multi-part near, single low-poly silhouette far)
    for e in &game.enemies {
        let d2 = (e.x - px).powi(2) + (e.y - py).powi(2);
        if d2 > cull_d2 || !keep(e.x, 0.7, e.y, 1.3) {
            continue;
        }
        let r = e.kind.radius();
        let h = match e.kind {
            EnemyKind::Imp => 0.95,
            EnemyKind::Stalker => 1.08,
            EnemyKind::Brute => 1.30,
            EnemyKind::Boss => 1.85,
        };
        let mut col = match e.kind {
            EnemyKind::Imp => [0.95, 0.36, 0.28, 1.0],
            EnemyKind::Stalker => [0.92, 0.88, 0.82, 1.0],
            EnemyKind::Brute => [0.72, 0.78, 0.86, 1.0],
            EnemyKind::Boss => [0.90, 0.22, 0.34, 1.0],
        };
        let mut eye_col = match e.kind {
            EnemyKind::Imp => [1.0, 0.66, 0.16, 0.0],
            EnemyKind::Stalker => [0.95, 0.22, 0.22, 0.0],
            EnemyKind::Brute => [1.0, 0.38, 0.12, 0.0],
            EnemyKind::Boss => [1.0, 0.18, 0.42, 0.0],
        };
        if e.hurt_flash > 0.1 {
            col = [1.0, 0.88, 0.78, 0.0];
            eye_col = [1.0, 1.0, 0.92, 0.0];
        }
        let es = verts.len();
        if d2 > lod_d2 {
            push_prism(verts, indices, e.x, e.y, 0.0, h, r * 0.85, r * 0.55, 5, col, true);
            push_prism(verts, indices, e.x, e.y, h * 0.80, h * 0.90, r * 0.62, r * 0.58, 5, eye_col, false);
        } else {
            push_prism(verts, indices, e.x, e.y, 0.0, h * 0.46, r * 0.72, r * 0.92, 6, col, true);
            push_prism(verts, indices, e.x, e.y, h * 0.46, h * 0.78, r * 0.98, r * 0.76, 6, col, true);
            push_prism(verts, indices, e.x, e.y, h * 0.78, h, r * 0.56, r * 0.42, 6, col, true);
            push_prism(verts, indices, e.x, e.y, h * 0.84, h * 0.91, r * 0.58, r * 0.56, 6, eye_col, false);
        }
        tag_mat_range(verts, es, MAT_METAL);
    }

    // 4. Projectiles (faceted glowing octahedrons)
    for pr in &game.projectiles {
        let col = match pr.kind {
            ProjKind::Plasma => [0.22, 0.92, 1.0, 0.0],
            ProjKind::Rocket => [1.0, 0.56, 0.12, 0.0],
            ProjKind::Fireball => [1.0, 0.42, 0.08, 0.0],
            ProjKind::BruteBolt => [1.0, 0.22, 0.16, 0.0],
        };
        push_octahedron(verts, indices, pr.x, 0.45, pr.y, 0.11, 0.12, col);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::pbr::MAT_COUNT;
    use crate::world::World;

    fn assert_valid_outward_mesh(verts: &[Vertex], indices: &[u32], label: &str) {
        assert!(!verts.is_empty(), "{label}: empty vertices");
        assert!(!indices.is_empty(), "{label}: empty indices");
        assert_eq!(indices.len() % 3, 0, "{label}: indices not multiple of 3");
        for (vi, v) in verts.iter().enumerate() {
            assert!(
                v.pos.iter().all(|c| c.is_finite())
                    && v.normal.iter().all(|c| c.is_finite())
                    && v.tangent.iter().all(|c| c.is_finite()),
                "{label}: non-finite vertex at {vi}"
            );
            let tlen = (v.tangent[0] * v.tangent[0] + v.tangent[1] * v.tangent[1] + v.tangent[2] * v.tangent[2]).sqrt();
            assert!((tlen - 1.0).abs() < 0.02, "{label}: non-unit tangent at {vi} (len={tlen})");
            let ortho = (v.tangent[0] * v.normal[0] + v.tangent[1] * v.normal[1] + v.tangent[2] * v.normal[2]).abs();
            assert!(ortho < 0.02, "{label}: tangent not orthogonal to normal at {vi} (dot={ortho})");
            assert!(v.mat_id < MAT_COUNT, "{label}: invalid mat_id {} at {vi}", v.mat_id);
        }
        for &idx in indices {
            assert!((idx as usize) < verts.len(), "{label}: out-of-range index {idx}");
        }
        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let v0 = verts[tri[0] as usize];
            let v1 = verts[tri[1] as usize];
            let v2 = verts[tri[2] as usize];
            let e1 = [v1.pos[0] - v0.pos[0], v1.pos[1] - v0.pos[1], v1.pos[2] - v0.pos[2]];
            let e2 = [v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1], v2.pos[2] - v0.pos[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let dot = cx * v0.normal[0] + cy * v0.normal[1] + cz * v0.normal[2];
            assert!(dot > 0.0, "{label}: tri {ti} winding disagrees with normal (dot={dot})");
        }
    }

    #[test]
    fn chunk_mesh_has_valid_indices_and_outward_normals() {
        let world = World::new(0xD00D_2026);
        let (verts, indices) = build_chunk_mesh(&world, 0, 0);
        assert_valid_outward_mesh(&verts, &indices, "chunk(0,0)");
        assert!(indices.len() / 3 > 100, "expected rich modular chunk geometry");
    }

    #[test]
    fn procedural_prop_helpers_have_valid_outward_winding() {
        let (mut v, mut i) = (Vec::new(), Vec::new());

        emit_street_lamp(&mut v, &mut i, 0.5, 0.5, 1.0);
        assert_valid_outward_mesh(&v, &i, "emit_street_lamp");

        v.clear();
        i.clear();
        emit_barrel(&mut v, &mut i, 0.0, 0.0);
        assert_valid_outward_mesh(&v, &i, "emit_barrel");

        v.clear();
        i.clear();
        emit_pine_tree(&mut v, &mut i, 1.0, -1.0);
        assert_valid_outward_mesh(&v, &i, "emit_pine_tree");

        v.clear();
        i.clear();
        emit_door_frame(&mut v, &mut i, 2.0, 3.0, true);
        emit_door_frame(&mut v, &mut i, 4.0, 5.0, false);
        assert_valid_outward_mesh(&v, &i, "emit_door_frame");

        v.clear();
        i.clear();
        push_octahedron(&mut v, &mut i, 0.0, 0.5, 0.0, 0.2, 0.3, [1.0, 0.5, 0.2, 0.0]);
        assert_valid_outward_mesh(&v, &i, "push_octahedron");

        let (rv, ri) = build_instanced_rooftop_unit_mesh();
        assert_valid_outward_mesh(&rv, &ri, "instanced_rooftop_unit");
    }

    #[test]
    fn varied_buildings_lod_and_instancing_work() {
        let mut world = World::new(0xD00D_2026);
        world.ensure_chunks_around(24.5, 8.5, 2);
        let mut found_building_chunk = false;
        let mut total_instances = 0usize;
        for &(cx, cy) in world.chunks.keys() {
            let (v0a, i0a, inst_a) = build_chunk_mesh_lod(&world, cx, cy, 0);
            let (v0b, i0b, inst_b) = build_chunk_mesh_lod(&world, cx, cy, 0);
            let (v1, i1, inst_far) = build_chunk_mesh_lod(&world, cx, cy, 1);
            assert_eq!(v0a.len(), v0b.len(), "near chunk verts must be deterministic");
            assert_eq!(i0a, i0b, "near chunk mesh must be deterministic");
            assert_eq!(inst_a, inst_b, "rooftop instances must be deterministic");
            assert!(inst_far.is_empty(), "far LOD should omit instanced rooftop units");
            total_instances += inst_a.len();
            if v0a.len() > v1.len() && i0a.len() > i1.len() {
                assert_valid_outward_mesh(&v0a, &i0a, "chunk lod0");
                assert_valid_outward_mesh(&v1, &i1, "chunk lod1");
                found_building_chunk = true;
            }
        }
        assert!(found_building_chunk, "expected at least one building chunk where lod0 > lod1");
        assert!(total_instances > 0, "expected shared instanced rooftop HVAC units on tall buildings");
    }

    #[test]
    fn terrain_chunk_edges_match_with_valid_normals() {
        let mut world = World::new(77);
        world.ensure_chunks_around(80.0, 80.0, 1);
        let (v_left, i_left, _) = build_chunk_mesh_lod(&world, 4, 4, 0);
        let (v_right, i_right, _) = build_chunk_mesh_lod(&world, 5, 4, 0);
        assert_valid_outward_mesh(&v_left, &i_left, "hills chunk(4,4)");
        assert_valid_outward_mesh(&v_right, &i_right, "hills chunk(5,4)");
        // Border x = 80.0 must match identically across chunk (4,4) and (5,4)
        let mut checked = 0usize;
        for vl in &v_left {
            if (vl.pos[0] - 80.0).abs() < 1e-4 && vl.normal[1] > 0.5 && vl.pos[1] > 0.0 {
                let matched = v_right.iter().any(|vr| {
                    (vr.pos[0] - 80.0).abs() < 1e-4
                        && (vr.pos[2] - vl.pos[2]).abs() < 1e-4
                        && (vr.pos[1] - vl.pos[1]).abs() < 1e-4
                });
                assert!(matched, "seam mismatch at z={} y={}", vl.pos[2], vl.pos[1]);
                checked += 1;
            }
        }
        assert!(checked > 0, "expected non-flat hill border vertices to verify seam");
    }
}
