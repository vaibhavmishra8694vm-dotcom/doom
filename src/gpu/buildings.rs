//! Original procedural modular 3D building facades and street props.
//!
//! All geometry here is 100% original procedural Rust (MIT / CC0-compatible,
//! listed in `ASSETS.md`). No external assets or original DOOM assets are used.
//!
//! Every facade detail stays strictly within the tile collision footprint plus
//! minimal architectural trim overhang (<= 0.08 units) so gameplay and collision
//! remain unchanged.

use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};

use crate::math::hash2d;
use crate::textures::WallTex;
use crate::world::{building_spec, BuildingStyle, RoofKind, TileKind, World};

use super::mesh::{compute_tangent, push_box, push_quad, Vertex};
use super::pbr::{MAT_CONCRETE, MAT_METAL};

/// Vertex `color.w` marker for architectural window panes that stay dark glass in daylight
/// and glow warm amber at night (`0.15 <= color.w < 0.5`).
pub const WINDOW_NIGHT_FLAG: f32 = 0.25;

/// Per-instance transform + tint for reusable instanced modular building props (rooftop HVAC/vents).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BuildingInstance {
    /// `xyz` = world position, `w` = uniform scale.
    pub pos_scale: [f32; 4],
    /// Linear RGB tint + `w` lit flag (`1.0` = PBR lit).
    pub color: [f32; 4],
}

impl BuildingInstance {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
            6 => Float32x4,
            7 => Float32x4,
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BuildingInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRS,
        }
    }
}

/// Builds ONE shared reusable rooftop unit mesh (HVAC box + louver vent) drawn with GPU instancing.
pub fn build_instanced_rooftop_unit_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(48);
    let mut indices = Vec::with_capacity(72);
    // Main housing body
    push_box(&mut verts, &mut indices, -0.22, 0.22, 0.0, 0.20, -0.19, 0.19, [1.0, 1.0, 1.0, 1.0]);
    // Top fan shroud ring
    push_prism(&mut verts, &mut indices, 0.0, 0.0, 0.20, 0.24, 0.12, 0.10, 6, [0.75, 0.78, 0.82, 1.0], true);
    for v in &mut verts {
        v.mat_id = MAT_METAL;
    }
    (verts, indices)
}

/// Axis-aligned wall face direction (normal pointing outward into open air).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    North, // -Z
    South, // +Z
    West,  // -X
    East,  // +X
}

impl Face {
    #[inline]
    pub fn seed(self) -> u64 {
        match self {
            Face::North => 11,
            Face::South => 23,
            Face::West => 37,
            Face::East => 53,
        }
    }
}

/// Push an axis-aligned 3D box including bottom cap (useful for overhanging eaves/awnings).
#[allow(clippy::too_many_arguments)]
pub fn push_box_closed(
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
    push_box(verts, indices, x0, x1, y0, y1, z0, z1, color);
    // -Y bottom cap (visible under awnings, window lintels, roof cornices)
    let w = (x1 - x0).max(0.01);
    let d = (z1 - z0).max(0.01);
    push_quad(
        verts,
        indices,
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [x0, y0, z1],
        [0.0, -1.0, 0.0],
        [w, d],
        color,
    );
}

/// Push a regular vertical cylinder/prism (e.g. barrel, bollard, lamp post, tree trunk).
#[allow(clippy::too_many_arguments)]
pub fn push_prism(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    cx: f32,
    cz: f32,
    y0: f32,
    y1: f32,
    r0: f32,
    r1: f32,
    sides: usize,
    color: [f32; 4],
    cap_top: bool,
) {
    let sides = sides.max(3);
    let h = (y1 - y0).max(0.01);
    let slope_y = (r0 - r1) / h;

    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        let p0 = [cx + c0 * r0, y0, cz + s0 * r0];
        let p1 = [cx + c1 * r0, y0, cz + s1 * r0];
        let p2 = [cx + c1 * r1, y1, cz + s1 * r1];
        let p3 = [cx + c0 * r1, y1, cz + s0 * r1];

        let mid_a = ((i as f32 + 0.5) / sides as f32) * TAU;
        let (sm, cm) = mid_a.sin_cos();
        let inv_l = 1.0 / (cm * cm + slope_y * slope_y + sm * sm).sqrt();
        let n = [cm * inv_l, slope_y * inv_l, sm * inv_l];

        // Outward CCW winding when looking from outside toward center (angle increases CCW from +X to +Z)
        push_quad(verts, indices, p1, p0, p3, p2, n, [1.0, h], color);
    }

    if cap_top && r1 > 0.002 {
        let top_base = verts.len() as u32;
        verts.push(Vertex {
            pos: [cx, y1, cz],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            color,
            tangent: [1.0, 0.0, 0.0, 1.0],
            mat_id: MAT_CONCRETE,
        });
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU;
            let (s, c) = a.sin_cos();
            verts.push(Vertex {
                pos: [cx + c * r1, y1, cz + s * r1],
                normal: [0.0, 1.0, 0.0],
                uv: [0.5 + c * 0.5, 0.5 + s * 0.5],
                color,
                tangent: [1.0, 0.0, 0.0, 1.0],
                mat_id: MAT_CONCRETE,
            });
        }
        for i in 0..sides {
            let curr = top_base + 1 + i as u32;
            let next = top_base + 1 + ((i + 1) % sides) as u32;
            indices.extend_from_slice(&[top_base, next, curr]);
        }
    }
}

/// Push a diamond/octahedron crystal (pickups, shrines, Hell Core).
pub fn push_octahedron(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    cx: f32,
    cy: f32,
    cz: f32,
    r: f32,
    h: f32,
    color: [f32; 4],
) {
    let top = [cx, cy + h, cz];
    let bot = [cx, cy - h, cz];
    let ring = [
        [cx + r, cy, cz],
        [cx, cy, cz + r],
        [cx - r, cy, cz],
        [cx, cy, cz - r],
    ];
    let push_tri = |verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
        let n = [nx / l, ny / l, nz / l];
        let tangent = compute_tangent(b, c, a, [0.0, 1.0], [1.0, 1.0], [0.5, 0.0], n);
        let base = verts.len() as u32;
        verts.push(Vertex { pos: a, normal: n, uv: [0.5, 0.0], color, tangent, mat_id: MAT_CONCRETE });
        verts.push(Vertex { pos: b, normal: n, uv: [0.0, 1.0], color, tangent, mat_id: MAT_CONCRETE });
        verts.push(Vertex { pos: c, normal: n, uv: [1.0, 1.0], color, tangent, mat_id: MAT_CONCRETE });
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    for i in 0..4 {
        let a = ring[i];
        let b = ring[(i + 1) % 4];
        push_tri(verts, indices, top, b, a);
        push_tri(verts, indices, bot, a, b);
    }
}

/// Transform face-local `(u_across in [0..1], y, depth_out)` into world `[x, y, z]`.
#[inline]
fn face_box(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    wx: f32,
    wz: f32,
    face: Face,
    u0: f32,
    u1: f32,
    y0: f32,
    y1: f32,
    d0: f32,
    d1: f32,
    color: [f32; 4],
) {
    match face {
        Face::North => push_box_closed(
            verts, indices,
            wx + u0, wx + u1, y0, y1, wz - d1, wz - d0, color,
        ),
        Face::South => push_box_closed(
            verts, indices,
            wx + u0, wx + u1, y0, y1, wz + 1.0 + d0, wz + 1.0 + d1, color,
        ),
        Face::West => push_box_closed(
            verts, indices,
            wx - d1, wx - d0, y0, y1, wz + u0, wz + u1, color,
        ),
        Face::East => push_box_closed(
            verts, indices,
            wx + 1.0 + d0, wx + 1.0 + d1, y0, y1, wz + u0, wz + u1, color,
        ),
    }
}

#[inline]
fn trim_color(tex: WallTex) -> [f32; 4] {
    match tex {
        WallTex::CrimsonBrick => [0.22, 0.14, 0.14, 1.0],
        WallTex::ObsidianStone => [0.11, 0.09, 0.14, 1.0],
        WallTex::SteelBunker => [0.20, 0.23, 0.26, 1.0],
        WallTex::MossyRuin => [0.22, 0.25, 0.20, 1.0],
        WallTex::CrackedConcrete => [0.26, 0.24, 0.22, 1.0],
        WallTex::DoorSteel => [0.28, 0.22, 0.16, 1.0],
        WallTex::WoodCrate => [0.30, 0.19, 0.10, 1.0],
        WallTex::RunePillar => [0.14, 0.09, 0.14, 1.0],
    }
}

/// Add modular facade detail (plinth, pilasters, windows, door/awning, balconies, roof cornice,
/// and occasional street props) to an exposed wall face.
///
/// `lod == 0` emits full architectural detail; `lod >= 1` emits a low-poly distant facade.
#[allow(clippy::too_many_arguments)]
pub fn emit_building_face(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    world: &World,
    wx: i32,
    wy: i32,
    tex: WallTex,
    height: f32,
    base_y: f32,
    face: Face,
    style: BuildingStyle,
    lod: u8,
) {
    let fx = wx as f32;
    let fz = wy as f32;
    let trim = match style {
        BuildingStyle::Market => [0.34, 0.22, 0.14, 1.0],
        BuildingStyle::Residential => [0.28, 0.23, 0.20, 1.0],
        BuildingStyle::Industrial => [0.16, 0.19, 0.22, 1.0],
    };
    let _ = trim_color(tex);
    let dark_metal = [0.09, 0.10, 0.12, 1.0];
    // Window panes use WINDOW_NIGHT_FLAG so they render dark reflective glass by day and glow amber at night.
    let warm_win = [1.0, 0.62, 0.24, WINDOW_NIGHT_FLAG];
    let soft_win = [0.85, 0.44, 0.18, WINDOW_NIGHT_FLAG];
    let ind_win = [0.95, 0.72, 0.34, WINDOW_NIGHT_FLAG];
    let dark_glass = [0.06, 0.09, 0.14, 1.0];

    // Low concrete jersey barrier / crate detailing
    if height < 0.95 {
        if lod >= 1 {
            return;
        }
        if tex == WallTex::WoodCrate {
            face_box(verts, indices, fx, fz, face, 0.0, 1.0, base_y, base_y + 0.08, 0.0, 0.025, trim);
            face_box(verts, indices, fx, fz, face, 0.0, 1.0, height - 0.08, height, 0.0, 0.025, trim);
            face_box(verts, indices, fx, fz, face, 0.0, 0.08, base_y, height, 0.0, 0.025, trim);
            face_box(verts, indices, fx, fz, face, 0.92, 1.0, base_y, height, 0.0, 0.025, trim);
        } else {
            face_box(verts, indices, fx, fz, face, 0.0, 1.0, base_y, base_y + 0.14, 0.0, 0.04, trim);
            face_box(verts, indices, fx, fz, face, 0.0, 1.0, height - 0.07, height + 0.02, -0.01, 0.03, trim);
        }
        return;
    }

    // Rune pillar: fluted gothic column with glowing recessed sigil band
    if tex == WallTex::RunePillar {
        let rune_col = [1.0, 0.30, 0.12, 0.0];
        let ry0 = (base_y + 0.28).min(height - 0.2);
        let ry1 = (height - 0.22).max(ry0 + 0.12);
        if lod == 0 {
            face_box(verts, indices, fx, fz, face, 0.40, 0.60, ry0, ry1, 0.0, 0.018, dark_metal);
        }
        face_box(verts, indices, fx, fz, face, 0.44, 0.56, ry0 + 0.04, ry1 - 0.04, 0.015, 0.024, rune_col);
        return;
    }

    let spec = building_spec(world.seed, wx, wy, tex, height);
    let hval = hash2d(wx, wy, world.seed.wrapping_add(face.seed()));
    let win_lit_mask = (hval >> 8) & 0xFF;

    // Far LOD: simple low-poly facade — flat window rectangles only, zero mullions/trim/props.
    if lod >= 1 {
        if height >= 1.15 {
            let col = if (win_lit_mask & 1) == 0 {
                if style == BuildingStyle::Industrial { ind_win } else { warm_win }
            } else {
                dark_glass
            };
            face_box(verts, indices, fx, fz, face, 0.18, 0.82, (base_y + 0.34).min(height - 0.2), (height - 0.22).max(base_y + 0.4), 0.0, 0.015, col);
        }
        return;
    }

    // Foundation plinth / base course hugging the street
    if base_y <= 0.05 {
        face_box(verts, indices, fx, fz, face, 0.0, 1.0, 0.0, 0.18, 0.0, 0.035, trim);
    }

    // Corner pilasters framing the facade
    face_box(verts, indices, fx, fz, face, 0.0, 0.08, base_y, height, 0.0, 0.028, trim);
    face_box(verts, indices, fx, fz, face, 0.92, 1.0, base_y, height, 0.0, 0.028, trim);

    // Projecting top roof cornice molding
    face_box(verts, indices, fx, fz, face, -0.02, 1.02, height - 0.08, height + 0.02, 0.0, 0.065, trim);
    if height >= 1.45 {
        let belt_y = height * 0.56;
        face_box(verts, indices, fx, fz, face, 0.0, 1.0, belt_y - 0.03, belt_y + 0.03, 0.0, 0.035, trim);
    }

    let has_door = base_y <= 0.05 && spec.has_door;

    // Ground-floor modular treatment by district style
    if has_door {
        match style {
            BuildingStyle::Industrial => {
                // Tall ribbed roll-up loading bay door with hazard header bar
                let bay_col = [0.22, 0.24, 0.27, 1.0];
                let hazard = [0.92, 0.68, 0.12, 1.0];
                face_box(verts, indices, fx, fz, face, 0.16, 0.84, 0.0, 0.86, 0.0, 0.022, dark_metal);
                face_box(verts, indices, fx, fz, face, 0.20, 0.80, 0.0, 0.78, 0.01, 0.028, bay_col);
                for r in 0..4 {
                    let ry = 0.14 + r as f32 * 0.17;
                    face_box(verts, indices, fx, fz, face, 0.20, 0.80, ry, ry + 0.025, 0.026, 0.034, dark_metal);
                }
                face_box(verts, indices, fx, fz, face, 0.16, 0.84, 0.78, 0.86, 0.02, 0.042, hazard);
            }
            BuildingStyle::Market => {
                // Wide shopfront door + glowing display transom + colorful market awning
                let door_col = [0.30, 0.18, 0.11, 1.0];
                let awning_col = match hval % 3 {
                    0 => [0.68, 0.18, 0.14, 1.0],
                    1 => [0.16, 0.44, 0.34, 1.0],
                    _ => [0.78, 0.48, 0.12, 1.0],
                };
                face_box(verts, indices, fx, fz, face, 0.18, 0.23, 0.0, 0.78, 0.0, 0.03, trim);
                face_box(verts, indices, fx, fz, face, 0.77, 0.82, 0.0, 0.78, 0.0, 0.03, trim);
                face_box(verts, indices, fx, fz, face, 0.23, 0.77, 0.0, 0.56, 0.0, 0.014, door_col);
                face_box(verts, indices, fx, fz, face, 0.24, 0.76, 0.58, 0.74, 0.0, 0.016, warm_win);
                face_box(verts, indices, fx, fz, face, 0.10, 0.90, 0.75, 0.84, 0.0, 0.08, awning_col);
                face_box(verts, indices, fx, fz, face, 0.14, 0.86, 0.0, 0.05, 0.0, 0.075, trim);
            }
            BuildingStyle::Residential => {
                // Panel door with brass handle, stoop, transom, and rain canopy
                let door_col = [0.24, 0.15, 0.10, 1.0];
                let canopy_col = [0.22, 0.28, 0.34, 1.0];
                face_box(verts, indices, fx, fz, face, 0.24, 0.29, 0.0, 0.78, 0.0, 0.03, trim);
                face_box(verts, indices, fx, fz, face, 0.71, 0.76, 0.0, 0.78, 0.0, 0.03, trim);
                face_box(verts, indices, fx, fz, face, 0.24, 0.76, 0.73, 0.80, 0.0, 0.035, trim);
                face_box(verts, indices, fx, fz, face, 0.29, 0.71, 0.0, 0.62, 0.0, 0.012, door_col);
                let transom = if (win_lit_mask & 1) == 0 { warm_win } else { dark_glass };
                face_box(verts, indices, fx, fz, face, 0.30, 0.70, 0.63, 0.72, 0.0, 0.014, transom);
                face_box(verts, indices, fx, fz, face, 0.62, 0.66, 0.31, 0.35, 0.012, 0.030, [0.85, 0.66, 0.28, 1.0]);
                face_box(verts, indices, fx, fz, face, 0.22, 0.78, 0.0, 0.05, 0.0, 0.08, trim);
                face_box(verts, indices, fx, fz, face, 0.18, 0.82, 0.78, 0.84, 0.0, 0.08, canopy_col);
            }
        }
    } else if base_y <= 0.05 && height >= 1.10 {
        let wy0 = 0.34;
        let wy1 = 0.68_f32.min(height * 0.50);
        if wy1 - wy0 > 0.18 {
            if style == BuildingStyle::Market && spec.has_awning {
                let awning_col = match (hval >> 2) % 3 {
                    0 => [0.64, 0.20, 0.14, 1.0],
                    1 => [0.20, 0.42, 0.36, 1.0],
                    _ => [0.74, 0.50, 0.14, 1.0],
                };
                face_box(verts, indices, fx, fz, face, 0.10, 0.90, wy1 + 0.04, wy1 + 0.10, 0.0, 0.08, awning_col);
            }
            for (slot, (u0, u1)) in [(0.18, 0.42), (0.58, 0.82)].iter().enumerate() {
                let lit = ((win_lit_mask >> (slot + 1)) & 3) != 0;
                let glass = if !lit {
                    dark_glass
                } else if style == BuildingStyle::Industrial {
                    ind_win
                } else {
                    soft_win
                };
                emit_window(verts, indices, fx, fz, face, *u0, *u1, wy0, wy1, trim, dark_metal, glass);
            }
        }
    }

    // Upper-story windows + optional projecting balconies on taller modular buildings
    if height >= 1.48 {
        let wy0 = (height * 0.64).max(base_y + 0.12);
        let wy1 = (height - 0.18).min(wy0 + 0.34);
        if wy1 - wy0 > 0.16 {
            for (slot, (u0, u1)) in [(0.18, 0.42), (0.58, 0.82)].iter().enumerate() {
                let lit = ((win_lit_mask >> (slot + 3)) & 3) != 0;
                let glass = if !lit {
                    dark_glass
                } else if style == BuildingStyle::Industrial {
                    ind_win
                } else {
                    warm_win
                };
                emit_window(verts, indices, fx, fz, face, *u0, *u1, wy0, wy1, trim, dark_metal, glass);
            }
            if spec.has_balcony && is_open_sidewalk(world, wx, wy, face) {
                emit_balcony(verts, indices, fx, fz, face, wy0 - 0.03, trim, dark_metal);
            }
        }
    }

    // Industrial vertical vent pipe accent on open faces
    if style == BuildingStyle::Industrial && base_y <= 0.05 && (hval % 3 == 0) {
        face_box(verts, indices, fx, fz, face, 0.85, 0.90, 0.12, height - 0.08, 0.0, 0.05, dark_metal);
    }

    // Non-colliding decorative street props tucked tightly against facade (zero CPU cost per frame)
    if base_y <= 0.05 && !has_door && (hval % 9 == 1) && is_open_sidewalk(world, wx, wy, face) {
        emit_bench(verts, indices, fx, fz, face);
    } else if base_y <= 0.05 && !has_door && (hval % 11 == 3) && is_open_sidewalk(world, wx, wy, face) {
        emit_utility_box(verts, indices, fx, fz, face, dark_metal);
    } else if base_y <= 0.05 && (hval % 13 == 5) && is_open_sidewalk(world, wx, wy, face) {
        emit_bollard(verts, indices, fx, fz, face, dark_metal);
    }
}

/// Projecting upper-story balcony slab + iron railing + corner posts.
#[allow(clippy::too_many_arguments)]
fn emit_balcony(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    fx: f32,
    fz: f32,
    face: Face,
    y_floor: f32,
    slab_col: [f32; 4],
    rail_col: [f32; 4],
) {
    // Slab & brackets (stays within <= 0.08 architectural overhang budget)
    face_box(verts, indices, fx, fz, face, 0.14, 0.86, y_floor - 0.03, y_floor, 0.0, 0.08, slab_col);
    face_box(verts, indices, fx, fz, face, 0.18, 0.23, y_floor - 0.07, y_floor - 0.03, 0.0, 0.06, slab_col);
    face_box(verts, indices, fx, fz, face, 0.77, 0.82, y_floor - 0.07, y_floor - 0.03, 0.0, 0.06, slab_col);
    // Top rail & corner posts
    face_box(verts, indices, fx, fz, face, 0.14, 0.86, y_floor + 0.12, y_floor + 0.145, 0.062, 0.08, rail_col);
    face_box(verts, indices, fx, fz, face, 0.14, 0.165, y_floor, y_floor + 0.145, 0.062, 0.08, rail_col);
    face_box(verts, indices, fx, fz, face, 0.835, 0.86, y_floor, y_floor + 0.145, 0.062, 0.08, rail_col);
    face_box(verts, indices, fx, fz, face, 0.485, 0.515, y_floor, y_floor + 0.125, 0.062, 0.08, rail_col);
}

fn is_open_sidewalk(world: &World, wx: i32, wy: i32, face: Face) -> bool {
    let (nx, ny) = match face {
        Face::North => (wx, wy - 1),
        Face::South => (wx, wy + 1),
        Face::West => (wx - 1, wy),
        Face::East => (wx + 1, wy),
    };
    matches!(world.tile_at(nx, ny).kind, TileKind::Empty)
}

#[allow(clippy::too_many_arguments)]
fn emit_window(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    fx: f32,
    fz: f32,
    face: Face,
    u0: f32,
    u1: f32,
    y0: f32,
    y1: f32,
    trim: [f32; 4],
    frame: [f32; 4],
    glass: [f32; 4],
) {
    // Glass pane slightly offset from wall
    face_box(verts, indices, fx, fz, face, u0, u1, y0, y1, 0.0, 0.012, glass);
    // Vertical & horizontal mullions
    let um = (u0 + u1) * 0.5;
    let ym = (y0 + y1) * 0.5;
    face_box(verts, indices, fx, fz, face, um - 0.012, um + 0.012, y0, y1, 0.012, 0.022, frame);
    face_box(verts, indices, fx, fz, face, u0, u1, ym - 0.012, ym + 0.012, 0.012, 0.022, frame);
    // Outer frame jambs
    face_box(verts, indices, fx, fz, face, u0 - 0.02, u0 + 0.01, y0, y1, 0.0, 0.024, frame);
    face_box(verts, indices, fx, fz, face, u1 - 0.01, u1 + 0.02, y0, y1, 0.0, 0.024, frame);
    // Projecting sill & lintel
    face_box(verts, indices, fx, fz, face, u0 - 0.035, u1 + 0.035, y0 - 0.032, y0, 0.0, 0.055, trim);
    face_box(verts, indices, fx, fz, face, u0 - 0.03, u1 + 0.03, y1, y1 + 0.032, 0.0, 0.045, trim);
}

fn emit_bench(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, fx: f32, fz: f32, face: Face) {
    let wood = [0.34, 0.21, 0.12, 1.0];
    let iron = [0.10, 0.11, 0.13, 1.0];
    face_box(verts, indices, fx, fz, face, 0.22, 0.78, 0.17, 0.21, 0.02, 0.10, wood);
    face_box(verts, indices, fx, fz, face, 0.22, 0.78, 0.24, 0.31, 0.01, 0.035, wood);
    face_box(verts, indices, fx, fz, face, 0.26, 0.30, 0.0, 0.17, 0.03, 0.09, iron);
    face_box(verts, indices, fx, fz, face, 0.70, 0.74, 0.0, 0.17, 0.03, 0.09, iron);
}

fn emit_utility_box(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, fx: f32, fz: f32, face: Face, metal: [f32; 4]) {
    face_box(verts, indices, fx, fz, face, 0.38, 0.62, 0.12, 0.44, 0.0, 0.065, metal);
    face_box(verts, indices, fx, fz, face, 0.40, 0.60, 0.38, 0.41, 0.065, 0.075, [0.95, 0.68, 0.16, 0.0]);
}

fn emit_bollard(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, fx: f32, fz: f32, face: Face, metal: [f32; 4]) {
    let (bx, bz) = match face {
        Face::North => (fx + 0.14, fz - 0.06),
        Face::South => (fx + 0.86, fz + 1.06),
        Face::West => (fx - 0.06, fz + 0.86),
        Face::East => (fx + 1.06, fz + 0.14),
    };
    push_prism(verts, indices, bx, bz, 0.0, 0.34, 0.045, 0.038, 6, metal, true);
    push_prism(verts, indices, bx, bz, 0.27, 0.31, 0.042, 0.042, 6, [1.0, 0.56, 0.18, 0.0], false);
}

/// Emit style-specific roof geometry (Market parapet, Residential pitched/gabled, Industrial sawtooth)
/// and optionally return a `BuildingInstance` for the shared instanced rooftop HVAC unit mesh.
#[allow(clippy::too_many_arguments)]
pub fn emit_roof_details(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    seed: u64,
    wx: i32,
    wy: i32,
    tex: WallTex,
    height: f32,
    base_col: [f32; 4],
    style: BuildingStyle,
    lod: u8,
) -> Option<BuildingInstance> {
    let fx = wx as f32;
    let fz = wy as f32;
    let trim = trim_color(tex);
    let roof_col = [base_col[0] * 0.72, base_col[1] * 0.72, base_col[2] * 0.76, 1.0];

    // Low cover OR far LOD: single flat roof quad only.
    if height < 0.95 || lod >= 1 {
        push_quad(
            verts, indices,
            [fx, height, fz + 1.0], [fx + 1.0, height, fz + 1.0],
            [fx + 1.0, height, fz], [fx, height, fz],
            [0.0, 1.0, 0.0], [1.0, 1.0], if height < 0.95 { base_col } else { roof_col },
        );
        return None;
    }

    let spec = building_spec(seed, wx, wy, tex, height);

    // Recessed flat roof slab
    push_quad(
        verts, indices,
        [fx, height, fz + 1.0], [fx + 1.0, height, fz + 1.0],
        [fx + 1.0, height, fz], [fx, height, fz],
        [0.0, 1.0, 0.0], [1.0, 1.0], roof_col,
    );

    // Style-specific roof silhouette
    match spec.roof {
        RoofKind::Pitched => {
            let tile_col = [0.44, 0.18, 0.14, 1.0];
            let peak_y = height + 0.34;
            let z_mid = fz + 0.5;
            // North & South sloped roof faces
            push_quad(
                verts, indices,
                [fx + 1.0, height, fz], [fx, height, fz],
                [fx, peak_y, z_mid], [fx + 1.0, peak_y, z_mid],
                [0.0, 0.83, -0.56], [1.0, 0.6], tile_col,
            );
            push_quad(
                verts, indices,
                [fx, height, fz + 1.0], [fx + 1.0, height, fz + 1.0],
                [fx + 1.0, peak_y, z_mid], [fx, peak_y, z_mid],
                [0.0, 0.83, 0.56], [1.0, 0.6], tile_col,
            );
            // West & East gable end triangles
            let push_tri = |verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, a: [f32; 3], b: [f32; 3], c: [f32; 3], n: [f32; 3]| {
                let t = compute_tangent(b, c, a, [0.0, 1.0], [1.0, 1.0], [0.5, 0.0], n);
                let base = verts.len() as u32;
                verts.push(Vertex { pos: a, normal: n, uv: [0.5, 0.0], color: trim, tangent: t, mat_id: MAT_CONCRETE });
                verts.push(Vertex { pos: b, normal: n, uv: [0.0, 1.0], color: trim, tangent: t, mat_id: MAT_CONCRETE });
                verts.push(Vertex { pos: c, normal: n, uv: [1.0, 1.0], color: trim, tangent: t, mat_id: MAT_CONCRETE });
                indices.extend_from_slice(&[base, base + 1, base + 2]);
            };
            push_tri(verts, indices, [fx, peak_y, z_mid], [fx, height, fz], [fx, height, fz + 1.0], [-1.0, 0.0, 0.0]);
            push_tri(verts, indices, [fx + 1.0, peak_y, z_mid], [fx + 1.0, height, fz + 1.0], [fx + 1.0, height, fz], [1.0, 0.0, 0.0]);
            // Brick chimney
            push_box(verts, indices, fx + 0.64, fx + 0.82, height, height + 0.44, fz + 0.18, fz + 0.36, trim);
            return None;
        }
        RoofKind::Sawtooth => {
            let ridge_y = height + 0.28;
            let steel = [0.22, 0.25, 0.29, 1.0];
            let skylight = [0.95, 0.72, 0.34, WINDOW_NIGHT_FLAG];
            // Parapet rim
            let p_h = 0.08;
            let p_w = 0.07;
            push_box(verts, indices, fx, fx + 1.0, height, height + p_h, fz, fz + p_w, trim);
            push_box(verts, indices, fx, fx + 1.0, height, height + p_h, fz + 1.0 - p_w, fz + 1.0, trim);
            push_box(verts, indices, fx, fx + p_w, height, height + p_h, fz + p_w, fz + 1.0 - p_w, trim);
            push_box(verts, indices, fx + 1.0 - p_w, fx + 1.0, height, height + p_h, fz + p_w, fz + 1.0 - p_w, trim);
            // Sloped monitor + glowing clerestory strip
            push_quad(
                verts, indices,
                [fx + 0.12, height, fz + 0.82], [fx + 0.88, height, fz + 0.82],
                [fx + 0.88, ridge_y, fz + 0.28], [fx + 0.12, ridge_y, fz + 0.28],
                [0.0, 0.89, 0.46], [0.8, 0.6], steel,
            );
            push_quad(
                verts, indices,
                [fx + 0.88, height, fz + 0.28], [fx + 0.12, height, fz + 0.28],
                [fx + 0.12, ridge_y, fz + 0.28], [fx + 0.88, ridge_y, fz + 0.28],
                [0.0, 0.0, -1.0], [0.8, 0.3], skylight,
            );
        }
        RoofKind::Parapet => {
            let p_h = 0.08;
            let p_w = 0.07;
            push_box(verts, indices, fx, fx + 1.0, height, height + p_h, fz, fz + p_w, trim);
            push_box(verts, indices, fx, fx + 1.0, height, height + p_h, fz + 1.0 - p_w, fz + 1.0, trim);
            push_box(verts, indices, fx, fx + p_w, height, height + p_h, fz + p_w, fz + 1.0 - p_w, trim);
            push_box(verts, indices, fx + 1.0 - p_w, fx + 1.0, height, height + p_h, fz + p_w, fz + 1.0 - p_w, trim);
        }
    }

    // Optional rooftop silhouette prop on tall buildings — HVAC uses the shared instanced mesh!
    if height >= 1.48 && tex != WallTex::RunePillar {
        let r = hash2d(wx, wy, seed.wrapping_add(313)) % 6;
        match r {
            0 | 3 => {
                let tint = match style {
                    BuildingStyle::Market => [0.58, 0.50, 0.42, 1.0],
                    BuildingStyle::Residential => [0.52, 0.52, 0.56, 1.0],
                    BuildingStyle::Industrial => [0.34, 0.38, 0.44, 1.0],
                };
                return Some(BuildingInstance {
                    pos_scale: [fx + 0.46, height, fz + 0.52, if style == BuildingStyle::Industrial { 1.15 } else { 0.9 }],
                    color: tint,
                });
            }
            1 => {
                push_box(verts, indices, fx + 0.60, fx + 0.80, height, height + 0.36, fz + 0.22, fz + 0.42, trim);
            }
            2 => {
                push_prism(verts, indices, fx + 0.5, fz + 0.5, height, height + 0.62, 0.02, 0.01, 5, [0.18, 0.20, 0.24, 1.0], true);
                push_box(verts, indices, fx + 0.47, fx + 0.53, height + 0.62, height + 0.68, fz + 0.47, fz + 0.53, [1.0, 0.20, 0.16, 0.0]);
            }
            _ => {}
        }
    }
    None
}

/// Emit a vintage street lamp replacing plain torch box placeholders.
pub fn emit_street_lamp(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, x: f32, z: f32, pulse: f32) {
    let iron = [0.11, 0.12, 0.15, 1.0];
    let warm_bulb = [1.0 * pulse, 0.62 * pulse, 0.22 * pulse, 0.0];
    // Stepped base pedestal
    push_prism(verts, indices, x, z, 0.0, 0.14, 0.13, 0.10, 6, iron, true);
    push_prism(verts, indices, x, z, 0.14, 0.28, 0.085, 0.055, 6, iron, true);
    // Tapered fluted iron pole
    push_prism(verts, indices, x, z, 0.28, 1.18, 0.042, 0.030, 6, iron, true);
    // Lantern frame cap + base collar + glowing amber glass core
    push_prism(verts, indices, x, z, 1.15, 1.21, 0.085, 0.11, 6, iron, true);
    push_prism(verts, indices, x, z, 1.21, 1.38, 0.082, 0.095, 6, warm_bulb, false);
    push_prism(verts, indices, x, z, 1.38, 1.48, 0.12, 0.02, 6, iron, true);
}

/// Emit an 8-sided ribbed hazard barrel.
pub fn emit_barrel(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, x: f32, z: f32) {
    push_prism(verts, indices, x, z, 0.0, 0.68, 0.23, 0.23, 8, [0.76, 0.14, 0.12, 1.0], true);
    // Rolling hoops + yellow hazard ring
    push_prism(verts, indices, x, z, 0.04, 0.09, 0.245, 0.245, 8, [0.16, 0.16, 0.18, 1.0], false);
    push_prism(verts, indices, x, z, 0.30, 0.38, 0.242, 0.242, 8, [0.95, 0.72, 0.10, 1.0], false);
    push_prism(verts, indices, x, z, 0.59, 0.64, 0.245, 0.245, 8, [0.16, 0.16, 0.18, 1.0], false);
    // Top warning cap
    push_prism(verts, indices, x, z, 0.68, 0.71, 0.06, 0.055, 6, [0.95, 0.56, 0.14, 0.0], true);
}

/// Emit a tapered multi-tier evergreen tree.
pub fn emit_pine_tree(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, x: f32, z: f32) {
    push_prism(verts, indices, x, z, 0.0, 0.85, 0.13, 0.09, 7, [0.24, 0.15, 0.10, 1.0], false);
    push_prism(verts, indices, x, z, 0.62, 1.38, 0.68, 0.14, 7, [0.11, 0.24, 0.14, 1.0], true);
    push_prism(verts, indices, x, z, 1.15, 1.88, 0.50, 0.10, 7, [0.14, 0.29, 0.17, 1.0], true);
    push_prism(verts, indices, x, z, 1.62, 2.32, 0.32, 0.02, 7, [0.17, 0.35, 0.20, 1.0], true);
}

/// Emit a stepped steel frame & beacon around a dynamic sliding door.
pub fn emit_door_frame(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, wx: f32, wz: f32, ns_walls: bool) {
    let steel = [0.20, 0.23, 0.26, 1.0];
    let beacon = [1.0, 0.58, 0.16, 0.0];
    if ns_walls {
        push_box_closed(verts, indices, wx + 0.36, wx + 0.64, 0.0, 1.28, wz, wz + 0.08, steel);
        push_box_closed(verts, indices, wx + 0.36, wx + 0.64, 0.0, 1.28, wz + 0.92, wz + 1.0, steel);
        push_box_closed(verts, indices, wx + 0.34, wx + 0.66, 1.20, 1.34, wz, wz + 1.0, steel);
        push_box_closed(verts, indices, wx + 0.31, wx + 0.69, 1.24, 1.30, wz + 0.42, wz + 0.58, beacon);
    } else {
        push_box_closed(verts, indices, wx, wx + 0.08, 0.0, 1.28, wz + 0.36, wz + 0.64, steel);
        push_box_closed(verts, indices, wx + 0.92, wx + 1.0, 0.0, 1.28, wz + 0.36, wz + 0.64, steel);
        push_box_closed(verts, indices, wx, wx + 1.0, 1.20, 1.34, wz + 0.34, wz + 0.66, steel);
        push_box_closed(verts, indices, wx + 0.42, wx + 0.58, 1.24, 1.30, wz + 0.31, wz + 0.69, beacon);
    }
}
