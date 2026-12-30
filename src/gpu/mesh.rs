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
use crate::world::{TileKind, World, CHUNK_SIZE};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Linear-ish RGB color + material flag in `.w` (1.0 = standard lit, 0.0 = emissive/unlit)
    pub color: [f32; 4],
}

impl Vertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32x4,
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        }
    }
}

pub const LAVA_DEPTH: f32 = -0.14;

use super::buildings::{
    emit_barrel, emit_building_face, emit_door_frame, emit_pine_tree, emit_roof_details,
    emit_street_lamp, push_box_closed, push_octahedron, push_prism, Face,
};

#[inline]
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
    let base = verts.len() as u32;
    verts.push(Vertex { pos: p0, normal, uv: [0.0, uv_max[1]], color });
    verts.push(Vertex { pos: p1, normal, uv: [uv_max[0], uv_max[1]], color });
    verts.push(Vertex { pos: p2, normal, uv: [uv_max[0], 0.0], color });
    verts.push(Vertex { pos: p3, normal, uv: [0.0, 0.0], color });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Push an axis-aligned 3D box `[x0..x1, y0..y1, z0..z1]`.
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
    let w = (x1 - x0).max(0.01);
    let h = (y1 - y0).max(0.01);
    let d = (z1 - z0).max(0.01);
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
fn floor_color(floor: FloorTex) -> [f32; 4] {
    match floor {
        FloorTex::AshGround => [0.20, 0.17, 0.17, 1.0],
        FloorTex::DirtRoad => [0.16, 0.15, 0.16, 1.0], // wet-street slate asphalt mood
        FloorTex::CrimsonFlagstone => [0.26, 0.14, 0.14, 1.0],
        FloorTex::SteelGrate => [0.22, 0.25, 0.29, 1.0],
        FloorTex::MossSoil => [0.14, 0.22, 0.14, 1.0],
        FloorTex::LavaPool => [1.0, 0.36, 0.06, 0.0], // unlit/emissive lava
    }
}

#[inline]
fn wall_color(tex: WallTex) -> [f32; 4] {
    match tex {
        WallTex::CrimsonBrick => [0.44, 0.19, 0.16, 1.0],
        WallTex::ObsidianStone => [0.18, 0.16, 0.24, 1.0],
        WallTex::SteelBunker => [0.32, 0.36, 0.42, 1.0],
        WallTex::MossyRuin => [0.28, 0.33, 0.28, 1.0],
        WallTex::CrackedConcrete => [0.38, 0.36, 0.35, 1.0],
        WallTex::DoorSteel => [0.52, 0.40, 0.26, 1.0],
        WallTex::WoodCrate => [0.44, 0.29, 0.16, 1.0],
        WallTex::RunePillar => [0.28, 0.15, 0.22, 1.0],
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
/// recessed windows, doors, roof edges/parapets, sidewalk curbs, and street props.
pub fn build_chunk_mesh(world: &World, cx: i32, cy: i32) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(2048);
    let mut indices = Vec::with_capacity(3072);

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
                    emit_roof_details(&mut verts, &mut indices, world.seed, wx, wy, tex, height, col);

                    // Emit side faces & modular building facade details only where neighbor is lower
                    let h_n = tile_surface_height(world.tile_at(wx, wy - 1).kind);
                    if h_n < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x1, h_n, z0], [x0, h_n, z0], [x0, height, z0], [x1, height, z0],
                            [0.0, 0.0, -1.0], [1.0, height - h_n], col,
                        );
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_n, Face::North);
                    }
                    let h_s = tile_surface_height(world.tile_at(wx, wy + 1).kind);
                    if h_s < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x0, h_s, z1], [x1, h_s, z1], [x1, height, z1], [x0, height, z1],
                            [0.0, 0.0, 1.0], [1.0, height - h_s], col,
                        );
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_s, Face::South);
                    }
                    let h_w = tile_surface_height(world.tile_at(wx - 1, wy).kind);
                    if h_w < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x0, h_w, z0], [x0, h_w, z1], [x0, height, z1], [x0, height, z0],
                            [-1.0, 0.0, 0.0], [1.0, height - h_w], col,
                        );
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_w, Face::West);
                    }
                    let h_e = tile_surface_height(world.tile_at(wx + 1, wy).kind);
                    if h_e < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x1, h_e, z1], [x1, h_e, z0], [x1, height, z0], [x1, height, z1],
                            [1.0, 0.0, 0.0], [1.0, height - h_e], col,
                        );
                        emit_building_face(&mut verts, &mut indices, world, wx, wy, tex, height, h_e, Face::East);
                    }
                }
                TileKind::Lava => {
                    let col = floor_color(FloorTex::LavaPool);
                    push_quad(
                        &mut verts, &mut indices,
                        [x0, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z0],
                        [0.0, 1.0, 0.0], [1.0, 1.0], col,
                    );
                }
                TileKind::Empty | TileKind::Door { .. } => {
                    let mut col = floor_color(tile.floor);
                    if ((wx + wy) & 1) == 0 {
                        col[0] *= 0.92;
                        col[1] *= 0.92;
                        col[2] *= 0.92;
                    }
                    push_quad(
                        &mut verts, &mut indices,
                        [x0, 0.0, z1], [x1, 0.0, z1], [x1, 0.0, z0], [x0, 0.0, z0],
                        [0.0, 1.0, 0.0], [1.0, 1.0], col,
                    );

                    // Raised stone sidewalk curb bordering street tiles (`DirtRoad`), skipped on door thresholds
                    if matches!(tile.kind, TileKind::Empty) && !matches!(tile.floor, FloorTex::DirtRoad) {
                        let curb = [0.28, 0.27, 0.29, 1.0];
                        if matches!(world.tile_at(wx, wy - 1).floor, FloorTex::DirtRoad) {
                            push_box(&mut verts, &mut indices, x0, x1, 0.0, 0.055, z0, z0 + 0.08, curb);
                        }
                        if matches!(world.tile_at(wx, wy + 1).floor, FloorTex::DirtRoad) {
                            push_box(&mut verts, &mut indices, x0, x1, 0.0, 0.055, z1 - 0.08, z1, curb);
                        }
                        if matches!(world.tile_at(wx - 1, wy).floor, FloorTex::DirtRoad) {
                            push_box(&mut verts, &mut indices, x0, x0 + 0.08, 0.0, 0.055, z0, z1, curb);
                        }
                        if matches!(world.tile_at(wx + 1, wy).floor, FloorTex::DirtRoad) {
                            push_box(&mut verts, &mut indices, x1 - 0.08, x1, 0.0, 0.055, z0, z1, curb);
                        }
                    }

                    // Trench lip walls down to recessed lava neighbors
                    let lip_col = [0.16, 0.11, 0.10, 1.0];
                    if matches!(world.tile_at(wx, wy - 1).kind, TileKind::Lava) {
                        push_quad(&mut verts, &mut indices, [x1, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z0], [x0, 0.0, z0], [x1, 0.0, z0], [0.0, 0.0, -1.0], [1.0, 0.14], lip_col);
                    }
                    if matches!(world.tile_at(wx, wy + 1).kind, TileKind::Lava) {
                        push_quad(&mut verts, &mut indices, [x0, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z1], [x1, 0.0, z1], [x0, 0.0, z1], [0.0, 0.0, 1.0], [1.0, 0.14], lip_col);
                    }
                    if matches!(world.tile_at(wx - 1, wy).kind, TileKind::Lava) {
                        push_quad(&mut verts, &mut indices, [x0, LAVA_DEPTH, z0], [x0, LAVA_DEPTH, z1], [x0, 0.0, z1], [x0, 0.0, z0], [-1.0, 0.0, 0.0], [1.0, 0.14], lip_col);
                    }
                    if matches!(world.tile_at(wx + 1, wy).kind, TileKind::Lava) {
                        push_quad(&mut verts, &mut indices, [x1, LAVA_DEPTH, z1], [x1, LAVA_DEPTH, z0], [x1, 0.0, z0], [x1, 0.0, z1], [1.0, 0.0, 0.0], [1.0, 0.14], lip_col);
                    }
                }
            }
        }
    }

    (verts, indices)
}

/// Build dynamic 3D geometry: framed sliding doors, modular street props,
/// pickups, and clearly marked placeholder silhouettes for enemies/corpses/projectiles
/// (to be replaced with rigged glTF models in a later phase).
pub fn build_dynamic_mesh(game: &Game, verts: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    verts.clear();
    indices.clear();

    let px = game.player.x;
    let py = game.player.y;
    let cull_d2 = 42.0 * 42.0;

    // 1. Real 3D sliding doors near player with stepped steel frames & beacons
    let ptx = px.floor() as i32;
    let pty = py.floor() as i32;
    for dy in -28..=28 {
        for dx in -28..=28 {
            let wx = ptx + dx;
            let wy = pty + dy;
            if let TileKind::Door { open } = game.world.tile_at(wx, wy).kind {
                let slide = open.clamp(0.0, 1.0) * 0.92;
                // Detect door orientation by checking walls N/S vs E/W
                let ns_walls = matches!(game.world.tile_at(wx, wy - 1).kind, TileKind::Wall { .. })
                    || matches!(game.world.tile_at(wx, wy + 1).kind, TileKind::Wall { .. });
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
            }
        }
    }

    // 2. Modular procedural 3D street props & pickups (listed in ASSETS.md)
    for prop in &game.props {
        if !prop.active {
            continue;
        }
        if (prop.x - px).powi(2) + (prop.y - py).powi(2) > cull_d2 {
            continue;
        }
        let x = prop.x;
        let z = prop.y;
        let bob = (game.time * 3.2 + prop.bob_seed).sin() * 0.06;
        match prop.kind {
            PropKind::Barrel => {
                emit_barrel(verts, indices, x, z);
            }
            PropKind::Torch => {
                let pulse = 0.90 + (game.time * 6.0 + prop.bob_seed).sin() * 0.12;
                emit_street_lamp(verts, indices, x, z, pulse);
            }
            PropKind::Portal => {
                // Multi-tiered gothic obsidian archway + glowing vortex slab
                let obs = [0.14, 0.10, 0.18, 1.0];
                let trim = [0.28, 0.22, 0.34, 1.0];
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
                    verts,
                    indices,
                    x - 0.50,
                    x + 0.50,
                    0.08,
                    1.72,
                    z - 0.04,
                    z + 0.04,
                    [0.95 * pulse, 0.16, 0.60 * pulse, 0.0],
                );
            }
            PropKind::Shrine => {
                // Stepped cylindrical stone pedestal + floating emerald crystal
                push_prism(verts, indices, x, z, 0.0, 0.18, 0.36, 0.32, 8, [0.30, 0.32, 0.36, 1.0], true);
                push_prism(verts, indices, x, z, 0.18, 0.44, 0.26, 0.22, 8, [0.40, 0.42, 0.46, 1.0], true);
                push_octahedron(verts, indices, x, 0.82 + bob, z, 0.18, 0.30, [0.18, 0.95, 0.54, 0.0]);
            }
            PropKind::PineTree => {
                emit_pine_tree(verts, indices, x, z);
            }
            PropKind::Medkit => {
                // Closed white case with raised 3D red cross emblem
                push_box_closed(verts, indices, x - 0.22, x + 0.22, 0.18 + bob, 0.42 + bob, z - 0.15, z + 0.15, [0.88, 0.90, 0.92, 1.0]);
                push_box_closed(verts, indices, x - 0.04, x + 0.04, 0.22 + bob, 0.38 + bob, z - 0.17, z + 0.17, [0.92, 0.12, 0.12, 0.0]);
                push_box_closed(verts, indices, x - 0.10, x + 0.10, 0.27 + bob, 0.33 + bob, z - 0.17, z + 0.17, [0.92, 0.12, 0.12, 0.0]);
            }
            PropKind::AmmoBox => {
                // Ribbed olive supply crate with clasp band
                push_box_closed(verts, indices, x - 0.22, x + 0.22, 0.16 + bob, 0.40 + bob, z - 0.16, z + 0.16, [0.30, 0.40, 0.20, 1.0]);
                push_box_closed(verts, indices, x - 0.24, x + 0.24, 0.38 + bob, 0.44 + bob, z - 0.18, z + 0.18, [0.24, 0.32, 0.16, 1.0]);
                push_box_closed(verts, indices, x - 0.06, x + 0.06, 0.26 + bob, 0.38 + bob, z - 0.19, z + 0.19, [0.84, 0.68, 0.20, 1.0]);
            }
            PropKind::ArmorShard => {
                push_octahedron(verts, indices, x, 0.38 + bob, z, 0.17, 0.24, [0.20, 0.72, 1.0, 0.0]);
            }
            PropKind::PlasmaCell => {
                push_prism(verts, indices, x, z, 0.18 + bob, 0.24 + bob, 0.15, 0.15, 8, [0.20, 0.24, 0.30, 1.0], true);
                push_prism(verts, indices, x, z, 0.24 + bob, 0.48 + bob, 0.12, 0.12, 8, [0.16, 0.92, 1.0, 0.0], false);
                push_prism(verts, indices, x, z, 0.48 + bob, 0.54 + bob, 0.15, 0.15, 8, [0.20, 0.24, 0.30, 1.0], true);
            }
            PropKind::HellCore => {
                push_octahedron(verts, indices, x, 0.52 + bob, z, 0.22, 0.30, [1.0, 0.78, 0.22, 0.0]);
            }
            PropKind::Corpse => {
                // Temporary geometric placeholder until rigged glTF assets arrive
                push_prism(verts, indices, x, z, 0.0, 0.09, 0.34, 0.26, 6, [0.40, 0.09, 0.09, 1.0], true);
            }
        }
    }

    // 3. Temporary geometric placeholder enemies (distinct silhouette/color per type; glTF planned later)
    for e in &game.enemies {
        if (e.x - px).powi(2) + (e.y - py).powi(2) > cull_d2 {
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
            EnemyKind::Imp => [0.72, 0.22, 0.16, 1.0],
            EnemyKind::Stalker => [0.78, 0.74, 0.68, 1.0],
            EnemyKind::Brute => [0.42, 0.46, 0.52, 1.0],
            EnemyKind::Boss => [0.64, 0.12, 0.22, 1.0],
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
        // Tapered armored torso prism + shoulder collar + head prism + glowing core/eye band
        push_prism(verts, indices, e.x, e.y, 0.0, h * 0.46, r * 0.72, r * 0.92, 6, col, true);
        push_prism(verts, indices, e.x, e.y, h * 0.46, h * 0.78, r * 0.98, r * 0.76, 6, col, true);
        push_prism(verts, indices, e.x, e.y, h * 0.78, h, r * 0.56, r * 0.42, 6, col, true);
        push_prism(verts, indices, e.x, e.y, h * 0.84, h * 0.91, r * 0.58, r * 0.56, 6, eye_col, false);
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
    use crate::world::World;

    fn assert_valid_outward_mesh(verts: &[Vertex], indices: &[u32], label: &str) {
        assert!(!verts.is_empty(), "{label}: empty vertices");
        assert!(!indices.is_empty(), "{label}: empty indices");
        assert_eq!(indices.len() % 3, 0, "{label}: indices not multiple of 3");
        for (vi, v) in verts.iter().enumerate() {
            assert!(
                v.pos.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite()),
                "{label}: non-finite vertex at {vi}"
            );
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
        // Modular buildings should emit substantially more detail than bare boxes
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
    }
}
