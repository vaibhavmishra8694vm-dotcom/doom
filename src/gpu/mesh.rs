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

/// Push a counter-clockwise quad (viewed from the front normal side).
#[inline]
fn push_quad(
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
        FloorTex::AshGround => [0.24, 0.18, 0.16, 1.0],
        FloorTex::DirtRoad => [0.38, 0.28, 0.19, 1.0],
        FloorTex::CrimsonFlagstone => [0.34, 0.16, 0.14, 1.0],
        FloorTex::SteelGrate => [0.24, 0.27, 0.30, 1.0],
        FloorTex::MossSoil => [0.16, 0.24, 0.14, 1.0],
        FloorTex::LavaPool => [1.0, 0.36, 0.06, 0.0], // unlit/emissive lava
    }
}

#[inline]
fn wall_color(tex: WallTex) -> [f32; 4] {
    match tex {
        WallTex::CrimsonBrick => [0.54, 0.18, 0.14, 1.0],
        WallTex::ObsidianStone => [0.20, 0.15, 0.24, 1.0],
        WallTex::SteelBunker => [0.40, 0.44, 0.48, 1.0],
        WallTex::MossyRuin => [0.34, 0.39, 0.31, 1.0],
        WallTex::CrackedConcrete => [0.46, 0.41, 0.37, 1.0],
        WallTex::DoorSteel => [0.58, 0.44, 0.26, 1.0],
        WallTex::WoodCrate => [0.48, 0.31, 0.16, 1.0],
        WallTex::RunePillar => [0.36, 0.16, 0.22, 1.0],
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

/// Build static 3D world geometry for one `16x16` chunk.
pub fn build_chunk_mesh(world: &World, cx: i32, cy: i32) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(1024);
    let mut indices = Vec::with_capacity(1536);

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
                    // Top cap at y = height (outward normal +Y)
                    push_quad(
                        &mut verts, &mut indices,
                        [x0, height, z1], [x1, height, z1], [x1, height, z0], [x0, height, z0],
                        [0.0, 1.0, 0.0], [1.0, 1.0], col,
                    );

                    // Emit side faces only where adjacent tile is lower (hidden-face culling!)
                    let h_n = tile_surface_height(world.tile_at(wx, wy - 1).kind);
                    if h_n < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x1, h_n, z0], [x0, h_n, z0], [x0, height, z0], [x1, height, z0],
                            [0.0, 0.0, -1.0], [1.0, height - h_n], col,
                        );
                    }
                    let h_s = tile_surface_height(world.tile_at(wx, wy + 1).kind);
                    if h_s < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x0, h_s, z1], [x1, h_s, z1], [x1, height, z1], [x0, height, z1],
                            [0.0, 0.0, 1.0], [1.0, height - h_s], col,
                        );
                    }
                    let h_w = tile_surface_height(world.tile_at(wx - 1, wy).kind);
                    if h_w < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x0, h_w, z0], [x0, h_w, z1], [x0, height, z1], [x0, height, z0],
                            [-1.0, 0.0, 0.0], [1.0, height - h_w], col,
                        );
                    }
                    let h_e = tile_surface_height(world.tile_at(wx + 1, wy).kind);
                    if h_e < height {
                        push_quad(
                            &mut verts, &mut indices,
                            [x1, h_e, z1], [x1, h_e, z0], [x1, height, z0], [x1, height, z1],
                            [1.0, 0.0, 0.0], [1.0, height - h_e], col,
                        );
                    }

                    // Glowing molten rune band accent on RunePillars so portals stand out in 3D
                    if tex == WallTex::RunePillar {
                        let rune_col = [1.0, 0.28, 0.14, 0.0];
                        let pad = 0.015;
                        let r_y0 = 0.35;
                        let r_y1 = (height - 0.35).max(0.55);
                        if h_n < height {
                            push_quad(&mut verts, &mut indices,
                                [x1 - 0.38, r_y0, z0 - pad], [x0 + 0.38, r_y0, z0 - pad],
                                [x0 + 0.38, r_y1, z0 - pad], [x1 - 0.38, r_y1, z0 - pad],
                                [0.0, 0.0, -1.0], [1.0, 1.0], rune_col);
                        }
                        if h_s < height {
                            push_quad(&mut verts, &mut indices,
                                [x0 + 0.38, r_y0, z1 + pad], [x1 - 0.38, r_y0, z1 + pad],
                                [x1 - 0.38, r_y1, z1 + pad], [x0 + 0.38, r_y1, z1 + pad],
                                [0.0, 0.0, 1.0], [1.0, 1.0], rune_col);
                        }
                        if h_w < height {
                            push_quad(&mut verts, &mut indices,
                                [x0 - pad, r_y0, z0 + 0.38], [x0 - pad, r_y0, z1 - 0.38],
                                [x0 - pad, r_y1, z1 - 0.38], [x0 - pad, r_y1, z0 + 0.38],
                                [-1.0, 0.0, 0.0], [1.0, 1.0], rune_col);
                        }
                        if h_e < height {
                            push_quad(&mut verts, &mut indices,
                                [x1 + pad, r_y0, z1 - 0.38], [x1 + pad, r_y0, z0 + 0.38],
                                [x1 + pad, r_y1, z0 + 0.38], [x1 + pad, r_y1, z1 - 0.38],
                                [1.0, 0.0, 0.0], [1.0, 1.0], rune_col);
                        }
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
                    // Subtle checkerboard tint variation so tiles read cleanly before Phase 2 textures
                    let mut col = floor_color(tile.floor);
                    if ((wx + wy) & 1) == 0 {
                        col[0] *= 0.90;
                        col[1] *= 0.90;
                        col[2] *= 0.90;
                    }
                    push_quad(
                        &mut verts, &mut indices,
                        [x0, 0.0, z1], [x1, 0.0, z1], [x1, 0.0, z0], [x0, 0.0, z0],
                        [0.0, 1.0, 0.0], [1.0, 1.0], col,
                    );

                    // Trench lip walls down to recessed lava neighbors
                    let lip_col = [0.18, 0.10, 0.08, 1.0];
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

/// Build dynamic 3D geometry: sliding doors + Phase 1 geometric placeholder volumes
/// for props, enemies, and projectiles (replaced with rigged glTF models in Phase 4).
pub fn build_dynamic_mesh(game: &Game, verts: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    verts.clear();
    indices.clear();

    let px = game.player.x;
    let py = game.player.y;
    let cull_d2 = 42.0 * 42.0;

    // 1. Real 3D sliding doors near player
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
                let door_col = wall_color(WallTex::DoorSteel);
                if ns_walls {
                    let x0 = wx as f32 + 0.42;
                    let x1 = wx as f32 + 0.58;
                    let z0 = wy as f32 + slide;
                    let z1 = z0 + (1.0 - slide).max(0.08);
                    push_box(verts, indices, x0, x1, 0.0, 1.2, z0, z1, door_col);
                } else {
                    let z0 = wy as f32 + 0.42;
                    let z1 = wy as f32 + 0.58;
                    let x0 = wx as f32 + slide;
                    let x1 = x0 + (1.0 - slide).max(0.08);
                    push_box(verts, indices, x0, x1, 0.0, 1.2, z0, z1, door_col);
                }
            }
        }
    }

    // 2. Phase 1 placeholder props (clearly marked geometry until Phase 4 glTF models)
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
                push_box(verts, indices, x - 0.24, x + 0.24, 0.0, 0.68, z - 0.24, z + 0.24, [0.78, 0.14, 0.12, 1.0]);
                push_box(verts, indices, x - 0.26, x + 0.26, 0.48, 0.56, z - 0.26, z + 0.26, [0.92, 0.72, 0.12, 1.0]);
            }
            PropKind::Torch => {
                push_box(verts, indices, x - 0.07, x + 0.07, 0.0, 0.78, z - 0.07, z + 0.07, [0.30, 0.20, 0.14, 1.0]);
                push_box(verts, indices, x - 0.13, x + 0.13, 0.78, 1.04 + bob * 0.5, z - 0.13, z + 0.13, [1.0, 0.52, 0.10, 0.0]);
            }
            PropKind::Portal => {
                // Obsidian arch pillars + glowing vortex slab
                push_box(verts, indices, x - 0.72, x - 0.50, 0.0, 1.85, z - 0.18, z + 0.18, [0.18, 0.10, 0.22, 1.0]);
                push_box(verts, indices, x + 0.50, x + 0.72, 0.0, 1.85, z - 0.18, z + 0.18, [0.18, 0.10, 0.22, 1.0]);
                push_box(verts, indices, x - 0.74, x + 0.74, 1.68, 1.92, z - 0.20, z + 0.20, [0.18, 0.10, 0.22, 1.0]);
                let pulse = 0.8 + (game.time * 4.5).sin() * 0.2;
                push_box(verts, indices, x - 0.50, x + 0.50, 0.08, 1.68, z - 0.05, z + 0.05, [0.95 * pulse, 0.16, 0.58 * pulse, 0.0]);
            }
            PropKind::Shrine => {
                push_box(verts, indices, x - 0.30, x + 0.30, 0.0, 0.42, z - 0.30, z + 0.30, [0.42, 0.44, 0.46, 1.0]);
                push_box(verts, indices, x - 0.15, x + 0.15, 0.52 + bob, 1.05 + bob, z - 0.15, z + 0.15, [0.18, 0.95, 0.52, 0.0]);
            }
            PropKind::PineTree => {
                push_box(verts, indices, x - 0.12, x + 0.12, 0.0, 0.85, z - 0.12, z + 0.12, [0.28, 0.18, 0.12, 1.0]);
                push_box(verts, indices, x - 0.58, x + 0.58, 0.72, 1.38, z - 0.58, z + 0.58, [0.14, 0.30, 0.16, 1.0]);
                push_box(verts, indices, x - 0.40, x + 0.40, 1.32, 1.90, z - 0.40, z + 0.40, [0.18, 0.36, 0.20, 1.0]);
                push_box(verts, indices, x - 0.20, x + 0.20, 1.85, 2.30, z - 0.20, z + 0.20, [0.22, 0.42, 0.24, 1.0]);
            }
            PropKind::Medkit => {
                push_box(verts, indices, x - 0.22, x + 0.22, 0.18 + bob, 0.44 + bob, z - 0.16, z + 0.16, [0.88, 0.90, 0.92, 1.0]);
                push_box(verts, indices, x - 0.07, x + 0.07, 0.22 + bob, 0.40 + bob, z - 0.18, z + 0.18, [0.92, 0.12, 0.12, 0.0]);
            }
            PropKind::AmmoBox => {
                push_box(verts, indices, x - 0.22, x + 0.22, 0.16 + bob, 0.44 + bob, z - 0.18, z + 0.18, [0.34, 0.44, 0.22, 1.0]);
            }
            PropKind::ArmorShard => {
                push_box(verts, indices, x - 0.16, x + 0.16, 0.20 + bob, 0.56 + bob, z - 0.16, z + 0.16, [0.20, 0.72, 1.0, 0.0]);
            }
            PropKind::PlasmaCell => {
                push_box(verts, indices, x - 0.16, x + 0.16, 0.18 + bob, 0.52 + bob, z - 0.16, z + 0.16, [0.16, 0.92, 1.0, 0.0]);
            }
            PropKind::HellCore => {
                push_box(verts, indices, x - 0.20, x + 0.20, 0.30 + bob, 0.70 + bob, z - 0.20, z + 0.20, [1.0, 0.78, 0.22, 0.0]);
            }
            PropKind::Corpse => {
                push_box(verts, indices, x - 0.34, x + 0.34, 0.0, 0.10, z - 0.26, z + 0.26, [0.48, 0.10, 0.10, 1.0]);
            }
        }
    }

    // 3. Phase 1 placeholder enemies (distinct silhouette/color per type; Phase 4 replaces with glTF)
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
        if e.hurt_flash > 0.1 {
            col = [1.0, 0.88, 0.78, 0.0];
        }
        push_box(verts, indices, e.x - r, e.x + r, 0.0, h * 0.78, e.y - r, e.y + r, col);
        // Head prism
        let hr = r * 0.62;
        push_box(verts, indices, e.x - hr, e.x + hr, h * 0.78, h, e.y - hr, e.y + hr, col);
    }

    // 4. Projectiles
    for pr in &game.projectiles {
        let col = match pr.kind {
            ProjKind::Plasma => [0.22, 0.92, 1.0, 0.0],
            ProjKind::Rocket => [1.0, 0.56, 0.12, 0.0],
            ProjKind::Fireball => [1.0, 0.42, 0.08, 0.0],
            ProjKind::BruteBolt => [1.0, 0.22, 0.16, 0.0],
        };
        push_box(verts, indices, pr.x - 0.10, pr.x + 0.10, 0.35, 0.55, pr.y - 0.10, pr.y + 0.10, col);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    #[test]
    fn chunk_mesh_has_valid_indices_and_outward_normals() {
        let world = World::new(0xD00D_2026);
        let (verts, indices) = build_chunk_mesh(&world, 0, 0);
        assert!(!verts.is_empty());
        assert!(!indices.is_empty());
        assert_eq!(indices.len() % 3, 0);
        for &idx in &indices {
            assert!((idx as usize) < verts.len());
        }
        // Check first few triangles have winding consistent with stored normal
        for tri in indices.chunks_exact(3).take(24) {
            let v0 = verts[tri[0] as usize];
            let v1 = verts[tri[1] as usize];
            let v2 = verts[tri[2] as usize];
            let e1 = [v1.pos[0] - v0.pos[0], v1.pos[1] - v0.pos[1], v1.pos[2] - v0.pos[2]];
            let e2 = [v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1], v2.pos[2] - v0.pos[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let dot = cx * v0.normal[0] + cy * v0.normal[1] + cz * v0.normal[2];
            assert!(dot > 0.0, "Triangle winding must match outward normal, dot={dot}");
        }
    }
}
