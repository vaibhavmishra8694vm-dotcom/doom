//! Capsule character controller for player movement, wall sliding, solid props,
//! step-up, slope limits, substepped anti-tunneling, and grounded landing (Step 9/50).
//!
//! Reuses `World` tile collision (`TileKind::Wall`, `TileKind::Door`),
//! `DOOR_COLLISION_HEIGHT`, and `Prop` geometry without external physics crates.

use crate::camera::DOOR_COLLISION_HEIGHT;
use crate::entities::{Prop, PropKind};
use crate::math::clamp;
use crate::world::{TileKind, World};

/// Matches the existing player collision footprint so 1-tile doorways stay passable.
pub const CAPSULE_RADIUS: f32 = 0.28;
pub const CAPSULE_HEIGHT: f32 = 1.05;
/// Maximum ledge/curb/step height the capsule climbs smoothly without jumping.
pub const MAX_STEP_HEIGHT: f32 = 0.22;
/// Maximum walkable slope angle from horizontal.
pub const MAX_SLOPE_RAD: f32 = 0.7853982; // 45 degrees
/// Maximum horizontal distance per swept substep (prevents tunneling at dash speed / low FPS).
pub const MAX_SUBSTEP_DIST: f32 = 0.12;
/// Converts `Player::jump_z` to world-space Y elevation (`src/gpu/mod.rs` & `src/game.rs`).
pub const JUMP_WORLD_SCALE: f32 = 0.42;

const RESOLVE_ITERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleState {
    pub x: f32,
    pub y: f32,
    /// Elevation above `y = 0.0` floor in world units.
    pub z: f32,
    /// Vertical velocity in world units/sec.
    pub vz: f32,
    pub grounded: bool,
    pub hit_wall: bool,
}

#[derive(Clone, Copy, Debug)]
struct SolidCylinder {
    x: f32,
    y: f32,
    radius: f32,
    top_z: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SlopeSurface {
    pub normal: [f32; 3],
    pub height: f32,
}

/// Returns `true` if a surface normal is walkable (slope <= `MAX_SLOPE_RAD`).
#[inline]
pub fn is_walkable_slope(normal_up: f32) -> bool {
    normal_up.is_finite() && normal_up >= MAX_SLOPE_RAD.cos()
}

fn push_prop_colliders(prop: &Prop, out: &mut [Option<SolidCylinder>; 2]) -> usize {
    if prop.hp <= 0.0 && matches!(prop.kind, PropKind::Barrel) {
        return 0;
    }
    match prop.kind {
        PropKind::Barrel => {
            out[0] = Some(SolidCylinder {
                x: prop.x,
                y: prop.y,
                radius: 0.24,
                top_z: 0.71,
            });
            1
        }
        PropKind::PineTree => {
            out[0] = Some(SolidCylinder {
                x: prop.x,
                y: prop.y,
                radius: 0.14,
                top_z: 2.32,
            });
            1
        }
        PropKind::Torch => {
            out[0] = Some(SolidCylinder {
                x: prop.x,
                y: prop.y,
                radius: 0.12,
                top_z: 2.40,
            });
            1
        }
        PropKind::Shrine => {
            out[0] = Some(SolidCylinder {
                x: prop.x,
                y: prop.y,
                radius: 0.34,
                top_z: 0.44,
            });
            1
        }
        PropKind::Portal => {
            // Two side pillars only; center archway stays open to walk through.
            out[0] = Some(SolidCylinder {
                x: prop.x - 0.62,
                y: prop.y,
                radius: 0.19,
                top_z: 1.98,
            });
            out[1] = Some(SolidCylinder {
                x: prop.x + 0.62,
                y: prop.y,
                radius: 0.19,
                top_z: 1.98,
            });
            2
        }
        PropKind::Medkit
        | PropKind::AmmoBox
        | PropKind::ArmorShard
        | PropKind::PlasmaCell
        | PropKind::HellCore
        | PropKind::Corpse => 0,
    }
}

#[inline]
fn tile_top_height(world: &World, tx: i32, ty: i32) -> f32 {
    match world.tile_at(tx, ty).kind {
        TileKind::Wall { height, .. } => height.max(0.0),
        TileKind::Door { open } if open < 0.72 => DOOR_COLLISION_HEIGHT,
        TileKind::Empty | TileKind::Lava | TileKind::Door { .. } => 0.0,
    }
}

/// Pushes `(x, y)` horizontally out of an AABB `[x0, x1] x [y0, y1]` if circle `(x, y, radius)` overlaps.
/// Returns `true` if penetration occurred.
fn resolve_circle_aabb(
    x: &mut f32,
    y: &mut f32,
    radius: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
) -> bool {
    let cx = clamp(*x, x0, x1);
    let cy = clamp(*y, y0, y1);
    let dx = *x - cx;
    let dy = *y - cy;
    let d2 = dx * dx + dy * dy;
    if d2 >= radius * radius {
        return false;
    }
    if d2 > 1e-8 {
        let d = d2.sqrt();
        let push = radius - d;
        *x += (dx / d) * push;
        *y += (dy / d) * push;
    } else {
        // Center is inside the box: eject out of the nearest face.
        let left = *x - x0;
        let right = x1 - *x;
        let bottom = *y - y0;
        let top = y1 - *y;
        let m = left.min(right).min(bottom).min(top);
        if (m - left).abs() < 1e-6 {
            *x = x0 - radius;
        } else if (m - right).abs() < 1e-6 {
            *x = x1 + radius;
        } else if (m - bottom).abs() < 1e-6 {
            *y = y0 - radius;
        } else {
            *y = y1 + radius;
        }
    }
    true
}

/// Pushes `(x, y)` horizontally out of a cylinder `(cx, cy, cr)` if overlapped.
fn resolve_circle_circle(
    x: &mut f32,
    y: &mut f32,
    radius: f32,
    cx: f32,
    cy: f32,
    cr: f32,
) -> bool {
    let min_d = radius + cr;
    let dx = *x - cx;
    let dy = *y - cy;
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d {
        return false;
    }
    if d2 > 1e-8 {
        let d = d2.sqrt();
        let push = min_d - d;
        *x += (dx / d) * push;
        *y += (dy / d) * push;
    } else {
        *x += min_d;
    }
    true
}

/// Highest walkable floor/step surface beneath the capsule footprint that is reachable
/// from `current_z` (never snaps up onto tall roofs/walls).
pub fn support_height_under(world: &World, props: &[Prop], x: f32, y: f32, current_z: f32) -> f32 {
    let mut best = world.terrain_height(x, y).max(world.roads.curb_height_at(x, y));
    let reach = current_z + MAX_STEP_HEIGHT;

    let min_tx = (x - CAPSULE_RADIUS).floor() as i32;
    let max_tx = (x + CAPSULE_RADIUS).floor() as i32;
    let min_ty = (y - CAPSULE_RADIUS).floor() as i32;
    let max_ty = (y + CAPSULE_RADIUS).floor() as i32;
    for ty in min_ty..=max_ty {
        for tx in min_tx..=max_tx {
            let top = tile_top_height(world, tx, ty);
            if top <= best || top > reach {
                continue;
            }
            let cx = clamp(x, tx as f32, (tx + 1) as f32);
            let cy = clamp(y, ty as f32, (ty + 1) as f32);
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy < CAPSULE_RADIUS * CAPSULE_RADIUS {
                best = top;
            }
        }
    }

    for prop in props {
        let mut cols = [None; 2];
        let count = push_prop_colliders(prop, &mut cols);
        for c in cols.into_iter().take(count).flatten() {
            if c.top_z <= best || c.top_z > reach {
                continue;
            }
            let r = CAPSULE_RADIUS + c.radius;
            let dx = x - c.x;
            let dy = y - c.y;
            if dx * dx + dy * dy < r * r {
                best = c.top_z;
            }
        }
    }
    best
}

fn resolve_horizontal(
    world: &World,
    props: &[Prop],
    x: &mut f32,
    y: &mut f32,
    z: &mut f32,
) -> bool {
    let mut hit = false;
    let cur_z = *z;
    for _ in 0..RESOLVE_ITERS {
        let mut step_hit = false;
        let min_tx = (*x - CAPSULE_RADIUS).floor() as i32;
        let max_tx = (*x + CAPSULE_RADIUS).floor() as i32;
        let min_ty = (*y - CAPSULE_RADIUS).floor() as i32;
        let max_ty = (*y + CAPSULE_RADIUS).floor() as i32;

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                let top = tile_top_height(world, tx, ty);
                if top <= 0.0 {
                    continue;
                }
                // Check overlap first; step up if obstacle top is within MAX_STEP_HEIGHT.
                let cx = clamp(*x, tx as f32, (tx + 1) as f32);
                let cy = clamp(*y, ty as f32, (ty + 1) as f32);
                let dx = *x - cx;
                let dy = *y - cy;
                if dx * dx + dy * dy >= CAPSULE_RADIUS * CAPSULE_RADIUS {
                    continue;
                }
                if top <= cur_z + MAX_STEP_HEIGHT && top > *z {
                    *z = top;
                    continue;
                }
                if cur_z >= top - 1e-4 {
                    continue;
                }
                if resolve_circle_aabb(
                    x,
                    y,
                    CAPSULE_RADIUS,
                    tx as f32,
                    ty as f32,
                    (tx + 1) as f32,
                    (ty + 1) as f32,
                ) {
                    step_hit = true;
                }
            }
        }

        for prop in props {
            let mut cols = [None; 2];
            let count = push_prop_colliders(prop, &mut cols);
            for c in cols.into_iter().take(count).flatten() {
                if cur_z >= c.top_z - 1e-4 {
                    continue;
                }
                let dx = *x - c.x;
                let dy = *y - c.y;
                let r = CAPSULE_RADIUS + c.radius;
                if dx * dx + dy * dy >= r * r {
                    continue;
                }
                if c.top_z <= cur_z + MAX_STEP_HEIGHT && c.top_z > *z {
                    *z = c.top_z;
                    continue;
                }
                if resolve_circle_circle(x, y, CAPSULE_RADIUS, c.x, c.y, c.radius) {
                    step_hit = true;
                }
            }
        }

        // Traffic signal pole collision
        for pole in world.roads.signal_poles() {
            if cur_z >= crate::roads::SIGNAL_POLE_HEIGHT - 1e-4 {
                continue;
            }
            if resolve_circle_circle(x, y, CAPSULE_RADIUS, pole.x, pole.y, crate::roads::SIGNAL_POLE_RADIUS) {
                step_hit = true;
            }
        }

        if !step_hit {
            break;
        }
        hit = true;
    }
    hit
}

/// Steps the player capsule with substepped anti-tunneling, wall/corner/prop sliding,
/// automatic step-up up to `MAX_STEP_HEIGHT`, and safe ground clamping.
///
/// Horizontal velocity `(vx, vy)` is in world units/sec; `z` and `vz` are in world units.
pub fn step_player_capsule(
    world: &World,
    props: &[Prop],
    state: &mut CapsuleState,
    vx: f32,
    vy: f32,
    dt: f32,
    gravity: f32,
) {
    let dt = dt.clamp(0.0, 0.25);
    if dt <= 0.0 {
        return;
    }

    let total_dx = vx * dt;
    let total_dy = vy * dt;
    let dist = total_dx.hypot(total_dy);
    let steps = ((dist / MAX_SUBSTEP_DIST).ceil() as usize).clamp(1, 32);
    let sub_dt = dt / steps as f32;
    let step_dx = total_dx / steps as f32;
    let step_dy = total_dy / steps as f32;

    let mut hit_wall = false;
    for _ in 0..steps {
        let cur_th = world.terrain_height(state.x, state.y);
        let nx = state.x + step_dx;
        let ny = state.y + step_dy;
        let next_th = world.terrain_height(nx, ny);
        let t_norm = world.terrain_normal(nx, ny);
        // Prevent climbing slopes steeper than MAX_SLOPE_RAD (slide along the contour instead).
        if next_th > cur_th && !is_walkable_slope(t_norm[1]) {
            let dot = step_dx * t_norm[0] + step_dy * t_norm[2];
            let horiz_len2 = t_norm[0] * t_norm[0] + t_norm[2] * t_norm[2];
            if horiz_len2 > 1e-6 {
                state.x += step_dx - (dot / horiz_len2) * t_norm[0];
                state.y += step_dy - (dot / horiz_len2) * t_norm[2];
            }
            hit_wall = true;
        } else {
            state.x = nx;
            state.y = ny;
        }
        if resolve_horizontal(world, props, &mut state.x, &mut state.y, &mut state.z) {
            hit_wall = true;
        }

        // Vertical motion & landing (never falls below terrain height)
        state.z += state.vz * sub_dt;
        state.vz -= gravity * sub_dt;
        let support = support_height_under(world, props, state.x, state.y, state.z);
        if state.z <= support {
            state.z = support;
            if state.vz < 0.0 {
                state.vz = 0.0;
            }
            state.grounded = true;
        } else {
            state.grounded = false;
        }
    }

    // Final safety floor clamp
    if !state.x.is_finite() || !state.y.is_finite() {
        state.x = 3.5;
        state.y = 8.5;
    }
    let min_floor = world.terrain_height(state.x, state.y);
    if !state.z.is_finite() || state.z < min_floor {
        state.z = min_floor;
        state.vz = 0.0;
        state.grounded = true;
    }
    state.hit_wall = hit_wall;
}

/// Optional slope projection helper for sloped surfaces (keeps movement flat on steep walls).
pub fn project_onto_slope(vx: f32, vy: f32, slope: SlopeSurface) -> (f32, f32, f32) {
    let [nx, ny, nz] = slope.normal;
    if !is_walkable_slope(ny) {
        return (vx, 0.0, vy);
    }
    let dot = vx * nx + vy * nz;
    let vz = if ny.abs() > 1e-4 { -dot / ny } else { 0.0 };
    (vx, vz, vy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textures::WallTex;

    fn clear_box(world: &mut World, x0: i32, y0: i32, x1: i32, y1: i32) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some(t) = world.tile_mut(x, y) {
                    t.kind = TileKind::Empty;
                }
            }
        }
    }

    fn set_wall(world: &mut World, x: i32, y: i32, height: f32) {
        if let Some(t) = world.tile_mut(x, y) {
            t.kind = TileKind::Wall {
                tex: WallTex::CrackedConcrete,
                height,
            };
        }
    }

    #[test]
    fn slides_along_wall_without_penetrating() {
        let mut world = World::new(1);
        clear_box(&mut world, 0, 0, 12, 12);
        for y in 0..=12 {
            set_wall(&mut world, 6, y, 2.0);
        }
        let mut s = CapsuleState { x: 5.5, y: 5.0, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..20 {
            step_player_capsule(&world, &[], &mut s, 4.85, 4.85, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(s.hit_wall);
        assert!(s.x <= 6.0 - CAPSULE_RADIUS + 1e-3, "clipped into wall: x={}", s.x);
        assert!(s.y > 6.5, "should slide smoothly along +Y wall: y={}", s.y);
    }

    #[test]
    fn corner_and_closed_door_block_cleanly_without_sticking() {
        let mut world = World::new(2);
        clear_box(&mut world, 0, 0, 12, 12);
        set_wall(&mut world, 6, 6, 2.0);
        // Approach corner diagonally and slide cleanly past it
        let mut s = CapsuleState { x: 5.4, y: 5.4, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..30 {
            step_player_capsule(&world, &[], &mut s, 4.0, 2.5, 0.02, 8.5 * JUMP_WORLD_SCALE);
            let cx = clamp(s.x, 6.0, 7.0);
            let cy = clamp(s.y, 6.0, 7.0);
            let dist = (s.x - cx).hypot(s.y - cy);
            assert!(dist >= CAPSULE_RADIUS - 1e-3, "corner clip: dist={dist} pos=({},{})", s.x, s.y);
        }
        assert!(s.x > 6.2, "capsule got stuck on corner: x={}", s.x);

        // Closed door blocks, open door passes
        if let Some(t) = world.tile_mut(4, 4) {
            t.kind = TileKind::Door { open: 0.2 };
        }
        let mut sd = CapsuleState { x: 3.5, y: 4.5, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        step_player_capsule(&world, &[], &mut sd, 4.85, 0.0, 0.1, 8.5 * JUMP_WORLD_SCALE);
        assert!(sd.x <= 4.0 - CAPSULE_RADIUS + 1e-3, "passed closed door: x={}", sd.x);
        if let Some(t) = world.tile_mut(4, 4) {
            t.kind = TileKind::Door { open: 1.0 };
        }
        for _ in 0..10 {
            step_player_capsule(&world, &[], &mut sd, 4.85, 0.0, 0.05, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(sd.x > 4.6, "open door blocked player: x={}", sd.x);
    }

    #[test]
    fn dash_at_low_fps_does_not_tunnel_through_wall() {
        let mut world = World::new(3);
        clear_box(&mut world, 0, 0, 12, 12);
        for y in 0..=12 {
            set_wall(&mut world, 6, y, 2.0);
        }
        let mut s = CapsuleState { x: 5.5, y: 5.0, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        // Dash speed 15.0 u/s at very low FPS (dt = 0.20 -> 3.0 units/frame across a 1-unit wall!)
        for _ in 0..5 {
            step_player_capsule(&world, &[], &mut s, 15.0, 0.0, 0.20, 8.5 * JUMP_WORLD_SCALE);
            assert!(s.x <= 6.0 - CAPSULE_RADIUS + 1e-3, "tunneled through wall: x={}", s.x);
        }
    }

    #[test]
    fn step_up_curb_slope_and_never_falls_below_ground() {
        let mut world = World::new(4);
        clear_box(&mut world, 0, 0, 12, 12);
        set_wall(&mut world, 6, 5, 0.16); // step <= MAX_STEP_HEIGHT (0.22)
        let mut s = CapsuleState { x: 5.5, y: 5.5, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..20 {
            step_player_capsule(&world, &[], &mut s, 4.85, 0.0, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(s.x > 6.2, "failed to step onto low curb/stair: x={}", s.x);
        assert!(s.z >= 0.15, "should be supported on top of step: z={}", s.z);

        // Tall wall (height 1.0) is NOT steppable
        set_wall(&mut world, 8, 5, 1.0);
        for _ in 0..20 {
            step_player_capsule(&world, &[], &mut s, 4.85, 0.0, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(s.x <= 8.0 - CAPSULE_RADIUS + 1e-3, "climbed tall wall: x={}", s.x);

        // Heavy downward velocity at low FPS still lands safely at z >= 0.0
        let mut sf = CapsuleState { x: 2.5, y: 2.5, z: 0.2, vz: -50.0, grounded: false, hit_wall: false };
        step_player_capsule(&world, &[], &mut sf, 0.0, 0.0, 0.25, 8.5 * JUMP_WORLD_SCALE);
        assert_eq!(sf.z, 0.0);
        assert_eq!(sf.vz, 0.0);
        assert!(sf.grounded);

        // Slope walkability check
        assert!(is_walkable_slope(0.9));
        assert!(!is_walkable_slope(0.4));
        let (_, slope_vz, _) = project_onto_slope(4.0, 0.0, SlopeSurface { normal: [-0.3, 0.95, 0.0], height: 0.0 });
        assert!(slope_vz > 0.0);
    }

    #[test]
    fn solid_props_block_while_pickups_and_portal_center_pass() {
        let mut world = World::new(5);
        clear_box(&mut world, 0, 0, 12, 12);
        let props = vec![
            Prop::new(PropKind::Barrel, 6.0, 5.0),
            Prop::new(PropKind::Medkit, 4.5, 5.0),
            Prop::new(PropKind::Portal, 6.0, 8.5),
        ];
        // Medkit does not block; Barrel stops player cleanly
        let mut sb = CapsuleState { x: 4.0, y: 5.0, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..25 {
            step_player_capsule(&world, &props, &mut sb, 4.85, 0.0, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(sb.x > 4.6, "medkit should not block");
        assert!(sb.x <= 6.0 - (CAPSULE_RADIUS + 0.24) + 1e-3, "clipped into barrel: x={}", sb.x);

        // Center of Portal archway stays walkable
        let mut sp = CapsuleState { x: 6.0, y: 7.8, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..20 {
            step_player_capsule(&world, &props, &mut sp, 0.0, 4.85, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(sp.y > 9.0, "portal archway center blocked player: y={}", sp.y);
    }

    #[test]
    fn curb_step_up_and_signal_pole_collision() {
        let mut world = World::new(42);
        clear_box(&mut world, 0, 0, 20, 20);
        // Step from road (y=8.5, half-width 1.5) north onto raised footpath (y in [6.1, 7.0], curb height 0.08)
        let mut sc = CapsuleState { x: 16.0, y: 8.5, z: 0.0, vz: 0.0, grounded: true, hit_wall: false };
        for _ in 0..20 {
            step_player_capsule(&world, &[], &mut sc, 0.0, -4.85, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(sc.y < 7.0 && sc.y > 6.1, "should stand on footpath: y={}", sc.y);
        assert!(
            (sc.z - crate::roads::CURB_HEIGHT).abs() < 1e-3,
            "capsule should stand on curb height {}, got {}",
            crate::roads::CURB_HEIGHT,
            sc.z
        );

        // Walk directly into a traffic signal pole -> must stop outside pole radius
        let pole = world.roads.signal_poles()[0];
        let mut sp = CapsuleState {
            x: pole.x - 0.8,
            y: pole.y,
            z: crate::roads::CURB_HEIGHT,
            vz: 0.0,
            grounded: true,
            hit_wall: false,
        };
        for _ in 0..20 {
            step_player_capsule(&world, &[], &mut sp, 4.85, 0.0, 0.02, 8.5 * JUMP_WORLD_SCALE);
        }
        let d = (sp.x - pole.x).hypot(sp.y - pole.y);
        assert!(
            d >= CAPSULE_RADIUS + crate::roads::SIGNAL_POLE_RADIUS - 1e-3,
            "clipped into signal pole: dist={d}"
        );
    }

    #[test]
    fn capsule_follows_terrain_elevation_outside_city() {
        let mut world = World::new(77);
        world.ensure_chunks_around(80.0, 80.0, 1);
        clear_box(&mut world, 76, 76, 84, 84);
        let start_h = world.terrain_height(80.0, 80.0);
        let mut s = CapsuleState { x: 80.0, y: 80.0, z: start_h + 0.5, vz: 0.0, grounded: false, hit_wall: false };
        for _ in 0..30 {
            step_player_capsule(&world, &[], &mut s, 0.0, 0.0, 0.03, 8.5 * JUMP_WORLD_SCALE);
        }
        assert!(s.grounded, "capsule must land on hillside terrain");
        let h_now = world.terrain_height(s.x, s.y);
        assert!(
            (s.z - h_now).abs() < 1e-3,
            "capsule z={} should match terrain height {h_now}",
            s.z
        );
    }
}
