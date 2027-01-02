//! Third-person over-the-shoulder camera, sphere-cast spring arm, smooth character facing,
//! and crosshair-to-muzzle aim convergence (Step 7/50).
//!
//! Feature-independent so `src/game.rs`, `src/gpu/`, `src/android.rs`, and unit tests share
//! one exact source of truth for camera eye position, forward direction, and shot aiming.

use crate::entities::{Enemy, Prop, PropKind};
use crate::math::{clamp, wrap_angle};
use crate::world::{TileKind, World};

pub const MIN_DISTANCE: f32 = 1.2;
pub const MAX_DISTANCE: f32 = 4.5;
pub const DEFAULT_DISTANCE: f32 = 2.45;

pub const MIN_HEIGHT: f32 = 0.55;
pub const MAX_HEIGHT: f32 = 1.80;
pub const DEFAULT_HEIGHT: f32 = 0.92;

pub const DEFAULT_SHOULDER_OFFSET: f32 = 0.46;

pub const MIN_SENSITIVITY: f32 = 0.25;
pub const MAX_SENSITIVITY: f32 = 2.50;
pub const DEFAULT_SENSITIVITY: f32 = 1.00;

/// Downward look limit (radians, negative = looking down over character).
pub const PITCH_MIN: f32 = -0.68;
/// Upward look limit (radians, positive = looking up toward buildings/sky).
pub const PITCH_MAX: f32 = 0.58;
/// Slight downward angle on spawn so the street ahead reads clearly over the shoulder.
pub const DEFAULT_PITCH: f32 = -0.06;

/// Collision sphere radius for the camera spring arm.
pub const SPHERE_RADIUS: f32 = 0.22;
/// Minimum camera eye elevation above the `y = 0.0` floor plane.
pub const GROUND_CLEARANCE: f32 = 0.24;
/// Matches the steel sliding-door frame height emitted in `src/gpu/buildings.rs`.
pub const DOOR_COLLISION_HEIGHT: f32 = 1.28;
/// Spring-arm exponential return rate (1/s) once an obstacle clears.
pub const RETURN_SPEED: f32 = 6.5;
/// Smooth character yaw alignment speed (1/s).
pub const CHAR_TURN_SPEED: f32 = 11.5;
/// Maximum crosshair raycast range when converging shots onto open air.
pub const AIM_MAX_RANGE: f32 = 40.0;
/// First-person camera elevation above feet (matches soldier eye line under TARGET_HEIGHT = 1.05).
pub const FIRST_PERSON_EYE_HEIGHT: f32 = 0.94;
/// Exponential transition rate (1/s) when toggling between first and third person.
pub const MODE_BLEND_SPEED: f32 = 12.0;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CameraMode {
    #[default]
    ThirdPerson = 0,
    FirstPerson = 1,
}

impl CameraMode {
    pub fn from_u8(v: u8) -> Self {
        if v == 1 {
            CameraMode::FirstPerson
        } else {
            CameraMode::ThirdPerson
        }
    }

    pub fn as_saved_str(self) -> &'static str {
        match self {
            CameraMode::ThirdPerson => "3p",
            CameraMode::FirstPerson => "1p",
        }
    }

    pub fn parse_saved(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1p" | "first" | "first_person" | "fps" | "1" | "true" => CameraMode::FirstPerson,
            _ => CameraMode::ThirdPerson,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraConfig {
    pub distance: f32,
    pub height: f32,
    pub shoulder_offset: f32,
    pub sensitivity: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            distance: DEFAULT_DISTANCE,
            height: DEFAULT_HEIGHT,
            shoulder_offset: DEFAULT_SHOULDER_OFFSET,
            sensitivity: DEFAULT_SENSITIVITY,
        }
    }
}

impl CameraConfig {
    /// Clamps every field into a safe finite range, replacing NaN/Inf with defaults.
    pub fn sanitized(self) -> Self {
        let safe = |v: f32, lo: f32, hi: f32, def: f32| {
            if v.is_finite() {
                clamp(v, lo, hi)
            } else {
                def
            }
        };
        Self {
            distance: safe(self.distance, MIN_DISTANCE, MAX_DISTANCE, DEFAULT_DISTANCE),
            height: safe(self.height, MIN_HEIGHT, MAX_HEIGHT, DEFAULT_HEIGHT),
            shoulder_offset: safe(self.shoulder_offset, -1.0, 1.0, DEFAULT_SHOULDER_OFFSET),
            sensitivity: safe(self.sensitivity, MIN_SENSITIVITY, MAX_SENSITIVITY, DEFAULT_SENSITIVITY),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CameraState {
    pub mode: CameraMode,
    /// Smoothly blends `0.0` (third person) <-> `1.0` (first person).
    pub first_person_blend: f32,
    pub current_shoulder: f32,
    pub current_dist: f32,
    /// Character model yaw in right-handed Y-up convention (`local +Z` -> `(sin(yaw), 0, cos(yaw))`).
    pub char_yaw: f32,
    pub eye: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub pivot: [f32; 3],
    pub initialized: bool,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            mode: CameraMode::ThirdPerson,
            first_person_blend: 0.0,
            current_shoulder: DEFAULT_SHOULDER_OFFSET,
            current_dist: DEFAULT_DISTANCE,
            char_yaw: std::f32::consts::FRAC_PI_2, // facing +X (game angle = 0.0)
            eye: [0.0, DEFAULT_HEIGHT, DEFAULT_SHOULDER_OFFSET],
            fwd: [1.0, 0.0, 0.0],
            right: [0.0, 0.0, 1.0],
            pivot: [0.0, DEFAULT_HEIGHT, 0.0],
            initialized: false,
        }
    }
}

impl CameraState {
    pub fn reset(&mut self, aim_angle: f32) {
        self.initialized = false;
        self.char_yaw = aim_angle_to_model_yaw(aim_angle);
        self.first_person_blend = if self.mode == CameraMode::FirstPerson { 1.0 } else { 0.0 };
    }

    pub fn set_mode(&mut self, mode: CameraMode) {
        self.mode = mode;
    }

    /// Hide player's own head & body mesh in first person (shadow pass remains enabled).
    #[inline]
    pub fn should_hide_body(&self) -> bool {
        self.first_person_blend > 0.72
    }
}

/// Convert `Player::angle` (`dir = (cos(a), sin(a))` in X/Z plane) to the model yaw used by
/// `model_matrix_y_yaw`, which maps local `+Z` to `(sin(yaw), 0, cos(yaw))`.
#[inline]
pub fn aim_angle_to_model_yaw(aim_angle: f32) -> f32 {
    aim_angle.cos().atan2(aim_angle.sin())
}

/// Shortest-arc exponential angle smoothing across the `-PI/+PI` seam.
#[inline]
pub fn smooth_angle_toward(current: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let delta = wrap_angle(target - current);
    let alpha = (1.0 - (-rate * dt.max(0.0)).exp()).clamp(0.0, 1.0);
    wrap_angle(current + delta * alpha)
}

/// Smoothly damps a spring-arm scalar: snaps IN immediately on collision, eases OUT when clear.
#[inline]
fn damp_spring_arm(current: f32, target: f32, dt: f32, initialized: bool) -> f32 {
    if !initialized || target <= current {
        target
    } else {
        let alpha = (1.0 - (-RETURN_SPEED * dt.max(0.0)).exp()).clamp(0.0, 1.0);
        current + (target - current) * alpha
    }
}

/// Returns `true` if a sphere of `radius` centered at `(x, y, z)` intersects any solid wall,
/// closed sliding door, or the ground plane (`y < GROUND_CLEARANCE` when `check_ground`).
pub fn sphere_collides_world(world: &World, x: f32, y: f32, z: f32, radius: f32) -> bool {
    let min_tx = (x - radius).floor() as i32;
    let max_tx = (x + radius).floor() as i32;
    let min_tz = (z - radius).floor() as i32;
    let max_tz = (z + radius).floor() as i32;
    let r2 = radius * radius;
    let low_y = y - radius;

    for tz in min_tz..=max_tz {
        for tx in min_tx..=max_tx {
            let top_y = match world.tile_at(tx, tz).kind {
                TileKind::Wall { height, .. } => height,
                TileKind::Door { open } if open < 0.72 => DOOR_COLLISION_HEIGHT,
                _ => continue,
            };
            if low_y >= top_y {
                continue;
            }
            // Exact horizontal circle-vs-AABB distance test (zero corner blind spots)
            let cx = clamp(x, tx as f32, (tx + 1) as f32);
            let cz = clamp(z, tz as f32, (tz + 1) as f32);
            let dx = x - cx;
            let dz = z - cz;
            if dx * dx + dz * dz < r2 {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if the exact point `(x, y, z)` lies inside a solid wall or closed door.
#[inline]
pub fn point_inside_solid(world: &World, x: f32, y: f32, z: f32) -> bool {
    match world.tile_at(x.floor() as i32, z.floor() as i32).kind {
        TileKind::Wall { height, .. } => y >= 0.0 && y <= height,
        TileKind::Door { open } if open < 0.72 => y >= 0.0 && y <= DOOR_COLLISION_HEIGHT,
        _ => false,
    }
}

/// Casts a sphere of `radius` along `start -> end` and returns the maximum safe fraction
/// `t in [0.0, 1.0]` before hitting a wall or closed door (with binary refinement).
pub fn sphere_cast_world(world: &World, start: [f32; 3], end: [f32; 3], radius: f32) -> f32 {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let dz = end[2] - start[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist < 1e-5 {
        return 1.0;
    }

    let steps = (dist / 0.04).ceil().max(1.0) as usize;
    let mut last_safe_t = 0.0f32;
    for s in 1..=steps {
        let t = (s as f32) / (steps as f32);
        let px = start[0] + dx * t;
        let py = start[1] + dy * t;
        let pz = start[2] + dz * t;
        if sphere_collides_world(world, px, py, pz, radius) {
            // Refine the exact collision boundary between `last_safe_t` and `t`.
            let mut lo = last_safe_t;
            let mut hi = t;
            for _ in 0..6 {
                let mid = (lo + hi) * 0.5;
                if sphere_collides_world(
                    world,
                    start[0] + dx * mid,
                    start[1] + dy * mid,
                    start[2] + dz * mid,
                    radius,
                ) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return lo;
        }
        last_safe_t = t;
    }
    1.0
}

/// Advances the over-the-shoulder third-person camera state and resolves wall/ground collisions.
#[allow(clippy::too_many_arguments)]
pub fn update_third_person_camera(
    state: &mut CameraState,
    config: CameraConfig,
    world: &World,
    player_x: f32,
    player_z: f32,
    jump_y: f32,
    aim_yaw: f32,
    pitch: f32,
    dt: f32,
) {
    let cfg = config.sanitized();
    let p = clamp(pitch, PITCH_MIN, PITCH_MAX);
    let cos_p = p.cos();
    let fwd = [aim_yaw.cos() * cos_p, p.sin(), aim_yaw.sin() * cos_p];
    let right = [-aim_yaw.sin(), 0.0, aim_yaw.cos()];

    let target_model_yaw = aim_angle_to_model_yaw(aim_yaw);
    if !state.initialized {
        state.char_yaw = target_model_yaw;
    } else {
        state.char_yaw = smooth_angle_toward(state.char_yaw, target_model_yaw, CHAR_TURN_SPEED, dt);
    }

    let center = [player_x, cfg.height + jump_y, player_z];

    // Stage 1: Lateral sphere cast from player center to right shoulder so hugging a wall on
    // the right never pushes the spring arm origin inside geometry.
    let desired_shoulder_pt = [
        center[0] + right[0] * cfg.shoulder_offset,
        center[1],
        center[2] + right[2] * cfg.shoulder_offset,
    ];
    let shoulder_t = sphere_cast_world(world, center, desired_shoulder_pt, SPHERE_RADIUS);
    let max_shoulder = cfg.shoulder_offset * shoulder_t;
    let shoulder_off = damp_spring_arm(
        state.current_shoulder,
        max_shoulder,
        dt,
        state.initialized,
    );
    state.current_shoulder = shoulder_off;

    let pivot = [
        center[0] + right[0] * shoulder_off,
        center[1],
        center[2] + right[2] * shoulder_off,
    ];

    // Stage 2: Rear spring-arm sphere cast from shoulder pivot behind the character.
    let desired_eye = [
        pivot[0] - fwd[0] * cfg.distance,
        (pivot[1] - fwd[1] * cfg.distance).max(GROUND_CLEARANCE),
        pivot[2] - fwd[2] * cfg.distance,
    ];
    let arm_t = sphere_cast_world(world, pivot, desired_eye, SPHERE_RADIUS);
    let max_dist = cfg.distance * arm_t;
    let arm_dist = damp_spring_arm(state.current_dist, max_dist, dt, state.initialized);
    state.current_dist = arm_dist;

    let mut tp_eye = [
        pivot[0] - fwd[0] * arm_dist,
        (pivot[1] - fwd[1] * arm_dist).max(GROUND_CLEARANCE),
        pivot[2] - fwd[2] * arm_dist,
    ];

    // Final safety guarantee: after ground clamping, verify eye still clears nearby walls.
    if tp_eye[1] > pivot[1] - fwd[1] * arm_dist + 1e-4
        && sphere_collides_world(world, tp_eye[0], tp_eye[1], tp_eye[2], SPHERE_RADIUS)
    {
        let lift_t = sphere_cast_world(world, pivot, tp_eye, SPHERE_RADIUS);
        tp_eye = [
            pivot[0] + (tp_eye[0] - pivot[0]) * lift_t,
            (pivot[1] + (tp_eye[1] - pivot[1]) * lift_t).max(GROUND_CLEARANCE),
            pivot[2] + (tp_eye[2] - pivot[2]) * lift_t,
        ];
        state.current_dist = (arm_dist * lift_t).min(state.current_dist);
    }

    // First-person eye position (centered at player eye line, pushed back/safe if touching a wall)
    let fp_origin = [player_x, (FIRST_PERSON_EYE_HEIGHT + jump_y).max(GROUND_CLEARANCE), player_z];
    let fp_eye = if sphere_collides_world(world, fp_origin[0], fp_origin[1], fp_origin[2], SPHERE_RADIUS * 0.75) {
        let safe_t = sphere_cast_world(world, center, fp_origin, SPHERE_RADIUS * 0.75);
        [
            center[0] + (fp_origin[0] - center[0]) * safe_t,
            (center[1] + (fp_origin[1] - center[1]) * safe_t).max(GROUND_CLEARANCE),
            center[2] + (fp_origin[2] - center[2]) * safe_t,
        ]
    } else {
        fp_origin
    };

    // Smoothly blend camera mode while preserving identical aim yaw & pitch (`fwd`, `right`)
    let target_blend = if state.mode == CameraMode::FirstPerson { 1.0 } else { 0.0 };
    if !state.initialized {
        state.first_person_blend = target_blend;
    } else {
        let alpha = (1.0 - (-MODE_BLEND_SPEED * dt.max(0.0)).exp()).clamp(0.0, 1.0);
        state.first_person_blend += (target_blend - state.first_person_blend) * alpha;
        if (state.first_person_blend - target_blend).abs() < 1e-4 {
            state.first_person_blend = target_blend;
        }
    }
    let b = state.first_person_blend;
    let s = b * b * (3.0 - 2.0 * b);
    let eye = [
        tp_eye[0] + (fp_eye[0] - tp_eye[0]) * s,
        tp_eye[1] + (fp_eye[1] - tp_eye[1]) * s,
        tp_eye[2] + (fp_eye[2] - tp_eye[2]) * s,
    ];

    state.eye = eye;
    state.fwd = fwd;
    state.right = right;
    state.pivot = pivot;
    state.initialized = true;
}

/// Intersection distance along ray `(origin, dir)` with a vertical Y-axis cylinder centered at
/// `(cx, cz)` spanning `y in [0.0, height]`. Returns the closest valid `t >= min_t`.
fn ray_cylinder_hit(
    origin: [f32; 3],
    dir: [f32; 3],
    cx: f32,
    cz: f32,
    radius: f32,
    height: f32,
    min_t: f32,
    max_t: f32,
) -> Option<f32> {
    let ox = origin[0] - cx;
    let oz = origin[2] - cz;
    let a = dir[0] * dir[0] + dir[2] * dir[2];
    if a < 1e-6 {
        return None;
    }
    let b = 2.0 * (ox * dir[0] + oz * dir[2]);
    let c = ox * ox + oz * oz - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t0 = (-b - sqrt_d) / (2.0 * a);
    let t1 = (-b + sqrt_d) / (2.0 * a);
    for t in [t0, t1] {
        if t >= min_t && t <= max_t {
            let hy = origin[1] + dir[1] * t;
            if hy >= 0.0 && hy <= height {
                return Some(t);
            }
        }
    }
    None
}

/// Traces the exact center crosshair ray `(eye, fwd)` into the 3D world to find where the
/// crosshair points, ignoring anything behind the player plane so shots never fire backwards.
#[allow(clippy::too_many_arguments)]
pub fn compute_crosshair_aim_target(
    eye: [f32; 3],
    fwd: [f32; 3],
    player_x: f32,
    player_z: f32,
    world: &World,
    enemies: &[Enemy],
    props: &[Prop],
    max_range: f32,
) -> [f32; 3] {
    // Only accept hits strictly in front of the player along camera forward.
    let player_t = (player_x - eye[0]) * fwd[0] + (player_z - eye[2]) * fwd[2];
    let min_t = (player_t + 0.15).max(0.2);
    let mut best_t = max_range.max(min_t + 1.0);

    // 1. Ground plane intersection (y = 0.0)
    if fwd[1] < -1e-4 {
        let tg = -eye[1] / fwd[1];
        if tg >= min_t && tg < best_t {
            best_t = tg;
        }
    }

    // 2. Solid walls and closed doors
    let step = 0.12f32;
    let mut d = min_t;
    while d < best_t {
        let px = eye[0] + fwd[0] * d;
        let py = eye[1] + fwd[1] * d;
        let pz = eye[2] + fwd[2] * d;
        if point_inside_solid(world, px, py, pz) {
            let mut lo = (d - step).max(min_t);
            let mut hi = d;
            for _ in 0..5 {
                let mid = (lo + hi) * 0.5;
                if point_inside_solid(
                    world,
                    eye[0] + fwd[0] * mid,
                    eye[1] + fwd[1] * mid,
                    eye[2] + fwd[2] * mid,
                ) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            best_t = hi;
            break;
        }
        d += step;
    }

    // 3. Active enemies (matching hitscan cylinder radius in `src/game.rs`)
    for e in enemies {
        let rad = e.kind.radius() * 1.15;
        let h = e.kind.scale() * 1.08;
        if let Some(t) = ray_cylinder_hit(eye, fwd, e.x, e.y, rad, h, min_t, best_t) {
            best_t = t;
        }
    }

    // 4. Destructible props (barrels & portals, matching `src/game.rs` radii)
    for prop in props {
        if !prop.active {
            continue;
        }
        let (rad, h) = match prop.kind {
            PropKind::Barrel => (0.42, 0.72),
            PropKind::Portal => (0.85, 1.85),
            _ => continue,
        };
        if let Some(t) = ray_cylinder_hit(eye, fwd, prop.x, prop.y, rad, h, min_t, best_t) {
            best_t = t;
        }
    }

    [
        eye[0] + fwd[0] * best_t,
        eye[1] + fwd[1] * best_t,
        eye[2] + fwd[2] * best_t,
    ]
}

/// Computes the horizontal firing angle from the player's muzzle position `(player_x, player_z)`
/// so shots converge directly onto `target_pt` even when the camera is offset over the shoulder.
#[inline]
pub fn compute_muzzle_aim_angle(
    player_x: f32,
    player_z: f32,
    target_pt: [f32; 3],
    fallback_angle: f32,
) -> f32 {
    let dx = target_pt[0] - player_x;
    let dz = target_pt[2] - player_z;
    if dx * dx + dz * dz > 0.0025 {
        dz.atan2(dx)
    } else {
        fallback_angle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::{EnemyKind, PropKind};
    use crate::textures::WallTex;
    use crate::world::TileKind;

    fn open_world() -> World {
        let mut w = World::new(7);
        // Clear a generous 18x18 test arena around (10, 10)
        for z in 2..=20 {
            for x in 2..=20 {
                if let Some(t) = w.tile_mut(x, z) {
                    t.kind = TileKind::Empty;
                }
            }
        }
        w
    }

    fn set_wall(w: &mut World, x: i32, z: i32, height: f32) {
        if let Some(t) = w.tile_mut(x, z) {
            t.kind = TileKind::Wall {
                tex: WallTex::SteelBunker,
                height,
            };
        }
    }

    #[test]
    fn spring_arm_never_enters_wall_in_narrow_lane() {
        let mut w = open_world();
        // Build a narrow 1-tile-wide corridor running East-West at z = 10..11
        for x in 4..=16 {
            set_wall(&mut w, x, 9, 3.0);
            set_wall(&mut w, x, 11, 3.0);
        }
        // And a wall directly behind the player at x = 8
        set_wall(&mut w, 8, 10, 3.0);

        let mut st = CameraState::default();
        let cfg = CameraConfig::default();
        update_third_person_camera(&mut st, cfg, &w, 9.5, 10.5, 0.0, 0.0, -0.05, 0.016);

        assert!(
            !sphere_collides_world(&w, st.eye[0], st.eye[1], st.eye[2], SPHERE_RADIUS),
            "camera eye {:?} must not intersect walls in narrow lane",
            st.eye
        );
        assert!(
            st.eye[0] >= 9.0 + SPHERE_RADIUS - 0.01,
            "camera eye x={} penetrated rear wall at x=9.0",
            st.eye[0]
        );
        assert!(
            st.eye[2] >= 10.0 + SPHERE_RADIUS - 0.01 && st.eye[2] <= 11.0 - SPHERE_RADIUS + 0.01,
            "camera eye z={} penetrated side walls [10, 11]",
            st.eye[2]
        );
    }

    #[test]
    fn spring_arm_snaps_in_on_hit_and_returns_smoothly() {
        let mut w = open_world();
        set_wall(&mut w, 8, 10, 3.0);

        let cfg = CameraConfig {
            distance: 3.0,
            ..CameraConfig::default()
        };
        let mut st = CameraState::default();
        // Frame 1 in open space establishes full distance
        update_third_person_camera(&mut st, cfg, &w, 13.0, 10.5, 0.0, 0.0, 0.0, 0.016);
        assert!((st.current_dist - 3.0).abs() < 1e-3);

        // Move back near the wall at x = 9.0 -> must snap IN immediately
        update_third_person_camera(&mut st, cfg, &w, 9.8, 10.5, 0.0, 0.0, 0.0, 0.016);
        let snapped = st.current_dist;
        assert!(snapped < 1.0, "expected immediate pull-in, got {snapped}");
        assert!(!sphere_collides_world(&w, st.eye[0], st.eye[1], st.eye[2], SPHERE_RADIUS));

        // Walk back into open space -> must return smoothly (not teleport instantly)
        update_third_person_camera(&mut st, cfg, &w, 14.0, 10.5, 0.0, 0.0, 0.0, 0.016);
        let after_one = st.current_dist;
        assert!(
            after_one > snapped && after_one < cfg.distance,
            "expected smooth return between {snapped} and {}, got {after_one}",
            cfg.distance
        );
        for _ in 0..120 {
            update_third_person_camera(&mut st, cfg, &w, 14.0, 10.5, 0.0, 0.0, 0.0, 0.016);
        }
        assert!((st.current_dist - cfg.distance).abs() < 0.02);
    }

    #[test]
    fn spring_arm_clamps_above_ground_when_looking_up() {
        let w = open_world();
        let mut st = CameraState::default();
        let cfg = CameraConfig::default();
        // Strong upward pitch would put naive eye well below y = 0.0
        update_third_person_camera(&mut st, cfg, &w, 10.5, 10.5, 0.0, 0.0, PITCH_MAX, 0.016);
        assert!(
            st.eye[1] >= GROUND_CLEARANCE - 1e-5,
            "camera eye y={} dropped below ground clearance {}",
            st.eye[1],
            GROUND_CLEARANCE
        );
    }

    #[test]
    fn shoulder_offset_pulls_in_when_hugging_right_wall() {
        let mut w = open_world();
        // Wall immediately to the player's right (+Z when looking +X)
        set_wall(&mut w, 10, 11, 3.0);

        let mut st = CameraState::default();
        let cfg = CameraConfig::default();
        update_third_person_camera(&mut st, cfg, &w, 10.5, 10.72, 0.0, 0.0, 0.0, 0.016);
        assert!(
            st.current_shoulder < cfg.shoulder_offset,
            "shoulder offset {} should retract near right wall",
            st.current_shoulder
        );
        assert!(!sphere_collides_world(&w, st.pivot[0], st.pivot[1], st.pivot[2], SPHERE_RADIUS));
    }

    #[test]
    fn crosshair_aim_converges_onto_offset_enemy_and_barrel() {
        let w = open_world();
        let mut st = CameraState::default();
        let cfg = CameraConfig::default();
        let px = 10.0;
        let pz = 10.0;
        update_third_person_camera(&mut st, cfg, &w, px, pz, 0.0, 0.0, -0.02, 0.016);

        // Enemy placed directly on the OFFSET camera crosshair line (NOT on player centerline z=10.0)
        let target_z = st.eye[2];
        let enemy_x = 16.0;
        let enemies = vec![Enemy::new(EnemyKind::Imp, enemy_x, target_z, 1.0)];
        let props = Vec::new();

        let target = compute_crosshair_aim_target(st.eye, st.fwd, px, pz, &w, &enemies, &props, AIM_MAX_RANGE);
        let aim_ang = compute_muzzle_aim_angle(px, pz, target, 0.0);

        // Shot along aim_ang must hit the enemy cylinder; naive angle=0 would miss!
        let dx = aim_ang.cos();
        let dz = aim_ang.sin();
        let vx = enemy_x - px;
        let vz = target_z - pz;
        let perp_converged = (vx * dz - vz * dx).abs();
        let perp_naive = (target_z - pz).abs();
        assert!(
            perp_naive > EnemyKind::Imp.radius() * 1.15,
            "test setup check: naive angle should miss (perp_naive={perp_naive})"
        );
        assert!(
            perp_converged < 0.05,
            "converged shot missed crosshair target (perp={perp_converged})"
        );

        // Also verify barrel aiming when pitching the crosshair down onto the barrel body (height 0.71)
        update_third_person_camera(&mut st, cfg, &w, px, pz, 0.0, 0.0, DEFAULT_PITCH, 0.016);
        let barrel_props = vec![Prop::new(PropKind::Barrel, 14.0, target_z)];
        let b_target = compute_crosshair_aim_target(st.eye, st.fwd, px, pz, &w, &[], &barrel_props, AIM_MAX_RANGE);
        assert!((b_target[0] - 14.0).abs() < 0.6, "expected barrel hit near x=14, got {:?}", b_target);
    }

    #[test]
    fn crosshair_aim_ignores_walls_behind_player() {
        let mut w = open_world();
        // Wall behind the player between camera and player? Even if placed at x=9.0 right behind px=10.0:
        set_wall(&mut w, 9, 10, 3.0);
        let eye = [8.2, 0.92, 10.46];
        let fwd = [1.0, 0.0, 0.0];
        let target = compute_crosshair_aim_target(eye, fwd, 10.5, 10.0, &w, &[], &[], AIM_MAX_RANGE);
        assert!(target[0] > 10.5, "aim target {:?} must be ahead of player", target);
    }

    #[test]
    fn smooth_angle_takes_shortest_path_across_pi_seam() {
        let a = std::f32::consts::PI - 0.1;
        let b = -std::f32::consts::PI + 0.1;
        let mid = smooth_angle_toward(a, b, 10.0, 0.05);
        assert!(
            wrap_angle(mid - a).abs() < 0.25,
            "expected short step across seam from {a} toward {b}, got {mid}"
        );
    }

    #[test]
    fn camera_config_sanitizes_corrupt_values() {
        let bad = CameraConfig {
            distance: f32::NAN,
            height: 99.0,
            shoulder_offset: f32::NEG_INFINITY,
            sensitivity: -5.0,
        }
        .sanitized();
        assert_eq!(bad.distance, DEFAULT_DISTANCE);
        assert_eq!(bad.height, MAX_HEIGHT);
        assert_eq!(bad.shoulder_offset, DEFAULT_SHOULDER_OFFSET);
        assert_eq!(bad.sensitivity, MIN_SENSITIVITY);
    }

    #[test]
    fn camera_mode_parse_and_roundtrip() {
        assert_eq!(CameraMode::parse_saved("1p"), CameraMode::FirstPerson);
        assert_eq!(CameraMode::parse_saved(" FIRST "), CameraMode::FirstPerson);
        assert_eq!(CameraMode::parse_saved("1"), CameraMode::FirstPerson);
        assert_eq!(CameraMode::parse_saved("true"), CameraMode::FirstPerson);
        assert_eq!(CameraMode::parse_saved("3p"), CameraMode::ThirdPerson);
        assert_eq!(CameraMode::parse_saved("0"), CameraMode::ThirdPerson);
        for corrupt in ["", "   ", "2", "vr", "null", "NaN"] {
            assert_eq!(CameraMode::parse_saved(corrupt), CameraMode::ThirdPerson);
        }
        for m in [CameraMode::ThirdPerson, CameraMode::FirstPerson] {
            assert_eq!(CameraMode::parse_saved(m.as_saved_str()), m);
        }
    }

    #[test]
    fn first_person_switch_preserves_yaw_pitch_hides_body_and_clears_walls() {
        let mut world = World::new(11);
        for z in 0..16 {
            for x in 0..16 {
                if let Some(t) = world.tile_mut(x, z) {
                    t.kind = TileKind::Empty;
                }
            }
        }
        let cfg = CameraConfig::default();
        let mut state = CameraState::default();
        update_third_person_camera(&mut state, cfg, &world, 8.0, 8.0, 0.0, 0.4, -0.15, 0.016);
        let tp_fwd = state.fwd;
        let tp_right = state.right;
        assert!(!state.should_hide_body());

        // Toggle to 1P and step repeatedly
        state.set_mode(CameraMode::FirstPerson);
        let mut last_blend = state.first_person_blend;
        for _ in 0..40 {
            update_third_person_camera(&mut state, cfg, &world, 8.0, 8.0, 0.0, 0.4, -0.15, 0.016);
            assert!(state.first_person_blend >= last_blend - 1e-5);
            last_blend = state.first_person_blend;
            for i in 0..3 {
                assert!((state.fwd[i] - tp_fwd[i]).abs() < 1e-5);
                assert!((state.right[i] - tp_right[i]).abs() < 1e-5);
            }
        }
        assert!(state.should_hide_body());
        assert!((state.eye[1] - FIRST_PERSON_EYE_HEIGHT).abs() < 1e-3);

        // Toggle back to 3P repeatedly without NaN/crash
        for _ in 0..6 {
            state.set_mode(CameraMode::ThirdPerson);
            update_third_person_camera(&mut state, cfg, &world, 8.0, 8.0, 0.0, 0.4, -0.15, 0.016);
            state.set_mode(CameraMode::FirstPerson);
            update_third_person_camera(&mut state, cfg, &world, 8.0, 8.0, 0.0, 0.4, -0.15, 0.016);
            assert!(state.eye[0].is_finite() && state.eye[1].is_finite() && state.eye[2].is_finite());
        }
    }

    #[test]
    fn aim_direction_matches_target_in_both_camera_modes() {
        let mut world = World::new(12);
        for z in 0..24 {
            for x in 0..24 {
                if let Some(t) = world.tile_mut(x, z) {
                    t.kind = TileKind::Empty;
                }
            }
        }
        let cfg = CameraConfig::default();

        // 3P aim converges onto enemy sitting under the shoulder-offset 3P crosshair
        let mut tp = CameraState::default();
        update_third_person_camera(&mut tp, cfg, &world, 6.0, 8.0, 0.0, 0.0, 0.0, 0.016);
        let tp_enemies = vec![Enemy::new(crate::entities::EnemyKind::Imp, 14.0, tp.eye[2], 1.0)];
        let tp_target = compute_crosshair_aim_target(tp.eye, tp.fwd, 6.0, 8.0, &world, &tp_enemies, &[], AIM_MAX_RANGE);
        let tp_aim = compute_muzzle_aim_angle(6.0, 8.0, tp_target, 0.0);
        assert!(tp_target[0] < 14.5, "3P crosshair should hit enemy, got {tp_target:?}");
        assert!((tp_aim - (tp_target[2] - 8.0).atan2(tp_target[0] - 6.0)).abs() < 1e-4);

        // 1P aim converges onto enemy sitting under the centered 1P crosshair
        let mut fp = CameraState::default();
        fp.set_mode(CameraMode::FirstPerson);
        update_third_person_camera(&mut fp, cfg, &world, 6.0, 8.0, 0.0, 0.0, 0.0, 0.016);
        let fp_enemies = vec![Enemy::new(crate::entities::EnemyKind::Imp, 14.0, fp.eye[2], 1.0)];
        let fp_target = compute_crosshair_aim_target(fp.eye, fp.fwd, 6.0, 8.0, &world, &fp_enemies, &[], AIM_MAX_RANGE);
        let fp_aim = compute_muzzle_aim_angle(6.0, 8.0, fp_target, 0.0);
        assert!(fp_target[0] < 14.5, "1P crosshair should hit enemy, got {fp_target:?}");
        assert!(fp_aim.abs() < 1e-3, "1P aim should be dead center, got {fp_aim}");
        assert!((tp.fwd[0] - fp.fwd[0]).abs() < 1e-5 && (tp.fwd[1] - fp.fwd[1]).abs() < 1e-5);
    }
}
