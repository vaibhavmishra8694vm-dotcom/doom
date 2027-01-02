//! Core game state machine, FPS movement, weapons, AI, open-world streaming, and combat.

use crate::audio::{AudioQueue, SoundEvent};
#[cfg(feature = "gpu-renderer")]
use crate::camera::{compute_crosshair_aim_target, compute_muzzle_aim_angle, AIM_MAX_RANGE};
use crate::camera::{update_third_person_camera, CameraConfig, CameraState, PITCH_MAX, PITCH_MIN};
use crate::entities::{Enemy, EnemyKind, Particle, Player, ProjKind, Projectile, Prop, PropKind, WeaponKind};
#[cfg(feature = "cpu-renderer")]
use crate::math::rgb_to_abgr;
use crate::math::{clamp, rgb, wrap_angle, Rng};
use crate::physics::{step_player_capsule, CapsuleState, JUMP_WORLD_SCALE};
#[cfg(feature = "cpu-renderer")]
use crate::renderer::{RenderState, Renderer, FB_H, FB_W};
use crate::textures::TextureAtlas;
use crate::types::ScreenMode;
use crate::world::{SpawnKind, TileKind, World};

#[derive(Clone, Copy, Debug, Default)]
pub struct InputState {
    pub forward: bool,
    pub backward: bool,
    pub strafe_left: bool,
    pub strafe_right: bool,
    pub turn_left: bool,
    pub turn_right: bool,
    pub fire: bool,
    pub sprint: bool,
    pub jump: bool,
    pub dash_pressed: bool,
    pub interact_pressed: bool,
    pub confirm_pressed: bool,
    pub restart_pressed: bool,
    pub pause_pressed: bool,
    pub map_pressed: bool,
    pub weapon_slot: u8, // 0 = unchanged, 1..=4 = select weapon
    pub mouse_dx: f32,
    pub mouse_dy: f32,
}

impl InputState {
    pub fn clear_edges(&mut self) {
        self.dash_pressed = false;
        self.interact_pressed = false;
        self.confirm_pressed = false;
        self.restart_pressed = false;
        self.pause_pressed = false;
        self.map_pressed = false;
        self.weapon_slot = 0;
        self.mouse_dx = 0.0;
        self.mouse_dy = 0.0;
    }
}

pub struct Game {
    pub world: World,
    pub player: Player,
    pub camera_config: CameraConfig,
    pub camera_state: CameraState,
    pub enemies: Vec<Enemy>,
    pub props: Vec<Prop>,
    pub projectiles: Vec<Projectile>,
    pub particles: Vec<Particle>,
    pub atlas: TextureAtlas,
    #[cfg(feature = "cpu-renderer")]
    pub renderer: Renderer,
    pub audio: AudioQueue,
    pub rng: Rng,
    pub time: f32,
    pub time_survived: f32,
    pub screen_mode: ScreenMode,
    pub banner_text: String,
    pub banner_timer: f32,
    pub nearby_prompt: String,
    pub best_score: u32,
    pub gps: crate::roads::GpsState,
    #[cfg(feature = "cpu-renderer")]
    pub abgr_fb: Vec<u32>,
    seed_counter: u64,
}

impl Game {
    pub fn new(seed: u64) -> Self {
        let atlas = TextureAtlas::generate();
        let mut game = Self {
            world: World::new(seed),
            player: Player::new(),
            camera_config: CameraConfig::default(),
            camera_state: CameraState::default(),
            enemies: Vec::new(),
            props: Vec::new(),
            projectiles: Vec::new(),
            particles: Vec::new(),
            atlas,
            #[cfg(feature = "cpu-renderer")]
            renderer: Renderer::new(),
            audio: AudioQueue::new(),
            rng: Rng::new(seed ^ 0xCAFE_BABE_1234_5678),
            time: 0.0,
            time_survived: 0.0,
            screen_mode: ScreenMode::Title,
            banner_text: String::new(),
            banner_timer: 0.0,
            nearby_prompt: String::new(),
            best_score: 0,
            gps: crate::roads::GpsState::default(),
            #[cfg(feature = "cpu-renderer")]
            abgr_fb: vec![0u32; FB_W * FB_H],
            seed_counter: seed,
        };
        game.ingest_world_spawns();
        game.sync_camera(0.016);
        #[cfg(feature = "cpu-renderer")]
        game.render();
        game
    }

    pub fn set_waypoint(&mut self, wx: f32, wy: f32) {
        self.gps.set_waypoint(&self.world.roads, self.player.x, self.player.y, wx, wy);
    }

    pub fn clear_waypoint(&mut self) {
        self.gps.clear();
    }

    pub fn set_camera_config(&mut self, config: CameraConfig) {
        self.camera_config = config.sanitized();
    }

    pub fn sync_camera(&mut self, dt: f32) {
        let p = &self.player;
        let eff_pitch = clamp(p.camera_pitch + p.pitch_offset * 0.008, PITCH_MIN, PITCH_MAX);
        update_third_person_camera(
            &mut self.camera_state,
            self.camera_config,
            &self.world,
            p.x,
            p.y,
            p.jump_z * 0.42,
            p.angle,
            eff_pitch,
            dt,
        );
    }

    pub fn start_new_run(&mut self) {
        self.seed_counter = self.seed_counter.wrapping_add(0x1337);
        self.world = World::new(self.seed_counter);
        self.player = Player::new();
        self.camera_state.reset(self.player.angle);
        self.enemies.clear();
        self.props.clear();
        self.projectiles.clear();
        self.particles.clear();
        self.audio.clear();
        self.time_survived = 0.0;
        self.screen_mode = ScreenMode::Playing;
        self.nearby_prompt.clear();
        self.ingest_world_spawns();
        self.sync_camera(0.016);
        self.show_banner("SEAL THE DEMON PORTALS!", 3.0);
    }

    pub fn show_banner(&mut self, msg: &str, duration: f32) {
        self.banner_text.clear();
        self.banner_text.push_str(msg);
        self.banner_timer = duration;
    }

    fn ingest_world_spawns(&mut self) {
        let spawns = self.world.drain_spawns();
        for s in spawns {
            let dist = (s.x - 8.0).hypot(s.y - 8.0);
            let hp_scale = 1.0 + (dist / 85.0).clamp(0.0, 1.4);
            match s.kind {
                SpawnKind::Imp => self.enemies.push(Enemy::new(EnemyKind::Imp, s.x, s.y, hp_scale)),
                SpawnKind::Stalker => self.enemies.push(Enemy::new(EnemyKind::Stalker, s.x, s.y, hp_scale)),
                SpawnKind::Brute => self.enemies.push(Enemy::new(EnemyKind::Brute, s.x, s.y, hp_scale)),
                SpawnKind::Boss => self.enemies.push(Enemy::new(EnemyKind::Boss, s.x, s.y, hp_scale)),
                SpawnKind::Barrel => self.props.push(Prop::new(PropKind::Barrel, s.x, s.y)),
                SpawnKind::Medkit => self.props.push(Prop::new(PropKind::Medkit, s.x, s.y)),
                SpawnKind::AmmoBox => self.props.push(Prop::new(PropKind::AmmoBox, s.x, s.y)),
                SpawnKind::ArmorShard => self.props.push(Prop::new(PropKind::ArmorShard, s.x, s.y)),
                SpawnKind::PlasmaCell => self.props.push(Prop::new(PropKind::PlasmaCell, s.x, s.y)),
                SpawnKind::Shrine => self.props.push(Prop::new(PropKind::Shrine, s.x, s.y)),
                SpawnKind::PineTree => self.props.push(Prop::new(PropKind::PineTree, s.x, s.y)),
                SpawnKind::Torch => self.props.push(Prop::new(PropKind::Torch, s.x, s.y)),
                SpawnKind::Portal => self.props.push(Prop::new(PropKind::Portal, s.x, s.y)),
            }
        }
    }

    pub fn update(&mut self, dt_raw: f32, input: &InputState) {
        let dt = clamp(dt_raw, 0.001, 0.05);
        self.time += dt;

        if self.banner_timer > 0.0 {
            self.banner_timer = (self.banner_timer - dt).max(0.0);
        }

        // Ambient floating embers around player even on Title screen
        if self.rng.chance(dt * 12.0) {
            let ex = self.player.x + self.rng.range_f32(-9.0, 12.0);
            let ey = self.player.y + self.rng.range_f32(-9.0, 9.0);
            self.particles.push(Particle {
                x: ex,
                y: ey,
                z: self.rng.range_f32(0.05, 0.2),
                vx: self.rng.range_f32(-0.35, 0.35),
                vy: self.rng.range_f32(-0.35, 0.35),
                vz: self.rng.range_f32(0.35, 0.85),
                color: rgb(255, 132, 36),
                size: 0.04,
                life: 1.4,
                max_life: 1.4,
            });
        }

        match self.screen_mode {
            ScreenMode::Title => {
                self.update_particles(dt);
                if input.confirm_pressed || input.fire {
                    self.start_new_run();
                }
                return;
            }
            ScreenMode::GameOver => {
                self.update_particles(dt);
                if input.confirm_pressed || input.restart_pressed {
                    self.start_new_run();
                }
                return;
            }
            ScreenMode::Paused => {
                if input.pause_pressed || input.confirm_pressed {
                    self.screen_mode = ScreenMode::Playing;
                } else if input.map_pressed {
                    self.screen_mode = ScreenMode::WorldMap;
                } else if input.restart_pressed {
                    self.start_new_run();
                }
                return;
            }
            ScreenMode::WorldMap => {
                if input.map_pressed || input.pause_pressed {
                    self.screen_mode = ScreenMode::Playing;
                }
                return;
            }
            ScreenMode::Playing => {
                if input.pause_pressed {
                    self.screen_mode = ScreenMode::Paused;
                    return;
                }
                if input.map_pressed {
                    self.screen_mode = ScreenMode::WorldMap;
                    return;
                }
            }
        }

        self.time_survived += dt;
        self.update_player(dt, input);
        self.update_doors(dt);
        self.update_pickups_and_prompts();
        self.update_enemies(dt);
        self.update_portals(dt);
        self.update_projectiles(dt);
        self.update_particles(dt);

        // Stream new open-world chunks on a background thread and unload far ones
        self.world.stream_chunks_around(
            self.player.x,
            self.player.y,
            2,
            crate::world::CHUNK_UNLOAD_RADIUS,
            2,
        );
        self.ingest_world_spawns();
        self.gps.update(&self.world.roads, self.player.x, self.player.y);

        // Check player death
        if self.player.hp <= 0.0 {
            self.player.hp = 0.0;
            if self.player.score > self.best_score {
                self.best_score = self.player.score;
            }
            self.screen_mode = ScreenMode::GameOver;
            self.audio.push(SoundEvent::Explosion);
        }
    }

    fn update_player(&mut self, dt: f32, input: &InputState) {
        let p = &mut self.player;

        // Timers
        p.weapon_cooldown = (p.weapon_cooldown - dt).max(0.0);
        p.recoil = (p.recoil - dt * 5.2).max(0.0);
        p.muzzle_flash = (p.muzzle_flash - dt * 14.0).max(0.0);
        p.hurt_flash = (p.hurt_flash - dt * 2.8).max(0.0);
        p.heal_flash = (p.heal_flash - dt * 2.4).max(0.0);
        p.hit_marker = (p.hit_marker - dt * 5.5).max(0.0);
        p.dash_cooldown = (p.dash_cooldown - dt).max(0.0);
        p.pitch_offset *= (1.0 - dt * 8.0).clamp(0.0, 1.0);

        // Turning (keyboard + mouse / touch orbit drag)
        let sens = self.camera_config.sensitivity;
        let turn_speed = 2.65;
        if input.turn_left {
            p.angle -= turn_speed * dt;
        }
        if input.turn_right {
            p.angle += turn_speed * dt;
        }
        p.angle = wrap_angle(p.angle + input.mouse_dx * 0.0028 * sens);
        #[cfg(feature = "gpu-renderer")]
        {
            p.camera_pitch = clamp(
                p.camera_pitch - input.mouse_dy * 0.0024 * sens,
                PITCH_MIN,
                PITCH_MAX,
            );
        }
        #[cfg(not(feature = "gpu-renderer"))]
        {
            p.pitch_offset = clamp(p.pitch_offset - input.mouse_dy * 0.09 * sens, -36.0, 36.0);
        }

        // Weapon selection
        if (1..=4).contains(&input.weapon_slot) {
            let new_w = WeaponKind::ALL[(input.weapon_slot - 1) as usize];
            if p.weapon != new_w {
                p.weapon = new_w;
                p.weapon_cooldown = 0.22;
                p.recoil = 0.45;
                self.audio.push(SoundEvent::WeaponSwitch);
            }
        }

        // Movement vector
        let dir_x = p.angle.cos();
        let dir_y = p.angle.sin();
        let right_x = -dir_y;
        let right_y = dir_x;
        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        if input.forward {
            mx += dir_x;
            my += dir_y;
        }
        if input.backward {
            mx -= dir_x;
            my -= dir_y;
        }
        if input.strafe_right {
            mx += right_x;
            my += right_y;
        }
        if input.strafe_left {
            mx -= right_x;
            my -= right_y;
        }
        let mlen = mx.hypot(my);
        if mlen > 0.001 {
            mx /= mlen;
            my /= mlen;
        }

        // Dash
        if input.dash_pressed && p.dash_cooldown <= 0.0 {
            p.dash_timer = 0.16;
            p.dash_cooldown = 1.65;
            if mlen > 0.01 {
                p.dash_dx = mx;
                p.dash_dy = my;
            } else {
                p.dash_dx = dir_x;
                p.dash_dy = dir_y;
            }
            self.audio.push(SoundEvent::Dash);
        }

        let speed = if p.dash_timer > 0.0 {
            p.dash_timer -= dt;
            mx = p.dash_dx;
            my = p.dash_dy;
            15.0
        } else if input.sprint {
            7.4
        } else {
            4.85
        };

        let old_x = p.x;
        let old_y = p.y;

        // Visual hop / jump (unchanged impulse & gravity)
        if input.jump && p.jump_z <= 0.001 {
            p.jump_vz = 2.6;
        }
        let mut cap = CapsuleState {
            x: p.x,
            y: p.y,
            z: p.jump_z * JUMP_WORLD_SCALE,
            vz: p.jump_vz * JUMP_WORLD_SCALE,
            grounded: p.jump_z <= 0.001,
            hit_wall: false,
        };
        step_player_capsule(
            &self.world,
            &self.props,
            &mut cap,
            mx * speed,
            my * speed,
            dt,
            8.5 * JUMP_WORLD_SCALE,
        );
        p.x = cap.x;
        p.y = cap.y;
        p.jump_z = (cap.z / JUMP_WORLD_SCALE).max(0.0);
        p.jump_vz = if cap.grounded && cap.vz <= 0.0 {
            0.0
        } else {
            cap.vz / JUMP_WORLD_SCALE
        };

        let moved = (p.x - old_x).hypot(p.y - old_y);
        p.distance_traveled += moved;
        if moved > 0.004 && p.jump_z <= 0.01 {
            p.bob_phase += dt * if input.sprint { 13.5 } else { 9.5 };
            p.bob_amount = (p.bob_amount + dt * 6.0).min(1.0);
            p.step_timer -= dt;
            if p.step_timer <= 0.0 {
                self.audio.push(SoundEvent::Footstep);
                p.step_timer = if input.sprint { 0.27 } else { 0.39 };
            }
        } else {
            p.bob_amount = (p.bob_amount - dt * 5.0).max(0.0);
        }

        // Lava damage
        if self.world.is_lava(p.x, p.y) && p.jump_z < 0.08 {
            p.lava_tick -= dt;
            if p.lava_tick <= 0.0 {
                self.damage_player(9.0);
                self.player.lava_tick = 0.45;
            }
        }

        // Keep spring-arm camera synchronized with latest player pose before shooting
        self.sync_camera(dt);

        // Firing weapon
        if input.fire && self.player.weapon_cooldown <= 0.0 {
            self.fire_weapon();
        }
    }

    fn resolve_aim_angle(&self) -> f32 {
        #[cfg(feature = "gpu-renderer")]
        {
            let target = compute_crosshair_aim_target(
                self.camera_state.eye,
                self.camera_state.fwd,
                self.player.x,
                self.player.y,
                &self.world,
                &self.enemies,
                &self.props,
                AIM_MAX_RANGE,
            );
            compute_muzzle_aim_angle(self.player.x, self.player.y, target, self.player.angle)
        }
        #[cfg(not(feature = "gpu-renderer"))]
        {
            self.player.angle
        }
    }

    fn fire_weapon(&mut self) {
        let w = self.player.weapon;
        let idx = w.index();
        if self.player.ammo[idx] <= 0 {
            self.player.weapon_cooldown = 0.3;
            self.audio.push(SoundEvent::EmptyClick);
            return;
        }
        self.player.ammo[idx] -= 1;
        self.player.weapon_cooldown = w.cooldown();
        self.player.muzzle_flash = 1.0;

        let aim_angle = self.resolve_aim_angle();
        let dmg_mult = self.player.damage_mult();
        match w {
            WeaponKind::Shotgun => {
                self.player.recoil = 1.0;
                self.player.pitch_offset += 4.2;
                self.audio.push(SoundEvent::ShotgunFire);
                for _ in 0..7 {
                    let spread = self.rng.range_f32(-0.11, 0.11);
                    self.cast_hitscan(aim_angle + spread, 15.5 * dmg_mult, 14.0);
                }
            }
            WeaponKind::Rifle => {
                self.player.recoil = 0.42;
                self.player.pitch_offset += 1.4;
                self.audio.push(SoundEvent::RifleFire);
                let spread = self.rng.range_f32(-0.028, 0.028);
                self.cast_hitscan(aim_angle + spread, 22.0 * dmg_mult, 22.0);
            }
            WeaponKind::Plasma => {
                self.player.recoil = 0.48;
                self.audio.push(SoundEvent::PlasmaFire);
                let ang = aim_angle + self.rng.range_f32(-0.02, 0.02);
                self.projectiles.push(Projectile {
                    kind: ProjKind::Plasma,
                    from_player: true,
                    x: self.player.x + ang.cos() * 0.45,
                    y: self.player.y + ang.sin() * 0.45,
                    vx: ang.cos() * 14.5,
                    vy: ang.sin() * 14.5,
                    damage: 38.0 * dmg_mult,
                    life: 2.2,
                });
            }
            WeaponKind::Rocket => {
                self.player.recoil = 1.15;
                self.player.pitch_offset += 5.5;
                self.audio.push(SoundEvent::RocketFire);
                let ang = aim_angle;
                self.projectiles.push(Projectile {
                    kind: ProjKind::Rocket,
                    from_player: true,
                    x: self.player.x + ang.cos() * 0.5,
                    y: self.player.y + ang.sin() * 0.5,
                    vx: ang.cos() * 11.2,
                    vy: ang.sin() * 11.2,
                    damage: 95.0 * dmg_mult,
                    life: 3.0,
                });
            }
        }
    }

    fn cast_hitscan(&mut self, angle: f32, damage: f32, max_range: f32) {
        let dx = angle.cos();
        let dy = angle.sin();
        let mut wall_dist = max_range;
        let step = 0.14;
        let mut d = 0.3;
        while d < max_range {
            let wx = self.player.x + dx * d;
            let wy = self.player.y + dy * d;
            if self.world.is_solid(wx, wy) {
                wall_dist = d;
                self.spawn_burst(wx - dx * 0.1, wy - dy * 0.1, 0.45, rgb(255, 206, 98), 4, 2.2);
                break;
            }
            d += step;
        }

        // Find closest enemy or destructible prop along ray
        let mut best_t = wall_dist;
        let mut hit_enemy: Option<usize> = None;
        let mut hit_prop: Option<usize> = None;

        for (i, e) in self.enemies.iter().enumerate() {
            let vx = e.x - self.player.x;
            let vy = e.y - self.player.y;
            let proj = vx * dx + vy * dy;
            if proj > 0.25 && proj < best_t {
                let perp = (vx * dy - vy * dx).abs();
                if perp < e.kind.radius() * 1.15 {
                    best_t = proj;
                    hit_enemy = Some(i);
                    hit_prop = None;
                }
            }
        }

        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active || !matches!(prop.kind, PropKind::Barrel | PropKind::Portal) {
                continue;
            }
            let rad = if prop.kind == PropKind::Portal { 0.85 } else { 0.42 };
            let vx = prop.x - self.player.x;
            let vy = prop.y - self.player.y;
            let proj = vx * dx + vy * dy;
            if proj > 0.25 && proj < best_t {
                let perp = (vx * dy - vy * dx).abs();
                if perp < rad {
                    best_t = proj;
                    hit_prop = Some(i);
                    hit_enemy = None;
                }
            }
        }

        if let Some(i) = hit_enemy {
            self.damage_enemy(i, damage);
            self.player.hit_marker = 1.0;
        } else if let Some(i) = hit_prop {
            self.damage_prop(i, damage);
            self.player.hit_marker = 1.0;
        }
    }

    fn damage_enemy(&mut self, idx: usize, amount: f32) {
        if idx >= self.enemies.len() {
            return;
        }
        let ex = self.enemies[idx].x;
        let ey = self.enemies[idx].y;
        let kind = self.enemies[idx].kind;
        self.enemies[idx].hp -= amount;
        self.enemies[idx].hurt_flash = 0.85;
        self.enemies[idx].alert = true;
        self.spawn_burst(ex, ey, 0.5, rgb(212, 34, 28), 6, 3.0);

        if self.enemies[idx].hp <= 0.0 {
            let dead = self.enemies.remove(idx);
            self.player.kills += 1;
            self.add_score_xp(kind.score_value(), kind.xp_value());
            self.audio.push(SoundEvent::EnemyDie);
            self.spawn_burst(dead.x, dead.y, 0.45, rgb(255, 86, 28), 16, 4.2);
            self.props.push(Prop::new(PropKind::Corpse, dead.x, dead.y));

            if kind == EnemyKind::Boss {
                self.show_banner("CITADEL WARDEN SLAIN! +1200", 3.5);
                self.props.push(Prop::new(PropKind::HellCore, dead.x, dead.y));
            } else if self.rng.chance(0.32) {
                let drop = match self.rng.range_i32(0, 3) {
                    0 => PropKind::AmmoBox,
                    1 => PropKind::Medkit,
                    _ => PropKind::ArmorShard,
                };
                self.props.push(Prop::new(drop, dead.x, dead.y));
            }
        } else {
            self.audio.push(SoundEvent::EnemyHurt);
        }
    }

    fn damage_prop(&mut self, idx: usize, amount: f32) {
        if idx >= self.props.len() {
            return;
        }
        let kind = self.props[idx].kind;
        let px = self.props[idx].x;
        let py = self.props[idx].y;
        self.props[idx].hp -= amount;
        self.spawn_burst(px, py, 0.45, rgb(255, 166, 42), 5, 2.8);

        if self.props[idx].hp <= 0.0 && self.props[idx].active {
            self.props[idx].active = false;
            match kind {
                PropKind::Barrel => {
                    self.explode(px, py, 3.4, 95.0);
                }
                PropKind::Portal => {
                    self.explode(px, py, 4.2, 70.0);
                    self.world.mark_portal_sealed(px, py);
                    self.player.portals_sealed += 1;
                    self.add_score_xp(500, 110);
                    self.audio.push(SoundEvent::PortalSeal);
                    self.props.push(Prop::new(PropKind::HellCore, px, py));
                    self.show_banner("PORTAL SEALED! +500", 3.2);

                    // Every 3 portals sealed awakens a Citadel Warden boss nearby!
                    if self.player.portals_sealed % 3 == 0 {
                        let ang = self.player.angle;
                        let bx = self.player.x + ang.cos() * 10.0;
                        let by = self.player.y + ang.sin() * 10.0;
                        if !self.world.is_solid(bx, by) {
                            self.enemies.push(Enemy::new(EnemyKind::Boss, bx, by, 1.0));
                            self.show_banner("BOSS AWAKENED!", 3.5);
                            self.audio.push(SoundEvent::BossRoar);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn explode(&mut self, x: f32, y: f32, radius: f32, max_damage: f32) {
        self.audio.push(SoundEvent::Explosion);
        self.spawn_burst(x, y, 0.5, rgb(255, 196, 56), 22, 6.0);
        self.spawn_burst(x, y, 0.4, rgb(255, 76, 22), 18, 4.8);

        // Splash damage to enemies (iterate reverse since enemies may die)
        let mut i = self.enemies.len();
        while i > 0 {
            i -= 1;
            let d = (self.enemies[i].x - x).hypot(self.enemies[i].y - y);
            if d < radius {
                let falloff = 1.0 - (d / radius);
                self.damage_enemy(i, max_damage * falloff);
            }
        }
        // Chain-react barrels & damage portals
        for j in 0..self.props.len() {
            if !self.props[j].active {
                continue;
            }
            if matches!(self.props[j].kind, PropKind::Barrel | PropKind::Portal) {
                let d = (self.props[j].x - x).hypot(self.props[j].y - y);
                if d > 0.05 && d < radius {
                    let falloff = 1.0 - (d / radius);
                    self.damage_prop(j, max_damage * falloff * 0.85);
                }
            }
        }
        // Gentle splash to player
        let pd = (self.player.x - x).hypot(self.player.y - y);
        if pd < radius * 0.82 {
            let falloff = 1.0 - (pd / (radius * 0.82));
            self.damage_player(max_damage * 0.28 * falloff);
        }
    }

    fn damage_player(&mut self, amount: f32) {
        if amount <= 0.0 || self.player.dash_timer > 0.0 {
            return; // dash gives brief i-frames!
        }
        let absorbed = (amount * 0.55).min(self.player.armor);
        self.player.armor -= absorbed;
        self.player.hp -= amount - absorbed;
        self.player.hurt_flash = 1.0;
        self.audio.push(SoundEvent::PlayerHurt);
    }

    fn add_score_xp(&mut self, score: u32, xp: u32) {
        self.player.score += score;
        if self.player.score > self.best_score {
            self.best_score = self.player.score;
        }
        self.player.xp += xp;
        while self.player.xp >= self.player.xp_to_next() {
            self.player.xp -= self.player.xp_to_next();
            self.player.level += 1;
            self.player.max_hp += 12.0;
            self.player.hp = (self.player.hp + 35.0).min(self.player.max_hp);
            self.player.armor = (self.player.armor + 25.0).min(self.player.max_armor);
            self.audio.push(SoundEvent::LevelUp);
            let msg = format!("LEVEL UP! LVL {}", self.player.level);
            self.show_banner(&msg, 2.8);
        }
    }

    fn update_doors(&mut self, dt: f32) {
        let px = self.player.x.floor() as i32;
        let py = self.player.y.floor() as i32;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let wx = px + dx;
                let wy = py + dy;
                if let Some(tile) = self.world.tile_mut(wx, wy) {
                    if let TileKind::Door { open } = &mut tile.kind {
                        let dist = (wx as f32 + 0.5 - self.player.x).hypot(wy as f32 + 0.5 - self.player.y);
                        if dist < 2.2 {
                            if *open < 0.05 {
                                self.audio.push(SoundEvent::DoorOpen);
                            }
                            *open = (*open + dt * 1.65).min(1.0);
                        } else if dist > 3.2 {
                            *open = (*open - dt * 0.9).max(0.0);
                        }
                    }
                }
            }
        }
    }

    fn update_pickups_and_prompts(&mut self) {
        self.nearby_prompt.clear();
        let px = self.player.x;
        let py = self.player.y;
        for prop in &mut self.props {
            if !prop.active {
                continue;
            }
            let d = (prop.x - px).hypot(prop.y - py);
            if prop.kind == PropKind::Shrine && d < 2.2 {
                self.nearby_prompt = "WALK CLOSE TO HEAL AT SHRINE".to_string();
                if d < 1.35 {
                    prop.active = false;
                    self.player.hp = self.player.max_hp;
                    self.player.armor = self.player.max_armor;
                    self.player.heal_flash = 1.0;
                    self.audio.push(SoundEvent::PickupRelic);
                    self.banner_text = "SHRINE BLESSING: FULL HP & ARMOR".to_string();
                    self.banner_timer = 2.6;
                }
                continue;
            }
            if d < 0.92 {
                match prop.kind {
                    PropKind::Medkit if self.player.hp < self.player.max_hp => {
                        prop.active = false;
                        self.player.hp = (self.player.hp + 32.0).min(self.player.max_hp);
                        self.player.heal_flash = 0.8;
                        self.audio.push(SoundEvent::PickupHealth);
                    }
                    PropKind::AmmoBox => {
                        prop.active = false;
                        self.player.ammo[0] += 8;
                        self.player.ammo[1] += 36;
                        self.player.ammo[3] += 2;
                        self.audio.push(SoundEvent::PickupAmmo);
                    }
                    PropKind::ArmorShard if self.player.armor < self.player.max_armor => {
                        prop.active = false;
                        self.player.armor = (self.player.armor + 30.0).min(self.player.max_armor);
                        self.player.heal_flash = 0.55;
                        self.audio.push(SoundEvent::PickupAmmo);
                    }
                    PropKind::PlasmaCell => {
                        prop.active = false;
                        self.player.ammo[2] += 18;
                        self.player.ammo[3] += 1;
                        self.audio.push(SoundEvent::PickupAmmo);
                    }
                    PropKind::HellCore => {
                        prop.active = false;
                        self.player.hp = (self.player.hp + 45.0).min(self.player.max_hp);
                        self.player.armor = (self.player.armor + 45.0).min(self.player.max_armor);
                        self.player.ammo[0] += 12;
                        self.player.ammo[2] += 25;
                        self.player.ammo[3] += 3;
                        self.player.score += 350;
                        self.player.heal_flash = 1.0;
                        self.audio.push(SoundEvent::PickupRelic);
                        self.banner_text = "HELL CORE ABSORBED! +350".to_string();
                        self.banner_timer = 2.6;
                    }
                    _ => {}
                }
            }
        }
    }

    fn update_portals(&mut self, dt: f32) {
        let px = self.player.x;
        let py = self.player.y;
        let mut to_spawn = Vec::new();
        for prop in &mut self.props {
            if prop.kind != PropKind::Portal || !prop.active {
                continue;
            }
            let d = (prop.x - px).hypot(prop.y - py);
            if d < 18.0 && self.enemies.len() < 42 {
                prop.timer -= dt;
                if prop.timer <= 0.0 {
                    prop.timer = 7.5;
                    let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                    let sx = prop.x + ang.cos() * 1.4;
                    let sy = prop.y + ang.sin() * 1.4;
                    if !self.world.is_solid(sx, sy) {
                        let k = if self.rng.chance(0.35) {
                            EnemyKind::Stalker
                        } else {
                            EnemyKind::Imp
                        };
                        to_spawn.push((k, sx, sy));
                    }
                }
            }
        }
        for (k, sx, sy) in to_spawn {
            self.enemies.push(Enemy::new(k, sx, sy, 1.0));
            self.spawn_burst(sx, sy, 0.5, rgb(255, 68, 178), 10, 3.2);
        }
    }

    fn update_enemies(&mut self, dt: f32) {
        let px = self.player.x;
        let py = self.player.y;
        let mut new_projectiles = Vec::new();
        let mut player_dmg = 0.0f32;

        for e in &mut self.enemies {
            e.hurt_flash = (e.hurt_flash - dt * 4.5).max(0.0);
            e.attack_anim = (e.attack_anim - dt * 2.5).max(0.0);
            e.attack_cd = (e.attack_cd - dt).max(0.0);

            let dx = px - e.x;
            let dy = py - e.y;
            let dist = dx.hypot(dy);
            if dist > 26.0 {
                continue;
            }
            if dist < 15.0 {
                e.alert = true;
            }
            if !e.alert {
                continue;
            }

            e.anim_phase += dt * 7.5;
            let nx = dx / dist.max(0.01);
            let ny = dy / dist.max(0.01);

            let desired_dist = match e.kind {
                EnemyKind::Stalker => 1.0,
                EnemyKind::Imp => 5.5,
                EnemyKind::Brute => 6.8,
                EnemyKind::Boss => 7.5,
            };

            let mut mvx = 0.0f32;
            let mut mvy = 0.0f32;
            if dist > desired_dist {
                mvx += nx;
                mvy += ny;
            } else if dist < desired_dist * 0.6 && e.kind != EnemyKind::Stalker {
                mvx -= nx * 0.55;
                mvy -= ny * 0.55;
            }
            // Tactical strafe
            mvx += -ny * 0.35 * e.strafe_dir;
            mvy += nx * 0.35 * e.strafe_dir;

            let mlen = mvx.hypot(mvy).max(0.001);
            let spd = e.kind.speed();
            let tx = e.x + (mvx / mlen) * spd * dt;
            let ty = e.y + (mvy / mlen) * spd * dt;
            if !self.world.is_solid(tx, e.y) {
                e.x = tx;
            } else {
                e.strafe_dir = -e.strafe_dir;
            }
            if !self.world.is_solid(e.x, ty) {
                e.y = ty;
            }

            // Attacks
            if e.attack_cd <= 0.0 && dist < 14.5 {
                match e.kind {
                    EnemyKind::Stalker => {
                        if dist < 1.35 {
                            player_dmg += 14.0;
                            e.attack_cd = 0.95;
                            e.attack_anim = 0.8;
                        }
                    }
                    EnemyKind::Imp => {
                        new_projectiles.push(Projectile {
                            kind: ProjKind::Fireball,
                            from_player: false,
                            x: e.x + nx * 0.45,
                            y: e.y + ny * 0.45,
                            vx: nx * 7.2,
                            vy: ny * 7.2,
                            damage: 11.0,
                            life: 2.6,
                        });
                        e.attack_cd = 2.0;
                        e.attack_anim = 0.8;
                    }
                    EnemyKind::Brute => {
                        for off in [-0.09f32, 0.09f32] {
                            let a = dy.atan2(dx) + off;
                            new_projectiles.push(Projectile {
                                kind: ProjKind::BruteBolt,
                                from_player: false,
                                x: e.x + a.cos() * 0.5,
                                y: e.y + a.sin() * 0.5,
                                vx: a.cos() * 9.0,
                                vy: a.sin() * 9.0,
                                damage: 13.0,
                                life: 2.6,
                            });
                        }
                        e.attack_cd = 1.9;
                        e.attack_anim = 0.9;
                    }
                    EnemyKind::Boss => {
                        for off in [-0.22f32, -0.11, 0.0, 0.11, 0.22] {
                            let a = dy.atan2(dx) + off;
                            new_projectiles.push(Projectile {
                                kind: ProjKind::Fireball,
                                from_player: false,
                                x: e.x + a.cos() * 0.65,
                                y: e.y + a.sin() * 0.65,
                                vx: a.cos() * 8.4,
                                vy: a.sin() * 8.4,
                                damage: 15.0,
                                life: 3.0,
                            });
                        }
                        e.attack_cd = 2.2;
                        e.attack_anim = 1.0;
                    }
                }
            }
        }

        self.projectiles.extend(new_projectiles);
        if player_dmg > 0.0 {
            self.damage_player(player_dmg);
        }
    }

    fn update_projectiles(&mut self, dt: f32) {
        let mut explosions = Vec::new();
        let mut enemy_hits = Vec::new();
        let mut prop_hits = Vec::new();
        let mut player_dmg = 0.0f32;

        let mut i = self.projectiles.len();
        while i > 0 {
            i -= 1;
            let remove = {
                let pr = &mut self.projectiles[i];
                pr.x += pr.vx * dt;
                pr.y += pr.vy * dt;
                pr.life -= dt;
                let hit_wall = self.world.is_solid(pr.x, pr.y);
                let mut dead = pr.life <= 0.0 || hit_wall;

                if pr.kind == ProjKind::Rocket && self.rng.chance(0.8) {
                    self.particles.push(Particle {
                        x: pr.x,
                        y: pr.y,
                        z: 0.45,
                        vx: self.rng.range_f32(-0.3, 0.3),
                        vy: self.rng.range_f32(-0.3, 0.3),
                        vz: self.rng.range_f32(0.1, 0.5),
                        color: rgb(255, 148, 56),
                        size: 0.07,
                        life: 0.25,
                        max_life: 0.25,
                    });
                }

                if pr.from_player {
                    for (ei, e) in self.enemies.iter().enumerate() {
                        if (e.x - pr.x).hypot(e.y - pr.y) < e.kind.radius() + 0.18 {
                            if pr.kind == ProjKind::Rocket {
                                explosions.push((pr.x, pr.y, 3.6, pr.damage));
                            } else {
                                enemy_hits.push((ei, pr.damage));
                            }
                            dead = true;
                            break;
                        }
                    }
                    if !dead {
                        for (pi, prop) in self.props.iter().enumerate() {
                            if prop.active && matches!(prop.kind, PropKind::Barrel | PropKind::Portal) {
                                let rad = if prop.kind == PropKind::Portal { 0.85 } else { 0.45 };
                                if (prop.x - pr.x).hypot(prop.y - pr.y) < rad {
                                    if pr.kind == ProjKind::Rocket {
                                        explosions.push((pr.x, pr.y, 3.6, pr.damage));
                                    } else {
                                        prop_hits.push((pi, pr.damage));
                                    }
                                    dead = true;
                                    break;
                                }
                            }
                        }
                    }
                    if dead && hit_wall && pr.kind == ProjKind::Rocket {
                        explosions.push((pr.x, pr.y, 3.6, pr.damage));
                    }
                } else if (self.player.x - pr.x).hypot(self.player.y - pr.y) < 0.38 {
                    player_dmg += pr.damage;
                    dead = true;
                }
                dead
            };

            if remove {
                let pr = self.projectiles.remove(i);
                let col = match pr.kind {
                    ProjKind::Plasma => rgb(64, 232, 255),
                    _ => rgb(255, 134, 36),
                };
                self.spawn_burst(pr.x, pr.y, 0.45, col, 5, 2.6);
            }
        }

        // Apply hits
        enemy_hits.sort_by(|a, b| b.0.cmp(&a.0));
        for (ei, dmg) in enemy_hits {
            self.damage_enemy(ei, dmg);
            self.player.hit_marker = 1.0;
        }
        for (pi, dmg) in prop_hits {
            self.damage_prop(pi, dmg);
            self.player.hit_marker = 1.0;
        }
        for (ex, ey, rad, dmg) in explosions {
            self.explode(ex, ey, rad, dmg);
        }
        if player_dmg > 0.0 {
            self.damage_player(player_dmg);
        }
    }

    fn update_particles(&mut self, dt: f32) {
        let mut i = self.particles.len();
        while i > 0 {
            i -= 1;
            let pt = &mut self.particles[i];
            pt.x += pt.vx * dt;
            pt.y += pt.vy * dt;
            pt.z += pt.vz * dt;
            pt.vz -= 2.4 * dt;
            if pt.z < 0.04 {
                pt.z = 0.04;
                pt.vz *= -0.25;
            }
            pt.life -= dt;
            if pt.life <= 0.0 {
                self.particles.remove(i);
            }
        }
    }

    fn spawn_burst(&mut self, x: f32, y: f32, z: f32, color: u32, count: usize, speed: f32) {
        for _ in 0..count {
            if self.particles.len() > 160 {
                break;
            }
            let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
            let spd = self.rng.range_f32(0.3, speed);
            let life = self.rng.range_f32(0.22, 0.65);
            self.particles.push(Particle {
                x,
                y,
                z,
                vx: ang.cos() * spd,
                vy: ang.sin() * spd,
                vz: self.rng.range_f32(0.4, 2.2),
                color,
                size: self.rng.range_f32(0.04, 0.09),
                life,
                max_life: life,
            });
        }
    }

    #[cfg(feature = "cpu-renderer")]
    pub fn render(&mut self) {
        let rs = RenderState {
            world: &self.world,
            player: &self.player,
            enemies: &self.enemies,
            props: &self.props,
            projectiles: &self.projectiles,
            particles: &self.particles,
            atlas: &self.atlas,
            time: self.time,
            screen_mode: self.screen_mode,
            banner_text: &self.banner_text,
            banner_timer: self.banner_timer,
            best_score: self.best_score,
            time_survived: self.time_survived,
            nearby_prompt: &self.nearby_prompt,
        };
        self.renderer.render(&rs);
    }

    /// Convert framebuffer (0x00RRGGBB) to little-endian RGBA (0xAABBGGRR) for Web Canvas ImageData.
    #[cfg(feature = "cpu-renderer")]
    pub fn update_abgr_framebuffer(&mut self) -> *const u32 {
        for (dst, &src) in self.abgr_fb.iter_mut().zip(self.renderer.fb.iter()) {
            *dst = rgb_to_abgr(src);
        }
        self.abgr_fb.as_ptr()
    }

    /// Write current framebuffer as a binary PPM image (useful for headless visual verification).
    #[cfg(feature = "cpu-renderer")]
    pub fn save_ppm(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let mut out = Vec::with_capacity(32 + FB_W * FB_H * 3);
        let header = format!("P6\n{} {}\n255\n", FB_W, FB_H);
        out.extend_from_slice(header.as_bytes());
        for &c in &self.renderer.fb {
            out.push(((c >> 16) & 0xFF) as u8);
            out.push(((c >> 8) & 0xFF) as u8);
            out.push((c & 0xFF) as u8);
        }
        let mut f = std::fs::File::create(path)?;
        f.write_all(&out)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_generation_is_deterministic() {
        let w1 = World::new(0xD00D_2026);
        let w2 = World::new(0xD00D_2026);
        assert_eq!(w1.biome_at(24.0, 24.0), w2.biome_at(24.0, 24.0));
        assert!(!w1.is_solid(3.5, 8.5), "Spawn tile must be walkable");
        assert!(w1.pois.iter().any(|p| p.kind == crate::world::PoiKind::Portal));
    }

    #[test]
    fn player_can_move_shoot_and_render_frames() {
        let mut game = Game::new(0xD00D_2026);
        let mut input = InputState::default();
        input.confirm_pressed = true;
        game.update(0.016, &input);
        assert_eq!(game.screen_mode, ScreenMode::Playing);

        let start_x = game.player.x;
        let start_ammo = game.player.ammo[0];
        input.clear_edges();
        input.forward = true;
        input.fire = true;
        for _ in 0..20 {
            game.update(0.016, &input);
        }
        assert!(game.player.x > start_x, "Player should advance down the road");
        assert!(game.player.ammo[0] < start_ammo, "Firing shotgun should consume ammo");

        #[cfg(feature = "cpu-renderer")]
        {
            game.render();
            let non_black = game.renderer.fb.iter().filter(|&&c| c != 0).count();
            assert!(non_black > FB_W * FB_H / 2, "Rendered frame should be richly populated");
        }
    }

    #[test]
    fn barrel_explosion_damages_nearby_entities() {
        let mut game = Game::new(42);
        game.start_new_run();
        game.enemies.clear();
        game.props.clear();
        game.enemies.push(Enemy::new(EnemyKind::Imp, 10.0, 10.0, 1.0));
        game.props.push(Prop::new(PropKind::Barrel, 10.6, 10.0));
        game.damage_prop(0, 99.0);
        assert!(game.enemies.is_empty(), "Exploding barrel should kill adjacent Imp");
    }

    #[cfg(feature = "gpu-renderer")]
    #[test]
    fn offset_camera_rifle_shot_hits_enemy_under_crosshair() {
        let mut game = Game::new(42);
        game.start_new_run();
        for z in 2..=18 {
            for x in 2..=22 {
                if let Some(t) = game.world.tile_mut(x, z) {
                    t.kind = crate::world::TileKind::Empty;
                }
            }
        }
        game.enemies.clear();
        game.props.clear();
        game.player.x = 6.0;
        game.player.y = 10.0;
        game.player.angle = 0.0;
        game.player.camera_pitch = 0.0;
        game.player.weapon = WeaponKind::Rifle;
        game.sync_camera(0.016);

        // Place an Imp straight down the OFFSET camera crosshair ray (+0.46 right of player)
        let target_z = game.camera_state.eye[2];
        assert!(
            (target_z - game.player.y).abs() > EnemyKind::Imp.radius() * 1.15,
            "offset camera must differ enough from player centerline"
        );
        game.enemies.push(Enemy::new(EnemyKind::Imp, 12.0, target_z, 1.0));
        let hp_before = game.enemies[0].hp;

        let mut input = InputState::default();
        input.fire = true;
        game.update(0.016, &input);

        assert!(
            game.enemies[0].hp < hp_before,
            "rifle shot should hit enemy directly under the offset crosshair"
        );
    }

    #[cfg(feature = "gpu-renderer")]
    #[test]
    fn third_person_pitch_persists_and_clamps() {
        let mut game = Game::new(42);
        game.start_new_run();
        let mut input = InputState::default();
        input.mouse_dy = -5000.0; // drag strongly upward -> look up
        game.update(0.016, &input);
        assert_eq!(game.player.camera_pitch, PITCH_MAX);

        // Pitch must persist when no drag occurs
        input.clear_edges();
        for _ in 0..30 {
            game.update(0.016, &input);
        }
        assert_eq!(game.player.camera_pitch, PITCH_MAX);

        input.mouse_dy = 9000.0; // drag strongly downward -> look down
        game.update(0.016, &input);
        assert_eq!(game.player.camera_pitch, PITCH_MIN);
    }
}
