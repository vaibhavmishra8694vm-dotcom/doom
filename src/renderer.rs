//! Pure Rust 3D software raycaster with variable-height walls, per-pixel depth
//! buffer, textured floors, dynamic point lights, Z-buffered pixel-art sprites,
//! procedural weapon viewmodels, tactical HUD, radar minimap, and world map.

use std::f32::consts::PI;

use crate::entities::{Enemy, EnemyKind, Particle, Player, PointLight, ProjKind, Projectile, Prop, PropKind, WeaponKind};
use crate::font::{draw_text, draw_text_centered, draw_text_gradient_centered, draw_text_shadow, text_width};
use crate::math::{add_color, apply_light_and_fog, blend, clamp, hash2d, rgb, shade, wrap_angle};
use crate::textures::{FloorTex, SpriteTex, TextureAtlas, WallTex, SPR_SIZE, TEX_SIZE};
use crate::world::{Biome, PoiKind, TileKind, World, CHUNK_SIZE};

pub const FB_W: usize = 480;
pub const FB_H: usize = 270;
const MAX_VIEW_DIST: f32 = 24.0;
const FOV_PLANE: f32 = 0.72; // ~71.5 deg horizontal FOV

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenMode {
    Title,
    Playing,
    WorldMap,
    Paused,
    GameOver,
}

pub struct RenderState<'a> {
    pub world: &'a World,
    pub player: &'a Player,
    pub enemies: &'a [Enemy],
    pub props: &'a [Prop],
    pub projectiles: &'a [Projectile],
    pub particles: &'a [Particle],
    pub atlas: &'a TextureAtlas,
    pub time: f32,
    pub screen_mode: ScreenMode,
    pub banner_text: &'a str,
    pub banner_timer: f32,
    pub best_score: u32,
    pub time_survived: f32,
    pub nearby_prompt: &'a str,
}

pub struct Renderer {
    pub fb: Vec<u32>,
    depth: Vec<f32>,
    lights: Vec<PointLight>,
}

struct WallHit {
    dist: f32,
    tex: WallTex,
    u: usize,
    height: f32,
    side: i32,
    is_door: bool,
    wx: f32,
    wy: f32,
}

impl Renderer {
    pub fn new() -> Self {
        Self {
            fb: vec![0u32; FB_W * FB_H],
            depth: vec![MAX_VIEW_DIST; FB_W * FB_H],
            lights: Vec::with_capacity(64),
        }
    }

    pub fn render(&mut self, state: &RenderState<'_>) {
        // Compute camera pose (cinematic pan on Title screen!)
        let (cam_x, cam_y, cam_angle, cam_z_off, pitch_px) = if state.screen_mode == ScreenMode::Title {
            let sway = (state.time * 0.22).sin() * 0.28;
            let bob = (state.time * 0.5).sin() * 0.04;
            (
                3.6 + (state.time * 0.18).sin() * 0.35,
                8.5 + (state.time * 0.14).cos() * 0.45,
                sway,
                bob,
                2.0,
            )
        } else {
            let p = state.player;
            let bob_y = p.bob_phase.sin() * p.bob_amount * 0.045;
            (p.x, p.y, p.angle, bob_y + p.jump_z * 0.42, p.pitch_offset)
        };

        let biome = state.world.biome_at(cam_x, cam_y);
        let horizon = (FB_H as f32 * 0.5 + pitch_px) as i32;
        let dir_x = cam_angle.cos();
        let dir_y = cam_angle.sin();
        let plane_x = -dir_y * FOV_PLANE;
        let plane_y = dir_x * FOV_PLANE;

        // Time-of-day atmospheric tint (slow cycling dusk/sunset/night)
        let tod = (state.time * 0.025).sin() * 0.5 + 0.5;
        let sky_top = blend(biome.sky_top(), rgb(10, 8, 20), (1.0 - tod) * 0.45);
        let sky_hor = blend(biome.sky_horizon(), rgb(72, 30, 44), (1.0 - tod) * 0.38);
        let fog_col = blend(biome.fog_color(), rgb(20, 14, 24), (1.0 - tod) * 0.32);

        // Gather dynamic point lights near camera
        self.gather_lights(state, cam_x, cam_y);

        // Reset depth buffer
        self.depth.fill(MAX_VIEW_DIST + 1.0);

        // 1. Skybox + distant parallax mountains + blood sun
        self.render_sky(cam_angle, horizon, sky_top, sky_hor, tod, state.time, biome);

        // 2. Textured floor raycasting with biome fog & dynamic lights
        self.render_floor(
            state,
            cam_x,
            cam_y,
            cam_z_off,
            dir_x,
            dir_y,
            plane_x,
            plane_y,
            horizon,
            fog_col,
            0.72 + tod * 0.28,
        );

        // 3. Variable-height textured walls with per-pixel depth buffer
        self.render_walls(
            state,
            cam_x,
            cam_y,
            cam_z_off,
            dir_x,
            dir_y,
            plane_x,
            plane_y,
            horizon,
            fog_col,
            0.72 + tod * 0.28,
        );

        // 4. Z-buffered sprites (props, enemies, projectiles, particles)
        self.render_sprites(
            state,
            cam_x,
            cam_y,
            cam_z_off,
            dir_x,
            dir_y,
            plane_x,
            plane_y,
            horizon,
            fog_col,
            0.74 + tod * 0.26,
        );

        // 5. Screen overlays per mode
        match state.screen_mode {
            ScreenMode::Title => self.render_title_overlay(state),
            ScreenMode::Playing => {
                self.render_weapon(state.player, state.time);
                self.render_screen_flashes(state.player);
                self.render_hud(state);
            }
            ScreenMode::WorldMap => {
                self.render_screen_flashes(state.player);
                self.render_world_map(state);
            }
            ScreenMode::Paused => {
                self.render_weapon(state.player, state.time);
                self.render_hud(state);
                self.darken_rect(0, 0, FB_W, FB_H, 0.55);
                self.draw_panel((FB_W - 220) / 2, (FB_H - 96) / 2, 220, 96, rgb(220, 72, 36));
                draw_text_centered(&mut self.fb, FB_W, FB_H, "PAUSED", (FB_H as i32) / 2 - 30, 3, rgb(255, 228, 120), 0x100808);
                draw_text_centered(&mut self.fb, FB_W, FB_H, "ESC / P : RESUME", (FB_H as i32) / 2 + 2, 1, rgb(225, 225, 232), 0x080808);
                draw_text_centered(&mut self.fb, FB_W, FB_H, "M : WORLD MAP   R : NEW RUN", (FB_H as i32) / 2 + 18, 1, rgb(188, 188, 198), 0x080808);
            }
            ScreenMode::GameOver => {
                self.render_screen_flashes(state.player);
                self.render_game_over_overlay(state);
            }
        }
    }

    fn gather_lights(&mut self, state: &RenderState<'_>, cam_x: f32, cam_y: f32) {
        self.lights.clear();
        // Player muzzle flash light
        if state.player.muzzle_flash > 0.01 {
            let (r, g, b) = match state.player.weapon {
                WeaponKind::Plasma => (0.25, 0.85, 1.25),
                _ => (1.25, 0.72, 0.25),
            };
            let strength = state.player.muzzle_flash * 1.4;
            self.lights.push(PointLight {
                x: cam_x + state.player.angle.cos() * 0.6,
                y: cam_y + state.player.angle.sin() * 0.6,
                r: r * strength,
                g: g * strength,
                b: b * strength,
                radius: 6.5,
            });
        }
        // Nearby torches, portals, shrines
        for prop in state.props {
            let d2 = (prop.x - cam_x).powi(2) + (prop.y - cam_y).powi(2);
            if d2 > 22.0 * 22.0 {
                continue;
            }
            match prop.kind {
                PropKind::Torch => {
                    let flicker = 0.85 + (state.time * 9.0 + prop.bob_seed * 4.0).sin() * 0.15;
                    self.lights.push(PointLight {
                        x: prop.x,
                        y: prop.y,
                        r: 0.95 * flicker,
                        g: 0.45 * flicker,
                        b: 0.14 * flicker,
                        radius: 4.8,
                    });
                }
                PropKind::Portal if prop.active => {
                    let pulse = 0.85 + (state.time * 4.5 + prop.bob_seed).sin() * 0.22;
                    self.lights.push(PointLight {
                        x: prop.x,
                        y: prop.y,
                        r: 1.15 * pulse,
                        g: 0.22 * pulse,
                        b: 0.68 * pulse,
                        radius: 7.2,
                    });
                }
                PropKind::Shrine if prop.active => {
                    self.lights.push(PointLight {
                        x: prop.x,
                        y: prop.y,
                        r: 0.18,
                        g: 0.95,
                        b: 0.52,
                        radius: 4.5,
                    });
                }
                _ => {}
            }
            if self.lights.len() >= 28 {
                break;
            }
        }
        // Nearby projectiles glow dynamically!
        for proj in state.projectiles {
            let (r, g, b, rad) = match proj.kind {
                ProjKind::Plasma => (0.2, 0.9, 1.2, 4.0),
                ProjKind::Rocket => (1.3, 0.65, 0.2, 5.2),
                ProjKind::Fireball => (1.1, 0.42, 0.12, 3.8),
                ProjKind::BruteBolt => (1.2, 0.25, 0.15, 3.6),
            };
            self.lights.push(PointLight {
                x: proj.x,
                y: proj.y,
                r,
                g,
                b,
                radius: rad,
            });
            if self.lights.len() >= 36 {
                break;
            }
        }
    }

    #[inline]
    fn sample_light(&self, wx: f32, wy: f32, ambient: f32) -> (f32, f32, f32) {
        let mut r = ambient;
        let mut g = ambient;
        let mut b = ambient;
        for l in &self.lights {
            let dx = wx - l.x;
            let dy = wy - l.y;
            let d2 = dx * dx + dy * dy;
            let r2 = l.radius * l.radius;
            if d2 < r2 {
                let falloff = 1.0 - (d2 / r2).sqrt();
                let f = falloff * falloff;
                r += l.r * f;
                g += l.g * f;
                b += l.b * f;
            }
        }
        (r.min(2.1), g.min(2.1), b.min(2.1))
    }

    fn render_sky(
        &mut self,
        cam_angle: f32,
        horizon: i32,
        sky_top: u32,
        sky_hor: u32,
        tod: f32,
        time: f32,
        biome: Biome,
    ) {
        let h_clamped = horizon.clamp(0, FB_H as i32) as usize;
        let sun_yaw = 0.25;
        let sun_diff = wrap_angle(sun_yaw - cam_angle);
        let sun_sx = (FB_W as f32 * 0.5 + (sun_diff / FOV_PLANE) * (FB_W as f32 * 0.36)) as i32;
        let sun_sy = (h_clamped as f32 * 0.48 - tod * 14.0) as i32;

        // Precompute parallax mountain ridge heights per column
        let mut ridge1 = [0i32; FB_W];
        let mut ridge2 = [0i32; FB_W];
        for x in 0..FB_W {
            let a = cam_angle + ((x as f32 / FB_W as f32) - 0.5) * 1.25;
            let m1 = (a * 3.0).sin().abs() * 20.0
                + (a * 7.0 + 1.2).sin() * 9.0
                + (a * 13.0).cos() * 5.0;
            let m2 = (a * 5.0 + 2.1).sin().abs() * 14.0 + (a * 11.0).sin() * 6.0;
            // Jagged citadel spire silhouettes
            let spire = if (a * 4.5).sin() > 0.94 { 18.0 } else { 0.0 };
            ridge1[x] = (m1 + spire).max(4.0) as i32;
            ridge2[x] = m2.max(2.0) as i32;
        }

        let ridge1_col = blend(sky_top, biome.fog_color(), 0.45);
        let ridge2_col = blend(sky_top, biome.fog_color(), 0.72);

        for y in 0..h_clamped {
            let t = (y as f32) / (h_clamped.max(1) as f32);
            let grad = blend(sky_top, sky_hor, t * t);
            let row_off = y * FB_W;
            for x in 0..FB_W {
                let mut col = grad;
                // Natural twinkling stars via 2D integer hash (no diagonal striping)
                if t < 0.48 && (hash2d(x as i32, y as i32, 991) % 997 == 0) {
                    let twinkle = 65 + (hash2d(x as i32, y as i32, 997) % 55) as i32;
                    col = add_color(col, twinkle, twinkle - 6, twinkle + 10);
                }
                // Blood moon / blazing sun
                let dx = x as i32 - sun_sx;
                let dy = y as i32 - sun_sy;
                let dist = ((dx * dx + dy * dy) as f32).sqrt();
                if dist < 17.0 {
                    col = rgb(255, 198, 92);
                } else if dist < 30.0 {
                    let g = (1.0 - (dist - 17.0) / 13.0) * 0.48;
                    col = blend(col, rgb(255, 96, 38), g);
                }

                // Distant drifting smoke/ember cloud bands
                let cx = (x as f32 * 0.03 + cam_angle * 4.0 + time * 0.25).sin();
                let cy = (y as f32 * 0.08 + cx * 1.4).sin();
                if t > 0.25 && t < 0.78 && cy > 0.65 {
                    col = blend(col, sky_hor, 0.16);
                }

                // Far & near parallax mountain silhouettes
                let ry = h_clamped as i32 - y as i32;
                if ry < ridge2[x] {
                    col = ridge2_col;
                } else if ry < ridge1[x] {
                    col = ridge1_col;
                }
                self.fb[row_off + x] = col;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_floor(
        &mut self,
        state: &RenderState<'_>,
        cam_x: f32,
        cam_y: f32,
        cam_z_off: f32,
        dir_x: f32,
        dir_y: f32,
        plane_x: f32,
        plane_y: f32,
        horizon: i32,
        fog_col: u32,
        ambient: f32,
    ) {
        let start_y = horizon.max(0) as usize;
        let ray_dx0 = dir_x - plane_x;
        let ray_dy0 = dir_y - plane_y;
        let ray_dx1 = dir_x + plane_x;
        let ray_dy1 = dir_y + plane_y;
        let cam_height = (0.52 + cam_z_off).max(0.18) * (FB_H as f32);
        let lava_scroll = (state.time * 8.0) as i32;

        for y in start_y..FB_H {
            let p = (y as i32 - horizon).max(1) as f32;
            let row_dist = cam_height / p;
            if row_dist > MAX_VIEW_DIST * 1.15 {
                let row_off = y * FB_W;
                self.fb[row_off..row_off + FB_W].fill(fog_col);
                continue;
            }

            let fog_t = clamp(row_dist / MAX_VIEW_DIST, 0.0, 1.0);
            let step_x = row_dist * (ray_dx1 - ray_dx0) / FB_W as f32;
            let step_y = row_dist * (ray_dy1 - ray_dy0) / FB_W as f32;
            let mut fx = cam_x + row_dist * ray_dx0;
            let mut fy = cam_y + row_dist * ray_dy0;
            let row_off = y * FB_W;

            // Subsample dynamic lights every 4 pixels for blazing speed
            let mut lr = ambient;
            let mut lg = ambient;
            let mut lb = ambient;

            for x in 0..FB_W {
                if (x & 3) == 0 {
                    let (nlr, nlg, nlb) = self.sample_light(fx, fy, ambient);
                    lr = nlr;
                    lg = nlg;
                    lb = nlb;
                }
                let tx = fx.floor() as i32;
                let ty = fy.floor() as i32;
                let tile = state.world.tile_at(tx, ty);
                let mut u = ((fx - tx as f32) * TEX_SIZE as f32) as usize;
                let mut v = ((fy - ty as f32) * TEX_SIZE as f32) as usize;

                let base = if matches!(tile.floor, FloorTex::LavaPool) {
                    u = (u as i32 + lava_scroll) as usize;
                    v = (v as i32 + (lava_scroll >> 1)) as usize;
                    let c = state.atlas.sample_floor(tile.floor, u, v);
                    // Lava glows brightly even in the dark
                    blend(c, fog_col, fog_t * 0.72)
                } else {
                    let c = state.atlas.sample_floor(tile.floor, u, v);
                    apply_light_and_fog(c, lr, lg, lb, fog_col, fog_t)
                };
                self.fb[row_off + x] = base;

                fx += step_x;
                fy += step_y;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_walls(
        &mut self,
        state: &RenderState<'_>,
        cam_x: f32,
        cam_y: f32,
        cam_z_off: f32,
        dir_x: f32,
        dir_y: f32,
        plane_x: f32,
        plane_y: f32,
        horizon: i32,
        fog_col: u32,
        ambient: f32,
    ) {
        let mut hits: Vec<WallHit> = Vec::with_capacity(6);

        for x in 0..FB_W {
            hits.clear();
            let camera_x = 2.0 * x as f32 / FB_W as f32 - 1.0;
            let rdx = dir_x + plane_x * camera_x;
            let rdy = dir_y + plane_y * camera_x;

            let mut map_x = cam_x.floor() as i32;
            let mut map_y = cam_y.floor() as i32;

            let delta_x = if rdx.abs() < 1e-6 { 1e30 } else { (1.0 / rdx).abs() };
            let delta_y = if rdy.abs() < 1e-6 { 1e30 } else { (1.0 / rdy).abs() };

            let (step_x, mut side_dx) = if rdx < 0.0 {
                (-1, (cam_x - map_x as f32) * delta_x)
            } else {
                (1, (map_x as f32 + 1.0 - cam_x) * delta_x)
            };
            let (step_y, mut side_dy) = if rdy < 0.0 {
                (-1, (cam_y - map_y as f32) * delta_y)
            } else {
                (1, (map_y as f32 + 1.0 - cam_y) * delta_y)
            };

            let mut side;
            let mut max_height_seen = 0.0f32;

            for _ in 0..42 {
                if side_dx < side_dy {
                    side_dx += delta_x;
                    map_x += step_x;
                    side = 0;
                } else {
                    side_dy += delta_y;
                    map_y += step_y;
                    side = 1;
                }

                let dist = if side == 0 {
                    side_dx - delta_x
                } else {
                    side_dy - delta_y
                };
                if dist > MAX_VIEW_DIST {
                    break;
                }
                if dist <= 0.05 {
                    continue;
                }

                let tile = state.world.tile_at(map_x, map_y);
                match tile.kind {
                    TileKind::Wall { tex, height } => {
                        let wall_x = if side == 0 {
                            cam_y + dist * rdy
                        } else {
                            cam_x + dist * rdx
                        };
                        let u_f = wall_x - wall_x.floor();
                        let u = (u_f * TEX_SIZE as f32) as usize;
                        hits.push(WallHit {
                            dist,
                            tex,
                            u,
                            height,
                            side,
                            is_door: false,
                            wx: cam_x + dist * rdx,
                            wy: cam_y + dist * rdy,
                        });
                        if height >= 1.55 || hits.len() >= 4 {
                            break;
                        }
                        if height > max_height_seen {
                            max_height_seen = height;
                        }
                    }
                    TileKind::Door { open } if open < 0.94 => {
                        let wall_x = if side == 0 {
                            cam_y + dist * rdy
                        } else {
                            cam_x + dist * rdx
                        };
                        let mut u_f = wall_x - wall_x.floor();
                        // Sliding door effect!
                        u_f = u_f + open;
                        if u_f < 1.0 {
                            hits.push(WallHit {
                                dist,
                                tex: WallTex::DoorSteel,
                                u: (u_f * TEX_SIZE as f32) as usize,
                                height: 1.05,
                                side,
                                is_door: true,
                                wx: cam_x + dist * rdx,
                                wy: cam_y + dist * rdy,
                            });
                            if open < 0.15 {
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Draw hits back-to-front so taller distant towers peek cleanly over low cover walls!
            for hit in hits.iter().rev() {
                let line_h = (FB_H as f32 / hit.dist) as i32;
                let base_bottom = horizon + (line_h as f32 * (0.52 + cam_z_off)) as i32;
                let wall_px_h = (line_h as f32 * hit.height).max(1.0) as i32;
                let draw_end = base_bottom.min(FB_H as i32 - 1);
                let draw_start = (base_bottom - wall_px_h).max(0);

                if draw_start > draw_end {
                    continue;
                }

                let fog_t = clamp(hit.dist / MAX_VIEW_DIST, 0.0, 1.0);
                let side_shade = if hit.side == 1 { 0.78 } else { 1.0 };
                let (mut lr, mut lg, mut lb) = self.sample_light(hit.wx, hit.wy, ambient);
                lr *= side_shade;
                lg *= side_shade;
                lb *= side_shade;

                let step = TEX_SIZE as f32 / wall_px_h as f32;
                let tex_start_y = draw_start - (base_bottom - wall_px_h);
                let mut tex_pos = tex_start_y as f32 * step;

                for y in draw_start..=draw_end {
                    let v = (tex_pos as usize) & (TEX_SIZE - 1);
                    tex_pos += step;
                    let raw = state.atlas.sample_wall(hit.tex, hit.u, v);
                    // Make rune pillars emit warm fiery glow on the rune glyphs
                    let col = if matches!(hit.tex, WallTex::RunePillar)
                        && ((raw >> 16) & 0xFF) > 200
                        && ((raw >> 8) & 0xFF) < 120
                    {
                        blend(raw, fog_col, fog_t * 0.55)
                    } else if hit.is_door && ((raw >> 16) & 0xFF) > 230 && ((raw >> 8) & 0xFF) > 170 {
                        blend(raw, fog_col, fog_t * 0.45)
                    } else {
                        apply_light_and_fog(raw, lr, lg, lb, fog_col, fog_t)
                    };
                    let idx = y as usize * FB_W + x;
                    self.fb[idx] = col;
                    self.depth[idx] = hit.dist;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_sprites(
        &mut self,
        state: &RenderState<'_>,
        cam_x: f32,
        cam_y: f32,
        cam_z_off: f32,
        dir_x: f32,
        dir_y: f32,
        plane_x: f32,
        plane_y: f32,
        horizon: i32,
        fog_col: u32,
        ambient: f32,
    ) {
        enum DrawItem {
            Sprite {
                dist2: f32,
                x: f32,
                y: f32,
                tex: SpriteTex,
                scale: f32,
                lift: f32,
                hurt_flash: f32,
                fullbright: bool,
                hp_frac: Option<f32>,
                is_boss: bool,
            },
            Orb {
                dist2: f32,
                x: f32,
                y: f32,
                z: f32,
                radius: f32,
                inner: u32,
                outer: u32,
            },
        }

        let mut items: Vec<DrawItem> = Vec::with_capacity(
            state.props.len() + state.enemies.len() + state.projectiles.len() + state.particles.len(),
        );

        let max_d2 = (MAX_VIEW_DIST + 2.0) * (MAX_VIEW_DIST + 2.0);

        for p in state.props {
            if !p.active && !matches!(p.kind, PropKind::Shrine | PropKind::Portal) {
                continue;
            }
            if !p.active && matches!(p.kind, PropKind::Portal) {
                continue;
            }
            let d2 = (p.x - cam_x).powi(2) + (p.y - cam_y).powi(2);
            if d2 > max_d2 || d2 < 0.04 {
                continue;
            }
            let lift = match p.kind {
                PropKind::Medkit
                | PropKind::AmmoBox
                | PropKind::ArmorShard
                | PropKind::PlasmaCell
                | PropKind::HellCore => 0.14 + (state.time * 3.8 + p.bob_seed).sin() * 0.05,
                _ => 0.0,
            };
            let fullbright = matches!(p.kind, PropKind::Torch | PropKind::Portal | PropKind::HellCore);
            items.push(DrawItem::Sprite {
                dist2: d2,
                x: p.x,
                y: p.y,
                tex: p.sprite(),
                scale: p.scale(),
                lift,
                hurt_flash: 0.0,
                fullbright,
                hp_frac: if p.kind == PropKind::Portal && p.hp < 260.0 {
                    Some((p.hp / 260.0).clamp(0.0, 1.0))
                } else {
                    None
                },
                is_boss: false,
            });
        }

        for e in state.enemies {
            let d2 = (e.x - cam_x).powi(2) + (e.y - cam_y).powi(2);
            if d2 > max_d2 || d2 < 0.04 {
                continue;
            }
            let hop = (e.anim_phase.sin().abs()) * 0.04;
            items.push(DrawItem::Sprite {
                dist2: d2,
                x: e.x,
                y: e.y,
                tex: e.kind.sprite(e.attack_anim > 0.0),
                scale: e.kind.scale(),
                lift: hop,
                hurt_flash: e.hurt_flash,
                fullbright: false,
                hp_frac: if e.hp < e.max_hp && e.kind != EnemyKind::Boss {
                    Some((e.hp / e.max_hp).clamp(0.0, 1.0))
                } else {
                    None
                },
                is_boss: e.kind == EnemyKind::Boss,
            });
        }

        for proj in state.projectiles {
            let d2 = (proj.x - cam_x).powi(2) + (proj.y - cam_y).powi(2);
            if d2 > max_d2 || d2 < 0.02 {
                continue;
            }
            let (rad, inner, outer) = match proj.kind {
                ProjKind::Plasma => (0.14, rgb(225, 255, 255), rgb(26, 202, 255)),
                ProjKind::Rocket => (0.17, rgb(255, 240, 160), rgb(255, 92, 24)),
                ProjKind::Fireball => (0.15, rgb(255, 244, 150), rgb(255, 96, 18)),
                ProjKind::BruteBolt => (0.13, rgb(255, 210, 160), rgb(255, 42, 28)),
            };
            items.push(DrawItem::Orb {
                dist2: d2,
                x: proj.x,
                y: proj.y,
                z: 0.45,
                radius: rad,
                inner,
                outer,
            });
        }

        for pt in state.particles {
            let d2 = (pt.x - cam_x).powi(2) + (pt.y - cam_y).powi(2);
            if d2 > max_d2 || d2 < 0.02 {
                continue;
            }
            items.push(DrawItem::Orb {
                dist2: d2,
                x: pt.x,
                y: pt.y,
                z: pt.z,
                radius: pt.size * (pt.life / pt.max_life).clamp(0.2, 1.0),
                inner: pt.color,
                outer: shade(pt.color, 0.55),
            });
        }

        // Back-to-front painter sort
        items.sort_by(|a, b| {
            let da = match a {
                DrawItem::Sprite { dist2, .. } | DrawItem::Orb { dist2, .. } => *dist2,
            };
            let db = match b {
                DrawItem::Sprite { dist2, .. } | DrawItem::Orb { dist2, .. } => *dist2,
            };
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });

        let inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y);

        for item in items {
            match item {
                DrawItem::Sprite {
                    x,
                    y,
                    tex,
                    scale,
                    lift,
                    hurt_flash,
                    fullbright,
                    hp_frac,
                    is_boss,
                    ..
                } => {
                    let sx = x - cam_x;
                    let sy = y - cam_y;
                    let tx = inv_det * (dir_y * sx - dir_x * sy);
                    let ty = inv_det * (-plane_y * sx + plane_x * sy);
                    if ty <= 0.15 || ty > MAX_VIEW_DIST {
                        continue;
                    }
                    let screen_x = ((FB_W as f32 * 0.5) * (1.0 + tx / ty)) as i32;
                    let base_h = (FB_H as f32 / ty) * scale;
                    let spr_h = base_h as i32;
                    let spr_w = base_h as i32;
                    if spr_h <= 1 || spr_w <= 1 {
                        continue;
                    }

                    let floor_y = horizon + ((FB_H as f32 / ty) * (0.52 + cam_z_off - lift)) as i32;
                    let draw_y0 = (floor_y - spr_h).max(0);
                    let draw_y1 = (floor_y - 1).min(FB_H as i32 - 1);
                    let raw_x0 = screen_x - spr_w / 2;
                    let draw_x0 = raw_x0.max(0);
                    let draw_x1 = (screen_x + spr_w / 2).min(FB_W as i32 - 1);

                    let fog_t = clamp(ty / MAX_VIEW_DIST, 0.0, 1.0);
                    let (lr, lg, lb) = if fullbright {
                        (1.25, 1.25, 1.25)
                    } else {
                        self.sample_light(x, y, ambient)
                    };

                    for px in draw_x0..=draw_x1 {
                        let u = ((px - raw_x0) * SPR_SIZE as i32 / spr_w.max(1)) as usize;
                        if u >= SPR_SIZE {
                            continue;
                        }
                        for py in draw_y0..=draw_y1 {
                            let idx = py as usize * FB_W + px as usize;
                            if ty >= self.depth[idx] {
                                continue;
                            }
                            let v = ((py - (floor_y - spr_h)) * SPR_SIZE as i32 / spr_h.max(1)) as usize;
                            let sample = state.atlas.sample_sprite(tex, u, v);
                            if (sample & 0xFF00_0000) == 0 {
                                continue;
                            }
                            let raw = sample & 0x00FF_FFFF;
                            let mut col = if fullbright {
                                blend(raw, fog_col, fog_t * 0.5)
                            } else {
                                apply_light_and_fog(raw, lr, lg, lb, fog_col, fog_t)
                            };
                            if hurt_flash > 0.01 {
                                col = blend(col, rgb(255, 240, 220), hurt_flash.min(0.85));
                            }
                            self.fb[idx] = col;
                            if !is_boss || hurt_flash <= 0.0 {
                                self.depth[idx] = ty;
                            }
                        }
                    }

                    // Compact health bar over wounded enemies / portals
                    if let Some(frac) = hp_frac {
                        let bw = (spr_w.clamp(14, 42)) as usize;
                        let bx = (screen_x - bw as i32 / 2).max(2) as usize;
                        let by = (floor_y - spr_h - 5).max(2) as usize;
                        if by + 2 < FB_H && bx + bw < FB_W && ty < self.depth[by * FB_W + bx + bw / 2] + 0.5 {
                            for ox in 0..bw {
                                let fill = ox < (bw as f32 * frac) as usize;
                                let c = if fill { rgb(238, 48, 38) } else { rgb(30, 18, 18) };
                                self.fb[by * FB_W + bx + ox] = c;
                                self.fb[(by + 1) * FB_W + bx + ox] = shade(c, 0.75);
                            }
                        }
                    }
                }
                DrawItem::Orb {
                    x,
                    y,
                    z,
                    radius,
                    inner,
                    outer,
                    ..
                } => {
                    let sx = x - cam_x;
                    let sy = y - cam_y;
                    let tx = inv_det * (dir_y * sx - dir_x * sy);
                    let ty = inv_det * (-plane_y * sx + plane_x * sy);
                    if ty <= 0.12 || ty > MAX_VIEW_DIST {
                        continue;
                    }
                    let screen_x = ((FB_W as f32 * 0.5) * (1.0 + tx / ty)) as i32;
                    let screen_y = horizon + ((FB_H as f32 / ty) * (0.52 + cam_z_off - z)) as i32;
                    let r_px = ((FB_H as f32 / ty) * radius).clamp(1.0, 18.0) as i32;
                    let fog_t = clamp(ty / MAX_VIEW_DIST, 0.0, 1.0);
                    let c_in = blend(inner, fog_col, fog_t * 0.45);
                    let c_out = blend(outer, fog_col, fog_t * 0.55);

                    for py in (screen_y - r_px).max(0)..=(screen_y + r_px).min(FB_H as i32 - 1) {
                        for px in (screen_x - r_px).max(0)..=(screen_x + r_px).min(FB_W as i32 - 1) {
                            let dx = px - screen_x;
                            let dy = py - screen_y;
                            let d2 = dx * dx + dy * dy;
                            if d2 <= r_px * r_px {
                                let idx = py as usize * FB_W + px as usize;
                                if ty < self.depth[idx] {
                                    let f = (d2 as f32) / (r_px * r_px).max(1) as f32;
                                    self.fb[idx] = if f < 0.36 { c_in } else { c_out };
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn render_weapon(&mut self, player: &Player, time: f32) {
        let bob_x = (player.bob_phase * 0.5).cos() * player.bob_amount * 7.0;
        let bob_y = player.bob_phase.sin().abs() * player.bob_amount * 6.0;
        let recoil_y = player.recoil * 18.0;
        let cx = FB_W as i32 / 2 + bob_x as i32;
        let by = FB_H as i32 - 30 + bob_y as i32 + recoil_y as i32;

        // Sharp star-shaped muzzle flash above barrel
        if player.muzzle_flash > 0.01 {
            let f_rad = (16.0 + player.muzzle_flash * 16.0) as i32;
            let fy = by - 90;
            let outer = match player.weapon {
                WeaponKind::Plasma => rgb(36, 206, 255),
                _ => rgb(255, 118, 22),
            };
            let mid = match player.weapon {
                WeaponKind::Plasma => rgb(146, 240, 255),
                _ => rgb(255, 198, 56),
            };
            let core = match player.weapon {
                WeaponKind::Plasma => rgb(232, 255, 255),
                _ => rgb(255, 250, 200),
            };
            for py in (fy - f_rad - 8).max(0)..=(fy + f_rad + 8).min(FB_H as i32 - 1) {
                for px in (cx - f_rad - 8).max(0)..=(cx + f_rad + 8).min(FB_W as i32 - 1) {
                    let dx = px - cx;
                    let dy = py - fy;
                    let ang = (dy as f32).atan2(dx as f32);
                    let rays = ((ang * 6.0 + time * 24.0).cos().abs()).powf(1.8);
                    let reach = (f_rad as f32) * (0.42 + rays * 0.78);
                    let dist = ((dx * dx + dy * dy) as f32).sqrt();
                    if dist < reach {
                        let idx = py as usize * FB_W + px as usize;
                        self.fb[idx] = if dist < f_rad as f32 * 0.28 {
                            core
                        } else if dist < f_rad as f32 * 0.56 {
                            blend(self.fb[idx], mid, 0.85)
                        } else {
                            blend(self.fb[idx], outer, 0.65)
                        };
                    }
                }
            }
        }

        // Shaded first-person weapon geometry per weapon type
        match player.weapon {
            WeaponKind::Shotgun => {
                // Wooden grip/stock
                self.fill_rect(cx - 18, by - 40, 36, 46, rgb(104, 62, 34));
                self.fill_rect(cx - 14, by - 36, 10, 42, rgb(128, 78, 44));
                // Steel receiver
                self.fill_rect(cx - 16, by - 66, 32, 30, rgb(68, 72, 80));
                self.fill_rect(cx - 12, by - 62, 24, 6, rgb(118, 124, 134));
                // Twin heavy barrels
                self.fill_rect(cx - 12, by - 96, 10, 34, rgb(48, 52, 60));
                self.fill_rect(cx + 2, by - 96, 10, 34, rgb(48, 52, 60));
                self.fill_rect(cx - 10, by - 94, 4, 30, rgb(138, 146, 156));
                self.fill_rect(cx + 4, by - 94, 4, 30, rgb(138, 146, 156));
                // Front sight bead
                self.fill_rect(cx - 2, by - 99, 4, 4, rgb(255, 198, 54));
            }
            WeaponKind::Rifle => {
                self.fill_rect(cx - 22, by - 48, 44, 54, rgb(58, 66, 76));
                self.fill_rect(cx - 16, by - 78, 32, 36, rgb(76, 86, 98));
                self.fill_rect(cx - 6, by - 104, 12, 34, rgb(44, 50, 58));
                self.fill_rect(cx - 3, by - 102, 4, 30, rgb(156, 166, 178));
                // Amber holographic optic stripe
                self.fill_rect(cx - 10, by - 82, 20, 6, rgb(242, 166, 38));
                self.fill_rect(cx - 18, by - 60, 6, 16, rgb(242, 166, 38));
                self.fill_rect(cx + 12, by - 60, 6, 16, rgb(242, 166, 38));
            }
            WeaponKind::Plasma => {
                // High-tech cyan coils
                self.fill_rect(cx - 24, by - 58, 48, 64, rgb(56, 62, 74));
                self.fill_rect(cx - 18, by - 88, 36, 40, rgb(78, 86, 100));
                for i in 0..3 {
                    let cy = by - 82 + i * 11;
                    self.fill_rect(cx - 14, cy, 28, 6, rgb(26, 202, 255));
                    self.fill_rect(cx - 10, cy + 1, 20, 3, rgb(196, 252, 255));
                }
                self.fill_rect(cx - 8, by - 100, 16, 14, rgb(42, 48, 58));
                self.fill_rect(cx - 4, by - 96, 8, 8, rgb(118, 240, 255));
            }
            WeaponKind::Rocket => {
                // Shoulder-mounted industrial launcher
                self.fill_rect(cx + 4, by - 92, 58, 98, rgb(72, 78, 64));
                self.fill_rect(cx + 10, by - 88, 12, 90, rgb(112, 118, 98));
                // Bore ring
                self.fill_rect(cx - 6, by - 98, 68, 14, rgb(44, 48, 42));
                self.fill_rect(cx + 2, by - 95, 52, 8, rgb(24, 18, 18));
                // Hazard stripes
                for i in 0..4 {
                    self.fill_rect(cx + 8 + i * 12, by - 52, 6, 12, rgb(228, 174, 34));
                }
                // Red target diode
                self.fill_rect(cx + 14, by - 76, 6, 6, rgb(255, 56, 36));
            }
        }
    }

    fn render_screen_flashes(&mut self, player: &Player) {
        if player.hurt_flash > 0.01 {
            let a = (player.hurt_flash * 0.55).min(0.62);
            self.tint_screen_edge(rgb(210, 24, 20), a);
        }
        if player.heal_flash > 0.01 {
            let a = (player.heal_flash * 0.35).min(0.4);
            self.tint_screen_edge(rgb(42, 218, 122), a);
        }
    }

    fn tint_screen_edge(&mut self, color: u32, strength: f32) {
        for y in 0..FB_H {
            let dy = ((y as f32 / FB_H as f32) - 0.5).abs() * 2.0;
            for x in 0..FB_W {
                let dx = ((x as f32 / FB_W as f32) - 0.5).abs() * 2.0;
                let vig = ((dx * dx + dy * dy) * 0.65).clamp(0.15, 1.0) * strength;
                let idx = y * FB_W + x;
                self.fb[idx] = blend(self.fb[idx], color, vig);
            }
        }
    }

    fn render_hud(&mut self, state: &RenderState<'_>) {
        let p = state.player;
        let biome = state.world.biome_at(p.x, p.y);

        // Crosshair + hit-marker
        let cx = FB_W as i32 / 2;
        let cy = FB_H as i32 / 2;
        let ch_col = if p.hit_marker > 0.05 {
            rgb(255, 92, 42)
        } else {
            rgb(240, 248, 224)
        };
        self.fill_rect(cx - 5, cy, 4, 1, ch_col);
        self.fill_rect(cx + 2, cy, 4, 1, ch_col);
        self.fill_rect(cx, cy - 5, 1, 4, ch_col);
        self.fill_rect(cx, cy + 2, 1, 4, ch_col);
        if p.hit_marker > 0.05 {
            for i in 3..=6 {
                self.put(cx - i, cy - i, rgb(255, 228, 110));
                self.put(cx + i, cy - i, rgb(255, 228, 110));
                self.put(cx - i, cy + i, rgb(255, 228, 110));
                self.put(cx + i, cy + i, rgb(255, 228, 110));
            }
        }

        // Top compass bar showing cardinals + nearest Portal / Citadel markers
        let comp_w = 180usize;
        let comp_x = (FB_W - comp_w) / 2;
        self.darken_rect(comp_x, 5, comp_w, 13, 0.58);
        self.draw_border(comp_x, 5, comp_w, 13, rgb(120, 92, 72));
        let cards = [("E", 0.0f32), ("S", PI * 0.5), ("W", PI), ("N", -PI * 0.5)];
        for (lbl, ang) in cards {
            let diff = wrap_angle(ang - p.angle);
            if diff.abs() < 1.05 {
                let sx = comp_x as i32 + (comp_w as i32 / 2) + (diff / 1.05 * (comp_w as f32 * 0.46)) as i32;
                draw_text(&mut self.fb, FB_W, FB_H, lbl, sx - 2, 8, 1, rgb(215, 206, 188));
            }
        }
        // Portal / Citadel objective pips on compass
        for poi in &state.world.pois {
            if !poi.active || !matches!(poi.kind, PoiKind::Portal | PoiKind::Citadel) {
                continue;
            }
            let dist = (poi.x - p.x).hypot(poi.y - p.y);
            if dist > 120.0 {
                continue;
            }
            let ang = (poi.y - p.y).atan2(poi.x - p.x);
            let diff = wrap_angle(ang - p.angle);
            if diff.abs() < 1.05 {
                let sx = comp_x as i32 + (comp_w as i32 / 2) + (diff / 1.05 * (comp_w as f32 * 0.46)) as i32;
                let col = if poi.kind == PoiKind::Portal {
                    rgb(255, 68, 168)
                } else {
                    rgb(255, 198, 48)
                };
                self.fill_rect(sx - 2, 7, 5, 5, col);
                self.put(sx, 12, col);
            }
        }

        // Biome & Stats top-left badge
        self.darken_rect(6, 5, 136, 26, 0.58);
        self.draw_border(6, 5, 136, 26, rgb(118, 66, 48));
        draw_text_shadow(&mut self.fb, FB_W, FB_H, biome.name(), 11, 9, 1, rgb(255, 196, 120), 0x100606);
        let stats = format!("LVL {}  PRT {}  SCR {}", p.level, p.portals_sealed, p.score);
        draw_text(&mut self.fb, FB_W, FB_H, &stats, 11, 20, 1, rgb(220, 214, 204));

        // Boss health bar if a Citadel Warden is nearby
        if let Some(boss) = state
            .enemies
            .iter()
            .find(|e| e.kind == EnemyKind::Boss && (e.x - p.x).hypot(e.y - p.y) < 22.0)
        {
            let bw = 200usize;
            let bx = (FB_W - bw) / 2;
            let frac = (boss.hp / boss.max_hp).clamp(0.0, 1.0);
            draw_text_centered(&mut self.fb, FB_W, FB_H, "CITADEL WARDEN", 24, 1, rgb(255, 108, 72), 0x100606);
            self.darken_rect(bx, 33, bw, 7, 0.72);
            self.fill_rect(bx as i32 + 1, 34, ((bw - 2) as f32 * frac) as i32, 5, rgb(232, 46, 36));
            self.draw_border(bx, 33, bw, 7, rgb(236, 186, 62));
        }

        // Corner circular-style tactical minimap (top-right)
        self.render_minimap(state, FB_W - 68, 5, 62);

        // Nearby interaction prompt
        if !state.nearby_prompt.is_empty() {
            draw_text_centered(&mut self.fb, FB_W, FB_H, state.nearby_prompt, FB_H as i32 - 58, 1, rgb(128, 255, 178), 0x080808);
        }

        // Event / Kill banner
        if state.banner_timer > 0.0 && !state.banner_text.is_empty() {
            draw_text_centered(&mut self.fb, FB_W, FB_H, state.banner_text, 48, 2, rgb(255, 224, 96), 0x1a0606);
        }

        // Bottom tactical status strip
        let hud_y = FB_H - 36;
        self.darken_rect(0, hud_y, FB_W, 36, 0.74);
        self.fill_rect(0, hud_y as i32, FB_W as i32, 2, rgb(138, 66, 44));

        // Health
        draw_text(&mut self.fb, FB_W, FB_H, "HP", 10, hud_y as i32 + 6, 1, rgb(255, 120, 108));
        let hp_str = format!("{}", p.hp.ceil() as i32);
        draw_text_shadow(&mut self.fb, FB_W, FB_H, &hp_str, 10, hud_y as i32 + 16, 2, rgb(255, 92, 76), 0x100404);
        self.draw_bar(62, hud_y + 18, 52, 8, p.hp / p.max_hp, rgb(232, 48, 42));

        // Armor
        draw_text(&mut self.fb, FB_W, FB_H, "ARMOR", 126, hud_y as i32 + 6, 1, rgb(118, 212, 255));
        let ar_str = format!("{}", p.armor.ceil() as i32);
        draw_text_shadow(&mut self.fb, FB_W, FB_H, &ar_str, 126, hud_y as i32 + 16, 2, rgb(76, 198, 255), 0x040c14);

        // Weapon slots [1]-[4]
        for (i, wk) in WeaponKind::ALL.iter().enumerate() {
            let wx = 190 + i * 48;
            let active = p.weapon == *wk;
            let bg_c = if active { rgb(172, 62, 32) } else { rgb(36, 32, 36) };
            self.fill_rect(wx as i32, hud_y as i32 + 6, 44, 24, bg_c);
            self.draw_border(wx, hud_y + 6, 44, 24, if active { rgb(255, 206, 86) } else { rgb(84, 78, 82) });
            let lbl = format!("{}:{}", i + 1, wk.short_name());
            draw_text(&mut self.fb, FB_W, FB_H, &lbl, wx as i32 + 3, hud_y as i32 + 10, 1, if active { rgb(255, 246, 200) } else { rgb(170, 168, 174) });
            let am = format!("{}", p.ammo[i]);
            draw_text(&mut self.fb, FB_W, FB_H, &am, wx as i32 + 14, hud_y as i32 + 20, 1, rgb(245, 212, 122));
        }

        // Active Weapon Ammo large readout on right
        let cur_ammo = format!("{}", p.ammo[p.weapon.index()]);
        draw_text(&mut self.fb, FB_W, FB_H, p.weapon.short_name(), FB_W as i32 - 86, hud_y as i32 + 6, 1, rgb(255, 208, 92));
        draw_text_shadow(&mut self.fb, FB_W, FB_H, &cur_ammo, FB_W as i32 - 86, hud_y as i32 + 16, 2, rgb(255, 232, 128), 0x100804);
        // Dash cooldown pip
        let dash_ready = p.dash_cooldown <= 0.0;
        let d_lbl = if dash_ready { "DASH*" } else { "DASH" };
        draw_text(
            &mut self.fb,
            FB_W,
            FB_H,
            d_lbl,
            FB_W as i32 - 38,
            hud_y as i32 + 6,
            1,
            if dash_ready { rgb(120, 255, 168) } else { rgb(110, 110, 120) },
        );
        // XP mini bar at bottom edge
        let xp_frac = (p.xp as f32 / p.xp_to_next() as f32).clamp(0.0, 1.0);
        self.fill_rect(0, FB_H as i32 - 2, (FB_W as f32 * xp_frac) as i32, 2, rgb(255, 198, 56));
    }

    fn render_minimap(&mut self, state: &RenderState<'_>, mx: usize, my: usize, size: usize) {
        self.darken_rect(mx, my, size, size, 0.72);
        let p = state.player;
        let range = 14.0f32;
        let half = size as f32 * 0.5;

        for py in 1..size - 1 {
            for px in 1..size - 1 {
                let wx = p.x + ((px as f32 - half) / half) * range;
                let wy = p.y + ((py as f32 - half) / half) * range;
                let t = state.world.tile_at(wx.floor() as i32, wy.floor() as i32);
                let col = match t.kind {
                    TileKind::Wall { .. } => rgb(156, 134, 122),
                    TileKind::Door { .. } => rgb(238, 192, 54),
                    TileKind::Lava => rgb(255, 96, 22),
                    TileKind::Empty => {
                        if matches!(t.floor, FloorTex::DirtRoad) {
                            rgb(112, 88, 66)
                        } else {
                            continue;
                        }
                    }
                };
                self.fb[(my + py) * FB_W + (mx + px)] = col;
            }
        }

        // Enemy dots
        for e in state.enemies {
            let dx = ((e.x - p.x) / range) * half;
            let dy = ((e.y - p.y) / range) * half;
            if dx.abs() < half - 2.0 && dy.abs() < half - 2.0 {
                let ex = (mx as f32 + half + dx) as i32;
                let ey = (my as f32 + half + dy) as i32;
                let c = if e.kind == EnemyKind::Boss { rgb(255, 224, 52) } else { rgb(255, 58, 46) };
                self.fill_rect(ex - 1, ey - 1, 2, 2, c);
            }
        }
        // Portal / Shrine dots
        for prop in state.props {
            if !prop.active {
                continue;
            }
            let c = match prop.kind {
                PropKind::Portal => rgb(255, 68, 196),
                PropKind::Shrine => rgb(48, 255, 138),
                _ => continue,
            };
            let dx = ((prop.x - p.x) / range) * half;
            let dy = ((prop.y - p.y) / range) * half;
            if dx.abs() < half - 2.0 && dy.abs() < half - 2.0 {
                let px = (mx as f32 + half + dx) as i32;
                let py = (my as f32 + half + dy) as i32;
                self.fill_rect(px - 1, py - 1, 3, 3, c);
            }
        }
        // Player indicator + heading ray
        let pcx = (mx as f32 + half) as i32;
        let pcy = (my as f32 + half) as i32;
        self.fill_rect(pcx - 1, pcy - 1, 3, 3, rgb(120, 255, 238));
        for s in 2..=6 {
            let hx = pcx + (p.angle.cos() * s as f32) as i32;
            let hy = pcy + (p.angle.sin() * s as f32) as i32;
            self.put(hx, hy, rgb(255, 255, 255));
        }
        self.draw_border(mx, my, size, size, rgb(196, 112, 62));
    }

    fn render_world_map(&mut self, state: &RenderState<'_>) {
        self.darken_rect(0, 0, FB_W, FB_H, 0.85);
        self.draw_panel(26, 16, FB_W - 52, FB_H - 32, rgb(212, 92, 42));
        draw_text_centered(&mut self.fb, FB_W, FB_H, "OPEN WORLD MAP", 24, 2, rgb(255, 214, 102), 0x100806);

        let p = state.player;
        let scale = 1.6f32; // pixels per tile
        let map_x = 40usize;
        let map_y = 46usize;
        let map_w = FB_W - 80;
        let map_h = FB_H - 96;
        let center_x = map_x as f32 + map_w as f32 * 0.5;
        let center_y = map_y as f32 + map_h as f32 * 0.5;
        self.fill_rect(map_x as i32, map_y as i32, map_w as i32, map_h as i32, rgb(14, 12, 18));

        for (&(cx, cy), chunk) in &state.world.chunks {
            if !state.world.discovered.contains(&(cx, cy)) {
                continue;
            }
            for ly in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    let t = chunk.get(lx as usize, ly as usize);
                    let wx = (cx * CHUNK_SIZE + lx) as f32;
                    let wy = (cy * CHUNK_SIZE + ly) as f32;
                    let sx = (center_x + (wx - p.x) * scale) as i32;
                    let sy = (center_y + (wy - p.y) * scale) as i32;
                    if sx < map_x as i32 || sx >= (map_x + map_w) as i32 || sy < map_y as i32 || sy >= (map_y + map_h) as i32 {
                        continue;
                    }
                    let col = match t.kind {
                        TileKind::Wall { .. } => rgb(206, 178, 152),
                        TileKind::Door { .. } => rgb(255, 210, 62),
                        TileKind::Lava => rgb(255, 92, 22),
                        TileKind::Empty => {
                            if matches!(t.floor, FloorTex::DirtRoad) {
                                rgb(138, 108, 76)
                            } else {
                                t.biome.map_color()
                            }
                        }
                    };
                    self.fill_rect(sx, sy, 2, 2, col);
                }
            }
        }

        // POI icons (only in discovered chunks for authentic fog-of-war)
        for poi in &state.world.pois {
            let pcx = (poi.x.floor() as i32).div_euclid(CHUNK_SIZE);
            let pcy = (poi.y.floor() as i32).div_euclid(CHUNK_SIZE);
            if !state.world.discovered.contains(&(pcx, pcy)) {
                continue;
            }
            let sx = (center_x + (poi.x - p.x) * scale) as i32;
            let sy = (center_y + (poi.y - p.y) * scale) as i32;
            if sx < map_x as i32 + 2 || sx >= (map_x + map_w) as i32 - 2 || sy < map_y as i32 + 2 || sy >= (map_y + map_h) as i32 - 2 {
                continue;
            }
            let c = match poi.kind {
                PoiKind::Portal => if poi.active { rgb(255, 58, 186) } else { rgb(98, 92, 108) },
                PoiKind::Citadel => rgb(255, 198, 48),
                PoiKind::Shrine => rgb(48, 255, 138),
                PoiKind::Bunker => rgb(96, 198, 255),
                PoiKind::Watchtower => rgb(220, 210, 190),
            };
            self.fill_rect(sx - 2, sy - 2, 5, 5, c);
        }

        // Player dot
        self.fill_rect(center_x as i32 - 2, center_y as i32 - 2, 5, 5, rgb(255, 255, 255));
        self.draw_border(map_x, map_y, map_w, map_h, rgb(164, 92, 58));

        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "PINK: PORTAL   GOLD: CITADEL   GREEN: SHRINE   BLUE: BUNKER",
            (FB_H - 43) as i32,
            1,
            rgb(212, 206, 198),
            0x080808,
        );
        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "PRESS M OR TAB TO CLOSE",
            (FB_H - 31) as i32,
            1,
            rgb(255, 212, 92),
            0x080808,
        );
    }

    fn render_title_overlay(&mut self, state: &RenderState<'_>) {
        // Subtle vignette so molten DOOM logo pops against the live 3D open world!
        self.tint_screen_edge(rgb(18, 6, 8), 0.45);
        self.darken_rect(0, 28, FB_W, 88, 0.25);

        draw_text_gradient_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "DOOM",
            34,
            9,
            rgb(255, 240, 128),
            rgb(255, 118, 28),
            rgb(176, 22, 18),
            rgb(24, 6, 6),
        );
        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "OPEN WORLD  -  RUST EDITION",
            106,
            1,
            rgb(255, 212, 148),
            rgb(16, 6, 6),
        );

        let pulse = (state.time * 4.5).sin() * 0.5 + 0.5;
        let btn_border = blend(rgb(196, 72, 32), rgb(255, 216, 92), pulse);
        let btn_text = blend(rgb(255, 210, 132), rgb(255, 252, 212), pulse);
        self.darken_rect((FB_W - 210) / 2, 174, 210, 24, 0.72);
        self.draw_border((FB_W - 210) / 2, 174, 210, 24, btn_border);
        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "ENTER / CLICK TO PLAY",
            182,
            1,
            btn_text,
            rgb(12, 6, 6),
        );

        self.darken_rect(20, FB_H - 42, FB_W - 40, 30, 0.66);
        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "WASD: MOVE   MOUSE/ARROWS: AIM   CLICK/F: FIRE",
            FB_H as i32 - 36,
            1,
            rgb(225, 214, 200),
            0x080808,
        );
        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "1-4: WEAPONS   SPACE: JUMP   SHIFT: SPRINT   C: DASH   M: MAP",
            FB_H as i32 - 24,
            1,
            rgb(200, 186, 172),
            0x080808,
        );
    }

    fn render_game_over_overlay(&mut self, state: &RenderState<'_>) {
        let p = state.player;
        self.darken_rect(0, 0, FB_W, FB_H, 0.66);
        self.draw_panel((FB_W - 270) / 2, 42, 270, 182, rgb(218, 48, 36));
        draw_text_gradient_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "YOU DIED",
            56,
            4,
            rgb(255, 188, 120),
            rgb(232, 44, 34),
            rgb(112, 12, 14),
            0x100404,
        );

        let lines = [
            format!("SCORE: {}", p.score),
            format!("BEST:  {}", state.best_score),
            format!("KILLS: {}", p.kills),
            format!("PORTALS SEALED: {}", p.portals_sealed),
            format!("LEVEL: {}  DIST: {}M", p.level, p.distance_traveled as u32),
            format!("TIME: {}S", state.time_survived as u32),
        ];
        for (i, l) in lines.iter().enumerate() {
            let tw = text_width(l, 1) as i32;
            draw_text_shadow(
                &mut self.fb,
                FB_W,
                FB_H,
                l,
                (FB_W as i32 - tw) / 2,
                102 + (i as i32) * 14,
                1,
                rgb(238, 228, 214),
                0x0c0606,
            );
        }

        draw_text_centered(
            &mut self.fb,
            FB_W,
            FB_H,
            "PRESS ENTER OR R TO RESTART",
            198,
            1,
            rgb(255, 224, 108),
            0x100606,
        );
    }

    #[inline]
    fn put(&mut self, x: i32, y: i32, c: u32) {
        if x >= 0 && x < FB_W as i32 && y >= 0 && y < FB_H as i32 {
            self.fb[y as usize * FB_W + x as usize] = c;
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: u32) {
        let x0 = x.max(0) as usize;
        let y0 = y.max(0) as usize;
        let x1 = (x + w).min(FB_W as i32).max(0) as usize;
        let y1 = (y + h).min(FB_H as i32).max(0) as usize;
        for py in y0..y1 {
            let off = py * FB_W;
            self.fb[off + x0..off + x1].fill(c);
        }
    }

    fn darken_rect(&mut self, x: usize, y: usize, w: usize, h: usize, amount: f32) {
        let f = (1.0 - amount).clamp(0.0, 1.0);
        let x1 = (x + w).min(FB_W);
        let y1 = (y + h).min(FB_H);
        for py in y.min(FB_H)..y1 {
            let off = py * FB_W;
            for px in x.min(FB_W)..x1 {
                self.fb[off + px] = shade(self.fb[off + px], f);
            }
        }
    }

    fn draw_border(&mut self, x: usize, y: usize, w: usize, h: usize, c: u32) {
        if w == 0 || h == 0 {
            return;
        }
        let x1 = (x + w - 1).min(FB_W - 1);
        let y1 = (y + h - 1).min(FB_H - 1);
        for px in x..=x1 {
            self.fb[y * FB_W + px] = c;
            self.fb[y1 * FB_W + px] = c;
        }
        for py in y..=y1 {
            self.fb[py * FB_W + x] = c;
            self.fb[py * FB_W + x1] = c;
        }
    }

    fn draw_panel(&mut self, x: usize, y: usize, w: usize, h: usize, border: u32) {
        self.darken_rect(x, y, w, h, 0.82);
        self.draw_border(x, y, w, h, border);
        if w > 4 && h > 4 {
            self.draw_border(x + 2, y + 2, w - 4, h - 4, shade(border, 0.55));
        }
    }

    fn draw_bar(&mut self, x: usize, y: usize, w: usize, h: usize, frac: f32, color: u32) {
        let f = frac.clamp(0.0, 1.0);
        self.fill_rect(x as i32, y as i32, w as i32, h as i32, rgb(28, 18, 18));
        self.fill_rect(x as i32 + 1, y as i32 + 1, ((w - 2) as f32 * f) as i32, h as i32 - 2, color);
        self.draw_border(x, y, w, h, rgb(120, 96, 86));
    }
}

impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}
