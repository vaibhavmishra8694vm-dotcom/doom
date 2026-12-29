//! Procedural 64x64 wall/floor textures and 32x32 pixel-art billboard sprites.
//!
//! Wall/floor textures store packed 0x00RRGGBB.
//! Sprites store 0xAARRGGBB where top byte 0xFF = opaque, 0x00 = transparent.

use crate::math::{add_color, blend, fbm_2d, hash2d_f32, rgb, shade};

pub const TEX_SIZE: usize = 64;
pub const SPR_SIZE: usize = 32;
pub const OPQ: u32 = 0xFF00_0000;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallTex {
    CrimsonBrick = 0,
    ObsidianStone = 1,
    SteelBunker = 2,
    MossyRuin = 3,
    CrackedConcrete = 4,
    DoorSteel = 5,
    WoodCrate = 6,
    RunePillar = 7,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorTex {
    AshGround = 0,
    DirtRoad = 1,
    CrimsonFlagstone = 2,
    SteelGrate = 3,
    MossSoil = 4,
    LavaPool = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpriteTex {
    ImpIdle = 0,
    ImpAttack = 1,
    StalkerIdle = 2,
    StalkerAttack = 3,
    BruteIdle = 4,
    BruteAttack = 5,
    BossIdle = 6,
    BossAttack = 7,
    Barrel = 8,
    Medkit = 9,
    AmmoBox = 10,
    ArmorShard = 11,
    PlasmaCell = 12,
    Shrine = 13,
    PineTree = 14,
    Torch = 15,
    Portal = 16,
    HellCore = 17,
    DeadDemon = 18,
}

pub struct TextureAtlas {
    pub walls: Vec<[u32; TEX_SIZE * TEX_SIZE]>,
    pub floors: Vec<[u32; TEX_SIZE * TEX_SIZE]>,
    pub sprites: Vec<[u32; SPR_SIZE * SPR_SIZE]>,
}

impl TextureAtlas {
    pub fn generate() -> Self {
        let walls = vec![
            gen_crimson_brick(),
            gen_obsidian_stone(),
            gen_steel_bunker(),
            gen_mossy_ruin(),
            gen_cracked_concrete(),
            gen_door_steel(),
            gen_wood_crate(),
            gen_rune_pillar(),
        ];

        let floors = vec![
            gen_ash_ground(),
            gen_dirt_road(),
            gen_crimson_flagstone(),
            gen_steel_grate(),
            gen_moss_soil(),
            gen_lava_pool(),
        ];

        let sprites = vec![
            gen_imp(false),
            gen_imp(true),
            gen_stalker(false),
            gen_stalker(true),
            gen_brute(false),
            gen_brute(true),
            gen_boss(false),
            gen_boss(true),
            gen_barrel(),
            gen_medkit(),
            gen_ammo_box(),
            gen_armor_shard(),
            gen_plasma_cell(),
            gen_shrine(),
            gen_pine_tree(),
            gen_torch(),
            gen_portal(),
            gen_hell_core(),
            gen_dead_demon(),
        ];

        Self {
            walls,
            floors,
            sprites,
        }
    }

    #[inline]
    pub fn sample_wall(&self, tex: WallTex, u: usize, v: usize) -> u32 {
        let x = u & (TEX_SIZE - 1);
        let y = v & (TEX_SIZE - 1);
        self.walls[tex as usize][y * TEX_SIZE + x]
    }

    #[inline]
    pub fn sample_floor(&self, tex: FloorTex, u: usize, v: usize) -> u32 {
        let x = u & (TEX_SIZE - 1);
        let y = v & (TEX_SIZE - 1);
        self.floors[tex as usize][y * TEX_SIZE + x]
    }

    #[inline]
    pub fn sample_sprite(&self, tex: SpriteTex, u: usize, v: usize) -> u32 {
        if u >= SPR_SIZE || v >= SPR_SIZE {
            return 0;
        }
        self.sprites[tex as usize][v * SPR_SIZE + u]
    }
}

fn gen_crimson_brick() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        let row = y / 16;
        let ly = y % 16;
        let x_off = if row % 2 == 0 { 0 } else { 16 };
        for x in 0..TEX_SIZE {
            let lx = (x + x_off) % 32;
            let n = fbm_2d(x as f32 * 0.18, y as f32 * 0.18, 101, 3);
            let grain = hash2d_f32(x as i32, y as i32, 102) * 0.14;
            let mortar = ly == 0 || ly == 15 || lx == 0 || lx == 31;
            let c = if mortar {
                shade(rgb(42, 26, 24), 0.8 + n * 0.35)
            } else {
                let b_hash = hash2d_f32((x + x_off) as i32 / 32, row as i32, 103);
                let base = blend(rgb(112, 38, 30), rgb(146, 56, 38), b_hash);
                let bevel = if ly == 1 || lx == 1 {
                    1.18
                } else if ly == 14 || lx == 30 {
                    0.72
                } else {
                    1.0
                };
                // Subtle grime near bottom
                let grime = if y > 48 { 0.86 } else { 1.0 };
                shade(base, (0.78 + n * 0.35 + grain) * bevel * grime)
            };
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_obsidian_stone() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.12, y as f32 * 0.12, 201, 4);
            let ridge = (fbm_2d(x as f32 * 0.22, y as f32 * 0.22, 202, 2) - 0.5).abs();
            let seam = (y % 32 == 0) || ((x + (y / 32) * 18) % 32 == 0);
            let mut c = if seam {
                rgb(24, 18, 28)
            } else {
                blend(rgb(44, 34, 52), rgb(82, 62, 88), n)
            };
            // Faint molten hairline veins
            if ridge < 0.032 && n > 0.52 {
                c = add_color(c, 130, 32, 10);
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_steel_bunker() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.16, y as f32 * 0.16, 301, 3);
            let panel_border = x == 0 || x == 63 || y == 0 || y == 63 || x == 32 || y == 32;
            let hazard_band = y >= 50 && y <= 57;
            let mut c = if panel_border {
                rgb(36, 42, 48)
            } else if hazard_band {
                if ((x + y) / 6) % 2 == 0 {
                    shade(rgb(196, 146, 30), 0.78 + n * 0.3)
                } else {
                    rgb(38, 36, 34)
                }
            } else {
                let brushed = hash2d_f32(x as i32 / 2, y as i32, 302) * 0.12;
                shade(rgb(96, 106, 118), 0.76 + n * 0.34 + brushed)
            };
            // Rivets in corners of sub-panels
            let lx = x % 32;
            let ly = y % 32;
            if (lx == 4 || lx == 28) && (ly == 4 || ly == 28) {
                c = rgb(164, 174, 182);
            } else if (lx == 5 || lx == 29) && (ly == 5 || ly == 29) {
                c = rgb(36, 42, 48);
            }
            // Subtle rust drips
            if y < 22 && (x == 12 || x == 45) && hash2d_f32(x as i32, y as i32, 309) > 0.3 {
                c = blend(c, rgb(120, 56, 30), 0.55);
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_mossy_ruin() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        let row = y / 16;
        let ly = y % 16;
        let x_off = if row % 2 == 0 { 0 } else { 12 };
        for x in 0..TEX_SIZE {
            let lx = (x + x_off) % 24;
            let n = fbm_2d(x as f32 * 0.14, y as f32 * 0.14, 401, 3);
            let moss = fbm_2d(x as f32 * 0.11, y as f32 * 0.11, 409, 3);
            let mortar = ly == 0 || lx == 0;
            let stone = if mortar {
                rgb(42, 46, 38)
            } else {
                shade(rgb(104, 108, 96), 0.72 + n * 0.42)
            };
            let moss_factor = ((moss - 0.52) * 3.0 + if y > 40 { 0.35 } else { 0.0 }).clamp(0.0, 0.85);
            let moss_col = shade(rgb(48, 92, 44), 0.75 + n * 0.4);
            t[y * TEX_SIZE + x] = blend(stone, moss_col, moss_factor);
        }
    }
    t
}

fn gen_cracked_concrete() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.15, y as f32 * 0.15, 501, 4);
            let crack = (fbm_2d(x as f32 * 0.2, y as f32 * 0.2, 502, 2) - 0.5).abs();
            let mut c = shade(rgb(112, 102, 92), 0.75 + n * 0.4);
            if y % 32 == 0 || x % 64 == 0 {
                c = shade(c, 0.58);
            }
            if crack < 0.025 {
                c = shade(c, 0.48);
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_door_steel() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = hash2d_f32(x as i32, y as i32, 601) * 0.08;
            let frame = x < 5 || x >= 59 || y < 5 || y >= 59;
            let mid_seam = x == 31 || x == 32;
            let mut c = if frame {
                rgb(54, 48, 44)
            } else if mid_seam {
                rgb(20, 22, 24)
            } else {
                let diag = ((x + y) / 6) % 2 == 0;
                if y >= 50 && y <= 56 && diag {
                    rgb(212, 152, 24)
                } else {
                    shade(rgb(118, 92, 68), 0.85 + n)
                }
            };
            // Center glowing lock emblem
            let dx = x as i32 - 32;
            let dy = y as i32 - 30;
            if dx * dx + dy * dy < 36 {
                c = if dx * dx + dy * dy < 16 {
                    rgb(255, 196, 64)
                } else {
                    rgb(64, 40, 24)
                };
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_wood_crate() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let grain = fbm_2d(x as f32 * 0.08, y as f32 * 0.45, 701, 2);
            let border = x < 7 || x >= 57 || y < 7 || y >= 57;
            let cross = (x as i32 - y as i32).abs() < 4 || ((63 - x as i32) - y as i32).abs() < 4;
            let plank = y % 12 == 0;
            let base = if border || cross {
                rgb(122, 82, 42)
            } else if plank {
                rgb(52, 34, 18)
            } else {
                rgb(96, 62, 32)
            };
            t[y * TEX_SIZE + x] = shade(base, 0.82 + grain * 0.34);
        }
    }
    t
}

fn gen_rune_pillar() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = gen_obsidian_stone();
    for y in 8..56 {
        let glow_band = (x_rune(y) as usize).min(TEX_SIZE - 1);
        for x in 20..44 {
            let dx = (x as i32 - 32).abs();
            let in_sigil = (dx == 6 && y > 14 && y < 50)
                || (y == 20 && dx <= 9)
                || (y == 32 && dx <= 10)
                || (y == 44 && dx <= 7)
                || (x == glow_band && y % 3 == 0);
            if in_sigil {
                t[y * TEX_SIZE + x] = rgb(255, 82, 42);
            } else if dx < 8 && (y == 19 || y == 21 || y == 31 || y == 33 || y == 43 || y == 45) {
                t[y * TEX_SIZE + x] = add_color(t[y * TEX_SIZE + x], 70, 14, 10);
            }
        }
    }
    t
}

fn x_rune(y: usize) -> i32 {
    32 + (((y as f32 * 0.45).sin()) * 6.0) as i32
}

fn gen_ash_ground() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.14, y as f32 * 0.14, 801, 3);
            let grit = hash2d_f32(x as i32, y as i32, 802) * 0.14;
            let mut c = blend(rgb(54, 42, 38), rgb(90, 70, 58), n);
            c = shade(c, 0.85 + grit);
            if hash2d_f32(x as i32, y as i32, 803) > 0.992 {
                c = rgb(220, 96, 36); // tiny hot ember speck
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_dirt_road() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.16, y as f32 * 0.16, 811, 3);
            let pebble = hash2d_f32(x as i32 / 2, y as i32 / 2, 812);
            let mut c = blend(rgb(88, 66, 48), rgb(124, 96, 70), n);
            if pebble > 0.88 {
                c = shade(c, 1.18);
            } else if pebble < 0.08 {
                c = shade(c, 0.78);
            }
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

fn gen_crimson_flagstone() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.12, y as f32 * 0.12, 821, 3);
            let seam = (x % 32 == 0) || (y % 32 == 0);
            t[y * TEX_SIZE + x] = if seam {
                rgb(36, 22, 22)
            } else {
                shade(blend(rgb(84, 46, 42), rgb(112, 64, 56), n), 0.88 + n * 0.22)
            };
        }
    }
    t
}

fn gen_steel_grate() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let border = x % 32 == 0 || y % 32 == 0;
            let bar = (x % 8 < 2) || (y % 8 < 2);
            t[y * TEX_SIZE + x] = if border {
                rgb(86, 94, 104)
            } else if bar {
                rgb(64, 70, 78)
            } else {
                rgb(28, 30, 34)
            };
        }
    }
    t
}

fn gen_moss_soil() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.14, y as f32 * 0.14, 831, 3);
            let blade = hash2d_f32(x as i32, y as i32, 832);
            let base = blend(rgb(42, 56, 36), rgb(68, 92, 48), n);
            t[y * TEX_SIZE + x] = if blade > 0.82 {
                shade(base, 1.24)
            } else {
                base
            };
        }
    }
    t
}

fn gen_lava_pool() -> [u32; TEX_SIZE * TEX_SIZE] {
    let mut t = [0u32; TEX_SIZE * TEX_SIZE];
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n = fbm_2d(x as f32 * 0.11, y as f32 * 0.11, 841, 4);
            let c = if n > 0.66 {
                rgb(255, 232, 102)
            } else if n > 0.50 {
                blend(rgb(255, 118, 22), rgb(255, 220, 82), (n - 0.50) / 0.16)
            } else if n > 0.34 {
                blend(rgb(168, 28, 12), rgb(255, 108, 20), (n - 0.34) / 0.16)
            } else {
                blend(rgb(42, 16, 12), rgb(156, 26, 12), n / 0.34)
            };
            t[y * TEX_SIZE + x] = c;
        }
    }
    t
}

// --- Sprite drawing helpers ---

#[inline]
fn s_put(s: &mut [u32; SPR_SIZE * SPR_SIZE], x: i32, y: i32, c: u32) {
    if x >= 0 && x < SPR_SIZE as i32 && y >= 0 && y < SPR_SIZE as i32 {
        s[y as usize * SPR_SIZE + x as usize] = OPQ | c;
    }
}

fn s_ellipse(s: &mut [u32; SPR_SIZE * SPR_SIZE], cx: f32, cy: f32, rx: f32, ry: f32, c: u32) {
    for y in (cy - ry - 1.0) as i32..=(cy + ry + 1.0) as i32 {
        for x in (cx - rx - 1.0) as i32..=(cx + rx + 1.0) as i32 {
            let nx = (x as f32 - cx) / rx;
            let ny = (y as f32 - cy) / ry;
            if nx * nx + ny * ny <= 1.0 {
                let rim = nx * nx + ny * ny;
                let col = if ny > 0.25 && rim > 0.55 {
                    shade(c, 0.72)
                } else if ny < -0.35 && nx < 0.25 {
                    add_color(c, 22, 18, 14)
                } else {
                    c
                };
                s_put(s, x, y, col);
            }
        }
    }
}

fn s_rect(s: &mut [u32; SPR_SIZE * SPR_SIZE], x0: i32, y0: i32, w: i32, h: i32, c: u32) {
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            s_put(s, x, y, c);
        }
    }
}

fn gen_imp(attack: bool) -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    let skin = rgb(164, 62, 42);
    let dark = rgb(104, 34, 24);
    let horn = rgb(228, 212, 178);
    // Legs
    s_ellipse(&mut s, 12.0, 26.0, 3.2, 5.0, dark);
    s_ellipse(&mut s, 20.0, 26.0, 3.2, 5.0, dark);
    // Torso
    s_ellipse(&mut s, 16.0, 17.5, 6.2, 7.2, skin);
    // Ribs / chest spikes
    for y in 14..21 {
        if y % 2 == 0 {
            s_put(&mut s, 13, y, rgb(206, 118, 86));
            s_put(&mut s, 19, y, rgb(206, 118, 86));
        }
    }
    // Arms
    if attack {
        s_ellipse(&mut s, 7.0, 14.0, 4.0, 2.5, skin);
        s_ellipse(&mut s, 25.0, 14.0, 4.0, 2.5, skin);
        // Fireballs in hands
        s_ellipse(&mut s, 5.0, 12.0, 3.0, 3.0, rgb(255, 118, 22));
        s_ellipse(&mut s, 5.0, 12.0, 1.5, 1.5, rgb(255, 240, 120));
        s_ellipse(&mut s, 27.0, 12.0, 3.0, 3.0, rgb(255, 118, 22));
        s_ellipse(&mut s, 27.0, 12.0, 1.5, 1.5, rgb(255, 240, 120));
    } else {
        s_ellipse(&mut s, 8.5, 18.0, 2.8, 5.0, skin);
        s_ellipse(&mut s, 23.5, 18.0, 2.8, 5.0, skin);
    }
    // Head
    s_ellipse(&mut s, 16.0, 8.5, 4.8, 4.6, skin);
    // Horns
    s_put(&mut s, 11, 5, horn);
    s_put(&mut s, 10, 3, horn);
    s_put(&mut s, 11, 4, horn);
    s_put(&mut s, 21, 5, horn);
    s_put(&mut s, 22, 3, horn);
    s_put(&mut s, 21, 4, horn);
    // Eyes
    s_rect(&mut s, 13, 7, 2, 2, rgb(255, 232, 62));
    s_rect(&mut s, 17, 7, 2, 2, rgb(255, 232, 62));
    // Mouth
    s_rect(&mut s, 14, 10, 4, 2, rgb(32, 10, 10));
    s_put(&mut s, 14, 10, horn);
    s_put(&mut s, 17, 10, horn);
    s
}

fn gen_stalker(attack: bool) -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    let bone = rgb(198, 192, 178);
    let armor = rgb(62, 52, 74);
    let y_shift = if attack { -1.5 } else { 0.0 };
    // Thin skeletal legs
    s_rect(&mut s, 11, 21, 2, 10, bone);
    s_rect(&mut s, 19, 21, 2, 10, bone);
    s_rect(&mut s, 10, 29, 4, 2, armor);
    s_rect(&mut s, 18, 29, 4, 2, armor);
    // Tall hunched torso
    s_ellipse(&mut s, 16.0, 16.0 + y_shift, 5.2, 6.5, armor);
    s_rect(&mut s, 13, 14, 6, 4, bone);
    // Blade arms
    if attack {
        s_rect(&mut s, 4, 10, 6, 2, rgb(210, 220, 235));
        s_rect(&mut s, 22, 10, 6, 2, rgb(210, 220, 235));
        s_rect(&mut s, 3, 9, 3, 4, rgb(255, 64, 64));
        s_rect(&mut s, 26, 9, 3, 4, rgb(255, 64, 64));
    } else {
        s_rect(&mut s, 8, 12, 3, 10, armor);
        s_rect(&mut s, 21, 12, 3, 10, armor);
        s_rect(&mut s, 7, 20, 2, 5, rgb(200, 215, 228));
        s_rect(&mut s, 23, 20, 2, 5, rgb(200, 215, 228));
    }
    // Skull head
    s_ellipse(&mut s, 16.0, 7.5 + y_shift, 4.2, 4.8, bone);
    // Glowing red visor eyes
    s_rect(&mut s, 12, (7.0 + y_shift) as i32, 8, 2, rgb(255, 38, 46));
    s_rect(&mut s, 14, (7.0 + y_shift) as i32, 4, 1, rgb(255, 190, 140));
    s
}

fn gen_brute(attack: bool) -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    let steel = rgb(104, 114, 124);
    let flesh = rgb(138, 72, 62);
    // Heavy legs
    s_rect(&mut s, 8, 22, 6, 9, steel);
    s_rect(&mut s, 18, 22, 6, 9, steel);
    s_rect(&mut s, 7, 28, 7, 3, rgb(54, 58, 66));
    s_rect(&mut s, 18, 28, 7, 3, rgb(54, 58, 66));
    // Broad armored chest
    s_ellipse(&mut s, 16.0, 16.0, 9.0, 7.8, steel);
    s_ellipse(&mut s, 16.0, 17.0, 5.5, 4.2, flesh);
    // Shoulder pauldrons
    s_ellipse(&mut s, 7.0, 12.0, 4.5, 4.2, rgb(132, 48, 38));
    s_ellipse(&mut s, 25.0, 12.0, 4.5, 4.2, rgb(132, 48, 38));
    // Cannon arms
    s_rect(&mut s, 2, 15, 6, 8, rgb(58, 62, 70));
    s_rect(&mut s, 24, 15, 6, 8, rgb(58, 62, 70));
    if attack {
        s_ellipse(&mut s, 4.0, 19.0, 3.2, 3.2, rgb(255, 166, 36));
        s_ellipse(&mut s, 28.0, 19.0, 3.2, 3.2, rgb(255, 166, 36));
    }
    // Helmeted head
    s_ellipse(&mut s, 16.0, 7.5, 4.8, 4.5, rgb(84, 92, 102));
    s_rect(&mut s, 12, 7, 8, 2, rgb(255, 66, 32));
    // Chest core
    s_ellipse(&mut s, 16.0, 16.0, 2.2, 2.2, rgb(255, 122, 28));
    s
}

fn gen_boss(attack: bool) -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    let obs = rgb(52, 28, 44);
    let armor = rgb(142, 32, 42);
    let gold = rgb(242, 186, 56);
    // Huge sweeping wings / horns
    for i in 0..8 {
        s_rect(&mut s, 2 + i, 4 + i, 4, 8, obs);
        s_rect(&mut s, 26 - i, 4 + i, 4, 8, obs);
        s_put(&mut s, 3 + i, 5 + i, gold);
        s_put(&mut s, 28 - i, 5 + i, gold);
    }
    // Legs
    s_ellipse(&mut s, 11.0, 26.0, 4.0, 5.5, obs);
    s_ellipse(&mut s, 21.0, 26.0, 4.0, 5.5, obs);
    // Massive torso
    s_ellipse(&mut s, 16.0, 16.5, 9.5, 8.8, armor);
    // Molten chest rune
    s_ellipse(&mut s, 16.0, 16.0, 3.8, 4.2, rgb(255, 88, 24));
    s_ellipse(&mut s, 16.0, 16.0, 1.8, 2.2, rgb(255, 242, 124));
    // Crowned head
    s_ellipse(&mut s, 16.0, 8.0, 5.4, 4.8, obs);
    s_rect(&mut s, 11, 3, 2, 4, gold);
    s_rect(&mut s, 15, 2, 2, 5, gold);
    s_rect(&mut s, 19, 3, 2, 4, gold);
    // Eyes
    s_rect(&mut s, 12, 7, 3, 2, if attack { rgb(255, 255, 160) } else { rgb(255, 76, 36) });
    s_rect(&mut s, 17, 7, 3, 2, if attack { rgb(255, 255, 160) } else { rgb(255, 76, 36) });
    if attack {
        s_ellipse(&mut s, 4.0, 16.0, 3.8, 3.8, rgb(255, 80, 20));
        s_ellipse(&mut s, 28.0, 16.0, 3.8, 3.8, rgb(255, 80, 20));
    }
    s
}

fn gen_barrel() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    for y in 10..30 {
        for x in 9..23 {
            let nx = (x as f32 - 16.0) / 7.0;
            let shade_f = (1.0 - nx * nx * 0.65).max(0.42);
            let col = if y == 10 || y == 11 || y == 19 || y == 20 || y == 28 || y == 29 {
                rgb(64, 62, 66)
            } else if y >= 14 && y <= 16 {
                if ((x + y) / 3) % 2 == 0 {
                    rgb(236, 194, 34)
                } else {
                    rgb(38, 34, 32)
                }
            } else {
                rgb(198, 42, 32)
            };
            s_put(&mut s, x, y, shade(col, shade_f));
        }
    }
    // Glowing top warning cap
    s_ellipse(&mut s, 16.0, 10.0, 5.5, 2.0, rgb(92, 90, 96));
    s_ellipse(&mut s, 16.0, 9.5, 2.2, 1.0, rgb(255, 148, 36));
    s
}

fn gen_medkit() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_rect(&mut s, 13, 14, 6, 3, rgb(120, 126, 134));
    s_rect(&mut s, 8, 17, 16, 11, rgb(228, 232, 236));
    s_rect(&mut s, 8, 26, 16, 2, rgb(146, 154, 164));
    s_rect(&mut s, 14, 19, 4, 7, rgb(224, 38, 42));
    s_rect(&mut s, 12, 21, 8, 3, rgb(224, 38, 42));
    s
}

fn gen_ammo_box() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_rect(&mut s, 8, 17, 16, 11, rgb(76, 98, 56));
    s_rect(&mut s, 8, 16, 16, 3, rgb(104, 128, 74));
    s_rect(&mut s, 8, 26, 16, 2, rgb(44, 58, 32));
    // Brass shells emblem
    for i in 0..3 {
        s_rect(&mut s, 11 + i * 4, 20, 2, 5, rgb(238, 192, 58));
        s_rect(&mut s, 11 + i * 4, 20, 2, 1, rgb(255, 232, 140));
    }
    s
}

fn gen_armor_shard() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_ellipse(&mut s, 16.0, 20.0, 6.2, 8.2, rgb(44, 168, 232));
    s_ellipse(&mut s, 16.0, 19.0, 4.0, 5.5, rgb(118, 224, 255));
    s_rect(&mut s, 14, 16, 2, 5, rgb(220, 252, 255));
    s
}

fn gen_plasma_cell() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_rect(&mut s, 11, 13, 10, 15, rgb(64, 72, 86));
    s_rect(&mut s, 13, 15, 6, 11, rgb(32, 218, 255));
    s_rect(&mut s, 14, 16, 2, 9, rgb(196, 252, 255));
    s_rect(&mut s, 10, 12, 12, 2, rgb(146, 158, 174));
    s_rect(&mut s, 10, 27, 12, 2, rgb(146, 158, 174));
    s
}

fn gen_shrine() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    // Stone pedestal
    s_rect(&mut s, 9, 24, 14, 7, rgb(92, 96, 98));
    s_rect(&mut s, 11, 18, 10, 7, rgb(114, 120, 122));
    // Glowing emerald crystal
    s_ellipse(&mut s, 16.0, 11.0, 4.6, 6.8, rgb(36, 228, 128));
    s_ellipse(&mut s, 15.0, 9.5, 2.0, 3.6, rgb(186, 255, 218));
    s
}

fn gen_pine_tree() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    // Trunk
    s_rect(&mut s, 14, 21, 4, 11, rgb(68, 44, 30));
    s_rect(&mut s, 14, 21, 2, 11, rgb(86, 56, 38));
    // Layered jagged foliage
    for y in 2..24 {
        let tier = y % 7;
        let base_w = (y as f32 * 0.56).min(13.0);
        let hw = (base_w * (0.62 + (tier as f32 / 7.0) * 0.45)) as i32;
        for x in (16 - hw)..=(16 + hw) {
            let n = hash2d_f32(x, y, 910);
            let mut col = if y < 8 {
                rgb(44, 78, 48)
            } else {
                rgb(28, 56, 34)
            };
            if n > 0.7 {
                col = add_color(col, 14, 24, 10);
            } else if n < 0.25 {
                col = shade(col, 0.72);
            }
            s_put(&mut s, x, y, col);
        }
    }
    s
}

fn gen_torch() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_rect(&mut s, 14, 14, 4, 17, rgb(74, 52, 38));
    s_rect(&mut s, 12, 13, 8, 3, rgb(104, 108, 116));
    s_ellipse(&mut s, 16.0, 9.0, 4.2, 5.2, rgb(255, 112, 22));
    s_ellipse(&mut s, 16.0, 9.5, 2.4, 3.6, rgb(255, 212, 68));
    s_ellipse(&mut s, 16.0, 10.5, 1.2, 1.8, rgb(255, 250, 210));
    s
}

fn gen_portal() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    // Obsidian arch frame
    s_ellipse(&mut s, 16.0, 16.0, 13.0, 15.0, rgb(42, 26, 46));
    // Swirling crimson-violet vortex
    for y in 3..29 {
        for x in 5..27 {
            let nx = (x as f32 - 16.0) / 10.5;
            let ny = (y as f32 - 16.0) / 12.8;
            let r = (nx * nx + ny * ny).sqrt();
            if r < 1.0 {
                let ang = ny.atan2(nx);
                let swirl = ((ang * 3.0 + r * 8.0).sin() * 0.5 + 0.5).powf(1.2);
                let c = if r < 0.28 {
                    blend(rgb(255, 240, 176), rgb(255, 106, 48), r / 0.28)
                } else {
                    blend(rgb(138, 22, 112), rgb(255, 58, 42), swirl * (1.0 - r * 0.35))
                };
                s_put(&mut s, x, y, c);
            }
        }
    }
    // Arch pillars foreground accents
    s_rect(&mut s, 3, 10, 3, 21, rgb(64, 42, 72));
    s_rect(&mut s, 26, 10, 3, 21, rgb(64, 42, 72));
    s_put(&mut s, 4, 15, rgb(255, 92, 42));
    s_put(&mut s, 27, 15, rgb(255, 92, 42));
    s
}

fn gen_hell_core() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    for y in 8..24 {
        let dy = (y as i32 - 16).abs();
        let hw = (7 - dy).max(0);
        for x in (16 - hw)..=(16 + hw) {
            let glow = 1.0 - ((x as i32 - 16).abs() + dy) as f32 / 9.0;
            let c = blend(rgb(255, 76, 22), rgb(255, 248, 130), glow);
            s_put(&mut s, x, y, c);
        }
    }
    s
}

fn gen_dead_demon() -> [u32; SPR_SIZE * SPR_SIZE] {
    let mut s = [0u32; SPR_SIZE * SPR_SIZE];
    s_ellipse(&mut s, 16.0, 27.5, 9.5, 3.0, rgb(128, 24, 24));
    s_ellipse(&mut s, 14.0, 26.5, 5.5, 2.2, rgb(156, 56, 42));
    s_rect(&mut s, 19, 25, 3, 2, rgb(214, 198, 168));
    s
}
