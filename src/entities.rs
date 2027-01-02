//! Entities, weapons, player state, projectiles, particles, and point lights.

use crate::textures::SpriteTex;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeaponKind {
    Shotgun = 0,
    Rifle = 1,
    Plasma = 2,
    Rocket = 3,
}

impl WeaponKind {
    pub const ALL: [WeaponKind; 4] = [
        WeaponKind::Shotgun,
        WeaponKind::Rifle,
        WeaponKind::Plasma,
        WeaponKind::Rocket,
    ];

    pub fn name(self) -> &'static str {
        match self {
            WeaponKind::Shotgun => "SHOTGUN",
            WeaponKind::Rifle => "PULSE RIFLE",
            WeaponKind::Plasma => "PLASMA CANNON",
            WeaponKind::Rocket => "HELLFIRE RPG",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            WeaponKind::Shotgun => "SHOT",
            WeaponKind::Rifle => "RIFL",
            WeaponKind::Plasma => "PLSM",
            WeaponKind::Rocket => "RPG",
        }
    }

    pub fn cooldown(self) -> f32 {
        match self {
            WeaponKind::Shotgun => 0.62,
            WeaponKind::Rifle => 0.11,
            WeaponKind::Plasma => 0.16,
            WeaponKind::Rocket => 0.85,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Debug)]
pub struct Player {
    pub x: f32,
    pub y: f32,
    pub angle: f32,
    pub camera_pitch: f32, // persistent third-person orbit pitch (radians)
    pub pitch_offset: f32, // subtle look tilt / recoil kick
    pub hp: f32,
    pub max_hp: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub ammo: [i32; 4], // shells, bullets, plasma cells, rockets
    pub weapon: WeaponKind,
    pub weapon_cooldown: f32,
    pub recoil: f32,
    pub muzzle_flash: f32,
    pub bob_phase: f32,
    pub bob_amount: f32,
    pub jump_z: f32,
    pub jump_vz: f32,
    pub dash_timer: f32,
    pub dash_cooldown: f32,
    pub dash_dx: f32,
    pub dash_dy: f32,
    pub score: u32,
    pub xp: u32,
    pub level: u32,
    pub kills: u32,
    pub portals_sealed: u32,
    pub distance_traveled: f32,
    pub hurt_flash: f32,
    pub heal_flash: f32,
    pub hit_marker: f32,
    pub step_timer: f32,
    pub lava_tick: f32,
}

impl Player {
    pub fn new() -> Self {
        Self {
            x: 3.5,
            y: 8.5,
            angle: 0.0, // looking east down the spawn valley toward the archway & first portal
            camera_pitch: crate::camera::DEFAULT_PITCH,
            pitch_offset: 0.0,
            hp: 100.0,
            max_hp: 100.0,
            armor: 50.0,
            max_armor: 100.0,
            ammo: [24, 90, 35, 6],
            weapon: WeaponKind::Shotgun,
            weapon_cooldown: 0.0,
            recoil: 0.0,
            muzzle_flash: 0.0,
            bob_phase: 0.0,
            bob_amount: 0.0,
            jump_z: 0.0,
            jump_vz: 0.0,
            dash_timer: 0.0,
            dash_cooldown: 0.0,
            dash_dx: 0.0,
            dash_dy: 0.0,
            score: 0,
            xp: 0,
            level: 1,
            kills: 0,
            portals_sealed: 0,
            distance_traveled: 0.0,
            hurt_flash: 0.0,
            heal_flash: 0.0,
            hit_marker: 0.0,
            step_timer: 0.0,
            lava_tick: 0.0,
        }
    }

    pub fn xp_to_next(&self) -> u32 {
        120 + (self.level - 1) * 90
    }

    pub fn damage_mult(&self) -> f32 {
        1.0 + (self.level - 1) as f32 * 0.12
    }
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnemyKind {
    Imp,
    Stalker,
    Brute,
    Boss,
}

impl EnemyKind {
    pub fn max_hp(self) -> f32 {
        match self {
            EnemyKind::Imp => 55.0,
            EnemyKind::Stalker => 70.0,
            EnemyKind::Brute => 150.0,
            EnemyKind::Boss => 460.0,
        }
    }

    pub fn speed(self) -> f32 {
        match self {
            EnemyKind::Imp => 2.1,
            EnemyKind::Stalker => 3.4,
            EnemyKind::Brute => 1.55,
            EnemyKind::Boss => 1.85,
        }
    }

    pub fn radius(self) -> f32 {
        match self {
            EnemyKind::Imp => 0.34,
            EnemyKind::Stalker => 0.32,
            EnemyKind::Brute => 0.44,
            EnemyKind::Boss => 0.58,
        }
    }

    pub fn scale(self) -> f32 {
        match self {
            EnemyKind::Imp => 0.92,
            EnemyKind::Stalker => 0.98,
            EnemyKind::Brute => 1.18,
            EnemyKind::Boss => 1.62,
        }
    }

    pub fn score_value(self) -> u32 {
        match self {
            EnemyKind::Imp => 100,
            EnemyKind::Stalker => 140,
            EnemyKind::Brute => 260,
            EnemyKind::Boss => 1200,
        }
    }

    pub fn xp_value(self) -> u32 {
        match self {
            EnemyKind::Imp => 25,
            EnemyKind::Stalker => 35,
            EnemyKind::Brute => 65,
            EnemyKind::Boss => 260,
        }
    }

    pub fn sprite(self, attacking: bool) -> SpriteTex {
        match (self, attacking) {
            (EnemyKind::Imp, false) => SpriteTex::ImpIdle,
            (EnemyKind::Imp, true) => SpriteTex::ImpAttack,
            (EnemyKind::Stalker, false) => SpriteTex::StalkerIdle,
            (EnemyKind::Stalker, true) => SpriteTex::StalkerAttack,
            (EnemyKind::Brute, false) => SpriteTex::BruteIdle,
            (EnemyKind::Brute, true) => SpriteTex::BruteAttack,
            (EnemyKind::Boss, false) => SpriteTex::BossIdle,
            (EnemyKind::Boss, true) => SpriteTex::BossAttack,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Enemy {
    pub kind: EnemyKind,
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub attack_cd: f32,
    pub attack_anim: f32,
    pub hurt_flash: f32,
    pub alert: bool,
    pub strafe_dir: f32,
    pub anim_phase: f32,
}

impl Enemy {
    pub fn new(kind: EnemyKind, x: f32, y: f32, scale_hp: f32) -> Self {
        let max_hp = kind.max_hp() * scale_hp;
        Self {
            kind,
            x,
            y,
            hp: max_hp,
            max_hp,
            attack_cd: 0.9,
            attack_anim: 0.0,
            hurt_flash: 0.0,
            alert: false,
            strafe_dir: if ((x * 13.0 + y * 7.0) as i32) & 1 == 0 { 1.0 } else { -1.0 },
            anim_phase: (x * 1.7 + y * 2.3).abs(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropKind {
    Barrel,
    Medkit,
    AmmoBox,
    ArmorShard,
    PlasmaCell,
    Shrine,
    PineTree,
    Torch,
    Portal,
    HellCore,
    Corpse,
}

#[derive(Clone, Debug)]
pub struct Prop {
    pub kind: PropKind,
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub active: bool, // e.g., shrine available, portal unsealed
    pub timer: f32,   // portal spawn timer or corpse fade
    pub bob_seed: f32,
}

impl Prop {
    pub fn new(kind: PropKind, x: f32, y: f32) -> Self {
        let hp = match kind {
            PropKind::Barrel => 28.0,
            PropKind::Portal => 260.0,
            _ => 9999.0,
        };
        Self {
            kind,
            x,
            y,
            hp,
            active: true,
            timer: 4.5,
            bob_seed: (x * 3.1 + y * 1.9).abs(),
        }
    }

    pub fn sprite(&self) -> SpriteTex {
        match self.kind {
            PropKind::Barrel => SpriteTex::Barrel,
            PropKind::Medkit => SpriteTex::Medkit,
            PropKind::AmmoBox => SpriteTex::AmmoBox,
            PropKind::ArmorShard => SpriteTex::ArmorShard,
            PropKind::PlasmaCell => SpriteTex::PlasmaCell,
            PropKind::Shrine => SpriteTex::Shrine,
            PropKind::PineTree => SpriteTex::PineTree,
            PropKind::Torch => SpriteTex::Torch,
            PropKind::Portal => SpriteTex::Portal,
            PropKind::HellCore => SpriteTex::HellCore,
            PropKind::Corpse => SpriteTex::DeadDemon,
        }
    }

    pub fn scale(&self) -> f32 {
        match self.kind {
            PropKind::Portal => 1.75,
            PropKind::PineTree => 1.85,
            PropKind::Shrine => 0.95,
            PropKind::Torch => 0.85,
            PropKind::Barrel => 0.72,
            PropKind::HellCore => 0.56,
            PropKind::Corpse => 0.76,
            _ => 0.52,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjKind {
    Plasma,
    Rocket,
    Fireball,
    BruteBolt,
}

#[derive(Clone, Debug)]
pub struct Projectile {
    pub kind: ProjKind,
    pub from_player: bool,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub damage: f32,
    pub life: f32,
}

#[derive(Clone, Debug)]
pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub color: u32,
    pub size: f32,
    pub life: f32,
    pub max_life: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PointLight {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub radius: f32,
}
