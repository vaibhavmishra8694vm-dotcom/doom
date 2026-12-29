//! Platform-agnostic sound event queue emitted by the Rust simulation.

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoundEvent {
    None = 0,
    ShotgunFire = 1,
    RifleFire = 2,
    PlasmaFire = 3,
    RocketFire = 4,
    Explosion = 5,
    EnemyHurt = 6,
    EnemyDie = 7,
    PlayerHurt = 8,
    PickupHealth = 9,
    PickupAmmo = 10,
    PickupRelic = 11,
    DoorOpen = 12,
    PortalSeal = 13,
    LevelUp = 14,
    Dash = 15,
    WeaponSwitch = 16,
    Footstep = 17,
    EmptyClick = 18,
    BossRoar = 19,
}

#[derive(Clone, Debug)]
pub struct AudioQueue {
    events: Vec<SoundEvent>,
}

impl AudioQueue {
    pub fn new() -> Self {
        Self {
            events: Vec::with_capacity(32),
        }
    }

    pub fn push(&mut self, event: SoundEvent) {
        if self.events.len() < 64 {
            self.events.push(event);
        }
    }

    pub fn pop(&mut self) -> SoundEvent {
        if self.events.is_empty() {
            SoundEvent::None
        } else {
            self.events.remove(0)
        }
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }
}

impl Default for AudioQueue {
    fn default() -> Self {
        Self::new()
    }
}
