//! Shared engine-level types independent of any specific renderer backend.

pub const FB_W: usize = 480;
pub const FB_H: usize = 270;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenMode {
    Title = 0,
    Playing = 1,
    WorldMap = 2,
    Paused = 3,
    GameOver = 4,
}
