//! DOOM — Procedural 3D Open-World FPS in pure Rust.
//! Supports:
//! - `gpu-renderer` (wgpu Vulkan + GLES fallback) for Android and Desktop
//! - `cpu-renderer` (legacy CPU raycaster) for fallback Desktop and WebAssembly

#[cfg(feature = "android")]
pub mod android;
pub mod audio;
pub mod camera;
pub mod entities;
pub mod font;
pub mod game;
#[cfg(feature = "gpu-renderer")]
pub mod gpu;
pub mod math;
pub mod physics;
pub mod roads;
#[cfg(feature = "cpu-renderer")]
pub mod renderer;
pub mod textures;
pub mod types;
pub mod world;

pub use game::{Game, InputState};
pub use types::{ScreenMode, FB_H, FB_W};

// --- Minimal zero-dependency C-ABI for WebAssembly (`web/index.html`, uses cpu-renderer) ---

#[cfg(feature = "cpu-renderer")]
mod wasm_abi {
    use std::sync::Mutex;

    use super::{Game, InputState, FB_H, FB_W};

    static WASM_GAME: Mutex<Option<Game>> = Mutex::new(None);
    static WASM_INPUT: Mutex<InputState> = Mutex::new(InputState {
        forward: false,
        backward: false,
        strafe_left: false,
        strafe_right: false,
        turn_left: false,
        turn_right: false,
        fire: false,
        sprint: false,
        jump: false,
        dash_pressed: false,
        interact_pressed: false,
        confirm_pressed: false,
        restart_pressed: false,
        pause_pressed: false,
        map_pressed: false,
        weapon_slot: 0,
        mouse_dx: 0.0,
        mouse_dy: 0.0,
    });

    #[no_mangle]
    pub extern "C" fn doom_init(seed: u32) {
        let mut g = WASM_GAME.lock().unwrap();
        *g = Some(Game::new(seed as u64 ^ 0xD00D_2026));
    }

    #[no_mangle]
    pub extern "C" fn doom_width() -> u32 {
        FB_W as u32
    }

    #[no_mangle]
    pub extern "C" fn doom_height() -> u32 {
        FB_H as u32
    }

    #[no_mangle]
    pub extern "C" fn doom_set_keys(mask: u32) {
        let mut i = WASM_INPUT.lock().unwrap();
        i.forward = (mask & (1 << 0)) != 0;
        i.backward = (mask & (1 << 1)) != 0;
        i.strafe_left = (mask & (1 << 2)) != 0;
        i.strafe_right = (mask & (1 << 3)) != 0;
        i.turn_left = (mask & (1 << 4)) != 0;
        i.turn_right = (mask & (1 << 5)) != 0;
        i.fire = (mask & (1 << 6)) != 0;
        i.sprint = (mask & (1 << 7)) != 0;
        i.jump = (mask & (1 << 8)) != 0;
    }

    #[no_mangle]
    pub extern "C" fn doom_trigger_action(action: u32) {
        let mut i = WASM_INPUT.lock().unwrap();
        match action {
            1 => i.confirm_pressed = true,
            2 => i.dash_pressed = true,
            3 => i.interact_pressed = true,
            4 => i.pause_pressed = true,
            5 => i.map_pressed = true,
            6 => i.restart_pressed = true,
            7 => i.weapon_slot = 1,
            8 => i.weapon_slot = 2,
            9 => i.weapon_slot = 3,
            10 => i.weapon_slot = 4,
            _ => {}
        }
    }

    #[no_mangle]
    pub extern "C" fn doom_add_mouse(dx: f32, dy: f32) {
        let mut i = WASM_INPUT.lock().unwrap();
        i.mouse_dx += dx;
        i.mouse_dy += dy;
    }

    #[no_mangle]
    pub extern "C" fn doom_step_and_render(dt: f32) -> *const u32 {
        let input_snapshot = {
            let mut i = WASM_INPUT.lock().unwrap();
            let snap = *i;
            i.clear_edges();
            snap
        };
        let mut g_opt = WASM_GAME.lock().unwrap();
        if let Some(g) = g_opt.as_mut() {
            g.update(dt, &input_snapshot);
            g.render();
            g.update_abgr_framebuffer()
        } else {
            std::ptr::null()
        }
    }

    #[no_mangle]
    pub extern "C" fn doom_pop_sound() -> u32 {
        let mut g_opt = WASM_GAME.lock().unwrap();
        if let Some(g) = g_opt.as_mut() {
            g.audio.pop() as u32
        } else {
            0
        }
    }

    #[no_mangle]
    pub extern "C" fn doom_get_mode() -> u32 {
        let g_opt = WASM_GAME.lock().unwrap();
        if let Some(g) = g_opt.as_ref() {
            g.screen_mode as u32
        } else {
            0
        }
    }
}
