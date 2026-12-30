//! JNI bridge for Android (`com.example.doom.NativeBridge`), gated behind the `android` feature.
//! Drives the Phase 1 `wgpu` 3D renderer directly onto Android's `ANativeWindow` surface
//! (Vulkan primary, GLES3 fallback).

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use jni::objects::{JClass, JObject, JString};
use jni::sys::{jfloat, jint, jlong};
use jni::JNIEnv;
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
};

use crate::game::{Game, InputState};
use crate::gpu::GpuRenderer;
use crate::types::{ScreenMode, FB_H, FB_W};

struct AndroidWindow(NonNull<c_void>);

// Guarded exclusively by ANDROID_STATE mutex; released only after wgpu::Surface is dropped.
unsafe impl Send for AndroidWindow {}
unsafe impl Sync for AndroidWindow {}

impl AndroidWindow {
    fn raw_target(&self) -> wgpu::SurfaceTargetUnsafe {
        let win_handle = AndroidNdkWindowHandle::new(self.0);
        let disp_handle = AndroidDisplayHandle::new();
        wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: RawDisplayHandle::Android(disp_handle),
            raw_window_handle: RawWindowHandle::AndroidNdk(win_handle),
        }
    }
}

impl Drop for AndroidWindow {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        unsafe {
            ndk_sys::ANativeWindow_release(self.0.as_ptr().cast());
        }
    }
}

struct AndroidState {
    game: Game,
    /// IMPORTANT: `gpu` must drop/detach BEFORE `window` is released!
    gpu: Option<GpuRenderer>,
    window: Option<AndroidWindow>,
    last_error: String,
}

impl Drop for AndroidState {
    fn drop(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.detach_surface();
        }
        self.gpu = None;
        self.window = None;
    }
}

static ANDROID_STATE: Mutex<Option<AndroidState>> = Mutex::new(None);
static ANDROID_INPUT: Mutex<InputState> = Mutex::new(InputState {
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

fn lock_state() -> std::sync::MutexGuard<'static, Option<AndroidState>> {
    ANDROID_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock_input() -> std::sync::MutexGuard<'static, InputState> {
    ANDROID_INPUT.lock().unwrap_or_else(|e| e.into_inner())
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeInit(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    seed: jlong,
) {
    let mut input = lock_input();
    *input = InputState::default();
    drop(input);

    let mut state = lock_state();
    *state = Some(AndroidState {
        game: Game::new((seed as u64) ^ 0xD00D_2026),
        gpu: None,
        window: None,
        last_error: String::new(),
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeAttachSurface<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
    surface: JObject<'a>,
    width: jint,
    height: jint,
) -> JString<'a> {
    let status = attach_surface_impl(&env, &surface, width.max(1) as u32, height.max(1) as u32);
    env.new_string(status)
        .unwrap_or_else(|_| env.new_string("ERR").expect("new_string"))
}

#[cfg(target_os = "android")]
fn attach_surface_impl(env: &JNIEnv<'_>, surface: &JObject<'_>, width: u32, height: u32) -> String {
    let raw_win = unsafe {
        ndk_sys::ANativeWindow_fromSurface(env.get_native_interface().cast(), surface.as_raw())
    };
    let Some(ptr) = NonNull::new(raw_win.cast::<c_void>()) else {
        return "ERR:ANativeWindow_fromSurface returned null".to_string();
    };
    let new_win = AndroidWindow(ptr);

    let mut state_opt = lock_state();
    let Some(state) = state_opt.as_mut() else {
        return "ERR:Engine not initialized".to_string();
    };

    // Safely detach old surface before releasing old ANativeWindow
    if let Some(gpu) = &mut state.gpu {
        gpu.detach_surface();
    }
    state.window = None;

    if let Some(gpu) = &mut state.gpu {
        let res = unsafe { gpu.reattach_unsafe_surface(new_win.raw_target(), width, height) };
        match res {
            Ok(()) => {
                let backend = gpu.backend_name().to_string();
                state.window = Some(new_win);
                state.last_error.clear();
                return backend;
            }
            Err(e) => {
                // Re-init fresh if previous device/surface became incompatible
                state.gpu = None;
                state.last_error = e;
            }
        }
    }

    let res = unsafe {
        GpuRenderer::new_from_unsafe_target(|| new_win.raw_target(), width, height)
    };
    match res {
        Ok(gpu) => {
            let backend = gpu.backend_name().to_string();
            state.gpu = Some(gpu);
            state.window = Some(new_win);
            state.last_error.clear();
            backend
        }
        Err(e) => {
            state.last_error = e.clone();
            format!("ERR:{e}")
        }
    }
}

#[cfg(not(target_os = "android"))]
fn attach_surface_impl(_env: &JNIEnv<'_>, _surface: &JObject<'_>, _width: u32, _height: u32) -> String {
    "ERR:Not running on Android".to_string()
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeResizeSurface(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    width: jint,
    height: jint,
) {
    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        if let Some(gpu) = &mut state.gpu {
            gpu.resize(width.max(1) as u32, height.max(1) as u32);
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeDetachSurface(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        if let Some(gpu) = &mut state.gpu {
            gpu.detach_surface();
        }
        state.window = None;
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeWidth(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    FB_W as jint
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeHeight(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    FB_H as jint
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetKeys(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mask: jint,
) {
    let mut i = lock_input();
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
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeTriggerAction(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    action: jint,
) {
    let mut i = lock_input();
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
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeAddLook(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    dx: jfloat,
    dy: jfloat,
) {
    let mut i = lock_input();
    i.mouse_dx += dx;
    i.mouse_dy += dy;
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativePauseIfPlaying(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    let mut input = lock_input();
    input.forward = false;
    input.backward = false;
    input.strafe_left = false;
    input.strafe_right = false;
    input.turn_left = false;
    input.turn_right = false;
    input.fire = false;
    input.jump = false;
    input.clear_edges();
    drop(input);

    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        if state.game.screen_mode == ScreenMode::Playing {
            state.game.screen_mode = ScreenMode::Paused;
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeRestart(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    let mut input = lock_input();
    input.clear_edges();
    drop(input);

    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        state.game.start_new_run();
        if let Some(gpu) = &mut state.gpu {
            gpu.clear_chunk_cache();
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeStepAndRenderGpu(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    dt: jfloat,
) -> jint {
    let input_snapshot = {
        let mut i = lock_input();
        let snap = *i;
        i.clear_edges();
        snap
    };

    let mut state_opt = lock_state();
    let Some(state) = state_opt.as_mut() else {
        return ScreenMode::Title as jint;
    };

    let prev_mode = state.game.screen_mode;
    state.game.update(dt, &input_snapshot);
    if (prev_mode == ScreenMode::Title || prev_mode == ScreenMode::GameOver)
        && state.game.screen_mode == ScreenMode::Playing
    {
        if let Some(gpu) = &mut state.gpu {
            gpu.clear_chunk_cache();
        }
    }
    if let Some(gpu) = &mut state.gpu {
        gpu.render_frame(&state.game);
    }
    state.game.screen_mode as jint
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativePopSound(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        state.game.audio.pop() as jint
    } else {
        0
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetMode(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    let state_opt = lock_state();
    if let Some(state) = state_opt.as_ref() {
        state.game.screen_mode as jint
    } else {
        0
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetQuality(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    level: jint,
) {
    let mut state_opt = lock_state();
    if let Some(state) = state_opt.as_mut() {
        if let Some(gpu) = &mut state.gpu {
            gpu.set_quality(crate::gpu::QualityPreset::from_u8(level.clamp(0, 2) as u8));
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetQuality(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    let state_opt = lock_state();
    if let Some(state) = state_opt.as_ref() {
        state
            .gpu
            .as_ref()
            .map(|g| g.quality() as jint)
            .unwrap_or(1)
    } else {
        1
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetHudStats<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
) -> JString<'a> {
    let state_opt = lock_state();
    let text = if let Some(state) = state_opt.as_ref() {
        let p = &state.game.player;
        let biome = state.game.world.biome_at(p.x, p.y).name();
        let (backend, hdr, q) = state
            .gpu
            .as_ref()
            .map(|g| (g.backend_name(), g.hdr_status_name(), g.quality().short_name()))
            .unwrap_or(("NO-GPU", "OFF", "MED"));
        format!(
            "{} HDR:{} Q:{} | {} | HP:{} AR:{} AM:{} | K:{} PRT:{}",
            backend,
            hdr,
            q,
            biome,
            p.hp.ceil() as i32,
            p.armor.ceil() as i32,
            p.ammo[p.weapon.index()],
            p.kills,
            p.portals_sealed
        )
    } else {
        "INIT...".to_string()
    };
    env.new_string(text)
        .unwrap_or_else(|_| env.new_string("").expect("new_string"))
}
