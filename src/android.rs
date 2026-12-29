//! JNI bridge for Android (`com.example.doom.NativeBridge`), gated behind the `android` feature.

use std::sync::Mutex;

use jni::objects::{JClass, JIntArray};
use jni::sys::{jfloat, jint, jlong};
use jni::JNIEnv;

use crate::game::{Game, InputState};
use crate::renderer::{ScreenMode, FB_H, FB_W};

struct AndroidState {
    game: Game,
    argb_buf: Vec<i32>,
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
        argb_buf: vec![0xFF00_0000u32 as i32; FB_W * FB_H],
    });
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
            state.game.render();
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
        state.game.render();
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeStepAndRender(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    dt: jfloat,
    out_pixels: JIntArray<'_>,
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

    state.game.update(dt, &input_snapshot);
    state.game.render();

    // Android Bitmap.Config.ARGB_8888 expects 0xAARRGGBB ints, matching renderer.fb's 0x00RRGGBB directly.
    for (dst, &src) in state.argb_buf.iter_mut().zip(state.game.renderer.fb.iter()) {
        *dst = (src | 0xFF00_0000) as i32;
    }

    let _ = env.set_int_array_region(&out_pixels, 0, &state.argb_buf);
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
