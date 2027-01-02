//! JNI bridge for Android (`com.example.doom.NativeBridge`), gated behind the `android` feature.
//! Drives the `wgpu` 3D renderer directly onto Android's `ANativeWindow` surface
//! (Vulkan primary, GLES3 fallback) with panic-safe JNI guards and logcat reporting.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe, PanicHookInfo};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once};

use jni::objects::{JByteArray, JClass, JObject, JString};
use jni::sys::{jboolean, jfloat, jfloatArray, jint, jlong};
use jni::JNIEnv;
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
};

use crate::game::{Game, InputState};
use crate::gpu::pbr::{MaterialView, RawTextureSource};
use crate::gpu::shadows::ShadowMode;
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

const RENDER_ERROR_SENTINEL: jint = -1;

static PANIC_HOOK_ONCE: Once = Once::new();
static FIRST_PANIC_LATCHED: AtomicBool = AtomicBool::new(false);
static RENDER_POISONED: AtomicBool = AtomicBool::new(false);
static LAST_RUST_PANIC: Mutex<Option<String>> = Mutex::new(None);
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

#[cfg(target_os = "android")]
extern "C" {
    fn __android_log_write(
        prio: i32,
        tag: *const std::ffi::c_char,
        text: *const std::ffi::c_char,
    ) -> i32;
}

/// Log a message to Android logcat (`ANDROID_LOG_ERROR = 6`) without panicking.
fn log_error(message: &str) {
    #[cfg(target_os = "android")]
    {
        use std::ffi::CString;
        const ANDROID_LOG_ERROR: i32 = 6;
        let tag = b"DOOM-RUST\0";
        let sanitized = message.replace('\0', " ");
        if let Ok(cmsg) = CString::new(sanitized) {
            unsafe {
                __android_log_write(
                    ANDROID_LOG_ERROR,
                    tag.as_ptr().cast(),
                    cmsg.as_ptr(),
                );
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[DOOM-RUST] {message}");
    }
}

fn format_panic_info(info: &PanicHookInfo<'_>) -> String {
    let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = info.payload().downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    };
    let location = info
        .location()
        .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
        .unwrap_or_else(|| "unknown location".to_string());
    format!("Rust panic at {location}: {payload}")
}

fn record_rust_panic(msg: String) {
    // Always log to logcat, but keep ONLY the FIRST panic so secondary errors
    // (like "Surface image is already acquired") never overwrite the root cause.
    if !FIRST_PANIC_LATCHED.swap(true, Ordering::AcqRel) {
        log_error(&format!("FIRST PANIC: {msg}"));
        let mut slot = LAST_RUST_PANIC.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(msg);
        }
    } else {
        log_error(&format!("SECONDARY PANIC (ignored for dialog): {msg}"));
    }
}

fn install_panic_hook() {
    PANIC_HOOK_ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            record_rust_panic(format_panic_info(info));
        }));
    });
}

fn take_last_panic_string() -> String {
    let mut slot = LAST_RUST_PANIC.lock().unwrap_or_else(|e| e.into_inner());
    slot.take().unwrap_or_default()
}

fn reset_panic_latch_for_tests_or_init() {
    RENDER_POISONED.store(false, Ordering::Release);
    FIRST_PANIC_LATCHED.store(false, Ordering::Release);
    let mut slot = LAST_RUST_PANIC.lock().unwrap_or_else(|e| e.into_inner());
    *slot = None;
}

/// Latch the first error, poison rendering so future frames stop immediately, and safely detach
/// the old renderer/surface (dropping `gpu` before `window`).
fn poison_renderer_with_error(state: &mut AndroidState, err: String) {
    let full = if let Some(gpu) = state.gpu.as_ref() {
        let gpu_first = gpu.first_gpu_error();
        let ctx = gpu.debug_context();
        match gpu_first {
            Some(first) if first != err => format!("{first}\nFollow-up: {err}\nState: {ctx}"),
            _ => format!("{err}\nState: {ctx}"),
        }
    } else {
        err
    };
    record_rust_panic(full);
    RENDER_POISONED.store(true, Ordering::Release);
    if let Some(gpu) = &mut state.gpu {
        gpu.detach_surface();
    }
    state.gpu = None;
    state.window = None;
}

/// Prevent any Rust panic from unwinding across the JNI boundary.
fn jni_guard<T, F>(fn_name: &str, default: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    install_panic_hook();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(payload) => {
            let detail = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic".to_string()
            };
            if !FIRST_PANIC_LATCHED.load(Ordering::Acquire) {
                record_rust_panic(format!("Rust panic caught in {fn_name}: {detail}"));
            } else {
                log_error(&format!("Caught unwinding panic at JNI boundary in {fn_name}"));
            }
            default
        }
    }
}

fn make_jstring<'a>(env: JNIEnv<'a>, text: &str) -> JString<'a> {
    env.new_string(text).unwrap_or_default()
}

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
    jni_guard("nativeInit", (), || {
        reset_panic_latch_for_tests_or_init();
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
    let status = jni_guard("nativeAttachSurface", "ERR:Rust panic in nativeAttachSurface".to_string(), || {
        attach_surface_impl(&env, &surface, width.max(1) as u32, height.max(1) as u32)
    });
    make_jstring(env, &status)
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
    jni_guard("nativeResizeSurface", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.resize(width.max(1) as u32, height.max(1) as u32);
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeDetachSurface(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_guard("nativeDetachSurface", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.detach_surface();
            }
            state.window = None;
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeWidth(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeWidth", FB_W as jint, || FB_W as jint)
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeHeight(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeHeight", FB_H as jint, || FB_H as jint)
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetKeys(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mask: jint,
) {
    jni_guard("nativeSetKeys", (), || {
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
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeTriggerAction(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    action: jint,
) {
    jni_guard("nativeTriggerAction", (), || {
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
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeAddLook(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    dx: jfloat,
    dy: jfloat,
) {
    jni_guard("nativeAddLook", (), || {
        let mut i = lock_input();
        i.mouse_dx += dx;
        i.mouse_dy += dy;
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativePauseIfPlaying(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_guard("nativePauseIfPlaying", (), || {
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
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeRestart(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_guard("nativeRestart", (), || {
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
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeStepAndRenderGpu(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    dt: jfloat,
) -> jint {
    if RENDER_POISONED.load(Ordering::Acquire) {
        return RENDER_ERROR_SENTINEL;
    }
    let res = jni_guard("nativeStepAndRenderGpu", RENDER_ERROR_SENTINEL, || {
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
        let render_err = if let Some(gpu) = &mut state.gpu {
            match gpu.render_frame(&state.game) {
                Ok(()) => gpu.first_gpu_error(),
                Err(e) => Some(e),
            }
        } else {
            None
        };
        if let Some(err) = render_err {
            poison_renderer_with_error(state, err);
            return RENDER_ERROR_SENTINEL;
        }
        state.game.screen_mode as jint
    });
    if res == RENDER_ERROR_SENTINEL {
        RENDER_POISONED.store(true, Ordering::Release);
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if state.gpu.is_some() {
                poison_renderer_with_error(state, "Render panic caught at JNI boundary".to_string());
            }
        }
    }
    res
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativePopSound(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativePopSound", 0, || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            state.game.audio.pop() as jint
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetMode(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetMode", ScreenMode::Title as jint, || {
        let state_opt = lock_state();
        if let Some(state) = state_opt.as_ref() {
            state.game.screen_mode as jint
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetQuality(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    level: jint,
) {
    if RENDER_POISONED.load(Ordering::Acquire) {
        return;
    }
    jni_guard("nativeSetQuality", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            let gpu_err = if let Some(gpu) = &mut state.gpu {
                gpu.set_quality(crate::gpu::QualityPreset::from_u8(level.clamp(0, 2) as u8));
                gpu.first_gpu_error()
            } else {
                None
            };
            if let Some(err) = gpu_err {
                poison_renderer_with_error(state, err);
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetQuality(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetQuality", 1, || {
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
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeParseQuality<'a>(
    mut env: JNIEnv<'a>,
    _class: JClass<'a>,
    raw: JString<'a>,
) -> jint {
    jni_guard("nativeParseQuality", crate::gpu::QualityPreset::DEFAULT as jint, || {
        let text: String = env
            .get_string(&raw)
            .map(|s| s.into())
            .unwrap_or_default();
        crate::gpu::QualityPreset::parse_saved(&text) as jint
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetDrawCalls(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetDrawCalls", 0, || {
        let state_opt = lock_state();
        state_opt
            .as_ref()
            .and_then(|s| s.gpu.as_ref())
            .map(|g| g.last_draw_calls() as jint)
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetTriangles(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetTriangles", 0, || {
        let state_opt = lock_state();
        state_opt
            .as_ref()
            .and_then(|s| s.gpu.as_ref())
            .map(|g| g.last_triangles() as jint)
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetWaypoint(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    wx: jfloat,
    wy: jfloat,
) {
    jni_guard("nativeSetWaypoint", (), || {
        if let Some(s) = lock_state().as_mut() {
            s.game.set_waypoint(wx, wy);
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeClearWaypoint(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_guard("nativeClearWaypoint", (), || {
        if let Some(s) = lock_state().as_mut() {
            s.game.clear_waypoint();
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetMapStaticData(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jfloatArray {
    let mut data: Vec<f32> = Vec::new();
    jni_guard("nativeGetMapStaticData", (), || {
        if let Some(s) = lock_state().as_ref() {
            let roads = &s.game.world.roads;
            data.push(roads.edges.len() as f32);
            for e in &roads.edges {
                if let (Some(a), Some(b)) = (roads.node(e.from), roads.node(e.to)) {
                    data.push(a.x);
                    data.push(a.y);
                    data.push(b.x);
                    data.push(b.y);
                    data.push(e.width);
                }
            }
            let bldg_count_idx = data.len();
            data.push(0.0);
            let mut bldgs = 0u32;
            let cs = crate::world::CHUNK_SIZE;
            for (&(cx, cy), chunk) in &s.game.world.chunks {
                for ly in 0..cs {
                    for lx in 0..cs {
                        let t = chunk.get(lx as usize, ly as usize);
                        if matches!(t.kind, crate::world::TileKind::Wall { .. }) {
                            data.push((cx * cs + lx) as f32);
                            data.push((cy * cs + ly) as f32);
                            bldgs += 1;
                        }
                    }
                }
            }
            data[bldg_count_idx] = bldgs as f32;
        }
    });
    match env.new_float_array(data.len() as i32) {
        Ok(arr) => {
            if !data.is_empty() {
                let _ = env.set_float_array_region(&arr, 0, &data);
            }
            arr.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetMapDynamicData(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jfloatArray {
    let mut data: Vec<f32> = Vec::with_capacity(24);
    jni_guard("nativeGetMapDynamicData", (), || {
        if let Some(s) = lock_state().as_ref() {
            data.push(s.game.player.x);
            data.push(s.game.player.y);
            data.push(s.game.player.angle);
            if let Some([wx, wy]) = s.game.gps.waypoint {
                data.push(1.0);
                data.push(wx);
                data.push(wy);
            } else {
                data.push(0.0);
                data.push(0.0);
                data.push(0.0);
            }
            data.push(s.game.gps.route.len() as f32);
            for pt in &s.game.gps.route {
                data.push(pt[0]);
                data.push(pt[1]);
            }
        }
    });
    match env.new_float_array(data.len() as i32) {
        Ok(arr) => {
            if !data.is_empty() {
                let _ = env.set_float_array_region(&arr, 0, &data);
            }
            arr.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeUsesAstc(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jboolean {
    jni_guard("nativeUsesAstc", 0, || {
        let state_opt = lock_state();
        let ok = state_opt
            .as_ref()
            .and_then(|s| s.gpu.as_ref())
            .map(|g| g.using_astc())
            .unwrap_or(false);
        u8::from(ok)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeUploadPbrAstc<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
    mat: jint,
    slot: jint,
    data: JByteArray<'a>,
) {
    jni_guard("nativeUploadPbrAstc", (), || {
        let bytes = match env.convert_byte_array(&data) {
            Ok(b) => b,
            Err(e) => {
                log_error(&format!("nativeUploadPbrAstc convert_byte_array failed for mat={mat} slot={slot}: {e}"));
                return;
            }
        };
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_pbr_source(
                    mat.max(0) as usize,
                    slot.max(0) as usize,
                    RawTextureSource::AstcPbmip(bytes),
                );
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeUploadPbrRgba<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
    mat: jint,
    slot: jint,
    width: jint,
    height: jint,
    data: JByteArray<'a>,
) {
    jni_guard("nativeUploadPbrRgba", (), || {
        let pixels = match env.convert_byte_array(&data) {
            Ok(b) => b,
            Err(e) => {
                log_error(&format!("nativeUploadPbrRgba convert_byte_array failed for mat={mat} slot={slot}: {e}"));
                return;
            }
        };
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_pbr_source(
                    mat.max(0) as usize,
                    slot.max(0) as usize,
                    RawTextureSource::Rgba8 {
                        width: width.max(0) as u32,
                        height: height.max(0) as u32,
                        pixels,
                    },
                );
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeMarkPbrMissing(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mat: jint,
    slot: jint,
) {
    jni_guard("nativeMarkPbrMissing", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_pbr_source(mat.max(0) as usize, slot.max(0) as usize, RawTextureSource::Missing);
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeFinalizePbrTextures(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_guard("nativeFinalizePbrTextures", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.rebuild_pbr_textures();
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetMaterialView(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mode: jint,
) {
    jni_guard("nativeSetMaterialView", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_material_view(MaterialView::from_u8(mode.clamp(0, 4) as u8));
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetMaterialView(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetMaterialView", 0, || {
        let state_opt = lock_state();
        state_opt
            .as_ref()
            .and_then(|s| s.gpu.as_ref())
            .map(|g| g.material_view() as jint)
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetShadowMode(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mode: jint,
) {
    jni_guard("nativeSetShadowMode", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_shadow_mode(ShadowMode::from_u8(mode.clamp(0, 2) as u8));
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetShadowMode(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    jni_guard("nativeGetShadowMode", 0, || {
        let state_opt = lock_state();
        state_opt
            .as_ref()
            .and_then(|s| s.gpu.as_ref())
            .map(|g| g.shadow_mode() as jint)
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeUploadCharacter<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
    glb_data: JByteArray<'a>,
    tex_data: JByteArray<'a>,
) -> JString<'a> {
    let status = jni_guard("nativeUploadCharacter", "ERR:PANIC".to_string(), || {
        let glb = match env.convert_byte_array(&glb_data) {
            Ok(b) => b,
            Err(e) => {
                let msg = format!("GLB byte conversion failed: {e}");
                log_error(&msg);
                return format!("ERR:{msg}");
            }
        };
        let tex = env.convert_byte_array(&tex_data).ok().filter(|b| !b.is_empty());
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                return match gpu.load_character_bytes(&glb, tex.as_deref()) {
                    Ok(()) => "OK".to_string(),
                    Err(e) => {
                        log_error(&format!("Character GLB load failed: {e}"));
                        format!("ERR:{e}")
                    }
                };
            }
        }
        "ERR:NO-GPU".to_string()
    });
    make_jstring(env, &status)
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetCharacterPlaceholder<'a>(
    mut env: JNIEnv<'a>,
    _class: JClass<'a>,
    reason: JString<'a>,
) {
    jni_guard("nativeSetCharacterPlaceholder", (), || {
        let msg: String = env
            .get_string(&reason)
            .map(|s| s.into())
            .unwrap_or_else(|_| "unknown load error".to_string());
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            if let Some(gpu) = &mut state.gpu {
                gpu.set_character_placeholder(&msg);
            }
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetCameraConfig(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    distance: jfloat,
    height: jfloat,
    sensitivity: jfloat,
) {
    jni_guard("nativeSetCameraConfig", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            let cfg = crate::camera::CameraConfig {
                distance,
                height,
                shoulder_offset: state.game.camera_config.shoulder_offset,
                sensitivity,
            };
            state.game.set_camera_config(cfg);
            state.game.sync_camera(0.016);
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeSetCameraMode(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    mode: jint,
) {
    jni_guard("nativeSetCameraMode", (), || {
        let mut state_opt = lock_state();
        if let Some(state) = state_opt.as_mut() {
            let m = crate::camera::CameraMode::from_u8(mode.clamp(0, 1) as u8);
            state.game.camera_state.set_mode(m);
            state.game.sync_camera(0.016);
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeParseCameraMode<'a>(
    mut env: JNIEnv<'a>,
    _class: JClass<'a>,
    raw: JString<'a>,
) -> jint {
    jni_guard("nativeParseCameraMode", crate::camera::CameraMode::ThirdPerson as jint, || {
        let text: String = env
            .get_string(&raw)
            .map(|s| s.into())
            .unwrap_or_default();
        crate::camera::CameraMode::parse_saved(&text) as jint
    })
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeTakeLastPanic<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
) -> JString<'a> {
    let text = jni_guard("nativeTakeLastPanic", String::new(), take_last_panic_string);
    make_jstring(env, &text)
}

#[no_mangle]
pub extern "system" fn Java_com_example_doom_NativeBridge_nativeGetHudStats<'a>(
    env: JNIEnv<'a>,
    _class: JClass<'a>,
) -> JString<'a> {
    let text = jni_guard("nativeGetHudStats", "ERR:HUD".to_string(), || {
        let state_opt = lock_state();
        if let Some(state) = state_opt.as_ref() {
            let p = &state.game.player;
            let biome = state.game.world.biome_at(p.x, p.y).name();
            let (backend, hdr, q, pbr, mv, sh, ch) = state
                .gpu
                .as_ref()
                .map(|g| {
                    (
                        g.backend_name(),
                        g.hdr_status_name(),
                        g.quality().short_name(),
                        g.pbr_status_name(),
                        g.material_view().short_name(),
                        g.shadow_status_name(),
                        g.character_status_name(),
                    )
                })
                .unwrap_or(("NO-GPU", "OFF", "MED", "CHK", "FIN", "ERR", "PH"));
            format!(
                "{} {} Q:{} {} M:{} S:{} C:{} | {} | HP:{} AR:{} AM:{} | K:{} PRT:{}",
                backend,
                hdr,
                q,
                pbr,
                mv,
                sh,
                ch,
                biome,
                p.hp.ceil() as i32,
                p.armor.ceil() as i32,
                p.ammo[p.weapon.index()],
                p.kills,
                p.portals_sealed
            )
        } else {
            "INIT...".to_string()
        }
    });
    make_jstring(env, &text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jni_guard_catches_and_preserves_first_panic_only() {
        reset_panic_latch_for_tests_or_init();
        let res1 = jni_guard("testFn1", -42, || -> i32 {
            panic!("first root cause panic");
        });
        assert_eq!(res1, -42);

        // Secondary panic must NOT overwrite the first panic
        let res2 = jni_guard("testFn2", -99, || -> i32 {
            panic!("Surface image is already acquired");
        });
        assert_eq!(res2, -99);

        let captured = take_last_panic_string();
        assert!(captured.contains("first root cause panic"), "got: {captured}");
        assert!(captured.contains("android.rs"), "expected file location, got: {captured}");
        assert!(
            !captured.contains("already acquired"),
            "secondary panic overwrote first panic: {captured}"
        );

        // Even after draining the dialog, another secondary panic must NOT re-latch
        let _ = jni_guard("testFn3", 0, || -> i32 {
            panic!("late secondary panic");
        });
        assert!(take_last_panic_string().is_empty());
    }
}
