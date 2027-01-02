//! Desktop launcher for the Phase 1 `wgpu` 3D renderer (`doom-3d`).
//!
//! Run with:
//! `cargo run --bin doom-3d --no-default-features --features gpu-desktop`

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use doom::gpu::GpuRenderer;
use doom::{Game, InputState};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct App {
    game: Game,
    window: Option<Arc<Window>>,
    gpu: Option<GpuRenderer>,
    keys: HashSet<KeyCode>,
    mouse_fire: bool,
    pending_dx: f32,
    pending_dy: f32,
    last_frame: Instant,
}

impl App {
    fn new() -> Self {
        Self {
            game: Game::new(0xD00D_2026),
            window: None,
            gpu: None,
            keys: HashSet::new(),
            mouse_fire: false,
            pending_dx: 0.0,
            pending_dy: 0.0,
            last_frame: Instant::now(),
        }
    }

    fn build_input(&mut self) -> InputState {
        let mut i = InputState::default();
        i.forward = self.keys.contains(&KeyCode::KeyW) || self.keys.contains(&KeyCode::ArrowUp);
        i.backward = self.keys.contains(&KeyCode::KeyS) || self.keys.contains(&KeyCode::ArrowDown);
        i.strafe_left = self.keys.contains(&KeyCode::KeyA);
        i.strafe_right = self.keys.contains(&KeyCode::KeyD);
        i.turn_left = self.keys.contains(&KeyCode::ArrowLeft) || self.keys.contains(&KeyCode::KeyQ);
        i.turn_right = self.keys.contains(&KeyCode::ArrowRight) || self.keys.contains(&KeyCode::KeyE);
        i.sprint = self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
        i.jump = self.keys.contains(&KeyCode::Space);
        i.fire = self.mouse_fire || self.keys.contains(&KeyCode::KeyF) || self.keys.contains(&KeyCode::ControlLeft);
        i.mouse_dx = self.pending_dx;
        i.mouse_dy = self.pending_dy;
        self.pending_dx = 0.0;
        self.pending_dy = 0.0;
        i
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("DOOM 3D (wgpu Phase 1)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create winit window"),
        );
        let size = window.inner_size();
        let gpu = GpuRenderer::new_with_surface(window.clone(), size.width, size.height)
            .expect("Failed to initialize wgpu renderer");
        println!("[doom-3d] Running on wgpu backend: {}", gpu.backend_name());
        self.window = Some(window);
        self.gpu = Some(gpu);
        self.last_frame = Instant::now();
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.pending_dx += dx as f32 * 1.4;
            self.pending_dy += dy as f32 * 0.4;
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.mouse_fire = state == ElementState::Pressed;
                if self.mouse_fire && self.game.screen_mode == doom::ScreenMode::Title {
                    self.game.start_new_run();
                    if let Some(gpu) = &mut self.gpu {
                        gpu.clear_chunk_cache();
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent {
                    physical_key: PhysicalKey::Code(code),
                    state,
                    repeat,
                    ..
                },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                if pressed {
                    self.keys.insert(code);
                } else {
                    self.keys.remove(&code);
                }
                if pressed && !repeat {
                    let mut edge = InputState::default();
                    match code {
                        KeyCode::Enter => edge.confirm_pressed = true,
                        KeyCode::KeyR => edge.restart_pressed = true,
                        KeyCode::Escape | KeyCode::KeyP => edge.pause_pressed = true,
                        KeyCode::KeyM | KeyCode::Tab => edge.map_pressed = true,
                        KeyCode::KeyC => edge.dash_pressed = true,
                        KeyCode::Digit1 => edge.weapon_slot = 1,
                        KeyCode::Digit2 => edge.weapon_slot = 2,
                        KeyCode::Digit3 => edge.weapon_slot = 3,
                        KeyCode::Digit4 => edge.weapon_slot = 4,
                        KeyCode::F2 => {
                            if let Some(gpu) = &mut self.gpu {
                                let next = gpu.quality().next();
                                gpu.set_quality(next);
                                println!(
                                    "[doom-3d] Quality: {} | HDR: {}",
                                    next.short_name(),
                                    gpu.hdr_status_name()
                                );
                            }
                        }
                        _ => {}
                    }
                    self.game.update(0.001, &edge);
                    if code == KeyCode::KeyR || (code == KeyCode::Enter && self.game.screen_mode == doom::ScreenMode::Playing) {
                        if let Some(gpu) = &mut self.gpu {
                            gpu.clear_chunk_cache();
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now
                    .duration_since(self.last_frame)
                    .min(Duration::from_millis(50))
                    .as_secs_f32();
                self.last_frame = now;

                let input = self.build_input();
                self.game.update(dt, &input);
                if let Some(gpu) = &mut self.gpu {
                    if let Err(err) = gpu.render_frame(&self.game) {
                        eprintln!("[doom-3d] Fatal render error (stopping loop): {err}");
                        self.gpu = None;
                        event_loop.exit();
                        return;
                    }
                    if cfg!(debug_assertions) {
                        if let Some(w) = &self.window {
                            let fps = (1.0 / dt.max(0.0001)).round() as u32;
                            w.set_title(&format!(
                                "DOOM 3D | {} HDR:{} Q:{} | {} FPS",
                                gpu.backend_name(),
                                gpu.hdr_status_name(),
                                gpu.quality().short_name(),
                                fps
                            ));
                        }
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("Event loop error");
}
