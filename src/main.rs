//! Native desktop launcher (minifb) + headless `--snapshot <dir>` renderer.

use std::time::{Duration, Instant};

use doom::{Game, InputState, FB_H, FB_W};
use minifb::{Key, KeyRepeat, MouseMode, Window, WindowOptions};

fn run_snapshots(out_dir: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let mut game = Game::new(0xD00D_2026);
    // 1. Title screen overlooking the spawn valley
    game.time = 1.2;
    game.render();
    game.save_ppm(&format!("{}/01_title.ppm", out_dir))?;

    // 2. Active gameplay right after starting
    let mut input = InputState::default();
    input.confirm_pressed = true;
    game.update(0.016, &input);
    game.render();
    game.save_ppm(&format!("{}/02_gameplay.ppm", out_dir))?;

    // 3. Advance down the road toward the archway & fire shotgun for muzzle flash!
    input.clear_edges();
    input.forward = true;
    for _ in 0..38 {
        game.update(0.016, &input);
    }
    input.fire = true;
    game.update(0.016, &input);
    game.render();
    game.save_ppm(&format!("{}/03_combat.ppm", out_dir))?;

    // 4. Open-world tactical map view
    input.clear_edges();
    input.fire = false;
    input.forward = false;
    input.map_pressed = true;
    game.update(0.016, &input);
    game.render();
    game.save_ppm(&format!("{}/04_worldmap.ppm", out_dir))?;

    println!("Saved 4 rendered frames to {}/", out_dir);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "--snapshot" {
        if let Err(e) = run_snapshots(&args[2]) {
            eprintln!("Snapshot error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let mut window = Window::new(
        "DOOM - Open World (Rust)",
        FB_W * 2,
        FB_H * 2,
        WindowOptions {
            resize: true,
            ..WindowOptions::default()
        },
    )
    .expect("Failed to open game window (use --snapshot <dir> for headless rendering)");

    window.set_target_fps(60);

    let mut game = Game::new(0xD00D_2026);
    let mut last_frame = Instant::now();
    let mut last_mouse_x: Option<f32> = None;
    let mut last_mouse_y: Option<f32> = None;

    while window.is_open() {
        let now = Instant::now();
        let dt = now.duration_since(last_frame).min(Duration::from_millis(50)).as_secs_f32();
        last_frame = now;

        let mut input = InputState::default();
        input.forward = window.is_key_down(Key::W) || window.is_key_down(Key::Up);
        input.backward = window.is_key_down(Key::S) || window.is_key_down(Key::Down);
        input.strafe_left = window.is_key_down(Key::A);
        input.strafe_right = window.is_key_down(Key::D);
        input.turn_left = window.is_key_down(Key::Left) || window.is_key_down(Key::Q);
        input.turn_right = window.is_key_down(Key::Right) || window.is_key_down(Key::E);
        input.sprint = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);
        input.jump = window.is_key_down(Key::Space);
        input.fire = window.is_key_down(Key::F)
            || window.is_key_down(Key::LeftCtrl)
            || window.get_mouse_down(minifb::MouseButton::Left);

        if window.is_key_pressed(Key::Enter, KeyRepeat::No) {
            input.confirm_pressed = true;
        }
        if window.is_key_pressed(Key::R, KeyRepeat::No) {
            input.restart_pressed = true;
        }
        if window.is_key_pressed(Key::Escape, KeyRepeat::No)
            || window.is_key_pressed(Key::P, KeyRepeat::No)
        {
            input.pause_pressed = true;
        }
        if window.is_key_pressed(Key::M, KeyRepeat::No)
            || window.is_key_pressed(Key::Tab, KeyRepeat::No)
        {
            input.map_pressed = true;
        }
        if window.is_key_pressed(Key::C, KeyRepeat::No) {
            input.dash_pressed = true;
        }
        if window.is_key_pressed(Key::Key1, KeyRepeat::No) {
            input.weapon_slot = 1;
        } else if window.is_key_pressed(Key::Key2, KeyRepeat::No) {
            input.weapon_slot = 2;
        } else if window.is_key_pressed(Key::Key3, KeyRepeat::No) {
            input.weapon_slot = 3;
        } else if window.is_key_pressed(Key::Key4, KeyRepeat::No) {
            input.weapon_slot = 4;
        }

        if let Some((mx, my)) = window.get_mouse_pos(MouseMode::Clamp) {
            if let (Some(lx), Some(ly)) = (last_mouse_x, last_mouse_y) {
                if window.get_mouse_down(minifb::MouseButton::Right) || window.is_active() {
                    let dx = mx - lx;
                    let dy = my - ly;
                    if dx.abs() < 120.0 && dy.abs() < 120.0 {
                        input.mouse_dx = dx * 1.4;
                        input.mouse_dy = dy * 0.5;
                    }
                }
            }
            last_mouse_x = Some(mx);
            last_mouse_y = Some(my);
        }

        game.update(dt, &input);
        game.render();

        window
            .update_with_buffer(&game.renderer.fb, FB_W, FB_H)
            .expect("Failed to update window framebuffer");
    }
}
