# DOOM — Open World (Rust)

A procedural **3D open-world FPS** built in **pure Rust**, featuring an endless chunk-streamed world with 5 distinct biomes, textured software raycasting with variable-height walls, per-pixel depth occlusion, dynamic point lighting, AI demon combat, explosive barrels, demon portals, bosses, a tactical radar minimap, and a full-screen open-world map.

The **exact same Rust engine** compiles to:
- **Native Desktop** (via `minifb`, works on Linux, Windows, macOS)
- **WebAssembly** (`wasm32-unknown-unknown`, zero-dependency C-ABI loaded by `web/index.html`)

## Screenshots

| Title Screen | Open-World Gameplay |
| --- | --- |
| ![Title](docs/01_title.png) | ![Gameplay](docs/02_gameplay.png) |
| **Combat & Dynamic Lighting** | **Tactical World Map** |
| ![Combat](docs/03_combat.png) | ![World Map](docs/04_worldmap.png) |

## Features

- **Endless Procedural Open World (`src/world.rs`)**: Seamless `16×16` chunk streaming around the player with deterministic seed generation and road networks connecting POIs.
- **5 Biomes**: *Ashlands*, *Crimson Ruins*, *Iron Wastes*, *Blighted Forest*, and *Obsidian Citadel*.
- **Points of Interest**: Demon Portals (spawners you can destroy/seal), Obsidian Citadels (guarded by the *Citadel Warden* boss), Supply Bunkers (with sliding steel doors), Health Shrines, and Ruined Watchtowers.
- **Custom Pure-Rust 3D Renderer (`src/renderer.rs`)**:
  - `480×270` 16:9 software framebuffer with procedural `64×64` textures (`src/textures.rs`).
  - Dynamic time-of-day skybox, blood moon/sun, parallax mountain/citadel silhouettes.
  - Perspective textured floor casting with animated lava channels.
  - Variable-height walls & low cover barricades with a per-pixel depth buffer so enemies and spires occlude accurately.
  - Dynamic point lights from torches, lava, portals, shrines, muzzle flashes, and projectiles.
- **4 Weapons & Combat (`src/game.rs`, `src/entities.rs`)**:
  1. **Combat Shotgun** — heavy close-range spread.
  2. **Pulse Rifle** — rapid accurate fire.
  3. **Plasma Cannon** — glowing cyan energy bolts with dynamic lighting.
  4. **Hellfire RPG** — explosive rockets that chain-react barrels & clear packs.
- **Enemy AI**: *Imp* (fireball kiter), *Stalker* (fast melee rusher), *Cyber-Brute* (armored burst shooter), and *Citadel Warden* (boss awakened in citadels or every 3 sealed portals).
- **Progression**: XP & level-ups (boosting max HP, armor, and damage), Hell Core relics, Health Shrines, compass objective pips, radar minimap, and full-screen tactical World Map (`M` / `Tab`).
- **Procedural Audio Queue (`src/audio.rs`)**: Retro Web Audio SFX triggered directly by events emitted from Rust.

## Controls

| Key / Input | Action |
| --- | --- |
| `W` `A` `S` `D` | Move / Strafe |
| Mouse / `Arrow Left` `Right` / `Q` `E` | Aim / Turn |
| Left Click / `F` / `Ctrl` | Fire |
| `1` – `4` | Switch Weapon |
| `Shift` | Sprint |
| `Space` | Jump |
| `C` | Dash (brief invulnerability frames) |
| `M` / `Tab` | Toggle Full-Screen World Map |
| `P` / `Esc` | Pause / Resume |
| `Enter` / `R` | Start / Restart Run |

## Quick Start

### 1. Run Native Desktop (Rust)
```bash
cargo run --release
```

### 2. Run Headless Snapshot Capture (renders 4 PPM frames)
```bash
cargo run --release -- --snapshot snapshots
```

### 3. Build & Play WebAssembly in Browser
```bash
./scripts/build-wasm.sh
python3 -m http.server 8080 -d web
# Open http://localhost:8080
```

### 4. Run Tests
```bash
cargo test
```

## Project Structure

```
src/
├── lib.rs        # Crate root & zero-dependency WASM C-ABI exports
├── main.rs       # Native desktop window (minifb) & --snapshot mode
├── math.rs       # Deterministic SplitMix64 RNG, FBM noise, color helpers
├── textures.rs   # Procedural 64x64 wall/floor textures & 32x32 pixel sprites
├── world.rs      # Chunk-based open-world generator (5 biomes & POIs)
├── entities.rs   # Player, weapons, enemies, props, projectiles, lights
├── renderer.rs   # 3D raycaster, depth buffer, weapons, HUD, minimap, map
├── font.rs       # Crisp 5x7 bitmap font renderer
├── audio.rs      # Platform-agnostic sound event queue
└── game.rs       # State machine, movement, combat, AI, unit tests
web/
└── index.html    # Thin HTML5 Canvas + Web Audio shell for doom.wasm
```

## License

MIT — see [LICENSE](LICENSE).
