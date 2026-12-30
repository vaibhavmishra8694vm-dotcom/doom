# Asset & Source Attribution (`ASSETS.md`)

All 3D geometry, procedural textures, environment maps, audio synthesis, and shaders currently in this repository are **100% original procedural code** written specifically for this project.

- **Zero assets** are taken from the original *DOOM* or any proprietary commercial game.
- **Zero unverified third-party downloads** are bundled in this repository.
- When external CC0 `.gltf`/`.glb` models or PBR texture sets are added in later steps, each file's author, URL, and license will be recorded here.

## Modular 3D Buildings & Street Props (Rainy Night Step 1)

| Asset / Component | Location | Source | License | Status |
| --- | --- | --- | --- | --- |
| Modular building facades (plinth, corner pilasters, roof cornice, belt courses, RunePillar fluted sigils) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_building_face`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Recessed multi-pane framed windows (mullions, jambs, sills, lintels, warm emissive & dark glass) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_window`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Ground-floor recessed doors (frame, transom, awning, brass handle, step) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_building_face`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Facade-hugging street props (benches, utility boxes, bollards) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_bench`, `emit_utility_box`, `emit_bollard`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Parapet roof rims & rooftop silhouettes (HVAC unit, chimney stack, beacon antenna) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_roof_details`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Raised stone sidewalk curbs | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_chunk_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Stepped steel sliding-door frame & warning beacon | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_door_frame`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Vintage street lamp (pedestal, fluted pole, lantern cap, warm HDR bulb) | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_street_lamp`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| 8-sided ribbed hazard barrel | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_barrel`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Tapered multi-tier evergreen pine tree | [`src/gpu/buildings.rs`](src/gpu/buildings.rs) (`emit_pine_tree`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Gothic obsidian portal archway & shrine pedestal/crystal | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_dynamic_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |
| Pickup meshes (medkit with 3D cross, ribbed ammo crate, octahedron armor shard & Hell Core, cylindrical plasma cell) | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_dynamic_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | Step 1 procedural |

## Temporary Placeholders (To Be Replaced Later)

| Asset / Component | Location | Source | License | Status |
| --- | --- | --- | --- | --- |
| Enemy silhouettes (`Imp`, `Stalker`, `Brute`, `Boss`) — multi-tier hexagonal prisms with glowing visor band | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_dynamic_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | **Temporary placeholder** (rigged glTF pending) |
| Corpse mound — low hexagonal prism | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_dynamic_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | **Temporary placeholder** (rigged glTF pending) |
| Projectiles (`Plasma`, `Rocket`, `Fireball`, `BruteBolt`) — glowing octahedrons | [`src/gpu/mesh.rs`](src/gpu/mesh.rs) (`build_dynamic_mesh`) | Original procedural Rust geometry | MIT / CC0-1.0 compatible | **Temporary placeholder** (VFX / mesh pending) |

## Procedural Rendering Data (Earlier Phases)

| Asset / Component | Location | Source | License | Status |
| --- | --- | --- | --- | --- |
| Per-biome HDR IBL cubemaps (irradiance, 5-mip prefiltered specular) & BRDF LUT | [`src/gpu/ibl.rs`](src/gpu/ibl.rs) | Original procedural Rust generator | MIT / CC0-1.0 compatible | Active (HDR stage) |
| Legacy CPU raycaster textures (64×64 procedural) | [`src/textures.rs`](src/textures.rs) | Original procedural Rust generator | MIT / CC0-1.0 compatible | Legacy (`cpu-renderer` feature) |
| Procedural sound effects & synth events | [`src/audio.rs`](src/audio.rs) / Android synth | Original procedural synthesis | MIT / CC0-1.0 compatible | Active |
| HDR skybox, PBR base shading, bloom & ACES tone-mapping shaders | [`src/gpu/shader.wgsl`](src/gpu/shader.wgsl), [`src/gpu/post.wgsl`](src/gpu/post.wgsl) | Original WGSL shaders | MIT / CC0-1.0 compatible | Active |
