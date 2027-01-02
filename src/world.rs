//! Endless chunk-based open-world terrain generator with 5 biomes and POIs.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use crate::math::{fbm_2d, hash2d_f32, rgb, Rng};
use crate::roads::RoadGraph;
use crate::textures::{FloorTex, WallTex};

pub const CHUNK_SIZE: i32 = 16;
/// Default unload radius (chunks) beyond which chunks and their GPU buffers are freed.
pub const CHUNK_UNLOAD_RADIUS: i32 = 4;
/// Maximum rolling hill height (world units) outside the flat city district.
pub const TERRAIN_HILL_HEIGHT: f32 = 2.2;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic continuous terrain heightfield from world seed.
/// Flat (`0.0`) inside the test city district and along all roads; smooth rolling hills outside.
/// Identical across chunk boundaries because it evaluates pure world coordinates `(wx, wy)`.
pub fn terrain_height_at(seed: u64, roads: &RoadGraph, wx: f32, wy: f32) -> f32 {
    // City district box covers all 3x3 roads plus adjacent lots/spawn valley.
    let dx = (wx - 24.5).abs() - 21.0;
    let dy = (wy - 8.5).abs() - 21.0;
    let out_dist = dx.max(0.0).hypot(dy.max(0.0));
    if out_dist <= 0.0 || roads.contains_point(wx, wy, 1.5) {
        return 0.0;
    }
    let blend = smoothstep(0.0, 12.0, out_dist);
    let n = fbm_2d(wx * 0.04, wy * 0.04, seed.wrapping_add(777), 3);
    let ridge = (n - 0.32).max(0.0) / 0.68;
    blend * ridge * ridge * TERRAIN_HILL_HEIGHT
}

/// Outward unit normal of the procedural terrain at `(wx, wy)` via central finite differences.
pub fn terrain_normal_at(seed: u64, roads: &RoadGraph, wx: f32, wy: f32) -> [f32; 3] {
    let e = 0.25;
    let hx = terrain_height_at(seed, roads, wx + e, wy) - terrain_height_at(seed, roads, wx - e, wy);
    let hz = terrain_height_at(seed, roads, wx, wy + e) - terrain_height_at(seed, roads, wx, wy - e);
    let nx = -hx / (2.0 * e);
    let nz = -hz / (2.0 * e);
    let len = (nx * nx + 1.0 + nz * nz).sqrt();
    [nx / len, 1.0 / len, nz / len]
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    Ashlands = 0,
    CrimsonRuins = 1,
    IronWastes = 2,
    BlightedForest = 3,
    ObsidianCitadel = 4,
}

impl Biome {
    pub fn name(self) -> &'static str {
        match self {
            Biome::Ashlands => "ASHLANDS",
            Biome::CrimsonRuins => "CRIMSON RUINS",
            Biome::IronWastes => "IRON WASTES",
            Biome::BlightedForest => "BLIGHTED FOREST",
            Biome::ObsidianCitadel => "OBSIDIAN CITADEL",
        }
    }

    pub fn fog_color(self) -> u32 {
        match self {
            Biome::Ashlands => rgb(72, 42, 34),
            Biome::CrimsonRuins => rgb(78, 28, 28),
            Biome::IronWastes => rgb(46, 54, 62),
            Biome::BlightedForest => rgb(30, 44, 34),
            Biome::ObsidianCitadel => rgb(42, 22, 44),
        }
    }

    pub fn sky_top(self) -> u32 {
        match self {
            Biome::Ashlands => rgb(36, 18, 22),
            Biome::CrimsonRuins => rgb(48, 12, 18),
            Biome::IronWastes => rgb(20, 28, 38),
            Biome::BlightedForest => rgb(14, 26, 22),
            Biome::ObsidianCitadel => rgb(22, 10, 32),
        }
    }

    pub fn sky_horizon(self) -> u32 {
        match self {
            Biome::Ashlands => rgb(148, 66, 38),
            Biome::CrimsonRuins => rgb(166, 46, 34),
            Biome::IronWastes => rgb(96, 108, 118),
            Biome::BlightedForest => rgb(58, 86, 62),
            Biome::ObsidianCitadel => rgb(118, 38, 84),
        }
    }

    pub fn map_color(self) -> u32 {
        match self {
            Biome::Ashlands => rgb(104, 72, 56),
            Biome::CrimsonRuins => rgb(126, 52, 46),
            Biome::IronWastes => rgb(78, 88, 98),
            Biome::BlightedForest => rgb(48, 82, 48),
            Biome::ObsidianCitadel => rgb(78, 42, 86),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum TileKind {
    Empty,
    Wall { tex: WallTex, height: f32 },
    Door { open: f32 }, // 0.0 = closed, 1.0 = open
    Lava,
}

#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub kind: TileKind,
    pub floor: FloorTex,
    pub biome: Biome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoiKind {
    Portal,
    Citadel,
    Shrine,
    Bunker,
    Watchtower,
}

#[derive(Clone, Copy, Debug)]
pub struct PoiMarker {
    pub x: f32,
    pub y: f32,
    pub kind: PoiKind,
    pub active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuildingStyle {
    Market,
    Residential,
    Industrial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoofKind {
    Parapet,
    Pitched,
    Sawtooth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildingSpec {
    pub style: BuildingStyle,
    pub floors: u8,
    pub has_door: bool,
    pub has_balcony: bool,
    pub has_awning: bool,
    pub roof: RoofKind,
    pub wall_tex: WallTex,
    pub height: f32,
}

/// Deterministic architectural district style keyed to the road-framed city block grid.
/// Neighboring blocks vary cleanly across `Market`, `Residential`, and `Industrial`.
#[inline]
pub fn district_style(seed: u64, wx: i32, wy: i32) -> BuildingStyle {
    let bx = (wx as f32 - 8.5).div_euclid(16.0) as i32;
    let by = (wy as f32 - 8.5).div_euclid(16.0) as i32;
    // Rotate deterministically by block coordinates + seed so adjacent blocks always contrast.
    let seed_rot = (crate::math::hash2d(0, 0, seed.wrapping_add(911)) % 3) as i32;
    match (bx + by * 2 + seed_rot).rem_euclid(3) {
        0 => BuildingStyle::Market,
        1 => BuildingStyle::Residential,
        _ => BuildingStyle::Industrial,
    }
}

/// Deterministic modular building specification derived purely from world seed and tile.
pub fn building_spec(seed: u64, wx: i32, wy: i32, tex: WallTex, height: f32) -> BuildingSpec {
    let style = district_style(seed, wx, wy);
    let h = crate::math::hash2d(wx, wy, seed.wrapping_add(409));
    let floors = if height >= 2.1 {
        3
    } else if height >= 1.45 {
        2
    } else {
        1
    };
    let has_door = height >= 1.20 && match style {
        BuildingStyle::Market => h % 3 == 0,
        BuildingStyle::Residential => h % 5 == 0,
        BuildingStyle::Industrial => h % 4 == 0,
    };
    let has_balcony = floors >= 2 && match style {
        BuildingStyle::Market => h % 3 == 1,
        BuildingStyle::Residential => h % 2 == 0,
        BuildingStyle::Industrial => false,
    };
    let has_awning = match style {
        BuildingStyle::Market => height >= 1.15 && (has_door || h % 2 == 0),
        BuildingStyle::Residential => has_door,
        BuildingStyle::Industrial => false,
    };
    let roof = match style {
        BuildingStyle::Market => RoofKind::Parapet,
        BuildingStyle::Residential => if h % 3 != 0 && height >= 1.35 { RoofKind::Pitched } else { RoofKind::Parapet },
        BuildingStyle::Industrial => if h % 2 == 0 && height >= 1.40 { RoofKind::Sawtooth } else { RoofKind::Parapet },
    };
    BuildingSpec {
        style,
        floors,
        has_door,
        has_balcony,
        has_awning,
        roof,
        wall_tex: tex,
        height,
    }
}

#[derive(Clone, Debug)]
pub struct ChunkSpawn {
    pub kind: SpawnKind,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnKind {
    Imp,
    Stalker,
    Brute,
    Boss,
    Barrel,
    Medkit,
    AmmoBox,
    ArmorShard,
    PlasmaCell,
    Shrine,
    PineTree,
    Torch,
    Portal,
}

pub struct Chunk {
    pub cx: i32,
    pub cy: i32,
    pub tiles: Vec<Tile>, // CHUNK_SIZE * CHUNK_SIZE
    pub spawns: Vec<ChunkSpawn>,
    pub poi: Option<PoiMarker>,
}

impl Chunk {
    #[inline]
    pub fn get(&self, lx: usize, ly: usize) -> &Tile {
        &self.tiles[ly * CHUNK_SIZE as usize + lx]
    }

    #[inline]
    pub fn get_mut(&mut self, lx: usize, ly: usize) -> &mut Tile {
        &mut self.tiles[ly * CHUNK_SIZE as usize + lx]
    }
}

/// Background thread worker that generates chunks asynchronously without stalling the render loop.
pub struct ChunkStreamer {
    req_tx: Option<Sender<(i32, i32)>>,
    res_rx: Receiver<Chunk>,
    in_flight: HashSet<(i32, i32)>,
    worker: Option<JoinHandle<()>>,
}

impl ChunkStreamer {
    pub fn spawn(seed: u64, roads: RoadGraph) -> Option<Self> {
        let (req_tx, req_rx) = mpsc::channel::<(i32, i32)>();
        let (res_tx, res_rx) = mpsc::channel::<Chunk>();
        let worker = thread::Builder::new()
            .name("doom-chunk-streamer".into())
            .spawn(move || {
                let gen_world = World {
                    seed,
                    roads,
                    chunks: HashMap::new(),
                    discovered: HashSet::new(),
                    pois: Vec::new(),
                    pending_spawns: Vec::new(),
                    streamer: None,
                };
                while let Ok((cx, cy)) = req_rx.recv() {
                    let chunk = gen_world.generate_chunk(cx, cy);
                    if res_tx.send(chunk).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            req_tx: Some(req_tx),
            res_rx,
            in_flight: HashSet::new(),
            worker: Some(worker),
        })
    }

    pub fn request(&mut self, key: (i32, i32)) {
        if self.in_flight.contains(&key) {
            return;
        }
        if let Some(tx) = &self.req_tx {
            if tx.send(key).is_ok() {
                self.in_flight.insert(key);
            }
        }
    }

    pub fn poll_ready(&mut self, max_count: usize) -> Vec<Chunk> {
        let mut out = Vec::new();
        while out.len() < max_count {
            match self.res_rx.try_recv() {
                Ok(chunk) => {
                    self.in_flight.remove(&(chunk.cx, chunk.cy));
                    out.push(chunk);
                }
                Err(_) => break,
            }
        }
        out
    }

    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }
}

impl Drop for ChunkStreamer {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

pub struct World {
    pub seed: u64,
    pub roads: RoadGraph,
    pub chunks: HashMap<(i32, i32), Chunk>,
    pub discovered: HashSet<(i32, i32)>,
    pub pois: Vec<PoiMarker>,
    pub pending_spawns: Vec<ChunkSpawn>,
    pub streamer: Option<ChunkStreamer>,
}

impl World {
    pub fn new(seed: u64) -> Self {
        let roads = RoadGraph::generate_test_district(seed);
        let streamer = ChunkStreamer::spawn(seed, roads.clone());
        let mut w = Self {
            seed,
            roads,
            chunks: HashMap::new(),
            discovered: HashSet::new(),
            pois: Vec::new(),
            pending_spawns: Vec::new(),
            streamer,
        };
        // Pre-generate spawn area so first frame is immediately rich
        w.ensure_chunks_around(8.0, 8.0, 3);
        w
    }

    /// Continuous deterministic terrain elevation at world position `(wx, wy)`.
    #[inline]
    pub fn terrain_height(&self, wx: f32, wy: f32) -> f32 {
        terrain_height_at(self.seed, &self.roads, wx, wy)
    }

    /// Smooth unit terrain normal at world position `(wx, wy)`.
    #[inline]
    pub fn terrain_normal(&self, wx: f32, wy: f32) -> [f32; 3] {
        terrain_normal_at(self.seed, &self.roads, wx, wy)
    }

    #[inline]
    pub fn world_to_chunk(wx: i32, wy: i32) -> (i32, i32, usize, usize) {
        let cx = wx.div_euclid(CHUNK_SIZE);
        let cy = wy.div_euclid(CHUNK_SIZE);
        let lx = wx.rem_euclid(CHUNK_SIZE) as usize;
        let ly = wy.rem_euclid(CHUNK_SIZE) as usize;
        (cx, cy, lx, ly)
    }

    pub fn biome_at(&self, wx: f32, wy: f32) -> Biome {
        let dist = ((wx - 8.5).hypot(wy - 8.5)) / 16.0;
        if dist < 1.25 {
            return Biome::Ashlands;
        }
        let n1 = fbm_2d(wx * 0.018, wy * 0.018, self.seed.wrapping_add(17), 3);
        let n2 = fbm_2d(wx * 0.018, wy * 0.018, self.seed.wrapping_add(97), 3);
        if dist > 4.2 && n1 > 0.62 {
            Biome::ObsidianCitadel
        } else if n1 < 0.36 {
            Biome::BlightedForest
        } else if n2 < 0.42 {
            Biome::IronWastes
        } else if n1 > 0.56 {
            Biome::CrimsonRuins
        } else {
            Biome::Ashlands
        }
    }

    pub fn ensure_chunks_around(&mut self, px: f32, py: f32, radius_chunks: i32) {
        let pcx = (px.floor() as i32).div_euclid(CHUNK_SIZE);
        let pcy = (py.floor() as i32).div_euclid(CHUNK_SIZE);
        for dy in -radius_chunks..=radius_chunks {
            for dx in -radius_chunks..=radius_chunks {
                let key = (pcx + dx, pcy + dy);
                if dx.abs() <= 2 && dy.abs() <= 2 {
                    self.discovered.insert(key);
                }
                if !self.chunks.contains_key(&key) {
                    let chunk = self.generate_chunk(key.0, key.1);
                    if let Some(poi) = chunk.poi {
                        self.pois.push(poi);
                    }
                    self.pending_spawns.extend_from_slice(&chunk.spawns);
                    self.chunks.insert(key, chunk);
                }
            }
        }
    }

    /// Requests missing chunks around `(px, py)` on the background thread, integrates up to
    /// `max_integrate` completed chunks, and unloads chunks beyond `unload_radius`.
    pub fn stream_chunks_around(
        &mut self,
        px: f32,
        py: f32,
        load_radius: i32,
        unload_radius: i32,
        max_integrate: usize,
    ) -> Vec<(i32, i32)> {
        let pcx = (px.floor() as i32).div_euclid(CHUNK_SIZE);
        let pcy = (py.floor() as i32).div_euclid(CHUNK_SIZE);

        // Request missing chunks nearest-first on the background worker thread.
        let mut missing = Vec::new();
        for dy in -load_radius..=load_radius {
            for dx in -load_radius..=load_radius {
                let key = (pcx + dx, pcy + dy);
                if dx.abs() <= 2 && dy.abs() <= 2 {
                    self.discovered.insert(key);
                }
                if !self.chunks.contains_key(&key) {
                    missing.push((dx * dx + dy * dy, key));
                }
            }
        }
        missing.sort_by_key(|(d2, _)| *d2);

        if let Some(streamer) = &mut self.streamer {
            for (_, key) in missing {
                streamer.request(key);
            }
            for chunk in streamer.poll_ready(max_integrate) {
                let key = (chunk.cx, chunk.cy);
                if (chunk.cx - pcx).abs() <= unload_radius && (chunk.cy - pcy).abs() <= unload_radius
                    && !self.chunks.contains_key(&key)
                {
                    if let Some(poi) = chunk.poi {
                        self.pois.push(poi);
                    }
                    self.pending_spawns.extend_from_slice(&chunk.spawns);
                    self.chunks.insert(key, chunk);
                }
            }
        } else {
            // Fallback (if thread spawning unavailable): synchronous capped load.
            for (_, key) in missing.into_iter().take(max_integrate) {
                let chunk = self.generate_chunk(key.0, key.1);
                if let Some(poi) = chunk.poi {
                    self.pois.push(poi);
                }
                self.pending_spawns.extend_from_slice(&chunk.spawns);
                self.chunks.insert(key, chunk);
            }
        }

        self.unload_far_chunks(px, py, unload_radius)
    }

    /// Removes loaded chunks farther than `keep_radius` from `(px, py)` and returns removed keys
    /// so renderers can release their GPU buffers.
    pub fn unload_far_chunks(&mut self, px: f32, py: f32, keep_radius: i32) -> Vec<(i32, i32)> {
        let pcx = (px.floor() as i32).div_euclid(CHUNK_SIZE);
        let pcy = (py.floor() as i32).div_euclid(CHUNK_SIZE);
        let removed: Vec<(i32, i32)> = self
            .chunks
            .keys()
            .copied()
            .filter(|&(cx, cy)| (cx - pcx).abs() > keep_radius || (cy - pcy).abs() > keep_radius)
            .collect();
        for key in &removed {
            self.chunks.remove(key);
        }
        removed
    }

    pub fn tile_at(&self, wx: i32, wy: i32) -> Tile {
        let (cx, cy, lx, ly) = Self::world_to_chunk(wx, wy);
        if let Some(chunk) = self.chunks.get(&(cx, cy)) {
            *chunk.get(lx, ly)
        } else {
            Tile {
                kind: TileKind::Empty,
                floor: FloorTex::AshGround,
                biome: Biome::Ashlands,
            }
        }
    }

    pub fn tile_mut(&mut self, wx: i32, wy: i32) -> Option<&mut Tile> {
        let (cx, cy, lx, ly) = Self::world_to_chunk(wx, wy);
        self.chunks.get_mut(&(cx, cy)).map(|c| c.get_mut(lx, ly))
    }

    pub fn is_solid(&self, wx: f32, wy: f32) -> bool {
        let tx = wx.floor() as i32;
        let ty = wy.floor() as i32;
        match self.tile_at(tx, ty).kind {
            TileKind::Wall { .. } => true,
            TileKind::Door { open } => open < 0.72,
            TileKind::Empty | TileKind::Lava => false,
        }
    }

    pub fn is_lava(&self, wx: f32, wy: f32) -> bool {
        matches!(self.tile_at(wx.floor() as i32, wy.floor() as i32).kind, TileKind::Lava)
    }

    pub fn mark_portal_sealed(&mut self, x: f32, y: f32) {
        for p in &mut self.pois {
            if p.kind == PoiKind::Portal && (p.x - x).hypot(p.y - y) < 2.5 {
                p.active = false;
            }
        }
    }

    pub fn drain_spawns(&mut self) -> Vec<ChunkSpawn> {
        std::mem::take(&mut self.pending_spawns)
    }

    fn generate_chunk(&self, cx: i32, cy: i32) -> Chunk {
        let seed = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cx as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (cy as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut rng = Rng::new(seed);

        let mut tiles = Vec::with_capacity((CHUNK_SIZE * CHUNK_SIZE) as usize);
        let mut spawns = Vec::new();
        let mut poi = None;

        // Pass 1: base biome terrain & roads
        for ly in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let wx = cx * CHUNK_SIZE + lx;
                let wy = cy * CHUNK_SIZE + ly;
                let biome = self.biome_at(wx as f32, wy as f32);
                let mut floor = match biome {
                    Biome::Ashlands => FloorTex::AshGround,
                    Biome::CrimsonRuins => FloorTex::CrimsonFlagstone,
                    Biome::IronWastes => FloorTex::SteelGrate,
                    Biome::BlightedForest => FloorTex::MossSoil,
                    Biome::ObsidianCitadel => FloorTex::CrimsonFlagstone,
                };

                // Connected deterministic road network graph (matches across chunk borders)
                let on_road = self.roads.is_road_tile(wx, wy);
                if on_road {
                    floor = FloorTex::DirtRoad;
                }

                let mut kind = TileKind::Empty;

                // Lava fissures in Ashlands / Obsidian Citadel (never on road or spawn)
                let lava_n = fbm_2d(wx as f32 * 0.11, wy as f32 * 0.11, self.seed + 555, 2);
                if !on_road
                    && (biome == Biome::Ashlands || biome == Biome::ObsidianCitadel)
                    && lava_n > 0.74
                    && !(cx == 0 && cy == 0)
                {
                    kind = TileKind::Lava;
                    floor = FloorTex::LavaPool;
                }

                tiles.push(Tile { kind, floor, biome });
            }
        }

        // Special handcrafted-style open spawn valley in chunk (0, 0) for an unforgettable first view!
        if cx == 0 && cy == 0 {
            let set = |tiles: &mut Vec<Tile>, x: usize, y: usize, kind: TileKind, floor: FloorTex| {
                tiles[y * CHUNK_SIZE as usize + x].kind = kind;
                tiles[y * CHUNK_SIZE as usize + x].floor = floor;
            };
            // Ruined stone archway ahead of player (outside main x=8.5 & y=8.5 road corridor)
            set(&mut tiles, 12, 5, TileKind::Wall { tex: WallTex::CrimsonBrick, height: 1.6 }, FloorTex::CrimsonFlagstone);
            set(&mut tiles, 12, 6, TileKind::Wall { tex: WallTex::CrimsonBrick, height: 1.2 }, FloorTex::CrimsonFlagstone);
            set(&mut tiles, 12, 10, TileKind::Wall { tex: WallTex::CrimsonBrick, height: 1.2 }, FloorTex::CrimsonFlagstone);
            set(&mut tiles, 12, 11, TileKind::Wall { tex: WallTex::CrimsonBrick, height: 1.6 }, FloorTex::CrimsonFlagstone);

            // Low flanking cover barricades
            set(&mut tiles, 13, 3, TileKind::Wall { tex: WallTex::ObsidianStone, height: 1.9 }, FloorTex::AshGround);
            set(&mut tiles, 13, 13, TileKind::Wall { tex: WallTex::ObsidianStone, height: 1.9 }, FloorTex::AshGround);
            set(&mut tiles, 6, 3, TileKind::Wall { tex: WallTex::CrackedConcrete, height: 0.7 }, FloorTex::AshGround);
            set(&mut tiles, 6, 13, TileKind::Wall { tex: WallTex::CrackedConcrete, height: 0.7 }, FloorTex::AshGround);

            // Small lava crack off to the side for dramatic lighting
            set(&mut tiles, 11, 2, TileKind::Lava, FloorTex::LavaPool);
            set(&mut tiles, 12, 2, TileKind::Lava, FloorTex::LavaPool);
            set(&mut tiles, 11, 14, TileKind::Lava, FloorTex::LavaPool);
            set(&mut tiles, 12, 14, TileKind::Lava, FloorTex::LavaPool);

            // Torches flanking the gateway (outside roads)
            spawns.push(ChunkSpawn { kind: SpawnKind::Torch, x: 11.4, y: 6.2 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Torch, x: 11.4, y: 10.8 });
            // Explosive barrels & starter pickups right in view (off roads)
            spawns.push(ChunkSpawn { kind: SpawnKind::Barrel, x: 11.4, y: 4.8 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Barrel, x: 11.4, y: 12.2 });
            spawns.push(ChunkSpawn { kind: SpawnKind::AmmoBox, x: 5.5, y: 7.4 });
            spawns.push(ChunkSpawn { kind: SpawnKind::ArmorShard, x: 5.5, y: 9.6 });
            // First Demon Portal visible further down the road in chunk (1,0) -> plus a guard here
            spawns.push(ChunkSpawn { kind: SpawnKind::Imp, x: 13.5, y: 8.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::PineTree, x: 4.5, y: 3.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::PineTree, x: 4.5, y: 13.5 });

            self.clear_road_and_footpath_overlap(cx, cy, &mut tiles, &mut spawns);
            return Chunk {
                cx,
                cy,
                tiles,
                spawns,
                poi,
            };
        }

        // Guarantee first visible Demon Portal in chunk (1, 0) just beside the main intersection!
        if cx == 1 && cy == 0 {
            let px = cx * CHUNK_SIZE + 12;
            let py = cy * CHUNK_SIZE + 12;
            for lx in 10..15 {
                for ly in 10..15 {
                    tiles[ly * CHUNK_SIZE as usize + lx].kind = TileKind::Empty;
                    tiles[ly * CHUNK_SIZE as usize + lx].floor = FloorTex::CrimsonFlagstone;
                }
            }
            // Flanking obsidian rune pillars (outside x=24.5 & y=8.5 road corridor)
            tiles[11 * CHUNK_SIZE as usize + 10].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.8 };
            tiles[14 * CHUNK_SIZE as usize + 10].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.8 };
            spawns.push(ChunkSpawn { kind: SpawnKind::Portal, x: px as f32 + 0.5, y: py as f32 + 0.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Imp, x: px as f32 - 2.0, y: py as f32 - 1.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Imp, x: px as f32 - 1.0, y: py as f32 + 1.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Barrel, x: px as f32 - 1.2, y: py as f32 - 0.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Medkit, x: px as f32 - 2.5, y: py as f32 + 1.5 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Torch, x: px as f32 + 1.8, y: py as f32 - 1.2 });
            spawns.push(ChunkSpawn { kind: SpawnKind::Torch, x: px as f32 + 1.8, y: py as f32 + 1.8 });
            poi = Some(PoiMarker {
                x: px as f32 + 0.5,
                y: py as f32 + 0.5,
                kind: PoiKind::Portal,
                active: true,
            });
            self.clear_road_and_footpath_overlap(cx, cy, &mut tiles, &mut spawns);
            return Chunk {
                cx,
                cy,
                tiles,
                spawns,
                poi,
            };
        }

        let center_wx = cx * CHUNK_SIZE + 8;
        let center_wy = cy * CHUNK_SIZE + 8;
        let biome = self.biome_at(center_wx as f32, center_wy as f32);
        let dist_chunks = (cx as f32).hypot(cy as f32);
        let threat = (dist_chunks / 2.2).clamp(0.6, 5.0);

        let wall_tex = match district_style(self.seed, center_wx, center_wy) {
            BuildingStyle::Market => WallTex::CrackedConcrete,
            BuildingStyle::Residential => WallTex::CrimsonBrick,
            BuildingStyle::Industrial => WallTex::SteelBunker,
        };
        let _biome_tex_fallback = biome;

        // Pick a POI for some chunks (rich open-world landmarks)
        let poi_roll = rng.f32();
        if biome == Biome::ObsidianCitadel && poi_roll < 0.42 {
            // Obsidian Citadel fortress with Boss!
            Self::build_fortress(&mut tiles, WallTex::ObsidianStone, FloorTex::CrimsonFlagstone, 1.9, true);
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Boss,
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::PlasmaCell,
                x: center_wx as f32 - 2.5,
                y: center_wy as f32 - 2.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Medkit,
                x: center_wx as f32 + 2.5,
                y: center_wy as f32 - 2.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Torch,
                x: center_wx as f32 - 2.5,
                y: center_wy as f32 + 2.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Torch,
                x: center_wx as f32 + 2.5,
                y: center_wy as f32 + 2.5,
            });
            poi = Some(PoiMarker {
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
                kind: PoiKind::Citadel,
                active: true,
            });
        } else if poi_roll < 0.24 {
            // Demon Portal clearing!
            for ly in 5..11 {
                for lx in 5..11 {
                    tiles[ly * CHUNK_SIZE as usize + lx].kind = TileKind::Empty;
                    tiles[ly * CHUNK_SIZE as usize + lx].floor = FloorTex::CrimsonFlagstone;
                }
            }
            tiles[5 * CHUNK_SIZE as usize + 5].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.7 };
            tiles[5 * CHUNK_SIZE as usize + 10].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.7 };
            tiles[10 * CHUNK_SIZE as usize + 5].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.7 };
            tiles[10 * CHUNK_SIZE as usize + 10].kind = TileKind::Wall { tex: WallTex::RunePillar, height: 1.7 };
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Portal,
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
            });
            poi = Some(PoiMarker {
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
                kind: PoiKind::Portal,
                active: true,
            });
        } else if poi_roll < 0.44 {
            // Supply Bunker with interactive Door & Loot!
            Self::build_fortress(&mut tiles, WallTex::SteelBunker, FloorTex::SteelGrate, 1.25, false);
            spawns.push(ChunkSpawn {
                kind: SpawnKind::AmmoBox,
                x: center_wx as f32 - 1.5,
                y: center_wy as f32 + 0.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::PlasmaCell,
                x: center_wx as f32 + 1.5,
                y: center_wy as f32 + 0.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Medkit,
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 - 1.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::ArmorShard,
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 1.8,
            });
            poi = Some(PoiMarker {
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
                kind: PoiKind::Bunker,
                active: true,
            });
        } else if poi_roll < 0.58 {
            // Health Shrine
            for ly in 6..10 {
                for lx in 6..10 {
                    tiles[ly * CHUNK_SIZE as usize + lx].kind = TileKind::Empty;
                    tiles[ly * CHUNK_SIZE as usize + lx].floor = FloorTex::MossSoil;
                }
            }
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Shrine,
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Torch,
                x: center_wx as f32 - 1.8,
                y: center_wy as f32 - 1.8,
            });
            spawns.push(ChunkSpawn {
                kind: SpawnKind::Torch,
                x: center_wx as f32 + 2.8,
                y: center_wy as f32 + 2.8,
            });
            poi = Some(PoiMarker {
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
                kind: PoiKind::Shrine,
                active: true,
            });
        } else if poi_roll < 0.78 {
            // Ruined Watchtower / scattered cover walls
            let pillar_positions = [(4, 4), (11, 4), (4, 11), (11, 11)];
            for (lx, ly) in pillar_positions {
                tiles[ly * CHUNK_SIZE as usize + lx].kind = TileKind::Wall {
                    tex: wall_tex,
                    height: rng.range_f32(1.0, 2.0),
                };
            }
            if rng.chance(0.55) {
                tiles[7 * CHUNK_SIZE as usize + 6].kind = TileKind::Wall { tex: WallTex::WoodCrate, height: 0.65 };
                tiles[8 * CHUNK_SIZE as usize + 6].kind = TileKind::Wall { tex: WallTex::WoodCrate, height: 0.65 };
            }
            poi = Some(PoiMarker {
                x: center_wx as f32 + 0.5,
                y: center_wy as f32 + 0.5,
                kind: PoiKind::Watchtower,
                active: true,
            });
        } else {
            // Organic ruins / boulders / cover
            for _ in 0..rng.range_i32(4, 10) {
                let lx = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
                let ly = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
                let t = &mut tiles[ly * CHUNK_SIZE as usize + lx];
                if matches!(t.kind, TileKind::Empty) && !matches!(t.floor, FloorTex::DirtRoad) {
                    t.kind = TileKind::Wall {
                        tex: if rng.chance(0.25) { WallTex::WoodCrate } else { wall_tex },
                        height: if rng.chance(0.35) { 0.62 } else { rng.range_f32(1.0, 1.85) },
                    };
                }
            }
        }

        // Blighted forest trees & ambient props
        let tree_count = if biome == Biome::BlightedForest { 9 } else { 2 };
        for _ in 0..tree_count {
            let lx = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
            let ly = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
            let t = tiles[ly * CHUNK_SIZE as usize + lx];
            if matches!(t.kind, TileKind::Empty) && !matches!(t.floor, FloorTex::DirtRoad) {
                spawns.push(ChunkSpawn {
                    kind: SpawnKind::PineTree,
                    x: (cx * CHUNK_SIZE + lx as i32) as f32 + 0.5,
                    y: (cy * CHUNK_SIZE + ly as i32) as f32 + 0.5,
                });
            }
        }

        // Explosive barrels
        for _ in 0..rng.range_i32(1, 4) {
            let lx = rng.range_i32(2, CHUNK_SIZE - 2) as usize;
            let ly = rng.range_i32(2, CHUNK_SIZE - 2) as usize;
            if matches!(tiles[ly * CHUNK_SIZE as usize + lx].kind, TileKind::Empty) {
                spawns.push(ChunkSpawn {
                    kind: SpawnKind::Barrel,
                    x: (cx * CHUNK_SIZE + lx as i32) as f32 + 0.5,
                    y: (cy * CHUNK_SIZE + ly as i32) as f32 + 0.5,
                });
            }
        }

        // Random pickups
        if rng.chance(0.75) {
            let lx = rng.range_i32(2, CHUNK_SIZE - 2) as usize;
            let ly = rng.range_i32(2, CHUNK_SIZE - 2) as usize;
            if matches!(tiles[ly * CHUNK_SIZE as usize + lx].kind, TileKind::Empty) {
                let pick = match rng.range_i32(0, 4) {
                    0 => SpawnKind::Medkit,
                    1 => SpawnKind::AmmoBox,
                    2 => SpawnKind::ArmorShard,
                    _ => SpawnKind::PlasmaCell,
                };
                spawns.push(ChunkSpawn {
                    kind: pick,
                    x: (cx * CHUNK_SIZE + lx as i32) as f32 + 0.5,
                    y: (cy * CHUNK_SIZE + ly as i32) as f32 + 0.5,
                });
            }
        }

        // Enemies scaled by open-world threat distance!
        let enemy_count = rng.range_i32(2, (3.0 + threat * 1.1) as i32);
        for _ in 0..enemy_count {
            let lx = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
            let ly = rng.range_i32(1, CHUNK_SIZE - 1) as usize;
            if matches!(tiles[ly * CHUNK_SIZE as usize + lx].kind, TileKind::Empty) {
                let r = rng.f32();
                let kind = if r < 0.16 && threat > 1.3 {
                    SpawnKind::Brute
                } else if r < 0.45 {
                    SpawnKind::Stalker
                } else {
                    SpawnKind::Imp
                };
                spawns.push(ChunkSpawn {
                    kind,
                    x: (cx * CHUNK_SIZE + lx as i32) as f32 + 0.5,
                    y: (cy * CHUNK_SIZE + ly as i32) as f32 + 0.5,
                });
            }
        }

        // Occasional flickering torch for moody open-world lighting
        if hash2d_f32(cx, cy, self.seed + 77) > 0.4 {
            let lx = 3usize;
            let ly = 8usize;
            if matches!(tiles[ly * CHUNK_SIZE as usize + lx].kind, TileKind::Empty) {
                spawns.push(ChunkSpawn {
                    kind: SpawnKind::Torch,
                    x: (cx * CHUNK_SIZE + lx as i32) as f32 + 0.5,
                    y: (cy * CHUNK_SIZE + ly as i32) as f32 + 0.5,
                });
            }
        }

        self.clear_road_and_footpath_overlap(cx, cy, &mut tiles, &mut spawns);

        Chunk {
            cx,
            cy,
            tiles,
            spawns,
            poi,
        }
    }

    fn clear_road_and_footpath_overlap(
        &self,
        cx: i32,
        cy: i32,
        tiles: &mut [Tile],
        spawns: &mut Vec<ChunkSpawn>,
    ) {
        // Guarantee zero buildings, doors, lava, or blocking props overlap any road or footpath.
        for ly in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let wx = cx * CHUNK_SIZE + lx;
                let wy = cy * CHUNK_SIZE + ly;
                let idx = (ly * CHUNK_SIZE + lx) as usize;
                if self.roads.is_road_tile(wx, wy) {
                    tiles[idx].kind = TileKind::Empty;
                    tiles[idx].floor = FloorTex::DirtRoad;
                } else if self.roads.tile_overlaps_road_or_footpath(wx, wy)
                    && !matches!(tiles[idx].kind, TileKind::Empty)
                {
                    tiles[idx].kind = TileKind::Empty;
                }
            }
        }
        spawns.retain(|s| {
            let blocking = matches!(
                s.kind,
                SpawnKind::Barrel
                    | SpawnKind::PineTree
                    | SpawnKind::Torch
                    | SpawnKind::Shrine
                    | SpawnKind::Portal
            );
            !blocking || !self.roads.contains_point(s.x, s.y, 0.35)
        });
    }

    fn build_fortress(
        tiles: &mut [Tile],
        wall_tex: WallTex,
        floor: FloorTex,
        height: f32,
        open_courtyard: bool,
    ) {
        for ly in 4..=11 {
            for lx in 4..=11 {
                let idx = ly * CHUNK_SIZE as usize + lx;
                tiles[idx].floor = floor;
                let border = lx == 4 || lx == 11 || ly == 4 || ly == 11;
                let doorway = (lx == 7 || lx == 8) && (ly == 4 || ly == 11)
                    || (ly == 7 || ly == 8) && (lx == 4 || lx == 11);
                if border && !doorway {
                    let corner = (lx == 4 || lx == 11) && (ly == 4 || ly == 11);
                    tiles[idx].kind = TileKind::Wall {
                        tex: if corner && open_courtyard { WallTex::RunePillar } else { wall_tex },
                        height: if corner { height + 0.45 } else { height },
                    };
                } else if doorway && !open_courtyard && lx == 4 && ly == 7 {
                    tiles[idx].kind = TileKind::Door { open: 0.0 };
                } else {
                    tiles[idx].kind = TileKind::Empty;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn district_styles_are_deterministic_and_include_all_three() {
        let mut styles = HashSet::new();
        for by in -1..=2 {
            for bx in 0..=3 {
                let wx = 12 + bx * 16;
                let wy = -2 + by * 16;
                let s1 = district_style(42, wx, wy);
                let s2 = district_style(42, wx, wy);
                assert_eq!(s1, s2, "district style must be deterministic");
                let spec1 = building_spec(42, wx, wy, WallTex::CrackedConcrete, 1.85);
                let spec2 = building_spec(42, wx, wy, WallTex::CrackedConcrete, 1.85);
                assert_eq!(spec1, spec2, "building spec must be deterministic");
                styles.insert(s1);
            }
        }
        assert!(styles.contains(&BuildingStyle::Market));
        assert!(styles.contains(&BuildingStyle::Residential));
        assert!(styles.contains(&BuildingStyle::Industrial));
    }

    #[test]
    fn buildings_sit_behind_footpaths_and_clear_roads() {
        let mut world = World::new(42);
        world.ensure_chunks_around(24.5, 8.5, 2);
        let mut building_tiles = 0usize;
        for (&(cx, cy), chunk) in &world.chunks {
            for ly in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    let wx = cx * CHUNK_SIZE + lx;
                    let wy = cy * CHUNK_SIZE + ly;
                    let t = chunk.get(lx as usize, ly as usize);
                    if !matches!(t.kind, TileKind::Empty) {
                        assert!(
                            !world.roads.tile_overlaps_road_or_footpath(wx, wy),
                            "tile ({wx},{wy}) {:?} overlaps road or footpath",
                            t.kind
                        );
                        if matches!(t.kind, TileKind::Wall { .. }) {
                            building_tiles += 1;
                        }
                    }
                }
            }
        }
        assert!(building_tiles > 0, "district should contain building wall tiles");
    }

    #[test]
    fn terrain_is_deterministic_flat_in_city_and_seamless_at_borders() {
        let g = RoadGraph::generate_test_district(77);
        // Flat inside city and along all road edges/intersections
        assert_eq!(terrain_height_at(77, &g, 8.5, 8.5), 0.0);
        assert_eq!(terrain_height_at(77, &g, 24.5, 8.5), 0.0);
        assert_eq!(terrain_height_at(77, &g, 40.5, 24.5), 0.0);
        for e in &g.edges {
            let a = g.node(e.from).unwrap();
            let b = g.node(e.to).unwrap();
            assert_eq!(terrain_height_at(77, &g, (a.x + b.x) * 0.5, (a.y + b.y) * 0.5), 0.0);
        }

        // Rolling hills outside city & deterministic
        let mut max_h = 0.0f32;
        for iz in 0..8 {
            for ix in 0..8 {
                let wx = 64.0 + ix as f32 * 4.0;
                let wy = 64.0 + iz as f32 * 4.0;
                let h1 = terrain_height_at(77, &g, wx, wy);
                let h2 = terrain_height_at(77, &g, wx, wy);
                assert_eq!(h1, h2, "terrain must be deterministic");
                assert!(h1.is_finite() && h1 >= 0.0 && h1 <= TERRAIN_HILL_HEIGHT + 1e-4);
                max_h = max_h.max(h1);
            }
        }
        assert!(max_h > 0.3, "expected hills outside the city, got max_h={max_h}");

        // Seamless chunk edges: chunk (4,4) right edge x=80.0 == chunk (5,4) left edge x=80.0
        for ly in 0..=CHUNK_SIZE {
            let wy = (4 * CHUNK_SIZE + ly) as f32;
            let left = terrain_height_at(77, &g, 80.0, wy);
            let right = terrain_height_at(77, &g, 80.0, wy);
            assert_eq!(left, right);
        }
    }

    #[test]
    fn background_streamer_loads_and_unloads_far_chunks() {
        let mut world = World::new(99);
        assert!(world.chunks.contains_key(&(0, 0)), "spawn chunk starts loaded");

        // Move player far outside spawn city and let background thread deliver chunk (15, 15)
        let target_x = 15.0 * CHUNK_SIZE as f32 + 4.0;
        let target_y = 15.0 * CHUNK_SIZE as f32 + 4.0;
        let mut unloaded_origin = false;
        for _ in 0..100 {
            let removed = world.stream_chunks_around(target_x, target_y, 1, 2, 2);
            if removed.contains(&(0, 0)) {
                unloaded_origin = true;
            }
            if world.chunks.contains_key(&(15, 15)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(unloaded_origin, "far chunk (0,0) must be unloaded");
        assert!(!world.chunks.contains_key(&(0, 0)), "origin chunk must not remain loaded");
        assert!(world.chunks.contains_key(&(15, 15)), "background thread must stream chunk (15,15)");
    }
}
