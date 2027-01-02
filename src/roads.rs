//! Data-driven road network graph for open-world streets, future traffic, and GPS (Step 11/50).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use crate::math::Rng;

/// World-space vertical offset for painted lane markings & zebra stripes (zero z-fighting on mobile).
pub const LANE_MARK_Y: f32 = 0.012;
/// Raised footpath height (well below physics MAX_STEP_HEIGHT=0.22 so walking curbs is smooth).
pub const CURB_HEIGHT: f32 = 0.08;
/// Width of raised footpaths flanking roads (Step 13 buildings sit behind this).
pub const FOOTPATH_WIDTH: f32 = 0.90;
pub const SIGNAL_POLE_RADIUS: f32 = 0.09;
pub const SIGNAL_POLE_HEIGHT: f32 = 2.15;
pub const SIGNAL_POLE_OFFSET: f32 = 0.35;
pub const SIGNAL_LOD_DIST: f32 = 22.0;

pub const SIGNAL_GREEN_SECS: f32 = 7.0;
pub const SIGNAL_YELLOW_SECS: f32 = 2.0;
pub const SIGNAL_ALL_RED_SECS: f32 = 1.0;
pub const SIGNAL_CYCLE_SECS: f32 = (SIGNAL_GREEN_SECS + SIGNAL_YELLOW_SECS + SIGNAL_ALL_RED_SECS) * 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalColor {
    Red,
    Yellow,
    Green,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalAxis {
    NorthSouth,
    EastWest,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalPole {
    pub node_id: u32,
    pub x: f32,
    pub y: f32,
    /// Facing direction into the intersection (`+1`/`-1` along X/Z).
    pub dir_x: f32,
    pub dir_y: f32,
    pub axis: SignalAxis,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoadNode {
    pub id: u32,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoadEdge {
    pub id: u32,
    pub from: u32,
    pub to: u32,
    /// Total drivable road width in world units.
    pub width: f32,
    /// Total number of lanes (e.g. 2 = one per direction).
    pub lanes: u8,
    /// Posted speed limit in m/s (reusable by traffic/GPS).
    pub speed_limit: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoadGraph {
    pub nodes: Vec<RoadNode>,
    pub edges: Vec<RoadEdge>,
}

impl RoadGraph {
    /// Generates one connected, deterministic 3x3 test district starting just east of
    /// player spawn `(3.5, 8.5)` and spanning across multiple 16x16 chunk boundaries.
    pub fn generate_test_district(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x524F_4144_4752_4150);
        // Anchored to exact tile centers so edges match cleanly across chunk borders (0, 1, 2, -1, 1).
        let xs = [8.5f32, 24.5, 40.5];
        let ys = [-7.5f32, 8.5, 24.5];

        let mut nodes = Vec::with_capacity(9);
        for (ry, &y) in ys.iter().enumerate() {
            for (rx, &x) in xs.iter().enumerate() {
                nodes.push(RoadNode {
                    id: (ry * 3 + rx) as u32,
                    x,
                    y,
                });
            }
        }

        let main_width = 3.0f32; // exact 3-tile width on main arterials (fits chunk 0 archway pillars)
        let side_width = if rng.chance(0.5) { 3.0 } else { 2.6 };
        let main_speed = 13.9; // ~50 km/h
        let side_speed = 11.1; // ~40 km/h

        let mut edges = Vec::with_capacity(12);
        let mut next_id = 0u32;
        let mut add_edge = |a: u32, b: u32, is_main: bool| {
            edges.push(RoadEdge {
                id: next_id,
                from: a,
                to: b,
                width: if is_main { main_width } else { side_width },
                lanes: 2,
                speed_limit: if is_main { main_speed } else { side_speed },
            });
            next_id += 1;
        };

        // Horizontal roads (row 1 = y=8.5 is the main east-west boulevard ahead of spawn)
        for ry in 0..3 {
            let is_main = ry == 1;
            for rx in 0..2 {
                let a = (ry * 3 + rx) as u32;
                let b = a + 1;
                add_edge(a, b, is_main);
            }
        }
        // Vertical roads (col 0 = x=8.5 runs right past spawn)
        for rx in 0..3 {
            let is_main = rx == 0;
            for ry in 0..2 {
                let a = (ry * 3 + rx) as u32;
                let b = a + 3;
                add_edge(a, b, is_main);
            }
        }

        Self { nodes, edges }
    }

    pub fn node(&self, id: u32) -> Option<RoadNode> {
        self.nodes.get(id as usize).copied().filter(|n| n.id == id)
            .or_else(|| self.nodes.iter().copied().find(|n| n.id == id))
    }

    /// Number of road edges meeting `node_id`.
    pub fn node_degree(&self, node_id: u32) -> usize {
        self.edges
            .iter()
            .filter(|e| e.from == node_id || e.to == node_id)
            .count()
    }

    /// Returns `true` for intersections controlled by traffic signals (3-way or 4-way junctions).
    #[inline]
    pub fn is_signal_node(&self, node_id: u32) -> bool {
        self.node_degree(node_id) >= 3
    }

    /// Deterministic per-junction phase offset (for green-wave feel without conflicting greens).
    #[inline]
    pub fn signal_phase_offset(&self, node_id: u32) -> f32 {
        (node_id as f32 * 5.0) % SIGNAL_CYCLE_SECS
    }

    /// Returns `(ns_color, ew_color)` at `time_sec` for traffic signals & future traffic AI.
    /// Guarantees NS and EW are never simultaneously Green or Yellow.
    pub fn signal_colors_at(&self, node_id: u32, time_sec: f32) -> (SignalColor, SignalColor) {
        let t = (time_sec + self.signal_phase_offset(node_id)).rem_euclid(SIGNAL_CYCLE_SECS);
        let ns_g = SIGNAL_GREEN_SECS;
        let ns_y = ns_g + SIGNAL_YELLOW_SECS;
        let r1 = ns_y + SIGNAL_ALL_RED_SECS;
        let ew_g = r1 + SIGNAL_GREEN_SECS;
        let ew_y = ew_g + SIGNAL_YELLOW_SECS;
        if t < ns_g {
            (SignalColor::Green, SignalColor::Red)
        } else if t < ns_y {
            (SignalColor::Yellow, SignalColor::Red)
        } else if t < r1 {
            (SignalColor::Red, SignalColor::Red)
        } else if t < ew_g {
            (SignalColor::Red, SignalColor::Green)
        } else if t < ew_y {
            (SignalColor::Red, SignalColor::Yellow)
        } else {
            (SignalColor::Red, SignalColor::Red)
        }
    }

    /// Returns the signal color governing a given pole's axis at `time_sec`.
    #[inline]
    pub fn pole_color_at(&self, pole: SignalPole, time_sec: f32) -> SignalColor {
        let (ns, ew) = self.signal_colors_at(pole.node_id, time_sec);
        match pole.axis {
            SignalAxis::NorthSouth => ns,
            SignalAxis::EastWest => ew,
        }
    }

    /// Places two diagonal traffic-light poles cleanly on footpath corners at each signalized junction.
    pub fn signal_poles(&self) -> Vec<SignalPole> {
        let mut poles = Vec::new();
        for n in &self.nodes {
            if !self.is_signal_node(n.id) {
                continue;
            }
            let off = self.node_half_width(n.id) + SIGNAL_POLE_OFFSET;
            // Corner (-, -) controls NS approach; corner (+, +) controls EW approach.
            poles.push(SignalPole {
                node_id: n.id,
                x: n.x - off,
                y: n.y - off,
                dir_x: 1.0,
                dir_y: 0.0,
                axis: SignalAxis::NorthSouth,
            });
            poles.push(SignalPole {
                node_id: n.id,
                x: n.x + off,
                y: n.y + off,
                dir_x: 0.0,
                dir_y: -1.0,
                axis: SignalAxis::EastWest,
            });
        }
        poles
    }

    /// Maximum half-width of any edge meeting `node_id` (used for seamless intersection pads).
    pub fn node_half_width(&self, node_id: u32) -> f32 {
        let mut hw = 0.0f32;
        for e in &self.edges {
            if e.from == node_id || e.to == node_id {
                hw = hw.max(e.width * 0.5);
            }
        }
        hw
    }

    /// Returns `true` if `(wx, wy)` lies on any road edge or intersection (expanded by `margin`).
    pub fn contains_point(&self, wx: f32, wy: f32, margin: f32) -> bool {
        for n in &self.nodes {
            let hw = self.node_half_width(n.id) + margin;
            if (wx - n.x).abs() <= hw && (wy - n.y).abs() <= hw {
                return true;
            }
        }
        for e in &self.edges {
            let (Some(a), Some(b)) = (self.node(e.from), self.node(e.to)) else {
                continue;
            };
            let hw = e.width * 0.5 + margin;
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 1e-6 {
                (((wx - a.x) * dx + (wy - a.y) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a.x + dx * t;
            let py = a.y + dy * t;
            if (wx - px).hypot(wy - py) <= hw {
                return true;
            }
        }
        false
    }

    /// Returns `true` if `(wx, wy)` lies on a raised footpath (outside drivable road, within `FOOTPATH_WIDTH`).
    #[inline]
    pub fn is_footpath_point(&self, wx: f32, wy: f32) -> bool {
        !self.contains_point(wx, wy, 0.0) && self.contains_point(wx, wy, FOOTPATH_WIDTH)
    }

    /// Exact curb elevation under `(wx, wy)` (`CURB_HEIGHT` on footpath, `0.0` on road or bare ground).
    #[inline]
    pub fn curb_height_at(&self, wx: f32, wy: f32) -> f32 {
        if self.is_footpath_point(wx, wy) {
            CURB_HEIGHT
        } else {
            0.0
        }
    }

    /// Exact tile classification using tile center `(tx + 0.5, ty + 0.5)`.
    #[inline]
    pub fn is_road_tile(&self, tx: i32, ty: i32) -> bool {
        self.contains_point(tx as f32 + 0.5, ty as f32 + 0.5, 0.0)
    }

    /// Returns `true` if any part of tile `[tx..tx+1, ty..ty+1]` overlaps a road or its raised footpath.
    #[inline]
    pub fn tile_overlaps_road_or_footpath(&self, tx: i32, ty: i32) -> bool {
        let x0 = tx as f32;
        let y0 = ty as f32;
        let x1 = x0 + 1.0;
        let y1 = y0 + 1.0;
        self.contains_point(x0 + 0.5, y0 + 0.5, FOOTPATH_WIDTH)
            || self.contains_point(x0, y0, FOOTPATH_WIDTH)
            || self.contains_point(x1, y0, FOOTPATH_WIDTH)
            || self.contains_point(x0, y1, FOOTPATH_WIDTH)
            || self.contains_point(x1, y1, FOOTPATH_WIDTH)
    }

    /// Returns `true` if point is strictly inside an intersection box (no lane dashes drawn there).
    pub fn inside_intersection(&self, wx: f32, wy: f32, margin: f32) -> bool {
        for n in &self.nodes {
            let hw = self.node_half_width(n.id) + margin;
            if (wx - n.x).abs() <= hw && (wy - n.y).abs() <= hw {
                return true;
            }
        }
        false
    }

    /// Checks undirected connectivity across all nodes in the road graph.
    pub fn is_connected(&self) -> bool {
        if self.nodes.len() <= 1 {
            return true;
        }
        let start = self.nodes[0].id;
        let mut visited = HashSet::new();
        let mut q = VecDeque::new();
        visited.insert(start);
        q.push_back(start);
        while let Some(cur) = q.pop_front() {
            for e in &self.edges {
                let next = if e.from == cur {
                    Some(e.to)
                } else if e.to == cur {
                    Some(e.from)
                } else {
                    None
                };
                if let Some(nid) = next {
                    if visited.insert(nid) {
                        q.push_back(nid);
                    }
                }
            }
        }
        visited.len() == self.nodes.len()
    }

    /// Nearest graph node to world position `(wx, wy)`.
    pub fn nearest_node(&self, wx: f32, wy: f32) -> Option<u32> {
        let mut best: Option<(u32, f32)> = None;
        for n in &self.nodes {
            let d2 = (n.x - wx).powi(2) + (n.y - wy).powi(2);
            if best.map_or(true, |(_, bd)| d2 < bd) {
                best = Some((n.id, d2));
            }
        }
        best.map(|(id, _)| id)
    }

    /// Undirected A* shortest path on the road graph using Euclidean edge lengths.
    /// Returns `None` if either node is missing or no path connects them.
    pub fn find_path_astar(&self, start_id: u32, goal_id: u32) -> Option<Vec<u32>> {
        let goal = self.node(goal_id)?;
        let _start = self.node(start_id)?;
        if start_id == goal_id {
            return Some(vec![start_id]);
        }

        #[derive(Clone, Copy)]
        struct HeapItem {
            f: f32,
            id: u32,
        }
        impl PartialEq for HeapItem {
            fn eq(&self, o: &Self) -> bool {
                self.f.to_bits() == o.f.to_bits() && self.id == o.id
            }
        }
        impl Eq for HeapItem {}
        impl Ord for HeapItem {
            fn cmp(&self, o: &Self) -> Ordering {
                // Reverse order so BinaryHeap acts as a min-heap on `f`.
                o.f.total_cmp(&self.f).then_with(|| o.id.cmp(&self.id))
            }
        }
        impl PartialOrd for HeapItem {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }

        let mut open = BinaryHeap::new();
        let mut came_from: HashMap<u32, u32> = HashMap::new();
        let mut g_score: HashMap<u32, f32> = HashMap::new();
        let h = |nid: u32| -> f32 {
            self.node(nid)
                .map_or(0.0, |n| (n.x - goal.x).hypot(n.y - goal.y))
        };

        g_score.insert(start_id, 0.0);
        open.push(HeapItem { f: h(start_id), id: start_id });

        while let Some(HeapItem { id: cur, .. }) = open.pop() {
            if cur == goal_id {
                let mut path = vec![cur];
                let mut step = cur;
                while let Some(&prev) = came_from.get(&step) {
                    path.push(prev);
                    step = prev;
                }
                path.reverse();
                return Some(path);
            }
            let Some(cn) = self.node(cur) else { continue };
            let cur_g = g_score.get(&cur).copied().unwrap_or(f32::INFINITY);

            for e in &self.edges {
                let next_id = if e.from == cur {
                    e.to
                } else if e.to == cur {
                    e.from
                } else {
                    continue;
                };
                let Some(nn) = self.node(next_id) else { continue };
                let tentative_g = cur_g + (nn.x - cn.x).hypot(nn.y - cn.y);
                let prev_g = g_score.get(&next_id).copied().unwrap_or(f32::INFINITY);
                if tentative_g + 1e-5 < prev_g {
                    came_from.insert(next_id, cur);
                    g_score.insert(next_id, tentative_g);
                    open.push(HeapItem { f: tentative_g + h(next_id), id: next_id });
                }
            }
        }
        None
    }

    /// Computes world-space route polyline from `(from_x, from_y)` to `(to_x, to_y)` along roads.
    pub fn find_route_points(&self, from_x: f32, from_y: f32, to_x: f32, to_y: f32) -> Vec<[f32; 2]> {
        let (Some(start), Some(goal)) = (self.nearest_node(from_x, from_y), self.nearest_node(to_x, to_y)) else {
            return Vec::new();
        };
        let Some(node_ids) = self.find_path_astar(start, goal) else {
            return Vec::new();
        };
        let mut pts = Vec::with_capacity(node_ids.len() + 2);
        pts.push([from_x, from_y]);
        for nid in node_ids {
            if let Some(n) = self.node(nid) {
                pts.push([n.x, n.y]);
            }
        }
        pts.push([to_x, to_y]);
        pts
    }
}

/// Shortest Euclidean distance from point `(px, py)` to polyline `pts`.
pub fn distance_to_polyline(px: f32, py: f32, pts: &[[f32; 2]]) -> f32 {
    if pts.is_empty() {
        return f32::INFINITY;
    }
    if pts.len() == 1 {
        return (px - pts[0][0]).hypot(py - pts[0][1]);
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        let (ax, ay) = (seg[0][0], seg[0][1]);
        let (bx, by) = (seg[1][0], seg[1][1]);
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 1e-6 {
            (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = ax + dx * t;
        let qy = ay + dy * t;
        best = best.min((px - qx).hypot(py - qy));
    }
    best
}

pub const GPS_RECALC_DIST: f32 = 3.0;
pub const GPS_ARRIVAL_DIST: f32 = 1.6;

/// Active player GPS waypoint and A* road route state.
#[derive(Clone, Debug, Default)]
pub struct GpsState {
    pub waypoint: Option<[f32; 2]>,
    pub route: Vec<[f32; 2]>,
    pub recalc_count: u32,
}

impl GpsState {
    pub fn set_waypoint(&mut self, roads: &RoadGraph, px: f32, py: f32, tx: f32, ty: f32) {
        self.waypoint = Some([tx, ty]);
        self.route = roads.find_route_points(px, py, tx, ty);
        self.recalc_count = self.recalc_count.saturating_add(1);
    }

    pub fn clear(&mut self) {
        self.waypoint = None;
        self.route.clear();
    }

    /// Updates route on arrival or recalculates automatically if player drifts off-route.
    pub fn update(&mut self, roads: &RoadGraph, px: f32, py: f32) {
        let Some([tx, ty]) = self.waypoint else { return };
        if (px - tx).hypot(py - ty) <= GPS_ARRIVAL_DIST {
            self.clear();
            return;
        }
        if self.route.is_empty() || distance_to_polyline(px, py, &self.route) > GPS_RECALC_DIST {
            self.route = roads.find_route_points(px, py, tx, ty);
            self.recalc_count = self.recalc_count.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{SpawnKind, TileKind, World, CHUNK_SIZE};

    #[test]
    fn road_graph_is_connected_and_deterministic() {
        let g1 = RoadGraph::generate_test_district(12345);
        let g2 = RoadGraph::generate_test_district(12345);
        assert_eq!(g1, g2, "same seed must produce identical road graph");
        assert_eq!(g1.nodes.len(), 9);
        assert_eq!(g1.edges.len(), 12);
        assert!(g1.is_connected(), "district road graph must be connected");
        for e in &g1.edges {
            assert!(e.width >= 2.5 && e.lanes >= 2 && e.speed_limit > 0.0);
        }
    }

    #[test]
    fn district_matches_across_chunk_borders() {
        let world = World::new(999);
        // Check horizontal main boulevard y=8 crossing x=15|16 and x=31|32
        assert!(world.roads.is_road_tile(15, 8));
        assert!(world.roads.is_road_tile(16, 8));
        assert!(world.roads.is_road_tile(31, 8));
        assert!(world.roads.is_road_tile(32, 8));
        // Check vertical avenue x=8 crossing y=15|16 and y=-1|0
        assert!(world.roads.is_road_tile(8, 15));
        assert!(world.roads.is_road_tile(8, 16));
        assert!(world.roads.is_road_tile(8, -1));
        assert!(world.roads.is_road_tile(8, 0));
    }

    #[test]
    fn no_buildings_lava_or_props_overlap_roads() {
        let mut world = World::new(42);
        world.ensure_chunks_around(24.5, 8.5, 2);
        for (&(cx, cy), chunk) in &world.chunks {
            for ly in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    let wx = cx * CHUNK_SIZE + lx;
                    let wy = cy * CHUNK_SIZE + ly;
                    if world.roads.is_road_tile(wx, wy) {
                        let t = chunk.get(lx as usize, ly as usize);
                        assert!(
                            matches!(t.kind, TileKind::Empty),
                            "non-empty tile on road at ({wx},{wy}): {:?}",
                            t.kind
                        );
                    }
                }
            }
            for s in &chunk.spawns {
                let is_blocking_prop = matches!(
                    s.kind,
                    SpawnKind::Barrel
                        | SpawnKind::PineTree
                        | SpawnKind::Torch
                        | SpawnKind::Shrine
                        | SpawnKind::Portal
                );
                if is_blocking_prop {
                    assert!(
                        !world.roads.contains_point(s.x, s.y, 0.35),
                        "prop {:?} overlaps road at ({},{})",
                        s.kind,
                        s.x,
                        s.y
                    );
                }
            }
        }
        // Player spawn (3.5, 8.5) sits right beside road x=8.5, y=8.5 (not on top of a building)
        assert!(!world.is_solid(3.5, 8.5));
        assert!(!world.roads.contains_point(3.5, 8.5, 0.0));
        assert!(world.roads.contains_point(8.5, 8.5, 0.0));
    }

    #[test]
    fn signal_timing_never_has_conflicting_greens() {
        let g = RoadGraph::generate_test_district(77);
        let sig_nodes: Vec<u32> = g.nodes.iter().map(|n| n.id).filter(|&id| g.is_signal_node(id)).collect();
        assert!(!sig_nodes.is_empty(), "district must have signalized junctions");
        for nid in sig_nodes {
            let mut saw_r = false;
            let mut saw_y = false;
            let mut saw_g = false;
            for step in 0..400 {
                let t = step as f32 * 0.1;
                let (ns, ew) = g.signal_colors_at(nid, t);
                // Never allow both directions to be Green or Yellow simultaneously.
                assert!(
                    !(ns != SignalColor::Red && ew != SignalColor::Red),
                    "conflicting signal at node {nid} t={t}: ns={ns:?} ew={ew:?}"
                );
                if ns == SignalColor::Red { saw_r = true; }
                if ns == SignalColor::Yellow { saw_y = true; }
                if ns == SignalColor::Green { saw_g = true; }
            }
            assert!(saw_r && saw_y && saw_g, "node {nid} must cycle through R/Y/G");
        }
    }

    #[test]
    fn junction_geometry_footpaths_and_poles_clear_roads() {
        let g = RoadGraph::generate_test_district(42);
        let poles = g.signal_poles();
        assert!(!poles.is_empty());
        for p in poles {
            assert!(!g.contains_point(p.x, p.y, 0.05), "signal pole on road: {p:?}");
            assert!(g.is_footpath_point(p.x, p.y), "signal pole off footpath: {p:?}");
            assert!((g.curb_height_at(p.x, p.y) - CURB_HEIGHT).abs() < 1e-5);
        }
        // Check road point never reports as footpath
        assert!(!g.is_footpath_point(8.5, 8.5));
        assert_eq!(g.curb_height_at(8.5, 8.5), 0.0);
        // Edge shoulder outside main width is raised footpath
        assert!(g.is_footpath_point(16.0, 8.5 + 1.5 + 0.4));
    }

    #[test]
    fn astar_finds_shortest_path_on_road_graph() {
        let g = RoadGraph::generate_test_district(42);
        // Node 0 (8.5, -7.5) -> Node 8 (40.5, 24.5): Manhattan distance = 64.0 (4 edges of length 16.0)
        let path = g.find_path_astar(0, 8).expect("path must exist on connected grid");
        assert_eq!(path.first(), Some(&0));
        assert_eq!(path.last(), Some(&8));
        assert_eq!(path.len(), 5, "shortest grid path must use 4 edges (5 nodes), got {path:?}");
        let mut total = 0.0f32;
        for w in path.windows(2) {
            let a = g.node(w[0]).unwrap();
            let b = g.node(w[1]).unwrap();
            total += (b.x - a.x).hypot(b.y - a.y);
        }
        assert!((total - 64.0).abs() < 1e-3, "expected shortest length 64.0, got {total}");
    }

    #[test]
    fn astar_returns_none_for_unreachable_target() {
        let mut g = RoadGraph::generate_test_district(42);
        // Add isolated unreachable node 99 with no connecting edges
        g.nodes.push(RoadNode { id: 99, x: 200.0, y: 200.0 });
        assert!(g.find_path_astar(0, 99).is_none());
        assert!(g.find_route_points(8.5, 8.5, 200.0, 200.0).is_empty());
    }

    #[test]
    fn gps_recalculates_when_player_leaves_route() {
        let g = RoadGraph::generate_test_district(42);
        let mut gps = GpsState::default();
        gps.set_waypoint(&g, 8.5, 8.5, 40.5, 8.5);
        assert_eq!(gps.recalc_count, 1);
        assert!(!gps.route.is_empty());

        // Stay on route -> no recalculation
        gps.update(&g, 16.0, 8.5);
        assert_eq!(gps.recalc_count, 1);

        // Drift far off-route (> GPS_RECALC_DIST) -> recalculates from new player position
        gps.update(&g, 16.0, 18.0);
        assert_eq!(gps.recalc_count, 2);
        assert!((gps.route[0][0] - 16.0).abs() < 1e-3 && (gps.route[0][1] - 18.0).abs() < 1e-3);

        // Arrive at waypoint -> clears route and waypoint
        gps.update(&g, 40.5, 8.5);
        assert!(gps.waypoint.is_none());
        assert!(gps.route.is_empty());
    }
}
