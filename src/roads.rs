//! Data-driven road network graph for open-world streets, future traffic, and GPS (Step 11/50).

use std::collections::{HashSet, VecDeque};

use crate::math::Rng;

/// World-space vertical offset for painted lane markings (flat visually, zero z-fighting on mobile).
pub const LANE_MARK_Y: f32 = 0.012;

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

    /// Exact tile classification using tile center `(tx + 0.5, ty + 0.5)`.
    #[inline]
    pub fn is_road_tile(&self, tx: i32, ty: i32) -> bool {
        self.contains_point(tx as f32 + 0.5, ty as f32 + 0.5, 0.0)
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
}
