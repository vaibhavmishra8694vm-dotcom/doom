//! Minimal column-major 4x4 matrix math for wgpu (right-handed, Y-up, [0, 1] depth).

#[derive(Clone, Copy, Debug)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            Self::new(self.x / l, self.y / l, self.z / l)
        } else {
            Self::new(0.0, 0.0, 1.0)
        }
    }
}

/// Column-major 4x4 matrix matching WGSL `mat4x4<f32>`.
#[derive(Clone, Copy, Debug)]
pub struct Mat4(pub [[f32; 4]; 4]);

impl Mat4 {
    pub fn identity() -> Self {
        Self([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Right-handed perspective projection mapping depth to [0, 1] for wgpu.
    pub fn perspective_rh_zo(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let nf = 1.0 / (near - far);
        Self([
            [f / aspect.max(0.01), 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far * nf, -1.0],
            [0.0, 0.0, near * far * nf, 0.0],
        ])
    }

    /// Right-handed orthographic projection mapping depth to [0, 1] for wgpu.
    pub fn ortho_rh_zo(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Self {
        let rl = 1.0 / (right - left);
        let tb = 1.0 / (top - bottom);
        let nf = 1.0 / (near - far);
        Self([
            [2.0 * rl, 0.0, 0.0, 0.0],
            [0.0, 2.0 * tb, 0.0, 0.0],
            [0.0, 0.0, nf, 0.0],
            [-(right + left) * rl, -(top + bottom) * tb, near * nf, 1.0],
        ])
    }

    /// Right-handed look-to matrix using camera position, forward direction, and up vector.
    pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Self {
        let f = dir.normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self([
            [s.x, u.x, -f.x, 0.0],
            [s.y, u.y, -f.y, 0.0],
            [s.z, u.z, -f.z, 0.0],
            [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
        ])
    }

    pub fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let mut out = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = a[0][r] * b[c][0]
                    + a[1][r] * b[c][1]
                    + a[2][r] * b[c][2]
                    + a[3][r] * b[c][3];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn transform_point(self, p: Vec3) -> [f32; 4] {
        let m = self.0;
        [
            m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
            m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
            m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2],
            m[0][3] * p.x + m[1][3] * p.y + m[2][3] * p.z + m[3][3],
        ]
    }

    /// General 4x4 matrix inverse (returns identity if singular).
    pub fn inverse(self) -> Self {
        let m = self.0;
        let s: [f32; 16] = [
            m[0][0], m[0][1], m[0][2], m[0][3],
            m[1][0], m[1][1], m[1][2], m[1][3],
            m[2][0], m[2][1], m[2][2], m[2][3],
            m[3][0], m[3][1], m[3][2], m[3][3],
        ];
        let mut inv = [0.0f32; 16];

        inv[0] = s[5] * s[10] * s[15] - s[5] * s[11] * s[14] - s[9] * s[6] * s[15]
            + s[9] * s[7] * s[14] + s[13] * s[6] * s[11] - s[13] * s[7] * s[10];
        inv[4] = -s[4] * s[10] * s[15] + s[4] * s[11] * s[14] + s[8] * s[6] * s[15]
            - s[8] * s[7] * s[14] - s[12] * s[6] * s[11] + s[12] * s[7] * s[10];
        inv[8] = s[4] * s[9] * s[15] - s[4] * s[11] * s[13] - s[8] * s[5] * s[15]
            + s[8] * s[7] * s[13] + s[12] * s[5] * s[11] - s[12] * s[7] * s[9];
        inv[12] = -s[4] * s[9] * s[14] + s[4] * s[10] * s[13] + s[8] * s[5] * s[14]
            - s[8] * s[6] * s[13] - s[12] * s[5] * s[10] + s[12] * s[6] * s[9];

        inv[1] = -s[1] * s[10] * s[15] + s[1] * s[11] * s[14] + s[9] * s[2] * s[15]
            - s[9] * s[3] * s[14] - s[13] * s[2] * s[11] + s[13] * s[3] * s[10];
        inv[5] = s[0] * s[10] * s[15] - s[0] * s[11] * s[14] - s[8] * s[2] * s[15]
            + s[8] * s[3] * s[14] + s[12] * s[2] * s[11] - s[12] * s[3] * s[10];
        inv[9] = -s[0] * s[9] * s[15] + s[0] * s[11] * s[13] + s[8] * s[1] * s[15]
            - s[8] * s[3] * s[13] - s[12] * s[1] * s[11] + s[12] * s[3] * s[9];
        inv[13] = s[0] * s[9] * s[14] - s[0] * s[10] * s[13] - s[8] * s[1] * s[14]
            + s[8] * s[2] * s[13] + s[12] * s[1] * s[10] - s[12] * s[2] * s[9];

        inv[2] = s[1] * s[6] * s[15] - s[1] * s[7] * s[14] - s[5] * s[2] * s[15]
            + s[5] * s[3] * s[14] + s[13] * s[2] * s[7] - s[13] * s[3] * s[6];
        inv[6] = -s[0] * s[6] * s[15] + s[0] * s[7] * s[14] + s[4] * s[2] * s[15]
            - s[4] * s[3] * s[14] - s[12] * s[2] * s[7] + s[12] * s[3] * s[6];
        inv[10] = s[0] * s[5] * s[15] - s[0] * s[7] * s[13] - s[4] * s[1] * s[15]
            + s[4] * s[3] * s[13] + s[12] * s[1] * s[7] - s[12] * s[3] * s[5];
        inv[14] = -s[0] * s[5] * s[14] + s[0] * s[6] * s[13] + s[4] * s[1] * s[14]
            - s[4] * s[2] * s[13] - s[12] * s[1] * s[6] + s[12] * s[2] * s[5];

        inv[3] = -s[1] * s[6] * s[11] + s[1] * s[7] * s[10] + s[5] * s[2] * s[11]
            - s[5] * s[3] * s[10] - s[9] * s[2] * s[7] + s[9] * s[3] * s[6];
        inv[7] = s[0] * s[6] * s[11] - s[0] * s[7] * s[10] - s[4] * s[2] * s[11]
            + s[4] * s[3] * s[10] + s[8] * s[2] * s[7] - s[8] * s[3] * s[6];
        inv[11] = -s[0] * s[5] * s[11] + s[0] * s[7] * s[9] + s[4] * s[1] * s[11]
            - s[4] * s[3] * s[9] - s[8] * s[1] * s[7] + s[8] * s[3] * s[5];
        inv[15] = s[0] * s[5] * s[10] - s[0] * s[6] * s[9] - s[4] * s[1] * s[10]
            + s[4] * s[2] * s[9] + s[8] * s[1] * s[6] - s[8] * s[2] * s[5];

        let det = s[0] * inv[0] + s[1] * inv[4] + s[2] * inv[8] + s[3] * inv[12];
        if det.abs() < 1e-8 {
            return Self::identity();
        }
        let inv_det = 1.0 / det;
        Self([
            [inv[0] * inv_det, inv[1] * inv_det, inv[2] * inv_det, inv[3] * inv_det],
            [inv[4] * inv_det, inv[5] * inv_det, inv[6] * inv_det, inv[7] * inv_det],
            [inv[8] * inv_det, inv[9] * inv_det, inv[10] * inv_det, inv[11] * inv_det],
            [inv[12] * inv_det, inv[13] * inv_det, inv[14] * inv_det, inv[15] * inv_det],
        ])
    }
}

/// Six normalized clip-space frustum planes extracted from a column-major `[0, 1]`-depth VP matrix.
/// Each plane stores `[nx, ny, nz, d]` with positive side pointing inside the frustum.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub planes: [[f32; 4]; 6],
}

impl Frustum {
    #[inline]
    fn normalize_plane(p: [f32; 4]) -> [f32; 4] {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-6 {
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    }

    /// Gribb-Hartmann frustum extraction for right-handed `[0, 1]` clip depth (wgpu).
    pub fn from_vp(vp: Mat4) -> Self {
        let m = vp.0;
        let row = |r: usize| [m[0][r], m[1][r], m[2][r], m[3][r]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        Self {
            planes: [
                Self::normalize_plane(add(r3, r0)), // Left
                Self::normalize_plane(sub(r3, r0)), // Right
                Self::normalize_plane(add(r3, r1)), // Bottom
                Self::normalize_plane(sub(r3, r1)), // Top
                Self::normalize_plane(r2),          // Near (z >= 0)
                Self::normalize_plane(sub(r3, r2)), // Far  (z <= w)
            ],
        }
    }

    /// Returns `true` if the sphere intersects or lies inside the frustum.
    #[inline]
    pub fn intersects_sphere(&self, center: [f32; 3], radius: f32) -> bool {
        for p in &self.planes {
            let d = p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3];
            if d < -radius {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the axis-aligned bounding box intersects or lies inside the frustum.
    #[inline]
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { max[0] } else { min[0] };
            let py = if p[1] >= 0.0 { max[1] } else { min[1] };
            let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Switches between near LOD (`0`) and far LOD (`1`) with hysteresis band to reduce popping.
#[inline]
pub fn select_lod_with_hysteresis(prev_lod: u8, dist: f32, switch_dist: f32, hysteresis: f32) -> u8 {
    let band = hysteresis.max(0.0);
    if prev_lod == 0 {
        if dist > switch_dist + band { 1 } else { 0 }
    } else if dist < switch_dist - band {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_round_trips_view_proj() {
        let eye = Vec3::new(3.5, 0.6, 8.5);
        let view = Mat4::look_to_rh(eye, Vec3::new(1.0, 0.0, 0.2), Vec3::new(0.0, 1.0, 0.0));
        let proj = Mat4::perspective_rh_zo(68.0_f32.to_radians(), 16.0 / 9.0, 0.12, 72.0);
        let vp = proj.mul(view);
        let prod = vp.mul(vp.inverse());
        for c in 0..4 {
            for r in 0..4 {
                let expected = if c == r { 1.0 } else { 0.0 };
                assert!((prod.0[c][r] - expected).abs() < 1e-3, "prod[{c}][{r}]={}", prod.0[c][r]);
            }
        }
    }

    #[test]
    fn camera_maps_forward_into_clip_depth_01() {
        let eye = Vec3::new(0.0, 0.6, 0.0);
        let view = Mat4::look_to_rh(eye, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let proj = Mat4::perspective_rh_zo(70.0_f32.to_radians(), 16.0 / 9.0, 0.1, 80.0);
        let vp = proj.mul(view);

        // Point directly in front of camera (+X) should land at screen center (x=0, y=0) with 0 < z/w < 1.
        let clip = vp.transform_point(Vec3::new(5.0, 0.6, 0.0));
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        let ndc_z = clip[2] / clip[3];
        assert!(ndc_x.abs() < 1e-4, "ndc_x={ndc_x}");
        assert!(ndc_y.abs() < 1e-4, "ndc_y={ndc_y}");
        assert!(ndc_z > 0.0 && ndc_z < 1.0, "ndc_z={ndc_z}");

        // Point to the right (+Z when looking +X with Y-up) should have ndc_x > 0.
        let clip_r = vp.transform_point(Vec3::new(5.0, 0.6, 1.0));
        assert!(clip_r[0] / clip_r[3] > 0.0);
    }

    #[test]
    fn frustum_culling_accepts_visible_and_rejects_behind_or_outside() {
        let eye = Vec3::new(0.0, 1.0, 0.0);
        let view = Mat4::look_to_rh(eye, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let proj = Mat4::perspective_rh_zo(68.0_f32.to_radians(), 16.0 / 9.0, 0.12, 50.0);
        let fr = Frustum::from_vp(proj.mul(view));

        assert!(fr.intersects_sphere([10.0, 1.0, 0.0], 0.5), "ahead center must be visible");
        assert!(fr.intersects_aabb([8.0, 0.0, -2.0], [12.0, 3.0, 2.0]), "ahead box must be visible");
        assert!(!fr.intersects_sphere([-10.0, 1.0, 0.0], 1.0), "behind camera must cull");
        assert!(!fr.intersects_aabb([-30.0, 0.0, -2.0], [-16.0, 3.0, 2.0]), "behind chunk must cull");
        assert!(!fr.intersects_sphere([80.0, 1.0, 0.0], 1.0), "beyond far plane must cull");
        assert!(!fr.intersects_sphere([5.0, 1.0, 40.0], 1.0), "far off to side must cull");
    }

    #[test]
    fn lod_hysteresis_prevents_popping_at_threshold() {
        // Near -> far only past 24 + 3 = 27
        assert_eq!(select_lod_with_hysteresis(0, 25.0, 24.0, 3.0), 0);
        assert_eq!(select_lod_with_hysteresis(0, 27.5, 24.0, 3.0), 1);
        // Far -> near only below 24 - 3 = 21
        assert_eq!(select_lod_with_hysteresis(1, 23.0, 24.0, 3.0), 1);
        assert_eq!(select_lod_with_hysteresis(1, 20.5, 24.0, 3.0), 0);
    }
}
