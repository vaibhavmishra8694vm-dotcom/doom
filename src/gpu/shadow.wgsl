// Minimal depth-only shader for Cascaded Shadow Maps (CSM).

struct LightVp {
    mat: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> light_vp: LightVp;

@vertex
fn vs_shadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return light_vp.mat * vec4<f32>(pos, 1.0);
}
