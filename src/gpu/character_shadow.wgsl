// Depth-only GPU-skinned shadow pass shader for Cascaded Shadow Maps (CSM).

struct LightVp {
    mat: mat4x4<f32>,
};

struct SkinUniform {
    model: mat4x4<f32>,
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> light_vp: LightVp;

@group(1) @binding(0)
var<uniform> skin: SkinUniform;

@vertex
fn vs_char_shadow(
    @location(0) pos: vec3<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let wsum = weights.x + weights.y + weights.z + weights.w;
    var s_mat = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
    if (wsum >= 1e-5) {
        let w = weights / wsum;
        s_mat = skin.joints[min(joints.x, 63u)] * w.x
            + skin.joints[min(joints.y, 63u)] * w.y
            + skin.joints[min(joints.z, 63u)] * w.z
            + skin.joints[min(joints.w, 63u)] * w.w;
    }
    let world = skin.model * s_mat * vec4<f32>(pos, 1.0);
    return light_vp.mat * world;
}
