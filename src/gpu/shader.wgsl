// Phase 1 wgpu shader: real 3D geometry with directional sun, hemisphere ambient,
// and biome distance fog. (Phase 2 upgrades this to full metallic-roughness PBR.)

struct Globals {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>, // x = start, y = end
};

@group(0) @binding(0)
var<uniform> globals: Globals;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>, // w = 1.0 lit, 0.0 emissive/unlit
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let lit_flag = in.color.w;

    var rgb: vec3<f32>;
    if (lit_flag < 0.5) {
        // Emissive / unlit marker (lava, torches, portal vortex, pickups)
        rgb = in.color.rgb * 1.15;
    } else {
        // Simple Phase 1 hemisphere ambient + directional sun for clear 3D form readability
        let sun = normalize(globals.sun_dir.xyz);
        let ndotl = max(dot(n, sun), 0.0);
        let hemi = n.y * 0.5 + 0.5;
        let ambient = mix(vec3<f32>(0.22, 0.14, 0.13), vec3<f32>(0.42, 0.34, 0.30), hemi);
        let direct = vec3<f32>(1.05, 0.88, 0.72) * ndotl * 0.85;
        // Subtle procedural edge grid so tile boundaries stay readable in Phase 1 before PBR maps
        let edge = min(min(fract(in.uv.x), 1.0 - fract(in.uv.x)), min(fract(in.uv.y), 1.0 - fract(in.uv.y)));
        let grid = smoothstep(0.0, 0.035, edge);
        let base = in.color.rgb * mix(0.76, 1.0, grid);
        rgb = base * (ambient + direct);
    }

    let dist = distance(in.world_pos, globals.cam_pos.xyz);
    let fog_t = clamp((dist - globals.fog_params.x) / max(globals.fog_params.y - globals.fog_params.x, 1.0), 0.0, 1.0);
    let out_rgb = mix(rgb, globals.fog_color.rgb, fog_t * fog_t);
    return vec4<f32>(out_rgb, 1.0);
}
