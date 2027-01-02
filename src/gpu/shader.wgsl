// HDR Scene + Skybox WGSL shader (linear radiance output into Rgba16Float).
// Includes:
// - Real CC0 PBR texture arrays (@group(2)): sRGB base color + linear normal, roughness, AO
// - Tangent-space normal mapping (OpenGL nor_gl) with world-space UVs & orthogonal tangents
// - Cascaded directional sun/moon shadow maps (@group(3)) with 3x3 PCF soft filtering
// - Shadows affect ONLY direct sunlight (not IBL ambient, emissive windows/lamps, or muzzle flash)
// - Per-biome IBL (diffuse irradiance cubemap + prefiltered specular cubemap + BRDF LUT)
// - Material debug view toggle (0=final, 1=base color, 2=normal, 3=roughness, 4=AO)
// - Shadow debug mode: on / cascade colors / off

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,   // x = start, y = end, z = material_view (0..4)
    muzzle_light: vec4<f32>, // xyz = world pos, w = intensity
    muzzle_color: vec4<f32>, // rgb = linear color
};

struct ShadowUniform {
    light_vp: array<mat4x4<f32>, 3>,
    splits: vec4<f32>,       // x, y, z = far splits; w = max shadow distance
    params: vec4<f32>,       // x = count, y = resolution, z = enabled, w = show_cascades
};

@group(0) @binding(0)
var<uniform> globals: Globals;

@group(1) @binding(0)
var irradiance_map: texture_cube<f32>;
@group(1) @binding(1)
var prefiltered_map: texture_cube<f32>;
@group(1) @binding(2)
var brdf_lut: texture_2d<f32>;
@group(1) @binding(3)
var env_sampler: sampler;
@group(1) @binding(4)
var lut_sampler: sampler;

@group(2) @binding(0)
var albedo_array: texture_2d_array<f32>;
@group(2) @binding(1)
var normal_array: texture_2d_array<f32>;
@group(2) @binding(2)
var roughness_array: texture_2d_array<f32>;
@group(2) @binding(3)
var ao_array: texture_2d_array<f32>;
@group(2) @binding(4)
var pbr_sampler: sampler;

@group(3) @binding(0)
var<uniform> shadow: ShadowUniform;
@group(3) @binding(1)
var shadow_map: texture_depth_2d_array;
@group(3) @binding(2)
var shadow_sampler: sampler_comparison;

// ---- Fullscreen Skybox Pass ----

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SkyOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let mat_view = i32(globals.fog_params.z + 0.5);
    if (mat_view != 0) {
        return vec4<f32>(0.06, 0.07, 0.09, 1.0);
    }
    let far_h = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world_p = far_h.xyz / max(far_h.w, 1e-5);
    let dir = normalize(world_p - globals.cam_pos.xyz);
    let sky = textureSampleLevel(prefiltered_map, env_sampler, dir, 0.0).rgb;
    return vec4<f32>(sky, 1.0);
}

// ---- 3D World Scene Pass ----

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,   // w = 1.0 lit, 0.0 emissive/unlit
    @location(4) tangent: vec4<f32>, // xyz = tangent along +U, w = bitangent handedness
    @location(5) mat_id: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
    @location(5) @interpolate(flat) mat_id: u32,
    @location(6) view_depth: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let clip = globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.clip_pos = clip;
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.tangent = in.tangent;
    out.mat_id = in.mat_id;
    out.view_depth = clip.w;
    return out;
}

struct InstanceIn {
    @location(6) pos_scale: vec4<f32>, // xyz = world pos, w = uniform scale
    @location(7) color: vec4<f32>,     // rgb = tint, w = lit flag
};

@vertex
fn vs_instanced(in: VsIn, inst: InstanceIn) -> VsOut {
    var out: VsOut;
    let wp = in.pos * inst.pos_scale.w + inst.pos_scale.xyz;
    let clip = globals.view_proj * vec4<f32>(wp, 1.0);
    out.clip_pos = clip;
    out.world_pos = wp;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = vec4<f32>(in.color.rgb * inst.color.rgb, inst.color.w);
    out.tangent = in.tangent;
    out.mat_id = in.mat_id;
    out.view_depth = clip.w;
    return out;
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Returns vec2(visibility 0..1, cascade_idx or -1.0 if outside shadow range)
fn sample_shadow_csm(world_pos: vec3<f32>, n_geo: vec3<f32>, sun_dir: vec3<f32>, view_depth: f32) -> vec2<f32> {
    if (shadow.params.z < 0.5) {
        return vec2<f32>(1.0, -1.0);
    }

    let count = i32(shadow.params.x + 0.5);
    var c_idx: i32 = 0;
    if (count >= 2 && view_depth > shadow.splits.x) {
        c_idx = 1;
    }
    if (count >= 3 && view_depth > shadow.splits.y) {
        c_idx = 2;
    }

    let max_dist = shadow.splits.w;
    if (view_depth > max_dist) {
        return vec2<f32>(1.0, -1.0);
    }

    // Normal-offset bias scaled by cascade index and light grazing angle
    // (stops acne & keeps objects firmly grounded without peter-panning)
    let ndotl_geo = clamp(dot(n_geo, sun_dir), 0.0, 1.0);
    let cascade_scale = 1.0 + f32(c_idx) * 0.85;
    let normal_bias = 0.018 * cascade_scale * (1.0 - ndotl_geo * 0.65);
    let biased_pos = world_pos + n_geo * normal_bias;

    var lmat = shadow.light_vp[0];
    if (c_idx == 1) {
        lmat = shadow.light_vp[1];
    } else if (c_idx == 2) {
        lmat = shadow.light_vp[2];
    }

    let lclip = lmat * vec4<f32>(biased_pos, 1.0);
    let lndc = lclip.xyz / max(lclip.w, 1e-6);
    let uv = vec2<f32>(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
    let depth = lndc.z - 0.00075;

    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return vec2<f32>(1.0, -1.0);
    }

    // 3x3 PCF soft filtering via comparison sampler (valid inside non-uniform control flow)
    let texel = 1.0 / max(shadow.params.y, 1.0);
    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + offset, c_idx, depth);
        }
    }
    let raw_vis = sum * (1.0 / 9.0);
    let fade = smoothstep(max_dist * 0.86, max_dist, view_depth);
    return vec2<f32>(mix(raw_vis, 1.0, fade), f32(c_idx));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Sample all PBR texture arrays in uniform control flow (hardware trilinear mip selection).
    let layer = i32(in.mat_id);
    let tex_albedo = textureSample(albedo_array, pbr_sampler, in.uv, layer).rgb;
    let tex_normal = textureSample(normal_array, pbr_sampler, in.uv, layer).rgb;
    let tex_rough = textureSample(roughness_array, pbr_sampler, in.uv, layer).r;
    let tex_ao = textureSample(ao_array, pbr_sampler, in.uv, layer).r;

    let n_geo = normalize(in.normal);
    let t_raw = in.tangent.xyz - n_geo * dot(in.tangent.xyz, n_geo);
    let t = normalize(select(vec3<f32>(1.0, 0.0, 0.0), t_raw, dot(t_raw, t_raw) > 1e-6));
    let b_up = cross(n_geo, t) * in.tangent.w;
    let n_ts = normalize(tex_normal * 2.0 - vec3<f32>(1.0));
    let n = normalize(t * n_ts.x + b_up * n_ts.y + n_geo * n_ts.z);

    let roughness = clamp(tex_rough, 0.06, 1.0);
    let ao = clamp(tex_ao, 0.05, 1.0);
    let lit_flag = in.color.w;
    let albedo = select(in.color.rgb, tex_albedo * in.color.rgb, lit_flag >= 0.5);

    let mat_view = i32(globals.fog_params.z + 0.5);
    if (mat_view == 1) {
        return vec4<f32>(albedo, 1.0);
    }
    if (mat_view == 2) {
        return vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    }
    if (mat_view == 3) {
        return vec4<f32>(vec3<f32>(roughness), 1.0);
    }
    if (mat_view == 4) {
        return vec4<f32>(vec3<f32>(ao), 1.0);
    }

    let v = normalize(globals.cam_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 0.001);

    var rgb: vec3<f32>;
    if (lit_flag < 0.15) {
        // Always-on high-radiance HDR emissives (lava, street lamps, traffic signals, portals, rune sigils)
        rgb = in.color.rgb * 3.2;
    } else if (lit_flag < 0.5) {
        // Architectural windows: dark reflective glass in daylight, warm glowing amber at night.
        let night = smoothstep(0.15, 0.75, clamp(globals.fog_params.w, 0.0, 1.0));
        let day_glass = vec3<f32>(0.05, 0.07, 0.11);
        rgb = mix(day_glass, in.color.rgb * 3.0, night);
    } else {
        let is_metal = select(0.04, 0.85, in.mat_id == 3u);
        let f0 = mix(vec3<f32>(0.04), albedo, is_metal);

        // Per-biome Image-Based Lighting (ambient — unaffected by sun shadows)
        let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd = (vec3<f32>(1.0) - f_ibl) * (1.0 - is_metal);
        let irradiance = textureSampleLevel(irradiance_map, env_sampler, n, 0.0).rgb;
        let diffuse_ibl = irradiance * albedo * kd * ao * 0.82;

        let refl = reflect(-v, n);
        let prefiltered = textureSampleLevel(prefiltered_map, env_sampler, refl, roughness * 4.0).rgb;
        let brdf = textureSampleLevel(brdf_lut, lut_sampler, vec2<f32>(ndotv, roughness), 0.0).rg;
        let spec_ibl = prefiltered * (f0 * brdf.x + brdf.y) * mix(0.4, 1.0, ao) * 0.72;

        // Direct HDR directional sun/moon — ONLY this term is attenuated by shadows!
        let sun = normalize(globals.sun_dir.xyz);
        let sh = sample_shadow_csm(in.world_pos, n_geo, sun, in.view_depth);
        let shadow_vis = sh.x;
        let ndotl = max(dot(n, sun), 0.0);
        let h = normalize(sun + v);
        let spec_pow = mix(112.0, 12.0, roughness);
        let sun_spec = pow(max(dot(n, h), 0.0), spec_pow) * f0 * ndotl * 1.5;
        let direct = (albedo * kd * ndotl + sun_spec) * globals.sun_color.rgb * 0.44 * shadow_vis;

        // Dynamic HDR muzzle flash point light (unaffected by sun shadows)
        var muzzle = vec3<f32>(0.0);
        if (globals.muzzle_light.w > 0.01) {
            let lv = globals.muzzle_light.xyz - in.world_pos;
            let d2 = max(dot(lv, lv), 0.25);
            let ldir = lv * inverseSqrt(d2);
            let lndotl = max(dot(n, ldir), 0.0);
            let atten = globals.muzzle_light.w / (1.0 + d2 * 0.42);
            muzzle = albedo * globals.muzzle_color.rgb * lndotl * atten * 3.8;
        }

        rgb = diffuse_ibl + spec_ibl + direct + muzzle;

        // Optional debug cascade visualization (S:CSC)
        if (shadow.params.w > 0.5 && sh.y >= 0.0) {
            let ci = i32(sh.y + 0.5);
            var tint = vec3<f32>(0.22, 1.0, 0.35); // Cascade 0: green
            if (ci == 1) {
                tint = vec3<f32>(1.0, 0.78, 0.18); // Cascade 1: amber
            } else if (ci == 2) {
                tint = vec3<f32>(0.20, 0.72, 1.0); // Cascade 2: cyan
            }
            rgb = mix(rgb, rgb * tint * 1.5, 0.45);
        }
    }

    let dist = distance(in.world_pos, globals.cam_pos.xyz);
    let fog_t = clamp((dist - globals.fog_params.x) / max(globals.fog_params.y - globals.fog_params.x, 1.0), 0.0, 1.0);
    let out_rgb = mix(rgb, globals.fog_color.rgb, fog_t * fog_t);
    return vec4<f32>(out_rgb, 1.0);
}
