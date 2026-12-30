// HDR Scene + Skybox WGSL shader (linear radiance output into Rgba16Float).
// Includes:
// - Real CC0 PBR texture arrays (@group(2)): sRGB base color + linear normal, roughness, AO
// - Tangent-space normal mapping (OpenGL nor_gl) with world-space UVs & orthogonal tangents
// - Per-biome IBL (diffuse irradiance cubemap + prefiltered specular cubemap + BRDF LUT)
// - Dynamic HDR muzzle flash light + high-radiance emissives for selective bloom
// - Material debug view toggle (0=final, 1=base color, 2=normal, 3=roughness, 4=AO)
// - Biome distance fog in linear HDR space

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
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.tangent = in.tangent;
    out.mat_id = in.mat_id;
    return out;
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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
    if (lit_flag < 0.5) {
        // High-radiance HDR emissives (lava, street lamps, windows, portals, rune sigils)
        rgb = in.color.rgb * 3.2;
    } else {
        let is_metal = select(0.04, 0.85, in.mat_id == 3u);
        let f0 = mix(vec3<f32>(0.04), albedo, is_metal);

        // Per-biome Image-Based Lighting (diffuse irradiance * AO + prefiltered specular + BRDF LUT)
        let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd = (vec3<f32>(1.0) - f_ibl) * (1.0 - is_metal);
        let irradiance = textureSampleLevel(irradiance_map, env_sampler, n, 0.0).rgb;
        let diffuse_ibl = irradiance * albedo * kd * ao * 0.82;

        let refl = reflect(-v, n);
        let prefiltered = textureSampleLevel(prefiltered_map, env_sampler, refl, roughness * 4.0).rgb;
        let brdf = textureSampleLevel(brdf_lut, lut_sampler, vec2<f32>(ndotv, roughness), 0.0).rg;
        let spec_ibl = prefiltered * (f0 * brdf.x + brdf.y) * mix(0.4, 1.0, ao) * 0.72;

        // Direct HDR directional sun (no shadows yet)
        let sun = normalize(globals.sun_dir.xyz);
        let ndotl = max(dot(n, sun), 0.0);
        let h = normalize(sun + v);
        let spec_pow = mix(112.0, 12.0, roughness);
        let sun_spec = pow(max(dot(n, h), 0.0), spec_pow) * f0 * ndotl * 1.5;
        let direct = (albedo * kd * ndotl + sun_spec) * globals.sun_color.rgb * 0.44;

        // Dynamic HDR muzzle flash point light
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
    }

    let dist = distance(in.world_pos, globals.cam_pos.xyz);
    let fog_t = clamp((dist - globals.fog_params.x) / max(globals.fog_params.y - globals.fog_params.x, 1.0), 0.0, 1.0);
    let out_rgb = mix(rgb, globals.fog_color.rgb, fog_t * fog_t);
    return vec4<f32>(out_rgb, 1.0);
}
