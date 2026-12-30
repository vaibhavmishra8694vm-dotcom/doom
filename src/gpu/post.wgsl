// Post-processing WGSL passes for HDR rendering:
// 1. Soft-knee bright extract for selective bloom
// 2. Separable 5-tap Gaussian blur (horizontal & vertical)
// 3. Bloom composite + exposure + ACES filmic tone mapping

struct PostParams {
    texel_size: vec2<f32>,
    exposure: f32,
    bloom_strength: f32,
    threshold: f32,
    knee: f32,
    output_is_srgb: f32,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> params: PostParams;
@group(0) @binding(1)
var src_tex: texture_2d<f32>;
@group(0) @binding(2)
var src_sampler: sampler;
@group(0) @binding(3)
var bloom_tex: texture_2d<f32>;

struct FsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fs(@builtin(vertex_index) vid: u32) -> FsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: FsOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_bright(in: FsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(src_tex, src_sampler, in.uv).rgb;
    let brightness = max(hdr.r, max(hdr.g, hdr.b));
    let soft = clamp(brightness - params.threshold + params.knee, 0.0, 2.0 * params.knee);
    let soft_w = (soft * soft) / max(4.0 * params.knee, 1e-4);
    let contrib = max(soft_w, brightness - params.threshold) / max(brightness, 1e-4);
    let clamped = min(hdr * max(contrib, 0.0), vec3<f32>(8.0));
    return vec4<f32>(clamped, 1.0);
}

fn gaussian_blur(uv: vec2<f32>, dir: vec2<f32>) -> vec3<f32> {
    let step_uv = dir * params.texel_size * 1.35;
    var acc = textureSample(src_tex, src_sampler, uv).rgb * 0.227027;
    acc += textureSample(src_tex, src_sampler, uv + step_uv * 1.0).rgb * 0.1945946;
    acc += textureSample(src_tex, src_sampler, uv - step_uv * 1.0).rgb * 0.1945946;
    acc += textureSample(src_tex, src_sampler, uv + step_uv * 2.0).rgb * 0.1216216;
    acc += textureSample(src_tex, src_sampler, uv - step_uv * 2.0).rgb * 0.1216216;
    acc += textureSample(src_tex, src_sampler, uv + step_uv * 3.0).rgb * 0.054054;
    acc += textureSample(src_tex, src_sampler, uv - step_uv * 3.0).rgb * 0.054054;
    return acc;
}

@fragment
fn fs_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(gaussian_blur(in.uv, vec2<f32>(1.0, 0.0)), 1.0);
}

@fragment
fn fs_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(gaussian_blur(in.uv, vec2<f32>(0.0, 1.0)), 1.0);
}

// Narkowicz 2015 ACES filmic approximation (operates on linear HDR RGB).
fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(lin: vec3<f32>) -> vec3<f32> {
    let low = lin * 12.92;
    let high = 1.055 * pow(max(lin, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, lin <= vec3<f32>(0.0031308));
}

@fragment
fn fs_tonemap(in: FsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(src_tex, src_sampler, in.uv).rgb;
    let bloom = textureSample(bloom_tex, src_sampler, in.uv).rgb;
    let combined = (hdr + bloom * params.bloom_strength) * params.exposure;
    var mapped = aces_filmic(combined);
    if (params.output_is_srgb < 0.5) {
        mapped = linear_to_srgb(mapped);
    }
    return vec4<f32>(mapped, 1.0);
}
