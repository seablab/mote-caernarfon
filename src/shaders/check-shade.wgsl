//! uses field forest march chart sun dome
// WHY: for `npm run check` only. Shadows come from charts, pictures of the ground as the sun sees it. Here the same
// question is asked of the ground itself, by marching a ray to the sun. And points on the ground are remembered, so
// that the light on them can be followed while the eye or the sun moves.

@group(0) @binding(3) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(4) var depths : texture_depth_2d_array;
@group(0) @binding(5) var tiles : texture_2d_array<f32>;
@group(0) @binding(6) var tops : texture_2d_array<f32>;
@group(0) @binding(7) var skylines : texture_2d_array<f32>;
@group(0) @binding(8) var level_ : sampler;
@group(0) @binding(9) var nearer : sampler_comparison;
@group(0) @binding(10) var picture : texture_2d<f32>;                   // nearness in the fourth channel
@group(0) @binding(11) var offsets : texture_2d<u32>;                   // and which way the ground faces
@group(0) @binding(12) var<storage, read_write> points : array<Point>;
@group(0) @binding(13) var<storage, read_write> answers : array<vec4f>;  // sun by chart, sun by ray, sky by chart, sky by rays
@group(0) @binding(15) var sun_rows : texture_2d<u32>;                  // SunRow of each chart of the sun, then of those before them
struct Point { at : vec3i, there : u32, rest : vec3f, cell : f32, n : vec3f, px : u32 }

const TALLEST = 0.0;
const PATIENCE = 3000u;
fn exact(leaf: Leaf, p: vec3f) -> vec4f { return coarse(leaf, p); }
const APART = 8u;       // pixels between points

// The ground a pixel shows.
fn shown_at(p: vec2u) -> Point {
    let near_ = textureLoad(picture, p, 0).w / F.deep;
    var r : Point;
    if (near_ > 0.0) {
        let ray = F.ahead + (F.right * (f32(p.x) + 0.5 - axis_of(F).x) + F.up * (axis_of(F).y - f32(p.y) - 0.5)) / F.focal;
        let rel = ray / near_ + F.eye_rest;
        let steps = floor(rel / F.unit);
        r.at = F.eye_at + vec3i(steps);
        r.rest = rel - steps * F.unit;
        r.there = 1u;
        let o = textureLoad(offsets, p, 0);
        r.n = normalize(unpack4x8snorm(o.y).xyz);
        r.cell = f32(o.x >> 24u) / 16.0 / (near_ * F.focal);       // the splats' spacing, as shade.wgsl stores it
        r.px = p.x | (p.y << 16u);
    }
    return r;
}

@compute @workgroup_size(8, 8)
fn remember(@builtin(global_invocation_id) id: vec3u) {
    let across = u32(F.width) / APART;
    if (id.x >= across || id.y >= u32(F.height) / APART) { return; }
    points[id.y * across + id.x] = shown_at(id.xy * APART + APART / 2u);
}

@compute @workgroup_size(64)
fn ask(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&points)) { return; }
    let p = points[id.x];
    if (p.there == 0u) { answers[id.x] = vec4f(-1.0); return; }
    let rel = from_eye(F, p.at) + p.rest;
    var free = 0.0;
    if (dot(p.n, F.sun) > 0.0) { free = sun_free(rel, p.n, p.cell, 12u); }
    let sky = sky_on(rel, p.n, vec3f(1.0, 0.0, 0.0), vec3f(1.0), vec3f(0.0), vec3f(0.0));
    answers[id.x] = vec4f(free, answers[id.x].y, sky.share, answers[id.x].w);
}

// Texels of the sun's charts far under all eight round them, on each layer, and from 64 on how much of a layer holds anything. Each
// is a spot of light in a shadow (`depth` in chart-sun.wgsl closes them).
@group(0) @binding(13) var<storage, read_write> counts : array<atomic<u32>>;
@compute @workgroup_size(8, 8)
fn pinholes(@builtin(global_invocation_id) id: vec3u) {
    let p = vec2i(id.xy);
    if (any(p < vec2i(1)) || any(p > vec2i(i32(SUN_SIZE) - 2)) || id.z >= textureNumLayers(depths)) { return; }
    let here = textureLoad(depths, p, id.z, 0);
    if (here > 0.0) { atomicAdd(&counts[64u + id.z], 1u); }
    for (var k = 0; k < 9; k++) {
        if (k != 4 && textureLoad(depths, p + vec2i(k % 3, k / 3) - 1, id.z, 0) <= here + 4.0 / f32(SUN_SIZE) + 0.00005) { return; }
    }
    atomicAdd(&counts[id.z], 1u);
}

// How buried the sky light took each place to be, how far the highest top of the four texels round it stands over
// it (in texels of the smallest chart from above that holds it), how far the surface faces up, and its share of sky.
// Buried with nothing standing over it, or on a vertical wall, the roof was a larger chart's top come down or dilated.
@compute @workgroup_size(64)
fn buried(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&points)) { return; }
    let p = points[id.x];
    if (p.there == 0u) { answers[id.x] = vec4f(-1.0); return; }
    let rel = from_eye(F, p.at) + p.rest;
    let sky = sky_on(rel, p.n, vec3f(1.0, 0.0, 0.0), vec3f(1.0), vec3f(0.0), vec3f(0.0));
    let at = from_above(rel);
    let size = log2(max(max(length(rel) * 1.3, F.deep * 1.5) / FIRST_HALF, 1.0));
    var l = max(u32(floor(size)) + 1u, F.charts_from);
    let end = min(F.charts_from + TOP_CHARTS, 27u);
    while (l < end && out_of_top(l, at)) { l++; }
    var over = -99.0;
    if (l < end) {
        let row = top_row(top_of(l));
        let q = on_top(row, at);
        let base = vec2i(floor(q.xy * f32(TOP_SIZE) - 0.5));
        for (var i = 0; i < 4; i++) {
            let t = textureLoad(tops, clamp(base + vec2i(i & 1, i >> 1), vec2i(0), vec2i(i32(TOP_SIZE) - 1)), layer_in(row), 0);
            if (t.y > 0.5) { over = max(over, (t.x / t.y + 0.5 - q.z) * f32(TOP_SIZE)); }
        }
    }
    answers[id.x] = vec4f(sky.buried, over, dot(p.n, normalize(rel - F.middle)), sky.share);
}

// Light on each remembered point in the picture (`r + g + b`, `r`, `b`), and how much of the sun is free, so a check can
// compare shaded snow close to a boulder with shaded snow further out.
@compute @workgroup_size(64)
fn lit_at(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&points)) { return; }
    let p = points[id.x];
    if (p.there == 0u) { answers[id.x] = vec4f(-1.0); return; }
    let rel = from_eye(F, p.at) + p.rest;
    var free = 0.0;
    if (dot(p.n, F.sun) > 0.0) { free = sun_free(rel, p.n, p.cell, 12u); }
    let xy = vec2i(i32(p.px & 0xffffu), i32(p.px >> 16u));
    let c = textureLoad(picture, xy, 0);
    answers[id.x] = vec4f(free, c.r + c.g + c.b, c.r, c.b);
}

fn sun_at(p: vec2i) -> f32 {
    if (any(p < vec2i(0)) || any(p >= vec2i(i32(F.width), i32(F.height)))) { return 1.0; }
    let q = shown_at(vec2u(p));
    if (q.there == 0u) { return 1.0; }
    if (dot(q.n, F.sun) <= 0.0) { return 0.0; }
    return sun_free(from_eye(F, q.at) + q.rest, q.n, q.cell, 12u);
}

// Specks of sun in a shadow, in the box `part` (x0, y0, x1, y1) of the picture: pixels the charts give sun, while those
// twelve pixels off have none on at least seven of eight sides, and a ray to the sun is blocked however it is lifted. They
// are pinholes between steep or thinned splats on a sun chart. Judged by the sun and not by how bright the pixel is, which
// changes with the sky and with what the ground throws back.
const SPECK = 0.05;     // of the sun: less than this nobody sees
@group(0) @binding(14) var<uniform> part : vec4u;
@compute @workgroup_size(8, 8)
fn specks(@builtin(global_invocation_id) id: vec3u) {
    let p = vec2i(id.xy + part.xy);
    if (any(p >= vec2i(part.zw))) { return; }
    let here = shown_at(vec2u(p));
    if (here.there == 0u || dot(here.n, F.sun) <= 0.0 || sun_at(p) < SPECK) { return; }
    let steps = array<vec2i, 8>(
        vec2i(12, 0), vec2i(-12, 0), vec2i(0, 12), vec2i(0, -12),
        vec2i(9, 9), vec2i(-9, 9), vec2i(9, -9), vec2i(-9, -9)
    );
    var dark = 0;
    for (var k = 0; k < 8; k++) {
        if (sun_at(p + steps[k]) < 0.01) { dark++; }
        if (k - dark >= 1) { return; }
    }
    let rel = from_eye(F, here.at) + here.rest;
    let cell = leaf_at(rel).edge / 16.0;
    if (march(rel + here.n * (3.0 * cell), F.sun, 0.0, 1e6, 1.0).t < 0.0
        || march(rel + F.sun * (3.0 * cell / max(dot(here.n, F.sun), 0.01)), F.sun, 0.0, 1e6, 1.0).t < 0.0) { return; }
    let slot = ((u32(p.y) / 4u) * (u32(F.width) / 4u) + u32(p.x) / 4u) % arrayLength(&answers);
    answers[slot].x = 1.0;
}

// The share of all a place faces that is sky, by 48 rays, for one point in eight.
@compute @workgroup_size(64)
fn march_all(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x * 8u + part.x / 6u;
    if (index >= arrayLength(&points)) { return; }
    let p = points[index];
    if (p.there == 0u) { return; }
    if (part.x % 6u == 0u) { answers[index].w = 0.0; }
    let rel = from_eye(F, p.at) + p.rest;
    let up = normalize(rel - F.middle);
    let cell = leaf_at(rel).edge / 16.0;
    let b = beside(p.n);
    var seen_ = 0.0;
    for (var k = part.x % 6u; k < 48u; k += 6u) {
        let r = sqrt((f32(k) + 0.5) / 48.0);
        let turn = f32(k) * 2.39996;
        let ray = b * (r * vec2f(cos(turn), sin(turn))) + p.n * sqrt(1.0 - r * r);
        if (dot(ray, up) <= 0.0) { continue; }
        if (march(rel + p.n * (2.0 * cell), ray, 0.0, 2e5, 1.0).t < 0.0) { seen_ += 1.0; }
    }
    answers[index].w += seen_ / 48.0;
}

@compute @workgroup_size(64)
fn march_there(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&points)) { return; }
    let p = points[id.x];
    if (p.there == 0u) { return; }
    let rel = from_eye(F, p.at) + p.rest;
    var free = 0.0;
    if (dot(p.n, F.sun) > 0.0) {
        // The march knows the ground as its bricks' parents have it, good to a cell or two. Lifted that far the way the
        // place faces, it also moves across the light and out of the thin end of a far shadow; raised as far over its
        // ground towards the sun only, it leaves out what stands close. Shut if either is.
        let cell = leaf_at(rel).edge / 16.0;
        let ahead = 3.0 * cell / max(dot(p.n, F.sun), 0.01);
        let shut = march(rel + p.n * (3.0 * cell), F.sun, 0.0, 1e6, 1.0).t > 0.0
            || march(rel + F.sun * ahead, F.sun, 0.0, 1e6, 1.0).t > 0.0;
        free = select(1.0, 0.0, shut);
    }
    answers[id.x].y = free;
}
