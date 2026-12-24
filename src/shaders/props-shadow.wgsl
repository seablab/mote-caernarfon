//! uses chart
// WHY: rasterizes opaque spawned 3D props directly into mote's sun shadow height charts so
// buildings, bridges, watchtowers, pine trees, and landed starships cast real planetary sun
// shadows across the 12M+ Gaussian-splat terrain as the sun moves from dawn to dusk.

@group(0) @binding(0) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(1) var<storage, read_write> heights : array<atomic<u32>>;

struct ShadowOut {
    @builtin(position) pos : vec4f,
    @location(0) rel : vec3f,
    @location(1) z : f32,
    @location(2) @interpolate(flat) which : u32,
}

@vertex
fn vs_shadow(@location(0) rel: vec3f, @builtin(instance_index) which: u32) -> ShadowOut {
    let c = charts[which];
    let p = on_chart(c, rel);
    var out : ShadowOut;
    // Unclamped p.z lets WebGPU clip cleanly to [0, 1] matching the chart's exact depth slice.
    out.pos = vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, p.z, 1.0);
    out.rel = rel;
    out.z = p.z;
    out.which = which;
    return out;
}

@fragment
fn fs_shadow(in: ShadowOut) {
    let c = charts[in.which];
    if (c.half_ <= 0.0 || c.room == NOT_DUE) { discard; }
    if (in.z <= 0.0001 || in.z >= 0.9999) { discard; }
    // Respect mote's nested chart ring rule (`chart-cut.wgsl`): never pollute a coarser chart's
    // inner hole where sun.wgsl drops self-shadow bias (`own = 0`).
    if (c.hole > 0.5 && length(in.rel + c.offset) < 0.48 * OVERLAP * c.half_) { discard; }
    let px = vec2u(in.pos.xy);
    if (px.x >= SUN_SIZE || px.y >= SUN_SIZE) { return; }
    atomicMax(&heights[first_of(c.room) + px.y * SUN_SIZE + px.x], pack_height(in.z, c.room));
}
