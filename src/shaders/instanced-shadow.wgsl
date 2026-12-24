//! uses chart
// WHY: injects GPU-instanced hero glTF ships & oak trees directly into mote's planetary sun shadow
// charts so real photogrammetry vessels and multi-card oak canopies cast crisp ground shadows.

struct ShadowBatchUniform {
    batch_rel   : vec4f, // batchAnchor - eye
    chart_index : vec4u, // x = chartIndex
}

@group(0) @binding(0) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(1) var<storage, read_write> heights : array<atomic<u32>>;
@group(0) @binding(2) var<uniform> SB : ShadowBatchUniform;

struct InstShadowOut {
    @builtin(position) pos : vec4f,
    @location(0) rel : vec3f,
    @location(1) z : f32,
    @location(2) @interpolate(flat) which : u32,
}

@vertex
fn vs_shadow(
    @location(0) pos : vec3f,
    @location(4) inst_pos_scale : vec4f,
    @location(5) inst_right_ph  : vec4f,
    @location(6) inst_up_ys     : vec4f,
    @location(7) inst_fwd_tint  : vec4f,
) -> InstShadowOut {
    let sc = inst_pos_scale.w;
    let ys = sc * inst_up_ys.w;
    let lp = vec3f(pos.x * sc, pos.y * ys, pos.z * sc);
    let rel = SB.batch_rel.xyz + inst_pos_scale.xyz + inst_right_ph.xyz * lp.x + inst_up_ys.xyz * lp.y + inst_fwd_tint.xyz * lp.z;
    let which = SB.chart_index.x;
    let c = charts[which];
    let p = on_chart(c, rel);
    var out : InstShadowOut;
    out.pos = vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, p.z, 1.0);
    out.rel = rel;
    out.z = p.z;
    out.which = which;
    return out;
}

@fragment
fn fs_shadow(in: InstShadowOut) {
    let c = charts[in.which];
    if (c.half_ <= 0.0 || c.room == NOT_DUE) { discard; }
    if (in.z <= 0.0001 || in.z >= 0.9999) { discard; }
    if (c.hole > 0.5 && length(in.rel + c.offset) < 0.48 * OVERLAP * c.half_) { discard; }
    let px = vec2u(in.pos.xy);
    if (px.x >= SUN_SIZE || px.y >= SUN_SIZE) { return; }
    atomicMax(&heights[first_of(c.room) + px.y * SUN_SIZE + px.x], pack_height(in.z, c.room));
}
