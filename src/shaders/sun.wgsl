// WHY: how much of the sun a place sees, read from the charts. Whoever uses this file declares `charts`, `depths`
// and `tiles`, `level_` (a linear sampler) and `nearer` (a comparing one, 'less').

const TAU = 6.2831853;

// How much of the sun's disc is free, 0 to 1. `rel` is seen from the eye, `n` is the way the ground faces there, `cell` how
// large the ground's own cells are there, metres. A chart may be a few frames older than the ground: whatever has become
// finer or coarser since lies up to a cell or two off what the chart holds, and must not shade itself.
fn sun_free(rel: vec3f, n: vec3f, cell: f32, taps: u32) -> f32 {
    var free_now = 1.0;
    var free_was = 1.0;
    var w_sum = 0.0;
    var d_sum = 0.0;
    // Where the light grazes a surface, the surface shades its own edge, and by how much depends on the texel. Lifted
    // further off it there, the edge of light on a stone stays put when the stone goes into a coarser chart.
    let graze = sqrt(max(0.0, 1.0 - dot(n, F.sun) * dot(n, F.sun)));
    let lift = SUN_BIAS * (1.0 + GRAZE * graze);
    let fit = u32(max(0, i32(ceil(log2(max(F.radius * cell * f32(SUN_SIZE) / (96.0 * FIRST_HALF), 1.0))))));
    // The old and new charts are combined before blending between them: blending each chart first flashed 50 % sun
    // midway through every handoff where a stone or hill moved from one chart into the next while zooming. One call site
    // to `free_in` keeps the inlined shade program small enough for full warp occupancy.
    for (var k = 0u; k < SUN_CHARTS; k++) {
        let c = charts[k];
        let was = charts[ALL_CHARTS + k];
        let retiring = was.half_ > 0.0 && (c.half_ == 0.0 || was.level != c.level);
        if (c.half_ <= 0.0 && !retiring) { continue; }
        var now_k = 1.0;
        var has_was = false;
        var in_ring = 1.0;
        if (!retiring && c.shown < 1.0 && was.half_ > 0.0 && was.level == c.level) {
            has_was = true;
            let exposed = was.hole > 0.5 && length(c.offset - was.offset) > 0.20 * was.half_;
            in_ring = select(1.0, smoothstep(0.20 * was.half_, 0.28 * was.half_, length(rel + was.offset)), exposed);
        }
        let passes = select(1u, 2u, retiring || has_was);
        for (var pass_ = select(0u, 1u, retiring); pass_ < passes; pass_++) {
            let use_was = pass_ == 1u;
            let val = free_in(charts[select(k, ALL_CHARTS + k, use_was)], select(k, was.room, use_was), rel, n, cell, lift, fit, taps);
            if (!use_was) {
                now_k = val;
                free_now = min(free_now, now_k);
                if (c.shown >= 1.0) {
                    free_was = min(free_was, now_k);
                } else if (!has_was) {
                    let diff = 1.0 - now_k;
                    w_sum += diff * c.shown;
                    d_sum += diff;
                }
            } else if (retiring) {
                let diff = 1.0 - val;
                w_sum += diff * (1.0 - was.shown);
                d_sum += diff;
                free_was = min(free_was, val);
            } else {
                let was_k = mix(now_k, val, in_ring);
                let diff = abs(now_k - was_k);
                w_sum += diff * c.shown;
                d_sum += diff;
                free_was = min(free_was, was_k);
            }
        }
        if (free_now <= 0.0 && free_was <= 0.0) { return 0.0; }
    }
    let blend = select(1.0, w_sum / d_sum, d_sum > 1e-4);
    return mix(free_was, free_now, blend);
}

// The same on one chart, kept in `layer`.
fn free_in(c: Chart, layer: u32, rel: vec3f, n: vec3f, cell: f32, lift: f32, fit: u32, taps: u32) -> f32 {
    let p_base = on_chart(c, rel);
    if (any(p_base.xy < vec2f(-0.04)) || any(p_base.xy > vec2f(1.04)) || p_base.z >= 1.01) { return 1.0; }
    // A little off the ground, or it would shade itself: by a texel or so, in the charts that hold the ground here. A chart
    // holds the bricks of its own ring only, and the ring of a larger one starts further out: from there this place is far
    // inside, and only throws back what lies further out. Lifted by that chart's texels, a stone rose out of the thin end
    // of a hill's shadow and shone.
    let inner = OVERLAP * 0.5 * c.half_;
    let handoff = c.hole > 0.5 && c.level > fit;
    let own = select(1.0, smoothstep(0.35 * inner, 0.95 * inner, length(rel + c.offset)), handoff);
    let off = own * max(lift * c.texel, OWN_CELLS * cell);
    let n_xy = vec2f(dot(n, c.right), dot(n, c.up));
    let facing = dot(n, c.towards);
    let lean = -own * n_xy / max(facing, 0.05);
    let drift = vec2f(dot(F.sun, c.right), dot(F.sun, c.up)) / max(dot(F.sun, c.towards), 0.5);
    let across = off * sqrt(max(0.0, 1.0 - facing * facing)) / c.texel;
    let asked = smoothstep(0.15, 0.3, across);
    let inv_span = 1.0 / (2.0 * c.half_);
    let p_lifted = p_base + vec3f(n_xy, facing) * (off * inv_span);
    let along_z = own * max(SUN_BIAS * c.texel, OWN_CELLS * cell) / max(facing, 0.025) * inv_span;
    var worst = 0.0;
    for (var ask = 0u; ask < 2u; ask++) {
        let p = select(p_lifted, vec3f(p_base.xy, p_base.z + along_z), ask == 1u);
        let s = shut_at(c, layer, p, lean, drift, taps, handoff);
        worst = max(worst, select(1.0, asked, ask == 1u) * s);
        if (worst >= 1.0 || asked <= 0.0) { break; }
    }
    return 1.0 - worst;
}

// A shadow looked up over 4 x 4 texels with the weights of a cubic B-spline, from four of the card's own bilinear compares.
// Two texels alone left a kink at every texel's edge, and far shadows showed the squares. One compare in a small loop,
// so the program stays small in registers.
fn cubic_shut(uv: vec2f, layer: u32, z_tap: f32, lean: vec2f, z_cut: f32) -> f32 {
    let tc = uv * f32(SUN_SIZE) - 0.5;
    let base = floor(tc);
    let f = tc - base;
    let om = 1.0 - f;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = om * om * om * (1.0 / 6.0);
    let w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    let w3 = f3 * (1.0 / 6.0);
    let g0 = w0 + w1;
    let g1 = 1.0 - g0;
    let inv = 1.0 / f32(SUN_SIZE);
    let uv0 = (base - 0.5 + w1 / g0) * inv;
    let uv1 = (base + 1.5 + w3 / max(g1, vec2f(1e-5))) * inv;
    var sum = 0.0;
    for (var q = 0u; q < 4u; q++) {
        let cx = (q & 1u) != 0u;
        let cy = q >= 2u;
        let p_q = vec2f(select(uv0.x, uv1.x, cx), select(uv0.y, uv1.y, cy));
        let w_q = select(g0.x, g1.x, cx) * select(g0.y, g1.y, cy);
        sum += w_q * textureSampleCompareLevel(depths, nearer, p_q, layer, max(z_tap + dot(p_q - uv, lean), z_cut));
    }
    return sum;
}

const TRI_DIRS = array<vec2f, 3>(
    vec2f(0.9460423, 0.3240430), vec2f(-0.7536502, 0.6572757), vec2f(-0.1923921, -0.9813187)
);

// How much of the sun is shut out at `p` on a chart, 0 to 1.
fn shut_at(c: Chart, layer: u32, p: vec3f, lean: vec2f, drift: vec2f, taps: u32, handoff: bool) -> f32 {
    if (any(p.xy < vec2f(0.0)) || any(p.xy > vec2f(1.0)) || p.z >= 1.0) { return 0.0; }
    let z = max(p.z, 0.00005);
    let near_ = textureLoad(tiles, vec2i(p.xy * f32(SUN_SIZE / TILE)), layer, 0);
    if (near_.x <= z) { return 0.0; }
    // Near or inside the hole in this chart the next smaller one holds every brick, at twice the detail, while bricks that
    // split across the edge of the hole tear the surface this one has. So inside `LEFT_TO_NEXT` only what stands beyond
    // `HELD_BY_NEXT` may shut the light out (`z_exit`), and between the two what stands close fades in.
    let q = (vec3f(p.xy, z) - 0.5) * 2.0;
    let r_here = length(q);
    let in_hole = handoff && r_here < HELD_BY_NEXT;
    let z_exit = select(z, max(z, 0.5 + 0.5 * sqrt(max(0.0, HELD_BY_NEXT * HELD_BY_NEXT - dot(q.xy, q.xy)))), in_hole);
    if (in_hole && r_here <= LEFT_TO_NEXT && near_.x <= z_exit) { return 0.0; }
    if (near_.y > z_exit + 0.001) { return 1.0; }
    let high = textureSampleLevel(tiles, level_, p.xy, layer, 0.0).x;
    let cap = 3.0 / f32(SUN_SIZE);
    let gentle = 1.0 - smoothstep(0.005, 0.009, length(drift));
    let shift = clamp(drift * (gentle * max(0.0, high - z)), vec2f(-cap), vec2f(cap));
    let dz = max(0.0, high - z) * f32(SUN_SIZE);
    let solar_r = clamp(SUN_WIDTH * dz, 0.0, 9.6);
    let reach = max(solar_r, 1.58) / f32(SUN_SIZE);
    let max_lean_r = mix(1.5, 9.0, smoothstep(512.0, 1024.0, c.half_)) / f32(SUN_SIZE);

    if (taps < 12u) {
        var s_fast = 0.0;
        let z_base = select(z, z_exit, in_hole && r_here <= LEFT_TO_NEXT);
        for (var i = 0u; i < taps; i++) {
            let turn = f32(i) * 2.39996;
            let off = vec2f(cos(turn), sin(turn)) * (reach * sqrt((f32(i) + 0.5) / f32(taps)));
            let b_off = off / max(1.0, length(off) / max_lean_r);
            s_fast += textureSampleCompareLevel(depths, nearer, p.xy + shift + off, layer, max(z + dot(b_off, lean), z_base));
        }
        return s_fast / f32(taps);
    }

    let blend_hole = in_hole && r_here > LEFT_TO_NEXT;
    let z_cut = select(z, z_exit, in_hole && !blend_hole);
    let middle = p.xy + shift;
    // A smooth look-up over 4 x 4 texels (four compares) for sharp edges, and a ring of eight round it for wide ones. Where
    // nothing shuts the light out that ends after 7 compares; else it takes 12 to 15, or 18 where two charts hand over.
    let c0 = cubic_shut(middle, layer, z, lean, z_cut);
    let w_ring = mix(0.74, 0.90, smoothstep(0.8, 2.2, solar_r));
    if (!blend_hole && solar_r <= 2.4 && c0 <= 0.0) {
        var p_sum = 0.0;
        let b_r = min(reach, max_lean_r);
        for (var j = 0u; j < 3u; j++) {
            let d = TRI_DIRS[j];
            p_sum += textureSampleCompareLevel(depths, nearer, middle + d * reach, layer, max(z + dot(d * b_r, lean), z_cut));
        }
        if (p_sum <= 0.0) { return 0.0; }
    }
    var ring = 0.0;
    var far_sum = 0.0;
    if (blend_hole) { far_sum = cubic_shut(middle, layer, z, lean, z_exit); }
    for (var i = 0u; i < 8u; i++) {
        let turn = f32(i) * 2.39996;
        let off = vec2f(cos(turn), sin(turn)) * (reach * sqrt((f32(i) + 1.0) / 8.5));
        let b_off = off / max(1.0, length(off) / max_lean_r);
        let z_tap = z + dot(b_off, lean);
        ring += textureSampleCompareLevel(depths, nearer, middle + off, layer, max(z_tap, z_cut));
        if (blend_hole && (i & 3u) == 0u) {
            far_sum += textureSampleCompareLevel(depths, nearer, middle + off, layer, max(z_tap, z_exit));
        }
    }
    var shut = c0 * (1.0 - w_ring) + (ring * 0.125) * w_ring;
    if (blend_hole && shut > 0.0) {
        let far_shut = far_sum * (1.0 / 3.0);
        shut = mix(min(shut, far_shut), shut, smoothstep(LEFT_TO_NEXT, HELD_BY_NEXT, r_here));
    }
    return shut;
}

const SUN_BIAS = 1.6;       // texels
const GRAZE = 2.0;          // times more where the light grazes
const HELD_BY_NEXT = 0.38;  // of a chart's half: the next smaller chart holds every brick this far from the middle
const LEFT_TO_NEXT = 0.31;  // and this near the middle what stands close is its business alone
const OWN_CELLS = 2.5;      // and at least this many of the ground's own spacings

const S2_WAY = 0.70710678;
const WAYS = array<vec2f, 8>(
    vec2f(1.0, 0.0), vec2f(S2_WAY, S2_WAY), vec2f(0.0, 1.0), vec2f(-S2_WAY, S2_WAY),
    vec2f(-1.0, 0.0), vec2f(-S2_WAY, -S2_WAY), vec2f(0.0, -1.0), vec2f(S2_WAY, -S2_WAY)
);

// Eight ways round, on a chart.
fn way_of(i: u32) -> vec2f { return WAYS[i & 7u]; }
