// WHY: how much of the sky a place sees, and the light of it. Whoever uses this file declares `tops`: the mean height
// of the ground, how much of the texel has any, how much sun falls there, and how high a roof there is over it; and
// `skylines`: how high the surroundings rise in eight directions, as a share of straight up.

struct Skyline { up : vec4f, round_ : vec4f, over : f32, roofed : f32, known : f32 }   // `up`: four ways; `round_`: the four between

fn no_skyline(level: u32) -> bool {
    let c = charts[SUN_CHARTS + level % TOP_CHARTS];
    return c.half_ == 0.0 || c.level != level;
}
// A chart drawn anew comes in from the one before it over a few frames, or the colour of the shade jumped whenever a
// chart was drawn. `look`: which of the two, 0 the new one, 1 the one before.
fn chart_from_above(level: u32, look: u32) -> Chart { return charts[select(0u, ALL_CHARTS, look == 1u) + SUN_CHARTS + level % TOP_CHARTS]; }
fn layer_from_above(level: u32, look: u32) -> u32 { return select(level % TOP_CHARTS, chart_from_above(level, 1u).room, look == 1u); }
fn looks_of(level: u32) -> u32 {
    let c = chart_from_above(level, 0u);
    return select(1u, 2u, c.shown < 1.0 && chart_from_above(level, 1u).half_ > 0.0);
}

fn out_of_top(level: u32, rel: vec3f) -> bool {
    if (no_skyline(level)) { return true; }
    let c = chart_from_above(level, 0u);
    let p = on_chart(c, rel);
    return any(p.xy < vec2f(0.03)) || any(p.xy > vec2f(0.97)) || length(rel + c.offset) > 0.88 * c.half_;
}

fn mix_skyline(a: Skyline, b: Skyline, t: f32) -> Skyline {
    let r = mix(a.roofed, b.roofed, t);
    let w = select(t, b.roofed * t / max(r, 1e-4), r > 1e-4);
    return Skyline(mix(a.up, b.up, t), mix(a.round_, b.round_, t), select(0.0, mix(a.over, b.over, w), r > 1e-4), r, mix(a.known, b.known, t));
}

// Height of rock standing well above `z_ref`, and the bilinear share of texels that have such a roof. Keeping ground
// texels out of the sum keeps the roof's true height all the way to its rim instead of ramping it down to zero there;
// bumps of less than 0.2 m on a close wall do not count as a roof.
fn roof_at(xy: vec2f, z_ref: f32, half_: f32, k: u32) -> vec2f {
    let ft = xy * f32(TOP_SIZE) - 0.5;
    let base = vec2i(floor(ft));
    let frac_ = ft - vec2f(base);
    let last_ = vec2i(i32(TOP_SIZE) - 1);
    var sum = 0.0;
    var w = 0.0;
    for (var i = 0; i < 4; i++) {
        let c2 = vec2i(i & 1, i >> 1);
        let t = textureLoad(tops, clamp(base + c2, vec2i(0), last_), k, 0);
        let bw = select(1.0 - frac_.x, frac_.x, c2.x == 1) * select(1.0 - frac_.y, frac_.y, c2.y == 1);
        let has_r = t.w > NO_ROOF + 0.05;
        let has_g = t.y > 0.5;
        if (has_g || has_r) {
            let high = select(t.w, select(t.x / t.y, max(t.x / t.y, t.w), has_r), has_g);
            let dz = high + 0.5 - z_ref;
            let is_roof = smoothstep(3.0, 6.0, dz * f32(TOP_SIZE)) * smoothstep(0.08, 0.20, dz * 2.0 * half_);
            sum += bw * is_roof * high;
            w += bw * is_roof;
        }
    }
    return vec2f(select(NO_ROOF, sum / w, w > 1e-4), clamp(w, 0.0, 1.0));
}

fn look_in(level: u32, look: u32, rel: vec3f, n: vec3f, ask_roof: bool) -> Skyline {
    let k = layer_from_above(level, look);
    let c = chart_from_above(level, look);
    // Beside a wall, not in it: a texel from above holds a wall's top, so on a steep face it is asked further out. Taken
    // close, the test for a roof went one way in one column and the other way in the next, and the wall had spikes.
    let steep = 1.0 - clamp(dot(n, c.towards), 0.0, 1.0);
    let own_p = on_chart(c, rel);
    let p = on_chart(c, rel + n * ((1.5 + 3.0 * steep) * c.texel));
    let top = textureSampleLevel(tops, level_, p.xy, k, 0.0);
    var up = textureSampleLevel(skylines, level_, p.xy, k * 2u, 0.0);
    var round_ = textureSampleLevel(skylines, level_, p.xy, k * 2u + 1u, 0.0);
    let ground_z = top.x / max(top.y, 0.01) + 0.5;
    let rise_m = (own_p.z - ground_z) * 2.0 * c.half_;
    let above = min(max(rise_m - 0.20, 0.0) / 2.5, 0.48 + max(rise_m - 1.4, 0.0) / 45.0) * smoothstep(0.30, 0.65, steep);
    if (above > 0.0 && top.y > 0.5) {
        up = atan(max(tan(min(up, vec4f(0.99)) * (0.25 * TAU)) - above, vec4f(0.0))) * (4.0 / TAU);
        round_ = atan(max(tan(min(round_, vec4f(0.99)) * (0.25 * TAU)) - above, vec4f(0.0))) * (4.0 / TAU);
    }
    var r = vec2f(NO_ROOF, 0.0);
    if (ask_roof) { r = roof_at(p.xy, p.z, c.half_, k); }
    let over = select(0.0, clamp((r.x + 0.5 - own_p.z) * 2.0 * c.half_, 0.0, 600.0), r.y > 1e-4);
    let ball = 1.0 - smoothstep(0.76, 0.88, length(rel + c.offset) / c.half_);
    return Skyline(up, round_, over, r.y, top.y * ball);
}

fn look_up(level: u32, rel: vec3f, n: vec3f, ask_roof: bool) -> Skyline {
    var l = level;
    let end = min(F.charts_from + TOP_CHARTS, 27u);
    while (l < end && out_of_top(l, rel)) { l++; }
    if (l >= end) { return Skyline(vec4f(0.0), vec4f(0.0), 0.0, 0.0, 1.0); }
    let now = look_in(l, 0u, rel, n, ask_roof);
    let t = chart_from_above(l, 0u).shown;
    if (t >= 1.0) { return now; }
    var old = Skyline(vec4f(0.0), vec4f(0.0), 0.0, 0.0, 1.0);
    var has_old = false;
    if (l + 1u < end && !out_of_top(l + 1u, rel)) {
        old = look_in(l + 1u, 0u, rel, n, ask_roof);
        has_old = true;
    }
    if (looks_of(l) == 2u) {
        let cw = chart_from_above(l, 1u);
        let p_was = on_chart(cw, rel);
        if (all(p_was.xy >= vec2f(0.02)) && all(p_was.xy <= vec2f(0.98)) && length(rel + cw.offset) < 0.88 * cw.half_) {
            let was = look_in(l, 1u, rel, n, ask_roof);
            if (has_old) { old = mix_skyline(old, was, clamp(was.known, 0.0, 1.0)); }
            else { old = was; }
            has_old = true;
        }
    }
    if (has_old) { return mix_skyline(old, now, t); }
    return Skyline(now.up * t, now.round_ * t, now.over, now.roofed * t, mix(1.0, now.known, t));
}
// `want` may lie between two charts, so there is no edge where one ends.
fn look_between(want: f32, rel: vec3f, n: vec3f, ask_roof: bool) -> Skyline {
    let x = min(want, f32(min(F.charts_from + TOP_CHARTS, 27u)) - 2.0);
    let a = look_up(u32(x), rel, n, ask_roof);
    let t = fract(x);
    if (t <= 0.0) { return a; }
    let b = look_up(u32(x) + 1u, rel, n, ask_roof);
    return mix_skyline(a, b, t);
}

// How much sun falls on the ground around, from a few steps away to a few hundred. A cliff sees far, a pebble does
// not, and looking at one size only left black rims wherever the sizes changed. Never more than falls close by: the
// rock that hides the sky from a place lies close, and a stone in the shadow of a hill shone below with the light of
// the sunny slopes beyond.
fn glow_around(want: f32, near_: f32, rel: vec3f, n: vec3f, flat_open: bool) -> f32 {
    var sum = 0.0;
    var all_ = 0.0;
    let last = min(F.charts_from + TOP_CHARTS - 1u, 26u);
    for (var level = (u32(want) + 2u) & ~1u; level <= min(last, u32(want) + 10u); level += 2u) {
        let top = glow_at(level, rel, n);
        let d = f32(level) - want;
        let w = smoothstep(1.0, 3.0, d) * (1.0 - smoothstep(7.0, 10.0, d));
        sum += top.x * w;
        all_ += top.y * w;
    }
    let far_glow = mix(0.5, sum / max(all_, 1e-3), clamp(all_ * 4.0, 0.0, 1.0));
    if (far_glow <= 1e-3) { return 0.0; }
    // Close by: kept at a steady world scale within two hundred metres so flying into a shadow does not shift the shade,
    // and probed in four compass directions round `rel` rather than along `n`, or craggy facets on a shaded overhang
    // alternated between black and brown according to which way each bump faced.
    let x = clamp(max(near_ + 1.0, 10.0), 1.0, f32(last) - 1.0);
    var close = glow_out(u32(x), rel, flat_open);
    if (fract(x) > 0.0) { close = mix(close, glow_out(u32(x) + 1u, rel, flat_open), fract(x)); }
    // Under a wide overhang the ground close by is hidden from above (`close.y == 0`). How much sun reaches the air just
    // out from the place says it instead, while near an alcove's rim `open_ground` tapers the outside bounce smoothly in.
    let open_ground = smoothstep(0.0, 0.5, close.y);
    var beside = 0.0;
    if (open_ground < 0.99) {
        let reach = FIRST_HALF * exp2(x - 2.0) / f32(TOP_SIZE);
        beside = sun_free(rel + n * reach, F.sun, 0.25 * reach, 4u);
    }
    return min(far_glow, close.x / max(close.y, 1e-3) * open_ground + beside * (1.0 - open_ground));
}
// Sun on the ground, and how much of the texel has any.
fn glow_at(level: u32, rel: vec3f, n: vec3f) -> vec2f {
    if (out_of_top(level, rel) || level >= F.charts_from + TOP_CHARTS) { return vec2f(0.0); }
    let c0 = chart_from_above(level, 0u);
    let now = textureSampleLevel(tops, level_, on_chart(c0, rel + n * (1.5 * c0.texel)).xy, layer_from_above(level, 0u), 0.0).zy;
    if (looks_of(level) == 2u) {
        let c1 = chart_from_above(level, 1u);
        let p1 = on_chart(c1, rel + n * (1.5 * c1.texel));
        if (all(p1.xy >= vec2f(0.02)) && all(p1.xy <= vec2f(0.98))) {
            let was = textureSampleLevel(tops, level_, p1.xy, layer_from_above(level, 1u), 0.0).zy;
            return mix(was, now, c0.shown);
        }
    }
    return now;
}
// The same in a ring of four compass steps round `rel`. Each texel of the four around every step is judged by its own
// height before blending: roof texels standing over `rel` are left out without cutting jagged teeth or normal blotches.
fn glow_ring(c: Chart, k: u32, rel: vec3f, flat_open: bool) -> vec2f {
    let p0 = on_chart(c, rel);
    if (any(p0.xy < vec2f(0.01)) || any(p0.xy > vec2f(0.99))) { return vec2f(0.0); }
    let last_ = vec2i(i32(TOP_SIZE) - 1);
    let step = 2.5 / f32(TOP_SIZE);
    var sum_glow = 0.0;
    var sum_known = 0.0;
    for (var d = 0; d < 4; d++) {
        let off = array<vec2f, 4>(vec2f(step, 0.0), vec2f(-step, 0.0), vec2f(0.0, step), vec2f(0.0, -step))[d];
        let ts = textureSampleLevel(tops, level_, p0.xy + off, k, 0.0);
        if (ts.z <= 1e-4 && ts.y > 0.995 && ts.w <= NO_ROOF + 0.002) {
            if ((ts.x + 0.5 - p0.z) * f32(TOP_SIZE) <= 0.5) { sum_known += ts.y; continue; }
        }
        if ((flat_open || c.half_ >= 1024.0) && ts.y > 0.995 && ts.w <= NO_ROOF + 0.002 && (ts.x + 0.5 - p0.z) * f32(TOP_SIZE) <= 0.35) {
            sum_glow += ts.z;
            sum_known += ts.y;
            continue;
        }
        let ft = (p0.xy + off) * f32(TOP_SIZE) - 0.5;
        let base = vec2i(floor(ft));
        let frac_ = ft - vec2f(base);
        for (var j = 0; j < 4; j++) {
            let c2 = vec2i(j & 1, j >> 1);
            let t = textureLoad(tops, clamp(base + c2, vec2i(0), last_), k, 0);
            let bw = select(1.0 - frac_.x, frac_.x, c2.x == 1) * select(1.0 - frac_.y, frac_.y, c2.y == 1);
            let has_r = t.w > NO_ROOF + 0.05;
            let has_g = t.y > 0.05;
            if (has_g || has_r) {
                let high = select(t.w, select(t.x / t.y, max(t.x / t.y, t.w), has_r), has_g) + 0.5;
                let below = 1.0 - smoothstep(1.0, 3.0, (high - p0.z) * f32(TOP_SIZE));
                sum_glow += bw * below * t.z;
                sum_known += bw * below * t.y;
            }
        }
    }
    return vec2f(sum_glow, sum_known) * 0.25;
}
fn glow_out(level: u32, rel: vec3f, flat_open: bool) -> vec2f {
    var l = level;
    let end = min(F.charts_from + TOP_CHARTS, 27u);
    while (l < end && out_of_top(l, rel)) { l++; }
    if (l >= end) { return vec2f(0.0); }
    let c0 = chart_from_above(l, 0u);
    let now = glow_ring(c0, layer_from_above(l, 0u), rel, flat_open);
    if (c0.shown >= 1.0) { return now; }
    if (looks_of(l) == 2u) {
        let c1 = chart_from_above(l, 1u);
        let p1 = on_chart(c1, rel);
        if (all(p1.xy >= vec2f(0.02)) && all(p1.xy <= vec2f(0.98))) {
            return mix(glow_ring(c1, layer_from_above(l, 1u), rel, flat_open), now, c0.shown);
        }
    }
    if (l + 1u < end && !out_of_top(l + 1u, rel)) {
        return mix(glow_ring(chart_from_above(l + 1u, 0u), layer_from_above(l + 1u, 0u), rel, flat_open), now, c0.shown);
    }
    return mix(vec2f(0.5, 1.0), now, c0.shown);
}

struct RimEdges { up : vec4f, round_ : vec4f, beside : vec3f, under : f32 }

const RIM_STEPS = 6;
const RIM_GROWTH = 1.82;
const RIM_FADE = 0.15;      // of the roof's height: how far in from its edge the light from under a high rock comes in

// How far, in texels, rock stands over the place `r` metres out along `dir`, beyond a hillside slope: below 0 the
// sky is open past the overhang's edge. Independent of the splat's own normal `n`, or ripples in snow under a rock
// drew streaks across the shade.
fn rock_out(c: Chart, k: u32, z: f32, rel: vec3f, dir: vec3f, r: f32) -> f32 {
    let t = textureSampleLevel(tops, level_, on_chart(c, rel + dir * r).xy, k, 0.0);
    let top = max(select(NO_ROOF, t.x / t.y, t.y > 0.01), t.w);
    return ((top + 0.5 - z) * 2.0 * c.half_ - 0.62 * r) / c.texel - 2.0;
}

// The overhang's edge as an elevation angle in each of the eight directions (`up` the four cardinal ways, `round_` the
// four between, matching `Skyline`), and the step `beside` out to the nearest open ground, read from one chart layer.
// Ways where the rock runs on past `max_span` belong to grounded rock or the hill behind an arch, and close smoothly.
fn edges_in(c: Chart, k: u32, rel: vec3f, over: f32) -> RimEdges {
    let here = on_chart(c, rel);
    let z = here.z;
    let r_here = roof_at(here.xy, z, c.half_, k);
    let under = smoothstep(0.35, 0.85, r_here.y) * smoothstep(3.0, 8.0, over / c.texel);
    if (under <= 0.0) { return RimEdges(vec4f(0.25 * TAU), vec4f(0.25 * TAU), vec3f(0.0), 0.0); }
    let e_here = max(rock_out(c, k, z, rel, vec3f(0.0), 0.0), 0.5);
    let reach = 1.25 * pow(RIM_GROWTH, f32(RIM_STEPS - 1)) * c.texel;
    let base_under = mix(0.18, 0.75, smoothstep(1.0, 20.0, over)) * over;
    let max_span = min(reach, mix(0.35, 1.65, smoothstep(1.0, 25.0, over)) * over);
    var nearest = reach;
    var up_e = vec4f(reach);
    var round_e = vec4f(reach);
    for (var i = 0u; i < 8u; i++) {
        let way = way_of(i);
        let dir = c.right * way.x + c.up * way.y;
        var r0 = 0.0;
        var e0 = e_here;
        var far_ = reach;
        var r = 1.25 * c.texel;
        for (var s = 0; s < RIM_STEPS; s++) {
            var e = rock_out(c, k, z, rel, dir, r);
            if (e < 0.0) {
                for (var b = 0; b < 2; b++) {
                    let m = 0.5 * (r0 + r);
                    let em = rock_out(c, k, z, rel, dir, m);
                    if (em < 0.0) { r = m; e = em; } else { r0 = m; e0 = em; }
                }
                far_ = mix(r0, r, clamp(e0 / max(e0 - e, 1e-4), 0.0, 1.0));
                break;
            }
            r0 = r;
            e0 = e;
            r *= RIM_GROWTH;
        }
        nearest = min(nearest, far_);
        if ((i & 1u) == 0u) { up_e[i >> 1u] = far_; } else { round_e[i >> 1u] = far_; }
    }
    // From just outside its edge a high rock is seen as a wall down to the ground, from just inside as a roof with sky
    // below it on the far side. Opened up all at once, that side drew a hard line across the snow.
    let at_rim = (1.0 - smoothstep(0.0, RIM_FADE * over, nearest)) * smoothstep(1.5, 12.0, over);
    var toward = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let way = way_of(i);
        let far_ = select(round_e[i >> 1u], up_e[i >> 1u], (i & 1u) == 0u);
        toward += (c.right * way.x + c.up * way.y) * (1.0 - smoothstep(1.0, 1.5, far_ / max(nearest, 1e-4)));
        let shut = max(smoothstep(0.50 * max_span, max_span, far_), at_rim * smoothstep(1.5, 4.0, far_ / max(nearest, c.texel)));
        let underside = base_under * (1.0 - shut);
        let ang = select(0.0, atan2(underside, max(far_, 1e-4)), underside > 0.0);
        if ((i & 1u) == 0u) { up_e[i >> 1u] = ang; } else { round_e[i >> 1u] = ang; }
    }
    let beside = select(vec3f(0.0), toward / max(length(toward), 1e-4) * (nearest + 1.5 * c.texel), nearest < 0.95 * reach);
    return RimEdges(up_e, round_e, beside, under);
}

fn mix_edges(a: RimEdges, b: RimEdges, t: f32) -> RimEdges {
    return RimEdges(mix(a.up, b.up, t), mix(a.round_, b.round_, t), mix(a.beside, b.beside, t), mix(a.under, b.under, t));
}

fn edges_level(level: u32, rel: vec3f, over: f32) -> RimEdges {
    var l = level;
    let end = min(F.charts_from + TOP_CHARTS, 27u);
    while (l < end && out_of_top(l, rel)) { l++; }
    if (l >= end) { return RimEdges(vec4f(0.25 * TAU), vec4f(0.25 * TAU), vec3f(0.0), 0.0); }
    let c0 = chart_from_above(l, 0u);
    let now = edges_in(c0, layer_from_above(l, 0u), rel, over);
    if (c0.shown >= 1.0) { return now; }
    if (looks_of(l) == 2u) {
        let c1 = chart_from_above(l, 1u);
        let p1 = on_chart(c1, rel);
        if (all(p1.xy >= vec2f(0.02)) && all(p1.xy <= vec2f(0.98)) && length(rel + c1.offset) < 0.88 * c1.half_) {
            return mix_edges(edges_in(c1, layer_from_above(l, 1u), rel, over), now, c0.shown);
        }
    }
    if (l + 1u < end && !out_of_top(l + 1u, rel)) {
        return mix_edges(edges_in(chart_from_above(l + 1u, 0u), layer_from_above(l + 1u, 0u), rel, over), now, c0.shown);
    }
    return mix_edges(RimEdges(vec4f(0.25 * TAU), vec4f(0.25 * TAU), vec3f(0.0), 0.0), now, c0.shown);
}

fn edges_between(want: f32, rel: vec3f, over: f32) -> RimEdges {
    let x = min(want, f32(min(F.charts_from + TOP_CHARTS, 27u)) - 2.0);
    let a = edges_level(u32(x), rel, over);
    let t = fract(x);
    if (t <= 0.0) { return a; }
    let b = edges_level(u32(x) + 1u, rel, over);
    return mix_edges(a, b, t);
}

// `buried`: how far under a rock the place looked from above, 0 to 1, for check-shade.wgsl. `bounce` and `ambient`:
// the sunlit and sky-lit shares of what is not sky, weighted by which way the obstacles around face the sun.
struct Sky { light : vec3f, share : f32, bounce : f32, buried : f32, ambient : f32 }

struct Gathered { light : vec3f, seen : f32, lit_ground : f32, ambient_ground : f32 }

// How much of what faces `n` lies between `lo` and `hi` up from the horizon, one of the eight ways, `high` and `level_part`
// how far `n` faces up and that way.
fn form_of(lo: f32, hi: f32, high: f32, level_part: f32) -> f32 {
    let s = sin(vec2f(lo, hi));
    let c2 = cos(vec2f(lo, hi));
    return max(0.0, high * 0.5 * (s.y * s.y - s.x * s.x) + level_part * 0.5 * ((hi - lo) + (s.y * c2.y - s.x * c2.x))) * (TAU / 8.0);
}

// Sums sky light and the sunlit and ambient shares of surrounding obstacles across the eight compass slices. A wall or
// boulder rising in the sun's direction has its shaded back towards this place, so it reflects ambient sky light only
// and no direct sun: otherwise shade grew lighter right beside the boulder that cast it.
fn gather_dome(around: Skyline, edges: mat2x4f, under: f32, high_roof: f32, c: Chart, n: vec3f, sunward: vec3f, base: vec3f, rise: vec3f, side: vec3f) -> Gathered {
    let high = dot(n, c.towards);
    let sun_up = dot(F.sun, c.towards);
    var light = vec3f(0.0);
    var seen_ = 0.0;
    var lit_ground = 0.0;
    var ambient_ground = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let way = way_of(i);
        let dir = c.right * way.x + c.up * way.y;
        let level_part = dot(n, dir);
        var plane_lo = -0.25 * TAU;
        var plane_hi = 0.25 * TAU;
        if (high >= 0.0) { plane_lo = atan2(-level_part, max(high, 1e-4)); }
        else { plane_hi = atan2(level_part, -high); }
        let whole_i = form_of(plane_lo, plane_hi, high, level_part);
        if (whole_i <= 0.0) { continue; }

        let sky_lo = select(around.round_[i >> 1u], around.up[i >> 1u], (i & 1u) == 0u) * (0.25 * TAU);
        let edge_hi = select(edges[1][i >> 1u], edges[0][i >> 1u], (i & 1u) == 0u);
        let lo = max(sky_lo, plane_lo);
        let hi = min(edge_hi, plane_hi);
        var sky_i = 0.0;
        if (lo < hi) {
            sky_i = select(form_of(lo, hi, high, level_part), whole_i, under <= 0.0 && sky_lo <= plane_lo);
            let d_sun = dot(dir, sunward);
            let open_mid = 0.5 * (lo + plane_hi);
            var col = max(base + rise * sin(open_mid) + side * (d_sun * cos(open_mid)), vec3f(0.0));
            if (high_roof > 0.0) {
                let mid = 0.5 * (lo + hi);
                let c_mid = max(base + rise * sin(mid) + side * (d_sun * cos(mid)), vec3f(0.0));
                col = mix(col, min(c_mid, col * 1.15), high_roof);
            }
            light += col * sky_i;
            seen_ += sky_i;
        }
        let under_roof = under > 0.0 && edge_hi < 0.245 * TAU;
        let window = select(1.0, smoothstep(0.0, 0.04 * TAU, edge_hi - sky_lo), under_roof);
        let under_hi = min(min(sky_lo, edge_hi), plane_hi);
        var wall_i = 0.0;
        if (under <= 0.0) {
            wall_i = max(whole_i - sky_i, 0.0);
        } else if (plane_lo < under_hi) {
            wall_i = form_of(plane_lo, under_hi, high, level_part) * window;
        }
        var lit_wall = wall_i;
        if (under_roof && high > 0.3) {
            let lit_lo = max(plane_lo, 0.0);
            lit_wall = select(0.0, form_of(lit_lo, under_hi, high, level_part) * window, lit_lo < under_hi);
        }
        let roof_i = select(0.0, max(whole_i - sky_i - wall_i, 0.0), under > 0.0);
        if (lit_wall > 0.0) {
            let face_sun = cos(sky_lo) * max(sun_up, 0.0) - sin(sky_lo) * dot(dir, F.sun);
            lit_ground += lit_wall * clamp(face_sun / max(sun_up, 0.15), 0.0, 1.25);
        }
        ambient_ground += wall_i + mix(1.0, 0.45, under) * roof_i;
    }
    return Gathered(light, seen_, lit_ground, ambient_ground);
}

// The light of the sky on ground that faces `n`, and the share of all it faces that is sky. `base`, `rise` and
// `side`: the sky's light is base + rise * (how high) + side * (how far towards the sun's side).
fn sky_on(rel: vec3f, n: vec3f, sunward: vec3f, base: vec3f, rise: vec3f, side: vec3f) -> Sky {
    let up_open = normalize(rel - F.middle);
    let share_open = dot(n, up_open) * 0.5 + 0.5;
    let open_sky = Sky((base + rise * 0.6 + side * dot(n, sunward) * 0.5) * share_open * 0.5 * TAU, share_open, 0.5 * (1.0 - share_open), 0.0, 1.0 - share_open);
    let far_fade = smoothstep(30000.0, 75000.0, max(length(rel), F.deep));
    // The smallest chart that surely holds the place, and the next one when it lies near the edge. Steep rock walls and
    // undersides step smoothly up to a steady world-space floor (`level >= 6.5`, ~35 cm step out) rather than centimetre top
    // charts, which are parallel to the wall and catch its own small crags and bulges as dark gashes that pop on zoom-out.
    let size = log2(max(max(length(rel) * 1.3, F.deep * 1.5) / FIRST_HALF, 1.0));
    let min_chart = max(f32(F.charts_from), log2(max(F.deep, 1e-3) / FIRST_HALF) + 1.0);
    var want = max(size + 1.0, min_chart);
    want = mix(want, max(want, 6.5), smoothstep(0.45, 0.80, 1.0 - clamp(dot(n, up_open), 0.0, 1.0)));
    let end = min(F.charts_from + TOP_CHARTS, 27u);
    while (F.sky_charts != 0u && u32(want) < end && out_of_top(u32(want), rel)) { want = floor(want) + 1.0; }
    if (F.sky_charts == 0u || u32(want) >= end || far_fade >= 1.0) { return open_sky; }
    let c = charts[SUN_CHARTS + u32(want) % TOP_CHARTS];
    // Ground that faces sideways or down looks far out over the rest.
    let wide = want + 6.0 * clamp(1.0 - dot(n, c.towards), 0.0, 1.0);
    let own_level = want;
    let up_facing = smoothstep(0.35, 0.65, dot(n, c.towards));
    var around = Skyline(vec4f(0.0), vec4f(0.0), 0.0, 0.0, 1.0);
    // The underside of a rock, a steep wall still under its own upper bulge, or ground outside a lagging chart's bricks
    // while flying fast, is missing here: move up smoothly to a chart that holds it.
    for (var i = 0; i < 5; i++) {
        around = look_between(want, rel, n, up_facing > 0.0);
        let missing = 1.0 - smoothstep(0.3, 0.7, around.known);
        if (i == 4 || missing <= 0.0) { break; }
        want += missing;
    }
    let unburied = want;
    // A ceiling or steep craggy side of a boulder (`dot(n, c.towards) < 0.35`) already cuts off the sky above its own
    // tangent plane; only upward-facing ground under an overhang needs a separate roof rim.
    let deep = around.roofed * up_facing;
    var buried_out = 0.0;
    var high_roof = 0.0;
    var edges = RimEdges(vec4f(0.25 * TAU), vec4f(0.25 * TAU), vec3f(0.0), 0.0);
    if (deep > 0.12 && around.over > 0.0) {
        let blend = smoothstep(0.12, 0.92, deep);
        high_roof = smoothstep(1.5, 12.0, around.over);
        let roof_scale = around.over * f32(TOP_SIZE) / (2.0 * FIRST_HALF);
        let w_roof = clamp(log2(max(roof_scale / mix(36.0, 15.0, high_roof), 1.0)), min_chart, f32(end) - 1.001);
        let w_sky = clamp(max(unburied, log2(max(roof_scale / 2.5, 1.0))), min_chart, f32(end) - 1.001);
        let rim = edges_between(w_roof, rel, around.over);
        let eff = blend * rim.under;
        buried_out = deep * rim.under;
        if (eff > 0.0) {
            let valley = look_between(mix(unburied, w_sky, high_roof), rel + rim.beside * (1.0 - high_roof), n, false);
            around = mix_skyline(around, valley, eff);
            edges = mix_edges(edges, rim, eff);
        }
    }
    let g = gather_dome(around, mat2x4f(edges.up, edges.round_), edges.under, high_roof, c, n, sunward, base, rise, side);
    var glow = 0.0;
    if (g.lit_ground > 1e-5) { glow = glow_around(max(unburied, wide), own_level, rel, n, dot(n, c.towards) > 0.55 && around.roofed <= 0.01); }
    let inv_pi = 2.0 / TAU;
    let near_sky = Sky(g.light, g.seen * inv_pi, glow * g.lit_ground * inv_pi, buried_out, g.ambient_ground * inv_pi);
    return Sky(mix(near_sky.light, open_sky.light, far_fade), mix(near_sky.share, open_sky.share, far_fade), mix(near_sky.bounce, open_sky.bounce, far_fade), near_sky.buried * (1.0 - far_fade), mix(near_sky.ambient, open_sky.ambient, far_fade));
}
