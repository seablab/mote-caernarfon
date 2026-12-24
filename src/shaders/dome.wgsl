// WHY: how much of the sky a place sees, and the light of it. Whoever uses this file declares `tops`: the mean height
// of the ground, how much of the texel has any, how much sun falls there, and how high a roof there is over it; and
// `skylines`: how high the surroundings rise in eight directions, as a share of straight up.
//
// What costs time here is not the arithmetic. A number read from `charts` by an index costs about as much as a sample of a
// picture, so what a frame knows of its charts beforehand stands in F, a bit for each, and a record is read only where it must
// be. The card gives every thread room for the most that any of them holds at once, and the less that is the more of them run
// while others wait for the charts: so eight ways round are kept in four words. And the compiler writes every call of a function
// out anew: the long ones stand in one loop, called once.

struct Skyline { up : vec4f, round_ : vec4f, over : f32, roofed : f32, known : f32 }   // `up`: four ways; `round_`: the four between

// Eight shares of straight up, 16 bits each: the ones of `up`, and above each in the same word the next on the way round.
fn pack_ways(up: vec4f, round_: vec4f) -> vec4u {
    let low = vec4u(clamp(up, vec4f(0.0), vec4f(1.0)) * 65535.0 + 0.5);
    return low | (vec4u(clamp(round_, vec4f(0.0), vec4f(1.0)) * 65535.0 + 0.5) << vec4u(16u));
}
fn ways_up(w: vec4u) -> vec4f { return vec4f(w & vec4u(0xffffu)) / 65535.0; }
fn ways_round(w: vec4u) -> vec4f { return vec4f(w >> vec4u(16u)) / 65535.0; }
const NO_EDGE = vec4u(0xffffffffu);         // no roof: its edge is straight up

// A chart from above is told by its level. Levels go up to 26, so one step back is enough.
fn top_of(level: u32) -> u32 { return SUN_CHARTS + select(level, level - TOP_CHARTS, level >= TOP_CHARTS); }
fn above_all() -> u32 { return min(F.charts_from + TOP_CHARTS, 27u); }

// All of them share one set of axes. So a place, or the way a surface faces, is turned into these once, and after that every
// look at a chart is one sum. Turned for each look anew, that took 0.04 ms of the shading at a standstill and 0.1 in fast flight.
// The functions below take places as seen from the eye, and ways, along these axes: to the right, up, and `z` towards the sky.
fn from_above(v: vec3f) -> vec3f { return vec3f(dot(v, F.tops_right), dot(v, F.tops_up), dot(v, F.tops_towards)); }

// All a look needs to know of its chart: `eye_on` and `top`, one row of its record.
struct TopRow { eye_on : vec3f, word : u32 }
fn top_row(k: u32) -> TopRow { return TopRow(charts[k].eye_on, charts[k].top); }
fn level_in(r: TopRow) -> u32 { return r.word & 31u; }
fn layer_in(r: TopRow) -> u32 { return (r.word >> 5u) & 31u; }

// The place on the chart: 0 to 1 over its edge, and height over the same length. A chart drawn before the axes last changed leans
// a little against them, 0.0008 radians for each five kilometres flown since. That moves nothing sideways by more than a fifth of
// a texel, but near a wide chart's rim it raises or lowers a place by up to a whole one, and is made good.
fn on_top(r: TopRow, p: vec3f) -> vec3f {
    let lean = vec2f(vec2i(vec2u(r.word << 11u, r.word)) >> vec2u(21u)) * (MOST_LEAN / 1023.0);
    let q = p + r.eye_on;
    let over_edge = bitcast<f32>((127u - level_in(r)) << 23u);
    return vec3f(q.xy, q.z + dot(lean, p.xy)) * over_edge + 0.5;
}

// Is the place outside the ball in which this chart counts, or is there none? For nearly all that is known without its record:
// the eye stands near its middle (F.tops_sure), and the place is not too far from the eye.
fn out_of_top(level: u32, p: vec3f) -> bool {
    let k = top_of(level);
    let near_ = SURE_WITHIN * half_of(level);
    if (((F.tops_sure >> (k - SUN_CHARTS)) & 1u) != 0u && dot(p, p) < near_ * near_) { return false; }
    let r = top_row(k);
    return level_in(r) != level || length(p + r.eye_on) > 0.88 * half_of(level);
}
const SURE_WITHIN = 0.679;      // of its half: 0.88 less the 0.2 that the eye may be from its middle, and a little for rounding

// A chart drawn anew comes in from the one before it over a few frames, or the colour of the shade jumped whenever a
// chart was drawn. The one before is at ALL_CHARTS + its index.
fn shown_of(k: u32) -> f32 {
    if (((F.tops_new >> (k - SUN_CHARTS)) & 1u) == 0u) { return 1.0; }
    return min(charts[k].shown, 1.0);
}
// May the one before be asked: does it hold the place? `ball`: only within its round part.
fn held_before(k: u32, at: vec3f, ball: bool) -> bool {
    let r = top_row(ALL_CHARTS + k);
    if (level_in(r) == NO_TOP) { return false; }
    let p = on_top(r, at);
    return all(p.xy >= vec2f(0.02)) && all(p.xy <= vec2f(0.98)) && (!ball || length(p - 0.5) < 0.44);
}

// Height of rock standing well above `z_ref`, and the bilinear share of texels that have such a roof. Keeping ground
// texels out of the sum keeps the roof's true height all the way to its rim instead of ramping it down to zero there;
// bumps of less than 0.2 m on a close wall do not count as a roof. `across`: of the chart, metres.
fn roof_at(xy: vec2f, z_ref: f32, across: f32, layer: u32) -> vec2f {
    let ft = xy * f32(TOP_SIZE) - 0.5;
    let base = floor(ft);
    // The four texels round the place at once. Asked for in the middle between them, or the card might round to four others.
    let mid = (base + 1.0) / f32(TOP_SIZE);
    let sums = textureGather(0, tops, level_, mid, layer);
    let there = textureGather(1, tops, level_, mid, layer);
    let roofs = textureGather(3, tops, level_, mid, layer);
    let has_g = there > vec4f(0.5);
    let has_r = roofs > vec4f(NO_ROOF + 0.05);
    // Mostly none of them stands three texels above the place, and there is no roof.
    let least = z_ref - 0.5 + 3.0 / f32(TOP_SIZE);
    if (!any((has_g & (sums > least * there)) | (has_r & (roofs > vec4f(least))))) { return vec2f(NO_ROOF, 0.0); }
    let mean = sums / max(there, vec4f(0.5));
    let high = select(roofs, select(mean, max(mean, roofs), has_r), has_g);
    let f = ft - base;
    let dz = high + 0.5 - z_ref;
    let counts = vec4f(1.0 - f.x, f.x, f.x, 1.0 - f.x) * vec4f(f.y, f.y, 1.0 - f.y, 1.0 - f.y)
        * smoothstep(vec4f(3.0), vec4f(6.0), dz * f32(TOP_SIZE)) * smoothstep(vec4f(0.08), vec4f(0.20), dz * across) * vec4f(has_g | has_r);
    let w = dot(counts, vec4f(1.0));
    return vec2f(select(NO_ROOF, dot(counts, high) / w, w > 1e-4), clamp(w, 0.0, 1.0));
}

fn look_in(k: u32, at: vec3f, facing: vec3f, ask_roof: bool) -> Skyline {
    let row = top_row(k);
    let own_p = on_top(row, at);
    let layer = layer_in(row);
    let across = 2.0 * half_of(level_in(row));
    // Beside a wall, not in it: a texel from above holds a wall's top, so on a steep face it is asked further out. Taken
    // close, the test for a roof went one way in one column and the other way in the next, and the wall had spikes.
    let steep = 1.0 - clamp(facing.z, 0.0, 1.0);
    let p = own_p + facing * ((1.5 + 3.0 * steep) / f32(TOP_SIZE));
    let top = textureSampleLevel(tops, level_, p.xy, layer, 0.0);
    var up = textureSampleLevel(skylines, level_, p.xy, layer * 2u, 0.0);
    var round_ = textureSampleLevel(skylines, level_, p.xy, layer * 2u + 1u, 0.0);
    var r = vec2f(NO_ROOF, 0.0);
    if (ask_roof) { r = roof_at(p.xy, p.z, across, layer); }
    let ground_z = top.x / max(top.y, 0.01) + 0.5;
    let rise_m = (own_p.z - ground_z) * across;
    let above = min(max(rise_m - 0.20, 0.0) / 2.5, 0.48 + max(rise_m - 1.4, 0.0) / 45.0) * smoothstep(0.30, 0.65, steep);
    if (above > 0.0 && top.y > 0.5) {
        up = atan(max(tan(min(up, vec4f(0.99)) * (0.25 * TAU)) - above, vec4f(0.0))) * (4.0 / TAU);
        round_ = atan(max(tan(min(round_, vec4f(0.99)) * (0.25 * TAU)) - above, vec4f(0.0))) * (4.0 / TAU);
    }
    let over = select(0.0, clamp((r.x + 0.5 - own_p.z) * across, 0.0, 600.0), r.y > 1e-4);
    let ball = 1.0 - smoothstep(0.76, 0.88, 2.0 * length(own_p - 0.5));
    return Skyline(up, round_, over, r.y, top.y * ball);
}

// `want` may lie between two charts, so there is no edge where one ends. Each of the two may still be coming in: then the one
// before it, and the next larger one, make up the rest. That is up to six looks, taken one after the other in a loop: what each
// of them found is added up at once, and nothing is held for the next.
fn look_between(want: f32, rel: vec3f, facing: vec3f, ask_roof: bool) -> Skyline {
    let end = above_all();
    let x = min(want, f32(end) - 2.0);
    var sum = Skyline(vec4f(0.0), vec4f(0.0), 0.0, 0.0, 0.0);       // `over` counts as much as there is a roof
    for (var part = 0u; part < 2u; part++) {
        var rest = select(1.0 - fract(x), fract(x), part == 1u);
        if (rest <= 0.0) { continue; }
        var level = u32(x) + part;
        while (level < end && out_of_top(level, rel)) { level++; }
        let first = top_of(level);
        // 0: the chart itself. 1: the one before it. 2: the next larger one.
        for (var turn = select(0u, 3u, level >= end); turn < 3u && rest > 0.0; turn++) {
            var weight = rest;
            var k = first;
            if (turn == 0u) {
                weight *= shown_of(first);
                if (weight <= 0.0) { continue; }
            } else if (turn == 1u) {
                if (!held_before(first, rel, true)) { continue; }
                k = ALL_CHARTS + first;
            } else {
                if (level + 1u >= end || out_of_top(level + 1u, rel)) { continue; }
                k = top_of(level + 1u);
            }
            let it = look_in(k, rel, facing, ask_roof);
            // Where the one before knows little of the ground, the next larger one says the rest, if it holds the place.
            if (turn == 1u && level + 1u < end && !out_of_top(level + 1u, rel)) { weight *= clamp(it.known, 0.0, 1.0); }
            sum.up += weight * it.up;
            sum.round_ += weight * it.round_;
            sum.over += weight * it.roofed * it.over;
            sum.roofed += weight * it.roofed;
            sum.known += weight * it.known;
            rest -= weight;
        }
        sum.known += rest;      // nothing there: open sky
    }
    sum.over = select(0.0, sum.over / max(sum.roofed, 1e-4), sum.roofed > 1e-4);
    return sum;
}

// The same for what is asked of a chart in other ways: which one, and how much its answer counts. `turn`: 0 for the chart of a
// level that holds the place, 1 for what stands in for it while it comes in.
struct Look { k : u32, weight : f32 }
const UNSEEN = 0xffffu;         // nothing is known from before
fn one_look(turn: u32, level: u32, share: f32, rel: vec3f, ball: bool) -> Look {
    let k = top_of(level);
    let shown = shown_of(k);
    if (turn == 0u) { return Look(k, share * shown); }
    let rest = share * (1.0 - shown);
    if (rest <= 0.0) { return Look(UNSEEN, 0.0); }
    if (held_before(k, rel, ball)) { return Look(ALL_CHARTS + k, rest); }
    if (level + 1u < above_all() && !out_of_top(level + 1u, rel)) { return Look(top_of(level + 1u), rest); }
    return Look(UNSEEN, rest);
}

// How much sun falls on the ground around, from a few steps away to a few hundred. A cliff sees far, a pebble does
// not, and looking at one size only left black rims wherever the sizes changed. Never more than falls close by: the
// rock that hides the sky from a place lies close, and a stone in the shadow of a hill shone below with the light of
// the sunny slopes beyond.
fn glow_around(want: f32, near_: f32, rel: vec3f, n: vec3f) -> f32 {
    let at = from_above(rel);
    let facing = from_above(n);
    var sum = vec2f(0.0);
    let end = above_all();
    // Every second level, from the first on that counts for anything.
    for (var level = (u32(want) + 3u) & ~1u; level < min(end, u32(want) + 11u); level += 2u) {
        let d = f32(level) - want;
        sum += glow_at(level, at, facing) * (smoothstep(1.0, 3.0, d) * (1.0 - smoothstep(7.0, 10.0, d)));
    }
    let far_glow = mix(0.5, sum.x / max(sum.y, 1e-3), clamp(sum.y * 4.0, 0.0, 1.0));
    if (far_glow <= 1e-3) { return 0.0; }
    // Close by: kept at a steady world scale within two hundred metres so flying into a shadow does not shift the shade,
    // and probed in four compass directions round `rel` rather than along `n`, or craggy facets on a shaded overhang
    // alternated between black and brown according to which way each bump faced.
    let x = clamp(max(near_ + 1.0, 10.0), 1.0, f32(end) - 2.0);
    var close = vec2f(0.0);
    for (var part = 0u; part < 2u; part++) {
        let share = select(1.0 - fract(x), fract(x), part == 1u);
        if (share <= 0.0) { continue; }
        var level = u32(x) + part;
        while (level < end && out_of_top(level, at)) { level++; }
        if (level >= end) { continue; }
        for (var turn = 0u; turn < 2u; turn++) {
            let it = one_look(turn, level, share, at, false);
            if (it.weight <= 0.0) { continue; }
            if (it.k == UNSEEN) { close += it.weight * vec2f(0.5, 1.0); continue; }
            close += it.weight * glow_ring(it.k, at);
        }
    }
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
fn glow_at(level: u32, rel: vec3f, facing: vec3f) -> vec2f {
    if (out_of_top(level, rel)) { return vec2f(0.0); }
    let k = top_of(level);
    let at = rel + facing * (half_of(level) * (3.0 / f32(TOP_SIZE)));       // a texel and a half off the ground
    let row = top_row(k);
    let now = textureSampleLevel(tops, level_, on_top(row, at).xy, layer_in(row), 0.0).zy;
    let shown = shown_of(k);
    if (shown < 1.0) {
        let before = top_row(ALL_CHARTS + k);
        let p = on_top(before, at).xy;
        if (level_in(before) != NO_TOP && all(p >= vec2f(0.02)) && all(p <= vec2f(0.98))) {
            return mix(textureSampleLevel(tops, level_, p, layer_in(before), 0.0).zy, now, shown);
        }
    }
    return now;
}
// The same in a ring of four compass steps round `rel`. Each texel of the four around every step is judged by its own
// height before blending: roof texels standing over `rel` are left out without cutting jagged teeth or normal blotches.
// Mostly there is nothing to judge, and one sample of each step says so: ground on all four texels, no roof, and on the whole
// not PLAIN_RISE texels higher than here. So all four steps are sampled at once, and only what is left is judged, one by one.
fn glow_ring(k: u32, rel: vec3f) -> vec2f {
    let row = top_row(k);
    let here = on_top(row, rel);
    if (any(here.xy < vec2f(0.01)) || any(here.xy > vec2f(0.99))) { return vec2f(0.0); }
    let layer = layer_in(row);
    let step = 2.5 / f32(TOP_SIZE);
    let a = textureSampleLevel(tops, level_, here.xy + vec2f(step, 0.0), layer, 0.0);
    let b = textureSampleLevel(tops, level_, here.xy - vec2f(step, 0.0), layer, 0.0);
    let c = textureSampleLevel(tops, level_, here.xy + vec2f(0.0, step), layer, 0.0);
    let d = textureSampleLevel(tops, level_, here.xy - vec2f(0.0, step), layer, 0.0);
    let ground = vec4f(a.y, b.y, c.y, d.y);
    let rise = (vec4f(a.x, b.x, c.x, d.x) + 0.5 - here.z) * f32(TOP_SIZE);
    let plain = (ground > vec4f(0.995)) & (vec4f(a.w, b.w, c.w, d.w) <= vec4f(NO_ROOF + 0.002)) & (rise <= vec4f(PLAIN_RISE));
    var sum = vec2f(dot(vec4f(plain), vec4f(a.z, b.z, c.z, d.z)), dot(vec4f(plain), ground));
    var left = dot(select(vec4u(1u, 2u, 4u, 8u), vec4u(0u), plain), vec4u(1u));
    while (left != 0u) {
        let i = firstTrailingBit(left);
        left &= left - 1u;
        let way = select(vec2f(0.0, step), vec2f(step, 0.0), i < 2u);
        sum += glow_judged(here.xy + select(way, -way, (i & 1u) == 1u), layer, here.z);
    }
    return sum * 0.25;
}
const PLAIN_RISE = 0.7;     // no pixel is off by more than 0.6 of 255 for it, and 0.0001 on the whole
// Sun on the four texels round a point, each judged by its own height before they are blended.
fn glow_judged(at: vec2f, layer: u32, high_here: f32) -> vec2f {
    let ft = at * f32(TOP_SIZE) - 0.5;
    let base = floor(ft);
    let f = ft - base;
    let mid = (base + 1.0) / f32(TOP_SIZE);         // between the four: see `roof_at`
    let sums = textureGather(0, tops, level_, mid, layer);
    let there = textureGather(1, tops, level_, mid, layer);
    let suns = textureGather(2, tops, level_, mid, layer);
    let roofs = textureGather(3, tops, level_, mid, layer);
    let has_g = there > vec4f(0.05);
    let has_r = roofs > vec4f(NO_ROOF + 0.05);
    let mean = sums / max(there, vec4f(0.05));
    let high = select(roofs, select(mean, max(mean, roofs), has_r), has_g) + 0.5;
    let counts = vec4f(1.0 - f.x, f.x, f.x, 1.0 - f.x) * vec4f(f.y, f.y, 1.0 - f.y, 1.0 - f.y)
        * (1.0 - smoothstep(vec4f(1.0), vec4f(3.0), (high - high_here) * f32(TOP_SIZE))) * vec4f(has_g | has_r);
    return vec2f(dot(counts, suns), dot(counts, there));
}

const RIM_STEPS = 6u;
const RIM_GROWTH = 1.82;
const RIM_START = 1.25;     // texels
const RIM_REACH = RIM_START * RIM_GROWTH * RIM_GROWTH * RIM_GROWTH * RIM_GROWTH * RIM_GROWTH;     // after the last step
const RIM_FADE = 0.15;      // of the roof's height: how far in from its edge the light from under a high rock comes in

// How far, in texels, rock stands over the place `r` texels out along `way`, beyond a hillside slope: below 0 the
// sky is open past the overhang's edge. Independent of the splat's own normal `n`, or ripples in snow under a rock
// drew streaks across the shade.
fn rock_out(layer: u32, here: vec3f, way: vec2f, r: f32) -> f32 {
    let t = textureSampleLevel(tops, level_, here.xy + way * (r / f32(TOP_SIZE)), layer, 0.0);
    let top = max(select(NO_ROOF, t.x / t.y, t.y > 0.01), t.w);
    return (top + 0.5 - here.z) * f32(TOP_SIZE) - 0.62 * r - 2.0;
}

// The overhang's edge as an elevation in each of the eight directions, a share of straight up as in `Skyline`, and the step
// `beside` out to the nearest open ground, read from one chart layer. All lengths are texels here but `over`, metres.
// Ways where the rock runs on past `max_span` belong to grounded rock or the hill behind an arch, and close smoothly.
struct RimEdges { ways : vec4u, beside : vec3f, under : f32 }
fn edges_in(k: u32, rel: vec3f, over: f32) -> RimEdges {
    let row = top_row(k);
    let here = on_top(row, rel);
    let layer = layer_in(row);
    let across = 2.0 * half_of(level_in(row));
    let roof = over / across * f32(TOP_SIZE);
    let under = smoothstep(0.35, 0.85, roof_at(here.xy, here.z, across, layer).y) * smoothstep(3.0, 8.0, roof);
    if (under <= 0.0) { return RimEdges(NO_EDGE, vec3f(0.0), 0.0); }
    let e_here = max(rock_out(layer, here, vec2f(0.0), 0.0), 0.5);
    var nearest = RIM_REACH;
    var ways = vec4u(0u);           // how far out each edge is, a share of RIM_REACH; then how high up
    for (var j = 0u; j < 4u; j++) {
        var word = 0u;
        for (var half_word = 0u; half_word < 2u; half_word++) {
            let way = way_of(2u * j + half_word);
            var r0 = 0.0;
            var e0 = e_here;
            var far_ = RIM_REACH;
            var r = RIM_START;
            for (var s = 0u; s < RIM_STEPS; s++) {
                var e = rock_out(layer, here, way, r);
                if (e < 0.0) {
                    for (var b = 0u; b < 2u; b++) {
                        let m = 0.5 * (r0 + r);
                        let em = rock_out(layer, here, way, m);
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
            word |= u32(clamp(far_ / RIM_REACH, 0.0, 1.0) * 65535.0 + 0.5) << (16u * half_word);
        }
        ways = vec4u(ways.yzw, word);
    }
    let base_under = mix(0.18, 0.75, smoothstep(1.0, 20.0, over)) * roof;
    let max_span = min(RIM_REACH, mix(0.35, 1.65, smoothstep(1.0, 25.0, over)) * roof);
    // From just outside its edge a high rock is seen as a wall down to the ground, from just inside as a roof with sky
    // below it on the far side. Opened up all at once, that side drew a hard line across the snow.
    let at_rim = (1.0 - smoothstep(0.0, RIM_FADE * roof, nearest)) * smoothstep(1.5, 12.0, over);
    var toward = vec2f(0.0);
    for (var j = 0u; j < 4u; j++) {
        var word = 0u;
        for (var half_word = 0u; half_word < 2u; half_word++) {
            let far_ = f32((ways.x >> (16u * half_word)) & 0xffffu) * (RIM_REACH / 65535.0);
            toward += way_of(2u * j + half_word) * (1.0 - smoothstep(1.0, 1.5, far_ / max(nearest, 1e-4)));
            let shut = max(smoothstep(0.50 * max_span, max_span, far_), at_rim * smoothstep(1.5, 4.0, far_ / max(nearest, 1.0)));
            let underside = base_under * (1.0 - shut);
            let up = select(0.0, atan2(underside, max(far_, 1e-4)) * (4.0 / TAU), underside > 0.0);
            word |= u32(clamp(up, 0.0, 1.0) * 65535.0 + 0.5) << (16u * half_word);
        }
        ways = vec4u(ways.yzw, word);
    }
    var beside = vec3f(0.0);
    if (nearest < 0.95 * RIM_REACH) {
        beside = vec3f(toward * ((nearest + 1.5) * across / f32(TOP_SIZE) / max(length(toward), 1e-4)), 0.0);
    }
    return RimEdges(ways, beside, under);
}

fn edges_between(want: f32, rel: vec3f, over: f32) -> RimEdges {
    let end = above_all();
    let x = min(want, f32(end) - 2.0);
    var sum = RimEdges(vec4u(0u), vec3f(0.0), 0.0);
    for (var part = 0u; part < 2u; part++) {
        let share = select(1.0 - fract(x), fract(x), part == 1u);
        if (share <= 0.0) { continue; }
        var level = u32(x) + part;
        while (level < end && out_of_top(level, rel)) { level++; }
        for (var turn = 0u; turn < 2u; turn++) {
            var look = Look(UNSEEN, select(0.0, share, turn == 0u));
            if (level < end) { look = one_look(turn, level, share, rel, true); }
            if (look.weight <= 0.0) { continue; }
            var it = RimEdges(NO_EDGE, vec3f(0.0), 0.0);
            if (look.k != UNSEEN) { it = edges_in(look.k, rel, over); }
            sum.ways = pack_ways(ways_up(sum.ways) + look.weight * ways_up(it.ways), ways_round(sum.ways) + look.weight * ways_round(it.ways));
            sum.beside += look.weight * it.beside;
            sum.under += look.weight * it.under;
        }
    }
    return sum;
}

// `buried`: how far under a rock the place looked from above, 0 to 1, for check-shade.wgsl. `bounce` and `ambient`:
// the sunlit and sky-lit shares of what is not sky, weighted by which way the obstacles around face the sun. `lit`: a share
// that counts as much as the ground around is in the sun (`glow_around`).
struct Sky { light : vec3f, share : f32, bounce : f32, buried : f32, ambient : f32, lit : f32 }

struct Gathered { light : vec3f, seen : f32, lit_ground : f32, ambient_ground : f32 }

// How much of what faces `n` lies between `lo` and `hi` up from the horizon, one of the eight ways, `high` and `level_part`
// how far `n` faces up and that way: the difference of `up_to` at both.
fn up_to(a: f32, s: f32, c: f32, high: f32, level_part: f32) -> f32 { return 0.5 * (high * s * s + level_part * (a + s * c)); }
fn form_of(lo: f32, hi: f32, high: f32, level_part: f32) -> f32 {
    return max(0.0, up_to(hi, sin(hi), cos(hi), high, level_part) - up_to(lo, sin(lo), cos(lo), high, level_part)) * (TAU / 8.0);
}

// Sums sky light and the sunlit and ambient shares of surrounding obstacles across the eight compass slices. A wall or
// boulder rising in the sun's direction has its shaded back towards this place, so it reflects ambient sky light only
// and no direct sun: otherwise shade grew lighter right beside the boulder that cast it.
fn gather_dome(h: Horizon, n: vec3f, sunward: vec3f, base: vec3f, rise: vec3f, side: vec3f) -> Gathered {
    // On the chart, where the ways are the same for every place.
    let facing = from_above(n);
    let sun = from_above(F.sun);
    let high = facing.z;
    let sun_up = sun.z;
    let flat_n = facing.xy;
    let flat_side = from_above(sunward).xy;
    let flat_sun = sun.xy;
    var g = Gathered(vec3f(0.0), 0.0, 0.0, 0.0);
    // Two ways that lie across from each other at a time: what the ground's own plane hides of one it shows of the other.
    for (var i = 0u; i < 8u; i++) {
        let line = i >> 1u;
        let slant = (line & 1u) == 1u;
        let sign_ = select(1.0, -1.0, (i & 1u) == 1u);
        let way = select(select(vec2f(1.0, 0.0), vec2f(0.0, 1.0), line == 2u), select(vec2f(S2_WAY, S2_WAY), vec2f(-S2_WAY, S2_WAY), line == 3u), slant) * sign_;
        let level_part = dot(flat_n, way);
        let tilt = atan2(level_part, max(abs(high), 1e-4));
        // From the ground's own plane up, and up to it where the ground faces down. Of these two ends the sines are known:
        // written out, `up_to` them comes to this, and the whole to their difference.
        let plane_lo = select(-0.25 * TAU, -tilt, high >= 0.0);
        let plane_hi = select(tilt, 0.25 * TAU, high >= 0.0);
        let to_plane_hi = 0.5 * select(level_part * tilt, high + level_part * (0.25 * TAU), high >= 0.0);
        let whole_i = max(0.0, 0.5 * (abs(high) + level_part * (0.25 * TAU + tilt))) * (TAU / 8.0);
        if (whole_i <= 0.0) { continue; }

        let shift = select(0u, 16u, slant);
        let pair = select(h.ways.xz, h.ways.yw, line >= 2u);
        let sky_lo = f32((select(pair.x, pair.y, (i & 1u) == 1u) >> shift) & 0xffffu) * (0.25 * TAU / 65535.0);
        let sin_lo = sin(sky_lo);
        let cos_lo = cos(sky_lo);
        let along_side = dot(flat_side, way);
        let above_plane = sky_lo > plane_lo;
        var sky_i = 0.0;
        var wall_i = 0.0;
        var lit_wall = 0.0;
        var roof_i = 0.0;
        if (h.under <= 0.0) {
            if (max(sky_lo, plane_lo) < plane_hi) {
                sky_i = select(whole_i, max(0.0, to_plane_hi - up_to(sky_lo, sin_lo, cos_lo, high, level_part)) * (TAU / 8.0), above_plane);
                let open_mid = 0.5 * (max(sky_lo, plane_lo) + plane_hi);
                g.light += max(base + rise * sin(open_mid) + side * (along_side * cos(open_mid)), vec3f(0.0)) * sky_i;
            }
            wall_i = max(whole_i - sky_i, 0.0);
            lit_wall = wall_i;
        } else {
            let edge_pair = select(h.edges.xz, h.edges.yw, line >= 2u);
            let edge_hi = f32((select(edge_pair.x, edge_pair.y, (i & 1u) == 1u) >> shift) & 0xffffu) * (0.25 * TAU / 65535.0);
            let lo = max(sky_lo, plane_lo);
            let hi = min(edge_hi, plane_hi);
            if (lo < hi) {
                sky_i = form_of(lo, hi, high, level_part);
                let open_mid = 0.5 * (lo + plane_hi);
                var col = max(base + rise * sin(open_mid) + side * (along_side * cos(open_mid)), vec3f(0.0));
                if (h.high_roof > 0.0) {
                    let mid = 0.5 * (lo + hi);
                    let c_mid = max(base + rise * sin(mid) + side * (along_side * cos(mid)), vec3f(0.0));
                    col = mix(col, min(c_mid, col * 1.15), h.high_roof);
                }
                g.light += col * sky_i;
            }
            let under_roof = edge_hi < 0.245 * TAU;
            let window = select(1.0, smoothstep(0.0, 0.04 * TAU, edge_hi - sky_lo), under_roof);
            let under_hi = min(min(sky_lo, edge_hi), plane_hi);
            if (plane_lo < under_hi) { wall_i = form_of(plane_lo, under_hi, high, level_part) * window; }
            lit_wall = wall_i;
            if (under_roof && high > 0.3) {
                let lit_lo = max(plane_lo, 0.0);
                lit_wall = select(0.0, form_of(lit_lo, under_hi, high, level_part) * window, lit_lo < under_hi);
            }
            roof_i = max(whole_i - sky_i - wall_i, 0.0);
        }
        g.seen += sky_i;
        g.lit_ground += lit_wall * clamp((cos_lo * max(sun_up, 0.0) - sin_lo * dot(flat_sun, way)) / max(sun_up, 0.15), 0.0, 1.25);
        g.ambient_ground += wall_i + mix(1.0, 0.45, h.under) * roof_i;
    }
    return g;
}

// What stands around a place, before any light: how high the surroundings rise, where a roof over it ends, and where to look
// for sunlit ground. It is worked out first and alone, since it asks the most of the charts.
struct Horizon {
    ways   : vec4u,             // how high the surroundings rise, and how high up a roof's edge is
    edges  : vec4u,
    under  : f32,               // how much of that edge counts: 0 without a roof
    high_roof : f32, buried : f32,
    wide   : f32, close : f32,  // the levels that show the ground far around and close by. `close` -1: no chart holds the place
}
fn horizon_of(rel: vec3f, n: vec3f) -> Horizon {
    var h = Horizon(vec4u(0u), NO_EDGE, 0.0, 0.0, 0.0, 0.0, -1.0);
    let at = from_above(rel);
    let facing = from_above(n);
    // The smallest chart that surely holds the place, and the next one when it lies near the edge. Steep rock walls and
    // undersides step smoothly up to a steady world-space floor (`level >= 6.5`, ~35 cm step out) rather than centimetre top
    // charts, which are parallel to the wall and catch its own small crags and bulges as dark gashes that pop on zoom-out.
    let size = log2(max(max(length(rel) * 1.3, F.deep * 1.5) / FIRST_HALF, 1.0));
    let min_chart = max(f32(F.charts_from), log2(max(F.deep, 1e-3) / FIRST_HALF) + 1.0);
    var want = max(size + 1.0, min_chart);
    want = mix(want, max(want, 6.5), smoothstep(0.45, 0.80, 1.0 - clamp(dot(n, normalize(rel - F.middle)), 0.0, 1.0)));
    let end = above_all();
    while (F.sky_charts != 0u && u32(want) < end && out_of_top(u32(want), at)) { want = floor(want) + 1.0; }
    if (F.sky_charts == 0u || u32(want) >= end || far_away(rel) >= 1.0) { return h; }
    let facing_up = facing.z;
    // Ground that faces sideways or down looks far out over the rest.
    let wide = want + 6.0 * clamp(1.0 - facing_up, 0.0, 1.0);
    h.close = want;
    let up_facing = smoothstep(0.35, 0.65, facing_up);
    // The underside of a rock, a steep wall still under its own upper bulge, or ground outside a lagging chart's bricks
    // while flying fast, is missing here: move up smoothly to a chart that holds it.
    var around : Skyline;
    for (var i = 0; i < 5; i++) {
        around = look_between(want, at, facing, up_facing > 0.0);
        let missing = 1.0 - smoothstep(0.3, 0.7, around.known);
        if (i == 4 || missing <= 0.0) { break; }
        want += missing;
    }
    h.ways = pack_ways(around.up, around.round_);
    h.wide = max(want, wide);
    // A ceiling or steep craggy side of a boulder (`facing_up < 0.35`) already cuts off the sky above its own
    // tangent plane; only upward-facing ground under an overhang needs a separate roof rim.
    let deep = around.roofed * up_facing;
    if (deep > 0.12 && around.over > 0.0) {
        let over = around.over;
        h.high_roof = smoothstep(1.5, 12.0, over);
        let roof_scale = over * f32(TOP_SIZE) / (2.0 * FIRST_HALF);
        let w_roof = clamp(log2(max(roof_scale / mix(36.0, 15.0, h.high_roof), 1.0)), min_chart, f32(end) - 1.001);
        let rim = edges_between(w_roof, at, over);
        let eff = smoothstep(0.12, 0.92, deep) * rim.under;
        h.buried = deep * rim.under;
        if (eff > 0.0) {
            h.under = eff * rim.under;
            h.edges = pack_ways(mix(vec4f(1.0), ways_up(rim.ways), eff), mix(vec4f(1.0), ways_round(rim.ways), eff));
            let w_sky = clamp(max(want, log2(max(roof_scale / 2.5, 1.0))), min_chart, f32(end) - 1.001);
            let beyond = look_between(mix(want, w_sky, h.high_roof), at + rim.beside * (1.0 - h.high_roof), facing, false);
            h.ways = pack_ways(mix(ways_up(h.ways), beyond.up, eff), mix(ways_round(h.ways), beyond.round_, eff));
        }
    }
    return h;
}
// 1: so far away that what stands around does not matter.
fn far_away(rel: vec3f) -> f32 { return smoothstep(30000.0, 75000.0, max(length(rel), F.deep)); }

// The light of the sky on ground that faces `n`, and the share of all it faces that is sky. `base`, `rise` and
// `side`: the sky's light is base + rise * (how high) + side * (how far towards the sun's side). What sunlit ground around
// throws back is `bounce` and, times `glow_around`, `lit`.
fn sky_light(h: Horizon, rel: vec3f, n: vec3f, sunward: vec3f, base: vec3f, rise: vec3f, side: vec3f) -> Sky {
    let share_open = dot(n, normalize(rel - F.middle)) * 0.5 + 0.5;
    let light_open = (base + rise * 0.6 + side * dot(n, sunward) * 0.5) * share_open * 0.5 * TAU;
    let bounce_open = 0.5 * (1.0 - share_open);
    if (h.close < 0.0) { return Sky(light_open, share_open, bounce_open, 0.0, 1.0 - share_open, 0.0); }
    let g = gather_dome(h, n, sunward, base, rise, side);
    let inv_pi = 2.0 / TAU;
    let away = far_away(rel);
    return Sky(mix(g.light, light_open, away), mix(g.seen * inv_pi, share_open, away), bounce_open * away,
        h.buried * (1.0 - away), mix(g.ambient_ground * inv_pi, 1.0 - share_open, away),
        select(0.0, g.lit_ground * inv_pi * (1.0 - away), g.lit_ground > 1e-5));
}

// All of it at once, for the checks.
fn sky_on(rel: vec3f, n: vec3f, sunward: vec3f, base: vec3f, rise: vec3f, side: vec3f) -> Sky {
    let h = horizon_of(rel, n);
    var s = sky_light(h, rel, n, sunward, base, rise, side);
    if (s.lit > 0.0) { s.bounce += s.lit * glow_around(h.wide, h.close, rel, n); }
    return s;
}
