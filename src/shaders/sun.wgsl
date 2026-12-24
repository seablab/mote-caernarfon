// WHY: how much of the sun a place sees, read from the charts. Whoever uses this file declares `charts`, `sun_rows`, `depths`
// and `tiles`, `level_` (a linear sampler) and `nearer` (a comparing one, 'less').

const TAU = 6.2831853;

// How much of the sun's disc is free, 0 to 1. `rel` is seen from the eye, `n` is the way the ground faces there, `cell` how
// large the ground's own cells are there, metres. A chart may be a few frames older than the ground: whatever has become
// finer or coarser since lies up to a cell or two off what the chart holds, and must not shade itself.
fn sun_free(rel: vec3f, n: vec3f, cell: f32, taps: u32) -> f32 { return sun_free_of(rel, n, cell, taps, F.suns_held); }

// The same, asking only the charts whose bit is set in `ask`. The others must be known to leave the place free (`may_shade`) or
// not be there. What a frame knows of its charts stands in F, a bit for each: a number read from `charts` by an index costs about
// as much as a sample of a picture.
//
// Near its rim, and in the middle it left out for a smaller one, a chart is not sure of what stands close to a place. How sure it
// is hangs on where it lies itself and on nothing else, and what it says of close things counts by that, measured by the surer of
// the two that share the place. (When it hung on where the neighbour lay, a chart changed its mind in the frame in which that one
// was drawn anew. And while each of the two faded out for the other, both held half a shadow, and half the sun came through.)
fn sun_free_of(rel: vec3f, n: vec3f, cell: f32, taps: u32, ask: u32) -> f32 {
    var now = 0.0;                  // how much of the sun the charts shut out as they are
    var was = 0.0;                  // and as they were before the new ones came in
    var moved = vec2f(0.0);         // how much the new ones change: times how far each has come in, and as it is
    // The old and new charts are combined before blending between them: blending each chart first flashed 50 % sun
    // midway through every handoff where a stone or hill moved from one chart into the next while zooming. One call site
    // to `shut_in` keeps the inlined shade program small.
    for (var bits = ask; bits != 0u; bits &= bits - 1u) {
        let k = firstTrailingBit(bits);
        // `two`: one before it is still going out. `gone`: that one alone is left, a whole round of levels below.
        let two = ((F.suns_two >> k) & 1u) != 0u;
        let gone = ((F.suns_gone >> k) & 1u) != 0u;
        let coming = ((F.suns_new >> k) & 1u) != 0u;
        let level = sun_level(k) - select(0u, SUN_CHARTS, gone);
        var shown = 1.0;
        if (coming) { shown = charts[select(k, ALL_CHARTS + k, gone)].shown; }
        var change = 0.0;
        beside_shown = 1.0;
        for (var turn = select(0u, 1u, gone); turn < select(1u, 2u, two); turn++) {
            let hollow = ((select(F.suns_hollow, F.suns_were_hollow, turn == 1u) >> k) & 1u) != 0u;
            let shut = shut_in(k, turn == 1u, level, hollow, rel, n, cell, taps);
            if (turn == 0u) { now = max(now, shut.x); change = shut.x; }
            if (turn == 1u || !coming) { was = max(was, shut.y); change = abs(change - shut.y); }
        }
        moved += change * vec2f(select(beside_shown, select(shown, 1.0 - shown, gone), coming), 1.0);
        if (min(now, was) >= 1.0) { return 0.0; }
    }
    if (moved.y <= 1e-4) { return 1.0 - now; }
    var known = vec2f(moved.x, moved.y - moved.x);
    // Zooming out fast there are places none of the old ones held. Of those only the new ones know.
    if ((F.suns_apart & NOT_HELD) != 0u) {
        var sure = vec2f(0.0);
        let first = u32(log2(max(length(rel) / FIRST_HALF, 1.0)));
        for (var level = first; level < first + 4u; level++) { sure = max(sure, sure_beside(level, rel, cell)); }
        known *= min(20.0 * sure, vec2f(1.0));
    }
    return 1.0 - mix(was, now, known.x / max(known.x + known.y, 1e-6));
}
var<private> beside_shown : f32;    // how far the neighbour asked last has come in

// How surely a chart holds all that stands close to a place `r` halves from its middle, 0 to 1. `last`: beyond `RIM_TO` next to
// nothing, but more than one that left the place out: where the next one may have done that, this one decides.
fn sure_of(r: f32, hollow: bool, last: bool) -> f32 {
    if (r > RIM_FROM) { return max(1.0 - smoothstep(RIM_FROM, RIM_TO, r), select(0.0, 0.01 * (1.0 - smoothstep(RIM_TO, 1.0, r)), last)); }
    return select(1.0, smoothstep(LEFT_TO_NEXT, SURE_FROM, r), hollow);
}
const NOT_HELD = 0x80000000u;       // in F.suns_apart: there may be places no chart holds
// Do the chart of this level and the next smaller one lie so far apart that there may be places of which neither is sure?
fn are_apart(level: u32) -> bool { return ((F.suns_apart >> (level % SUN_CHARTS)) & 1u) != 0u; }

// The same of the chart of another level: as it is, and as it was before the new ones came in.
fn sure_beside(level: u32, rel: vec3f, cell: f32) -> vec2f {
    let k = level % SUN_CHARTS;
    let gone = ((F.suns_gone >> k) & 1u) != 0u;
    if (((F.suns_held >> k) & 1u) == 0u || sun_level(k) - select(0u, SUN_CHARTS, gone) != level) { return vec2f(0.0); }
    let handoff = level > fit_for(cell);
    var sure = vec2f(0.0);
    if (!gone) { sure.x = sure_of(length(rel + charts[k].offset) / half_of(level), handoff && ((F.suns_hollow >> k) & 1u) != 0u, are_apart(level + 1u)); }
    if (((F.suns_new >> k) & 1u) == 0u) { return sure.xx; }
    if (((F.suns_two >> k) & 1u) != 0u) { sure.y = sure_of(length(rel + charts[ALL_CHARTS + k].offset) / half_of(level), handoff && ((F.suns_were_hollow >> k) & 1u) != 0u, are_apart(level + 1u)); }
    beside_shown = select(charts[k].shown, 1.0 - charts[ALL_CHARTS + k].shown, gone);
    return sure;
}

// `k`: a chart of the sun, or with SUN_CHARTS added the one before it.
fn sun_row(k: u32) -> SunRow {
    let last = textureLoad(sun_rows, vec2u(2u, k), 0);
    return SunRow(bitcast<vec4f>(textureLoad(sun_rows, vec2u(0u, k), 0)), bitcast<vec4f>(textureLoad(sun_rows, vec2u(1u, k), 0)),
        last.x, last.y, bitcast<f32>(last.z), last.w);
}
// The level of a chart of the sun, known without its record: they are kept by level, round and round.
fn sun_level(k: u32) -> u32 {
    let first = F.charts_from % SUN_CHARTS;
    return F.charts_from + k - first + select(0u, SUN_CHARTS, k < first);
}

// Can this chart shut out any light in a box round `middle` that reaches `half_box` each way, metres? A no is certain; a yes
// may be wrong. What `shut_in` answers with 0 for every place in the box is answered here for all of them: off the chart, or
// nothing on its tiles higher than the lowest place. `edge`: of the chart, metres.
fn may_shade(c: SunRow, edge: f32, middle: vec3f, half_box: vec3f) -> bool {
    let right = c.right.xyz;
    let up = c.up.xyz;
    let towards = cross(right, up) * edge;
    let p = vec3f(dot(middle, right), dot(middle, up), dot(middle, towards)) + vec3f(c.right.w, c.up.w, c.high);
    // And a little for rounding: a place is good to about a millionth of a chart.
    let r = vec3f(dot(half_box, abs(right)), dot(half_box, abs(up)), dot(half_box, abs(towards))) + 2e-6;
    let lo = p - r;
    let hi = p + r;
    if (any(hi.xy < vec2f(0.0)) || any(lo.xy > vec2f(1.0)) || lo.z >= 1.0) { return false; }
    let tiles_ = i32(SUN_SIZE / TILE);
    let a = clamp(vec2i(floor(lo.xy * f32(tiles_))), vec2i(0), vec2i(tiles_ - 1));
    let b = clamp(vec2i(floor(hi.xy * f32(tiles_))), vec2i(0), vec2i(tiles_ - 1));
    if (any(b - a > vec2i(2))) { return true; }
    let low = max(lo.z, 0.00005);
    for (var y = a.y; y <= b.y; y++) {
        for (var x = a.x; x <= b.x; x++) {
            if (textureLoad(tiles, vec2i(x, y), c.layer, 0).x > low) { return true; }
        }
    }
    return false;
}

// The level of the smallest chart that holds bricks with cells this large.
fn fit_for(cell: f32) -> u32 { return u32(max(0, i32(ceil(log2(max(F.radius * cell * f32(SUN_SIZE) / (96.0 * FIRST_HALF), 1.0)))))); }

// One of the card's own compares: over the four texels round a place at once.
fn tap(at: vec2f, layer: u32, z: f32) -> f32 { return textureSampleCompareLevel(depths, nearer, at, layer, z); }

// A shadow looked up over 4 x 4 texels with the weights of a cubic B-spline, from four compares. Two texels alone left a kink
// at every texel's edge, and far shadows showed the squares. All four are asked for before any is waited for.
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
    let zx = (vec2f(uv0.x, uv1.x) - uv.x) * lean.x;
    let zy = (vec2f(uv0.y, uv1.y) - uv.y) * lean.y + z_tap;
    let z = max(vec4f(zx, zx) + vec4f(zy.xx, zy.yy), vec4f(z_cut));
    let c = vec4f(tap(uv0, layer, z.x), tap(vec2f(uv1.x, uv0.y), layer, z.y), tap(vec2f(uv0.x, uv1.y), layer, z.z), tap(uv1, layer, z.w));
    return dot(c, vec4f(g0.x, g1.x, g0.x, g1.x) * vec4f(g0.yy, g1.yy));
}

// How far off, on the way from `q` to the sun, begins what a chart must answer for though it is not sure of what stands close,
// in depths of the chart. `ways`: its axes over its edge.
//
// Near its middle that is what stands beyond the ball in which the next smaller one holds everything. Usually that takes in all of
// `HELD_BY_NEXT`. Where the smaller one had moved on (`holds`), a mountain that stood between the two was in neither, and its
// shadow went out for some frames.
//
// Near its rim a chart holds only the bricks that fit in it whole. A place there can miss its own ground while the bricks beside
// it stand over it, and each time the chart is drawn anew the rim lies elsewhere: shadows flashed there while the eye flew. The
// next chart holds all of that ground but for its own hole. So here it is what stands in that hole. Of two holes, while a new
// next one comes in, the nearer.
fn not_its_own(which: u32, level: u32, q: vec3f, holds: u32, ways: mat3x3f) -> f32 {
    if (dot(q, q) < 0.25) {
        var out = sqrt(max(0.0, HELD_BY_NEXT * HELD_BY_NEXT - dot(q.xy, q.xy))) - q.z;
        if (holds != 0u) {
            let ball = unpack4x8snorm(holds) * 0.5;
            let p = q - ball.xyz;
            out = min(out, sqrt(max(0.0, ball.w * ball.w - dot(p.xy, p.xy))) - p.z);
        }
        return 0.5 * max(0.0, out);
    }
    let next = (level + 1u) % SUN_CHARTS;
    if (((F.suns_held >> next) & 1u) == 0u || sun_level(next) != level + 1u) { return 2.0; }
    var off = 2.0;
    for (var turn = 0u; turn < select(1u, 2u, ((F.suns_two >> next) & 1u) != 0u); turn++) {
        if (((select(F.suns_hollow, F.suns_were_hollow, turn == 1u) >> next) & 1u) == 0u) { continue; }
        // From the middle of the next one, in halves of this one.
        let at = q + 2.0 * ((charts[select(next, ALL_CHARTS + next, turn == 1u)].offset - charts[which].offset) * ways);
        off = min(off, to_the_ball(at, 2.0 * IN_THE_HOLE));
    }
    // And no sooner than where this one holds every brick.
    return max(off, to_the_ball(q, RIM_TO));
}
// How far off a ball of this size round the middle begins on the way to the sun, in depths of the chart; 2 where the way misses it.
fn to_the_ball(q: vec3f, size: f32) -> f32 {
    let out = dot(q, q) - size * size;
    if (out <= 0.0) { return 0.0; }
    let under = q.z * q.z - out;
    if (under <= 0.0 || q.z >= 0.0) { return 2.0; }
    return 0.5 * (-q.z - sqrt(under));
}

// Three compares round a place, and eight: turned by the golden angle from one to the next, each as far out as gives all of them
// the same share of the disc. `most`: how far out the ground's own slope is still followed.
fn three_round(at: vec2f, layer: u32, z: f32, lean: vec2f, z_cut: f32, reach: f32, most: f32) -> f32 {
    let r = min(reach, most);
    let zs = max(vec3f(dot(TRI_DIRS[0], lean), dot(TRI_DIRS[1], lean), dot(TRI_DIRS[2], lean)) * r + z, vec3f(z_cut));
    return tap(at + TRI_DIRS[0] * reach, layer, zs.x) + tap(at + TRI_DIRS[1] * reach, layer, zs.y) + tap(at + TRI_DIRS[2] * reach, layer, zs.z);
}
const TRI_DIRS = array<vec2f, 3>(vec2f(0.9460423, 0.3240430), vec2f(-0.7536502, 0.6572757), vec2f(-0.1923921, -0.9813187));
const ROUND = array<vec3f, 8>(          // which way, and how far out, a share of the reach
    vec3f(1.0000000, 0.0000000, 0.3429972),
    vec3f(-0.7373667, 0.6754927, 0.4850713),
    vec3f(0.0874193, -0.9961716, 0.5940885),
    vec3f(0.6084466, 0.7935949, 0.6859943),
    vec3f(-0.9847157, -0.1741692, 0.7669650),
    vec3f(0.8437466, -0.5367417, 0.8401681),
    vec3f(-0.2595856, 0.9657201, 0.9074852),
    vec3f(-0.4609271, -0.8874380, 0.9701425),
);
fn round_tap(i: u32, at: vec2f, layer: u32, z: f32, lean: vec2f, z_cut: f32, reach: f32, most: f32) -> f32 {
    let r = ROUND[i].z * reach;
    return tap(at + ROUND[i].xy * r, layer, max(z + dot(ROUND[i].xy, lean) * min(r, most), z_cut));
}
fn eight_round(at: vec2f, layer: u32, z: f32, lean: vec2f, z_cut: f32, reach: f32, most: f32) -> f32 {
    let a = vec4f(round_tap(0u, at, layer, z, lean, z_cut, reach, most), round_tap(1u, at, layer, z, lean, z_cut, reach, most),
        round_tap(2u, at, layer, z, lean, z_cut, reach, most), round_tap(3u, at, layer, z, lean, z_cut, reach, most));
    let b = vec4f(round_tap(4u, at, layer, z, lean, z_cut, reach, most), round_tap(5u, at, layer, z, lean, z_cut, reach, most),
        round_tap(6u, at, layer, z, lean, z_cut, reach, most), round_tap(7u, at, layer, z, lean, z_cut, reach, most));
    return dot(a + b, vec4f(1.0));
}

// How high over a place at height `z` stands what shades it, while the sun is off the one its chart was drawn for by `drift`: looked
// for at three places between here and where something `most` high throws its shadow from. 0: nothing there does.
//
// Moved by the height of the highest thing about, the shadow of a low stone goes as far as that of the cliff behind it: with an hour
// dragged by in a second 1 to 2 of 100 places were off by more than a quarter, and most of what jumped jumped for that. But that
// height changes evenly, while this one goes from texel to texel. So while only the day goes by, and shadows move by a texel or
// two between two drawings, they go by the highest thing about: that is the calmer of the two.
fn caster(at: vec2f, layer: u32, z: f32, drift: vec2f, most: f32) -> f32 {
    let size = f32(SUN_SIZE);
    let gone = drift * (most * size);                   // texels
    let far = length(gone);
    if (far < 0.25) { return most; }
    var best = 0.0;
    for (var j = 0u; j < 3u; j++) {
        let t = 0.5 * f32(j);
        let b = vec2i(floor(at * size + gone * t - 0.5));
        let v = vec4f(textureLoad(depths, b, layer, 0), textureLoad(depths, b + vec2i(1, 0), layer, 0),
            textureLoad(depths, b + vec2i(0, 1), layer, 0), textureLoad(depths, b + vec2i(1, 1), layer, 0)) - z;
        // What stands there throws its shadow here, give or take two texels.
        let fits = select(vec4f(0.0), v, (v > vec4f(1.0 / size)) & (abs(v / most - t) * far <= vec4f(2.0)));
        best = max(best, max(max(fits.x, fits.y), max(fits.z, fits.w)));
    }
    return best;
}

// How much of the sun is shut out on one chart of a known level, or on the one before it (`was`): among the charts as they are, and
// as they were. `hollow`: its middle was left out for a smaller one. Lengths are shares of the chart's edge here.
fn shut_in(k: u32, was: bool, level: u32, hollow: bool, rel: vec3f, n: vec3f, cell: f32, taps: u32) -> vec2f {
    let c = sun_row(select(k, SUN_CHARTS + k, was));
    let edge = 2.0 * half_of(level);
    let towards = cross(c.right.xyz, c.up.xyz) * edge;
    let base = vec3f(dot(rel, c.right.xyz), dot(rel, c.up.xyz), dot(rel, towards)) + vec3f(c.right.w, c.up.w, c.high);
    if (any(base.xy < vec2f(0.0)) || any(base.xy > vec2f(1.0))) { return vec2f(0.0); }
    // A little off the ground, or it would shade itself: by a texel or so, in the charts that hold the ground here. A chart
    // holds the bricks of its own ring only, and the ring of a larger one starts further out: from there this place is far
    // inside, and only throws back what lies further out. Lifted by that chart's texels, a stone rose out of the thin end
    // of a hill's shadow and shone.
    let handoff = hollow && level > fit_for(cell);
    let own = select(1.0, smoothstep(0.35 * 0.25 * OVERLAP, 0.95 * 0.25 * OVERLAP, length(base - 0.5)), handoff);
    // Straight towards the sun, and the further the more the light grazes the ground. A second look from a point moved off along
    // the ground's normal took as long again and brought the shadows no nearer to those of charts twice as fine.
    let facing = vec3f(dot(n, c.right.xyz), dot(n, c.up.xyz), dot(n, towards)) * edge;
    let z = max(base.z + own * max(SUN_BIAS / f32(SUN_SIZE), OWN_CELLS * cell / edge) / max(facing.z, 0.025), 0.00005);
    if (z >= 1.0) { return vec2f(0.0); }
    // The highest and the lowest of the tile it lies in and of those beside it.
    let near_ = textureLoad(tiles, vec2i(base.xy * f32(SUN_SIZE / TILE)), c.layer, 0).xy;
    if (near_.x <= z) { return vec2f(0.0); }
    // Near or inside the hole in this chart the next smaller one holds every brick, at twice the detail, while bricks that
    // split across the edge of the hole tear the surface this one has. So inside `LEFT_TO_NEXT` only what stands beyond
    // `HELD_BY_NEXT` may shut the light out (`z_exit`), and from there to `SURE_FROM` it gets surer of what stands close.
    let q = (vec3f(base.xy, z) - 0.5) * 2.0;
    let r_here = length(q);
    let sure = sure_of(r_here, handoff, are_apart(level + 1u));
    var z_exit = z;
    if (sure <= 0.0) {
        z_exit = z + not_its_own(select(k, ALL_CHARTS + k, was), level, q, c.holds, mat3x3f(c.right.xyz, c.up.xyz, towards));
        if (near_.x <= z_exit) { return vec2f(0.0); }
    }
    let between = sure > 0.0 && sure < 1.0;
    if (near_.y > z_exit + 0.001 && !between) { return vec2f(1.0); }
    let high = textureSampleLevel(tiles, level_, base.xy, c.layer, 0.0).x;
    let lean = -own * facing.xy / max(facing.z, 0.05);
    let cap = 12.0 / f32(SUN_SIZE);
    // The sun has moved since the chart was drawn, and shadows with it, the further the higher over the place stands what throws them.
    let drift = unpack2x16snorm(c.drift) * DRIFT_UNIT;
    var over = max(0.0, high - z);
    if (F.sun_quick > 0.0 && c.drift != 0u) { over = mix(over, caster(base.xy, c.layer, z, drift, over), F.sun_quick); }
    let middle = base.xy + clamp(drift * over, vec2f(-cap), vec2f(cap));
    let solar_r = clamp(SUN_WIDTH * max(0.0, high - z) * f32(SUN_SIZE), 0.0, 9.6);
    let reach = max(solar_r, 1.58) / f32(SUN_SIZE);
    let max_lean_r = select(1.5, 9.0, level > 10u) / f32(SUN_SIZE);
    let z_cut = z_exit;

    if (taps < 12u) {
        var s_fast = 0.0;
        for (var i = 0u; i < taps; i++) {
            let turn = f32(i) * 2.39996;
            let off = vec2f(cos(turn), sin(turn)) * (reach * sqrt((f32(i) + 0.5) / f32(taps)));
            let b_off = off / max(1.0, length(off) / max_lean_r);
            s_fast += tap(middle + off, c.layer, max(z + dot(b_off, lean), z_cut));
        }
        return vec2f(s_fast / f32(taps));
    }

    let w_ring = mix(0.74, 0.90, smoothstep(0.8, 2.2, solar_r));
    // A smooth look-up over 4 x 4 texels (four compares) for sharp edges, and a ring of eight round it for wide ones. Where
    // nothing shuts the light out that ends after 7 compares; else it takes 12 to 15.
    let c0 = cubic_shut(middle, c.layer, z, lean, z_cut);
    if (solar_r <= 2.4 && c0 <= 0.0) {
        if (three_round(middle, c.layer, z, lean, z_cut, reach, max_lean_r) <= 0.0) { return vec2f(0.0); }
    }
    let shut = c0 * (1.0 - w_ring) + eight_round(middle, c.layer, z, lean, z_cut, reach, max_lean_r) * (0.125 * w_ring);
    if (!between || shut <= 0.0) { return vec2f(shut); }
    return shut * how_much(k, was, level, rel, cell, high - z);
}

// Of what an unsure chart shuts out, how much counts, among the charts as they are and as they were: what stands close as much as
// it is sure of that, measured by its neighbour where that may be unsure as well; and all of what stands further off, which it must
// answer for. `over`: how high over the place it stands, a share of the chart's edge. All this is fetched anew: kept while the light
// is looked up it cost every thread room, and few come here.
fn how_much(k: u32, was: bool, level: u32, rel: vec3f, cell: f32, over: f32) -> vec2f {
    let c = sun_row(select(k, SUN_CHARTS + k, was));
    let ways = mat3x3f(c.right.xyz, c.up.xyz, cross(c.right.xyz, c.up.xyz) * (2.0 * half_of(level)));
    let q = 2.0 * (rel * ways + vec3f(c.right.w, c.up.w, c.high) - 0.5);
    let r_here = length(q);
    let at_rim = r_here > RIM_FROM;
    var part = vec2f(sure_of(r_here, true, are_apart(level + 1u)));
    if (are_apart(select(level, level + 1u, at_rim))) { part /= max(sure_beside(select(level - 1u, level + 1u, at_rim), rel, cell), max(part, vec2f(1e-4))); }
    // One that goes out is judged by a neighbour that is itself still coming in as far as that one has come, which is what was seen
    // the frame before. Judged by the neighbour as it was, light jumped the moment this one was drawn anew.
    if (was) { part.y = mix(part.y, part.x, beside_shown); }
    return max(part, vec2f(clamp((over - not_its_own(select(k, ALL_CHARTS + k, was), level, q, c.holds, ways)) * 50.0 + 0.5, 0.0, 1.0)));
}

const SUN_BIAS = 1.6;       // texels. With 2.0 the picture on the whole lies nearer to charts twice as fine, but four times as many light spots stand in shadows
const LEFT_TO_NEXT = 0.310;  // of a chart's half: so near the middle what stands close is the next smaller one's business alone
const SURE_FROM = 0.380;    // and from here on it is this one's as well
const RIM_FROM = 0.80;      // of a chart's half: from here towards its rim the next chart takes over
const RIM_TO = HELD;
const IN_THE_HOLE = 0.30;   // of a chart's half: its hole (OVERLAP / 2) and a little, for the bricks that reach into it
const OWN_CELLS = 2.5;      // and at least this many of the ground's own spacings

const S2_WAY = 0.70710678;
const WAYS = array<vec2f, 8>(
    vec2f(1.0, 0.0), vec2f(S2_WAY, S2_WAY), vec2f(0.0, 1.0), vec2f(-S2_WAY, S2_WAY),
    vec2f(-1.0, 0.0), vec2f(-S2_WAY, -S2_WAY), vec2f(0.0, -1.0), vec2f(S2_WAY, -S2_WAY)
);

// Eight ways round, on a chart.
fn way_of(i: u32) -> vec2f { return WAYS[i & 7u]; }
