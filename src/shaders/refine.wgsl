//! uses field forest stones
// WHY: makes a brick's field from its parent's. Cubic B-spline refinement is exact: without the detail
// the child holds the very same surface, which is why no seam or step can open between two levels.
//
// One workgroup makes a brick, and each of its threads makes two rows of weights from end to end. Along a row a wave of the
// ground costs little: it changes its shape only where the row passes into the next cell of the wave's lattice (`Run`). Asked for
// each weight by itself, as once, the waves took more than half of this pass. What only some bricks need has a loop of its own:
// in one loop for all, the plain ones waited for it at every weight. The coarse bricks, where a wave can be as short as a cell, are
// few and go through `rough_row`; the others through `ground_row`. Then come the beds, if the rock has any here, then the stones.

override LIST_BASE : u32 = 0u;
// Two groups a brick, each with half its rows. Of the bricks being split, and of the fields made again, a frame has too few to
// fill the card: what counts is how long one takes. Of their children it has enough.
override HALVES : bool = false;
const HALF = 182u;              // rows
override KEEP_LAND : bool = false;      // for bricks that get splats: `made` gets what the wide waves come to at their corners

@group(0) @binding(0) var<storage, read> lists : array<List>;          // each with its job
@group(0) @binding(1) var<storage, read_write> field : array<u32>;      // halves, two to a word
@group(0) @binding(2) var<uniform> F : Frame;
@group(0) @binding(3) var<storage, read_write> made : array<Made>;     // KEEP_LAND: for emit.wgsl
// Binding 4 is kept free for src/check/again.ts (`refineElsewhere` inserts `fresh` at binding 4).
@group(0) @binding(5) var dem_tex : texture_2d<f32>;
@group(0) @binding(6) var gis_mask : texture_2d<f32>;
@group(0) @binding(7) var gis_sampler : sampler;
@group(0) @binding(8) var lidar_tex : texture_2d<f32>;
@group(0) @binding(9) var earth_dem : texture_2d<f32>;

const ROWS  = 361u;             // of weights in a brick: SIDE * SIDE
const GROUP = 192u;             // threads: 181 make rows, two each
const NEAR  = 4.0;              // cells of the parent: further from the surface no detail will ever matter

// The 11 x 11 x 11 parent weights needed, two to a word as they are stored: 6 words a row.
var<workgroup> src : array<u32, 726>;
var<workgroup> meets : atomic<u32>;             // is any of them near the surface from outside, from inside?
// The row that each thread is at.
var<workgroup> line : array<f32, 3648>;
// Mountains, and how rocky it is, at the corners of the brick. Where the brick is small beside their waves that
// is enough for all points between: asking at each of them took twice as long as all the rest.
var<workgroup> wide : array<f32, 174>;          // the waves they come from: `WIDE`, field.wgsl, eight corners each; then six at the brick's middle
var<workgroup> corners : array<vec2f, 8>;
var<workgroup> kinds : array<vec4f, 8>;        // of the rock, and its long folds: only where ledges are cut
// Of the stones on the list, a bit each: those that become ground here, and those the beds are kept off. Asked once for the
// brick: for each weight, the way through the whole list took a third of this pass.
var<workgroup> joining : array<atomic<u32>, 2>;     // by their place from the front
var<workgroup> in_beds : array<atomic<u32>, 3>;     // by their turn: from the front, then from the back
// The slopes of the detail's waves, at the 5 x 5 x 5 points of its lattice that a brick meets: a word holds a row, six bits each.
// Its waves are 8 cells long. From level `SMOOTH` on all other waves are as long at least, and the same is kept of those of `RUNS`:
// how rocky it is, then the folds and the ripples of the beds. How long they are, in bits, and their seeds.
var<workgroup> waves : array<u32, 175>;
const SMOOTH = 18u;
const RUNS = array<vec2u, 7>(vec2u(0u), vec2u(12u, 91u), vec2u(11u, 92u), vec2u(17u, 61u), vec2u(14u, 62u), vec2u(12u, 63u), vec2u(10u, 33u));
const FOLD_BITS = ROOT_BITS + 6u;       // as in emit.wgsl
const ROCK_SMOOTH = 22u;        // a brick is a metre wide, the shortest wave 8

@compute @workgroup_size(GROUP)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    // The bricks' jobs and lists come first, then those of the bricks that are split.
    let list = LIST_BASE + select(group.x, group.x >> 1u, HALVES);
    let job = lists[list].job;
    let k = ledge_level(job.level);
    let origin = corner_of(job.at, job.level);
    // The wide waves at the corners of the brick, a thread for each. With one thread a corner the other 184 waited until these eight
    // had asked for them all, one after the other, and then for the same once more in emit.wgsl.
    if (job.level >= LAND_SMOOTH && l < 174u) {
        var at = corner_of(job.at + vec3i(vec3u(l & 1u, (l >> 1u) & 1u, (l >> 2u) & 1u)), job.level);
        var wave = l >> 3u;
        if (l >= 168u) {
            at = middle_of(job);
            wave = l - select(159u, 161u, l < 170u);
        }
        wide[l] = noise_in(Spot(at, vec3f(0.0)), WIDE[wave].x, WIDE[wave].y);
    }
    if (l < 25u || (l < 175u && job.level >= SMOOTH && (job.level < ROCK_SMOOTH || k >= 0))) {
        let wave = l / 25u;
        var begin = job.at * 2 - 1;
        var seed = 200u + job.level;
        if (wave > 0u) {
            begin = cell_in(origin - (1 << (ROOT_BITS - 4u - job.level)), RUNS[wave].x, RUNS[wave].y).at;
            seed = RUNS[wave].y;
        }
        let first = begin + vec3i(0, i32(l % 5u), i32((l / 5u) % 5u));
        var row = 0u;
        for (var x = 0u; x < 5u; x++) { row |= slope_of(first + vec3i(i32(x), 0, 0), seed) << (6u * x); }
        waves[l] = row;
    }
    let near = lists[list].near;
    if (l < near + lists[list].far) {
        let s = lists[list].stones[select(ROOM_ - 1u - (l - near), l, l < near)];
        if (l < near && s.size + SWALLOWED == job.level) { atomicOr(&joining[l >> 5u], 1u << (l & 31u)); }
        let gap = s.at - clamp(s.at, vec3f(-1.0), vec3f(17.0));
        let most = s.bound + 4.01;
        if (s.size + SWALLOWED < job.level && dot(gap, gap) < most * most) { atomicOr(&in_beds[l >> 5u], 1u << (l & 31u)); }
    }
    if (job.source != NONE) {
        let half_ = vec3u(job.octant & 1u, (job.octant >> 1u) & 1u, job.octant >> 2u) * 8u;
        let base = job.source * STRIDE;
        var sides_ = 0u;
        for (var p = l; p < 726u; p += GROUP) {
            let o = base + half_.x + 2u * (p % 6u) + SIDE * (half_.y + (p / 6u) % 11u + SIDE * (half_.z + p / 66u));
            let word = field[o >> 1u];
            let two = select(word, (word >> 16u) | (field[(o >> 1u) + 1u] << 16u), (o & 1u) == 1u);
            src[p] = two;
            let v = unpack2x16float(two);
            sides_ |= select(0u, 1u, min(v.x, v.y) < NEAR) | select(0u, 2u, max(v.x, v.y) > -NEAR);
        }
        atomicOr(&meets, sides_);
    }
    workgroupBarrier();
    if (job.level >= LAND_SMOOTH) {
        if (l < 8u) { corner(list, job, l); }
        if (k >= 0 && l >= 32u && l < 32u + 3u * TABLED) { lay(job, u32(k), l - 32u); }
        if (k >= 0 && l == 96u) { rock = rock_of(u32(k)); }
        if (KEEP_LAND && l == 97u) {        // the colours show beds of every size, and the thickest have the widest faults
            made[list].rock = rock_of(0u);
            made[list].deep = deep_of(job);
        }
    }
    workgroupBarrier();

    // A weight is a mean of its parent's: if those are all far off on one side, so is it.
    let busy = job.source != NONE && (job.level < 14u || atomicLoad(&meets) == 3u);
    let first = SIDE * l;
    // Two weights to a word, which is all a card without 16-bit floats can write. The second half of a brick's last word is padding.
    if (HALVES) {
        let above = HALF * (group.x & 1u);
        let row = above + l;
        let mine = l < HALF && row < ROWS;
        if (mine) { row_of(list, job, origin, first, row, busy, k); }
        workgroupBarrier();
        for (var o = row * SIDE + (row & 1u); mine && o < (row + 1u) * SIDE; o += 2u) {
            let i = o - above * SIDE;
            field[job.target_ * WORDS + o / 2u] = pack2x16float(vec2f(nearest_half(clamp(line[i], -60.0, 60.0)), nearest_half(clamp(line[i + 1u], -60.0, 60.0))));
        }
        return;
    }
    if (l > ROWS / 2u) { return; }
    var held = 0.0;
    for (var turn = 0u; turn < 2u; turn++) {
        let row = 2u * l + turn;
        if (row == ROWS) { field[job.target_ * WORDS + WORDS - 1u] = pack2x16float(vec2f(held, 0.0)); break; }
        row_of(list, job, origin, first, row, busy, k);
        for (var x = 0u; x < SIDE; x++) {
            let v = nearest_half(clamp(line[first + x], -60.0, 60.0));
            if (((x + turn) & 1u) == 0u) { held = v; }
            else { field[job.target_ * WORDS + (row * SIDE + x) / 2u] = pack2x16float(vec2f(held, v)); }
        }
    }
}

// 3-Tier Real Planet Earth Elevation sampler for Caernarfon mode: returns (h_planet, dem_w, lidar_w, detail_scale).
fn caernarfon_dem(job: Job, spot_here: Spot) -> vec4f {
    let duv = dem_uv_spot(F, spot_here);
    let dem_uv = duv.xy;
    let dem_w = duv.z;
    let luv = lidar_uv_spot(F, spot_here);
    let lidar_uv = luv.xy;
    let lidar_w = luv.z;
    let earth_uv = earth_equirect_uv(F, normalize(metres(spot_here)));
    let h_earth_raw = textureSampleLevel(earth_dem, gis_sampler, earth_uv, 0.0).r;
    var h_e = max(h_earth_raw, 0.0);
    if (dem_w > 0.001) {
        var h_reg = textureSampleLevel(dem_tex, gis_sampler, dem_uv, 0.0).r;
        if (job.level < 14u) {
            let tap = min(0.04, 0.35 * cell_size(job.level) / (2.0 * max(F.dem_half, 1.0)));
            let h1 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv + vec2f(tap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let h2 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv - vec2f(tap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let h3 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv + vec2f(0.0, tap), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let h4 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv - vec2f(0.0, tap), vec2f(0.0), vec2f(1.0)), 0.0).r;
            h_reg = h_reg * 0.4 + (h1 + h2 + h3 + h4) * 0.15;
        }
        h_e = mix(h_e, max(h_reg, 0.0), dem_w);
    }
    if (lidar_w > 0.001) {
        var h_l = textureSampleLevel(lidar_tex, gis_sampler, lidar_uv, 0.0).r;
        if (job.level < 17u) {
            let ltap = min(0.05, 0.35 * cell_size(job.level) / max(F.lidar_size_m, 1.0));
            let l1 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv + vec2f(ltap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let l2 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv - vec2f(ltap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let l3 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv + vec2f(0.0, ltap), vec2f(0.0), vec2f(1.0)), 0.0).r;
            let l4 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv - vec2f(0.0, ltap), vec2f(0.0), vec2f(1.0)), 0.0).r;
            h_l = h_l * 0.4 + (l1 + l2 + l3 + l4) * 0.15;
        }
        h_e = mix(h_e, h_l, lidar_w);
    }
    var detail_scale = 0.55;
    if (job.level <= 14u) {
        detail_scale = 0.0;
    } else if (h_e <= 0.35 && lidar_w < 0.5) {
        detail_scale = 0.0;
    } else if (dem_w > 0.001) {
        let gis = textureSampleLevel(gis_mask, gis_sampler, dem_uv, 0.0);
        let micro = mix(0.85, 1.25, gis.b) * (1.0 - 0.25 * gis.a * F.era_urban);
        detail_scale = mix(0.55, micro, dem_w);
    }
    return vec4f(h_e, dem_w, lidar_w, detail_scale);
}

// Makes a row of weights in `line`. All threads stand at the same x at any time, so they pass from one cell of a wave to the next
// together.
fn row_of(list: u32, job: Job, origin: vec3i, first: u32, row: u32, busy: bool, k: i32) {
    let yz = vec2u(row % SIDE, row / SIDE);
    var close = 0u;             // a bit for each weight near the surface
    if (job.source == NONE) { for (var x = 0u; x < SIDE; x++) { line[first + x] = root_at(job, vec3i(vec3u(x, yz)) - 1); } }
    else if (job.level < SMOOTH) { close = rough_row(job, origin, first, yz, busy); }
    else if (busy && job.level < ROCK_SMOOTH) { close = ground_row(job, origin, first, yz, true, true); }
    else { close = ground_row(job, origin, first, yz, busy, false); }
    if (close != 0u && k >= 0 && (rock & 1u) != 0u && (F.dem_mode < 0.5 || job.level > 14u)) {
        if (job.level < SMOOTH || (rock & 2u) != 0u) { beds_row(list, job, origin, first, yz, close, u32(k)); }
        else { smooth_beds_row(list, job, origin, first, yz, close, u32(k)); }
    }
    // Anchor real-world Caernarfon / Whole-Planet Earth elevation for levels 1..18.
    if (F.dem_mode > 0.5 && job.source != NONE && job.level >= 1u && job.level <= 18u) {
        let cell_m = cell_size(job.level);
        let steps = 1 << (ROOT_BITS - 4u - job.level);
        for (var x = 0u; x < SIDE; x++) {
            let spot_here = Spot(origin + (vec3i(vec3u(x, yz)) - 1) * steps, vec3f(0.0));
            let dem = caernarfon_dem(job, spot_here);
            if (job.level <= 14u) {
                let lvl_w = select(1.0, 0.35 * f32(job.level), job.level <= 2u);
                line[first + x] = (altitude(spot_here) - dem.x * lvl_w) / cell_m;
            } else if (dem.z > 0.001) {
                let d_lidar = (altitude(spot_here) - dem.x) / cell_m;
                let w_lvl = select(dem.z, dem.z * 0.72, job.level == 18u);
                line[first + x] = mix(line[first + x], d_lidar, w_lvl);
            } else if (dem.x <= 0.15) {
                line[first + x] = altitude(spot_here) / cell_m;
            }
        }
    }
    // The stones that have grown large enough become ground.
    for (var word = 0u; word < 2u; word++) {
        for (var bits = atomicLoad(&joining[word]); bits != 0u; bits &= bits - 1u) {
            let s = lists[list].stones[32u * word + firstTrailingBit(bits)];
            for (var x = 0u; x < SIDE; x++) {
                let i = vec3f(vec3i(vec3u(x, yz)) - 1);
                let value = line[first + x];
                let off = i - s.at;
                let most = stone_within(s.bound, value);
                if (most > 0.0 && dot(off, off) < most * most) { line[first + x] = min(value, stone_at(s, i).w); }
            }
        }
    }
}

// Weights that give back the round shape itself, not its mean over a cell of 262 km: that lies 3.6 km lower. So twice the height at
// a point less the mean of those at the six round it.
//
// Here a weight's last bit is worth up to 500 m, and nothing below ever makes it good again. As a difference of radii in metres it came
// out rounded otherwise on some cards, by how the compiler had put the sum in order: on an M1 Max the ground lay 9 to 13 m
// off in places. So nothing large is taken from anything nearly as large here but in whole numbers. All is counted in cells: `n`
// is the square of the point's radius, and each pair of points across from each other gives what their mean lies above it.
const ROUND   = RADIUS / ROOT_CELL;
const SQUARED = ROUND * ROUND;
fn root_at(job: Job, i: vec3i) -> f32 {
    let g = job.at * CELLS + i;
    let n = dot(g, g);
    let r = sqrt(f32(n));
    var above = 0.0;
    for (var k = 0u; k < 3u; k++) {
        let far = 4 * g[k] * g[k];
        let both = sqrt(f32((n + 1) * (n + 1) - far));      // the radii of the pair, multiplied
        above += (f32(3 * n + 1 - far) + both) / ((f32(n) + both) * (sqrt(2.0 * (f32(n + 1) + both)) + 2.0 * r));
    }
    return (f32(n - i32(floor(SQUARED))) - fract(SQUARED)) / (r + ROUND) - above / 3.0;
}

// The parent's weights on a row of the child's, at two of its own places along it. Even lattice points (`odd` 1) sit on a parent's
// point: 1 6 1 over 8. Odd ones between two: 1 1 over 2. There the third counts for nothing, and lies beyond the last at
// the brick's edge.
fn parents_at(two: u32, yz: vec2u) -> vec2f {
    let odd = yz & vec2u(1u);
    let first = two + 6u * ((yz.x >> 1u) + 11u * (yz.y >> 1u));
    let share = select(vec3f(0.5, 0.5, 0.0), vec3f(0.125, 0.75, 0.125), odd.x == 1u);
    let deep = select(vec3f(0.5, 0.5, 0.0), vec3f(0.125, 0.75, 0.125), odd.y == 1u);
    return deep.x * parents_in(first, share, odd.x) + deep.y * parents_in(first + 66u, share, odd.x) + deep.z * parents_in(first + 132u * odd.y, share, odd.x);
}
fn parents_in(o: u32, share: vec3f, odd: u32) -> vec2f {
    return share.x * unpack2x16float(src[o]) + share.y * unpack2x16float(src[o + 6u]) + share.z * unpack2x16float(src[o + 12u * odd]);
}

// The parent's surface at a weight of a row, in cells of the child, which are half as long. `p` holds four of the parent's weights and
// goes on with x.
fn parents_begin(yz: vec2u) -> vec4f { return vec4f(parents_at(0u, yz), parents_at(1u, yz)); }
fn parent_step(p: ptr<function, vec4f>, x: u32, yz: vec2u) -> f32 {
    if (x > 0u && (x & 3u) == 0u) { *p = vec4f((*p).zw, parents_at((x >> 2u) + 1u, yz)); }
    let q = select((*p).xyz, (*p).yzw, (x & 2u) != 0u);
    return select(q.x + q.y, 0.25 * (q.x + q.z) + 1.5 * q.y, (x & 1u) == 1u);
}

// The octave of detail that this level adds, along a row.
struct Own { ways : vec4u, t : vec2f, run : Run }
fn own_begin(yz: vec2u) -> Own {
    let i = yz + 7u;
    let o = (i.x >> 3u) + 5u * (i.y >> 3u);
    return Own(vec4u(waves[o], waves[o + 1u], waves[o + 5u], waves[o + 6u]), vec2f(i & vec2u(7u)) / 8.0, Run(vec2f(0.0), vec2f(0.0)));
}
fn own_step(own: ptr<function, Own>, x: u32) {
    if (x != 0u && (x & 7u) != 1u) { return; }
    let ways = (*own).ways >> vec4u(6u * ((x + 7u) >> 3u));
    (*own).run = Run(across(ways & vec4u(63u), (*own).t), across((ways >> vec4u(6u)) & vec4u(63u), (*own).t));
}
fn own_at(own: Own, x: u32) -> f32 { return between(own.run, f32((x + 7u) & 7u) / 8.0); }

// A row of the ground: the parent's surface and the octave of detail that this level adds. Gives a bit for each weight that is near
// the surface: detail matters to no other. `rocky`: how rocky it is follows from its waves. Else from the corners, beside which
// all waves that say what the ground is are long.
fn ground_row(job: Job, origin: vec3i, first: u32, yz: vec2u, busy: bool, rocky: bool) -> u32 {
    let f = (vec2f(yz) - 1.0) / 16.0;
    let land_a = mix(mix(corners[0], corners[2], f.x), mix(corners[4], corners[6], f.x), f.y);
    let land_b = mix(mix(corners[1], corners[3], f.x), mix(corners[5], corners[7], f.x), f.y);
    let steps = 1 << (ROOT_BITS - 4u - job.level);          // in a cell. Below level 26 it is no whole number, and nobody asks
    let from_ = origin - steps;
    let long = vec2f(4096.0, 2048.0);       // the waves, in steps
    let begin = vec2f(from_.xx & (vec2i(long) - 1)) / long;
    let shift = fract(vec2f(91.0, 92.0) * 0.618);
    var cell = vec2f(-1.0);
    var rock_a = Run(vec2f(0.0), vec2f(0.0));
    var rock_b = rock_a;
    var own = own_begin(yz);
    var p = parents_begin(yz);
    var close = 0u;
    for (var x = 0u; x < SIDE; x++) {
        var value = parent_step(&p, x, yz);
        // Where the waves change their shape. All threads do it at once, needed or not: one by one, as each came near the
        // surface, the others waited for it.
        if (busy) { own_step(&own, x); }
        var t = vec2f(0.0);
        if (rocky) {
            let way = begin + f32(x) * f32(steps) / long;
            let g = fract(way) + shift;
            let here = floor(way) + floor(g);
            if (any(here != cell)) {
                let c = vec2u(here - floor(begin + shift));
                rock_a = kept_run(1u, c.x, from_, steps, yz);
                rock_b = kept_run(2u, c.y, from_, steps, yz);
                cell = here;
            }
            t = fract(g);
        }
        if (busy && abs(value) < 2.0 * NEAR) {
            close |= 1u << x;
            var land = mix(land_a, land_b, (f32(x) - 1.0) / 16.0);
            if (rocky) { land.y = rockiness_of(vec2f(between(rock_a, t.x), between(rock_b, t.y)), land.x); }
            var d_scale = 1.0;
            if (F.dem_mode > 0.5) {
                let i_rel = vec3i(vec3u(x, yz)) - 1;
                var spot_here = Spot(origin, vec3f(i_rel) * cell_size(job.level));
                if (job.level <= 26u) { spot_here = Spot(origin + i_rel * steps, vec3f(0.0)); }
                d_scale = caernarfon_dem(job, spot_here).w;
            }
            value += octave(own_at(own, x), steepness(job.level, land.x, land.y, 0.0)) * d_scale;
        }
        line[first + x] = value;
    }
    return close;
}

// The same for a coarse brick, where only the wide waves can be told from the corners, and below `LAND_SMOOTH` none.
fn rough_row(job: Job, origin: vec3i, first: u32, yz: vec2u, busy: bool) -> u32 {
    let steps = 1 << (ROOT_BITS - 4u - job.level);
    let f = (vec2f(yz) - 1.0) / 16.0;
    let land_a = mix(mix(corners[0], corners[2], f.x), mix(corners[4], corners[6], f.x), f.y);
    let land_b = mix(mix(corners[1], corners[3], f.x), mix(corners[5], corners[7], f.x), f.y);
    let rocky = busy && job.level >= 14u;
    var rock_a = Walk(Run(vec2f(0.0), vec2f(0.0)), NOWHERE);
    var rock_b = rock_a;
    var own = own_begin(yz);
    var p = parents_begin(yz);
    var close = 0u;
    for (var x = 0u; x < SIDE; x++) {
        var value = parent_step(&p, x, yz);
        if (busy) {
            own_step(&own, x);
            let at = origin + (vec3i(vec3u(x, yz)) - 1) * steps;
            var u = vec2f(0.0);
            if (rocky) { u = vec2f(run_on(&rock_a, at, 12u, 91u), run_on(&rock_b, at, 11u, 92u)); }
            if (abs(value) < 2.0 * NEAR || job.level < 14u) {
                close |= 1u << x;
                var land = mix(land_a, land_b, (f32(x) - 1.0) / 16.0);
                var high = 0.0;
                if (job.level < LAND_SMOOTH) { land = vec2f(relief_at(Spot(at, vec3f(0.0))), 0.0); }
                if (job.level < 14u) { high = altitude(Spot(at, vec3f(0.0))) - value * cell_size(job.level); }
                if (rocky) { land.y = rockiness_of(vec2f(between(rock_a.run, u.x), between(rock_b.run, u.y)), land.x); }
                var d_scale = 1.0;
                if (F.dem_mode > 0.5) { d_scale = caernarfon_dem(job, Spot(at, vec3f(0.0))).w; }
                value += octave(own_at(own, x), steepness(job.level, land.x, land.y, high)) * d_scale;
                if (job.level == LIFTED && F.dem_mode < 0.5) { value -= lift(land.x) / cell_size(LIFTED); }
            }
        }
        line[first + x] = value;
    }
    return close;
}

// The beds of the rock, cut in at the first level that can hold them: in any brick, coarse or with a fault through it.
fn beds_row(list: u32, job: Job, origin: vec3i, first: u32, yz: vec2u, close: u32, k: u32) {
    let steps = 1 << (ROOT_BITS - 4u - job.level);
    let f = (vec2f(yz) - 1.0) / 16.0;
    let kind_a = mix(mix(kinds[0], kinds[2], f.x), mix(kinds[4], kinds[6], f.x), f.y);
    let kind_b = mix(mix(kinds[1], kinds[3], f.x), mix(kinds[5], kinds[7], f.x), f.y);
    let relief_a = mix(mix(corners[0].x, corners[2].x, f.x), mix(corners[4].x, corners[6].x, f.x), f.y);
    let relief_b = mix(mix(corners[1].x, corners[3].x, f.x), mix(corners[5].x, corners[7].x, f.x), f.y);
    let folded = FOLD_BITS - job.level;
    let low = vec3i(lowest[0], lowest[1], lowest[2]);
    let slip = f32(rock >> 8u) * 0.5;
    let faulted = (rock & 2u) != 0u;
    let stones = (atomicLoad(&in_beds[0]) | atomicLoad(&in_beds[1]) | atomicLoad(&in_beds[2])) != 0u;
    if (stones) { keep_off_row(list, first / SIDE, yz); }
    var fold_a = Walk(Run(vec2f(0.0), vec2f(0.0)), NOWHERE);
    var fold_b = fold_a;
    var fold_c = fold_a;
    var ripple = fold_a;
    var u = vec4f(0.0);
    for (var x = 0u; x < SIDE; x++) {
        let at = origin + (vec3i(vec3u(x, yz)) - 1) * steps;
        if (17u < folded) { u.x = run_on(&fold_a, at, 17u, 61u); }
        if (14u < folded) { u.y = run_on(&fold_b, at, 14u, 62u); }
        if (12u < folded) { u.z = run_on(&fold_c, at, 12u, 63u); }
        if (k >= 2u) { u.w = run_on(&ripple, at, 10u, 33u); }
        if ((close & (1u << x)) == 0u) { continue; }
        let kind = mix(kind_a, kind_b, (f32(x) - 1.0) / 16.0);
        if (kind.x <= 0.0) { continue; }
        var apart = 1.0;
        if (stones) { apart = off_stones(first / SIDE, x); }
        if (apart <= 0.0) { continue; }
        let value = line[first + x];
        var d = altitude(Spot(at, vec3f(0.0))) - value * cell_size(job.level) + kind.w;
        if (17u < folded) { d += FOLDS[1].y * between(fold_a.run, u.x); }
        if (14u < folded) { d += FOLDS[2].y * between(fold_b.run, u.y); }
        if (12u < folded) { d += FOLDS[3].y * between(fold_c.run, u.z); }
        if (k >= 2u) { d += RIPPLE * between(ripple.run, u.w); }
        var ledge_ = 0.0;
        if (faulted) { ledge_ = ledge_at(d, kind.xyz, k); }
        else { ledge_ = ledge_here(d + slip, kind.x, k, low); }
        // Wind and water work on steep rock in the mountains. Under moss the beds lie as they were.
        line[first + x] = value - ledge_ * mix(0.15, 1.0, mix(relief_a, relief_b, (f32(x) - 1.0) / 16.0)) * apart;
    }
}
// The same without a fault and from level `SMOOTH` on: the three folds and the ripples side by side, so there is one question at each
// weight, whether any of them passes into its next cell, and not four.
fn smooth_beds_row(list: u32, job: Job, origin: vec3i, first: u32, yz: vec2u, close: u32, k: u32) {
    let steps = 1 << (ROOT_BITS - 4u - job.level);
    let f = (vec2f(yz) - 1.0) / 16.0;
    let kind_a = mix(mix(kinds[0].xw, kinds[2].xw, f.x), mix(kinds[4].xw, kinds[6].xw, f.x), f.y);
    let kind_b = mix(mix(kinds[1].xw, kinds[3].xw, f.x), mix(kinds[5].xw, kinds[7].xw, f.x), f.y);
    let relief_a = mix(mix(corners[0].x, corners[2].x, f.x), mix(corners[4].x, corners[6].x, f.x), f.y);
    let relief_b = mix(mix(corners[1].x, corners[3].x, f.x), mix(corners[5].x, corners[7].x, f.x), f.y);
    let low = vec3i(lowest[0], lowest[1], lowest[2]);
    let slip = f32(rock >> 8u) * 0.5;
    let stones = (atomicLoad(&in_beds[0]) | atomicLoad(&in_beds[1]) | atomicLoad(&in_beds[2])) != 0u;
    if (stones) { keep_off_row(list, first / SIDE, yz); }
    // How much each counts at this level: the longer folds lie in the corners already.
    let much = select(vec4f(0.0), vec4f(FOLDS[1].y, FOLDS[2].y, FOLDS[3].y, RIPPLE), vec4<bool>(k < 2u, k < 3u, k < 4u, 1u < k));
    let from_ = origin - steps;
    let long = vec4f(131072.0, 16384.0, 4096.0, 1024.0);    // the waves, in steps
    let begin = vec4f(from_.xxxx & (vec4i(long) - 1)) / long;
    let shift = fract(vec4f(61.0, 62.0, 63.0, 33.0) * 0.618);
    var cell = vec4f(-1.0);
    var before_x : vec4f;       // of four runs
    var before_y : vec4f;
    var behind_x : vec4f;
    var behind_y : vec4f;
    for (var x = 0u; x < SIDE; x++) {
        let way = begin + f32(x) * f32(steps) / long;
        let g = fract(way) + shift;
        let here = floor(way) + floor(g);
        if (any(here != cell)) {
            let c = vec4u(here - floor(begin + shift));
            let a = kept_run(3u, c.x, from_, steps, yz);
            let b = kept_run(4u, c.y, from_, steps, yz);
            let d = kept_run(5u, c.z, from_, steps, yz);
            let e = kept_run(6u, c.w, from_, steps, yz);
            before_x = vec4f(a.before.x, b.before.x, d.before.x, e.before.x);
            before_y = vec4f(a.before.y, b.before.y, d.before.y, e.before.y);
            behind_x = vec4f(a.behind.x, b.behind.x, d.behind.x, e.behind.x);
            behind_y = vec4f(a.behind.y, b.behind.y, d.behind.y, e.behind.y);
            cell = here;
        }
        if ((close & (1u << x)) == 0u) { continue; }
        let t = fract(g);
        let bent = dot(much, mix(before_x * t + before_y, behind_x * (t - 1.0) + behind_y, t * t * t * (t * (t * 6.0 - 15.0) + 10.0)));
        let part = (f32(x) - 1.0) / 16.0;
        let kind = mix(kind_a, kind_b, part);
        var apart = 1.0;
        if (stones) { apart = off_stones(first / SIDE, x); }
        let value = line[first + x];
        let deep = altitude(Spot(from_ + vec3i(vec3u(x, yz)) * steps, vec3f(0.0))) - value * cell_size(job.level) + kind.y + bent + slip;
        line[first + x] = value - ledge_here(deep, max(kind.x, 0.0), k, low) * mix(0.15, 1.0, mix(relief_a, relief_b, part)) * apart;
    }
}
// Stones came from elsewhere: the beds of the hill do not go on in them. Those the ground has swallowed are ground by now, so they
// must be asked for. How far the beds of a row keep off them, a byte for each weight. Apart from the beds, whose waves
// leave no room for the shape of a stone: a third of a thread's numbers had to be put aside for each.
var<workgroup> aside : array<u32, 960>;
fn off_stones(l: u32, x: u32) -> f32 { return f32(extractBits(aside[5u * l + (x >> 2u)], 8u * (x & 3u), 8u)) / 255.0; }
fn keep_off_row(list: u32, l: u32, yz: vec2u) {
    for (var x = 0u; x < 5u; x++) { aside[5u * l + x] = 0xffffffffu; }
    let near = lists[list].near;
    for (var word = 0u; word < 3u; word++) {
        for (var bits = atomicLoad(&in_beds[word]); bits != 0u; bits &= bits - 1u) {
            let j = 32u * word + firstTrailingBit(bits);
            let s = lists[list].stones[select(ROOM_ - 1u - (j - near), j, j < near)];
            let most = s.bound + 4.0;
            for (var x = 0u; x < SIDE; x++) {
                let i = vec3f(vec3i(vec3u(x, yz)) - 1);
                let off = i - s.at;
                if (dot(off, off) >= most * most) { continue; }
                let apart = u32(255.0 * smoothstep(1.0, 3.5, stone_at(s, i).w));
                let o = 5u * l + (x >> 2u);
                let at = 8u * (x & 3u);
                aside[o] = insertBits(aside[o], min(extractBits(aside[o], at, 8u), apart), at, 8u);
            }
        }
    }
}

// The beds that a brick may meet, round the one that the surface cuts in its middle: how much those of the two thickest sizes let
// the thinner show, and the tones of the size this level cuts. A weight reads three of these; it made up to twelve hashes for
// them. A brick lies within five beds of its middle, folds and all, unless a fault runs through it: then it does without.
const TABLED = 16u;
var<workgroup> beds : array<u32, 48>;           // where one ends, 12 bits, its number and the next one's, 10 bits each
var<workgroup> lowest : array<i32, 3>;
var<workgroup> rock : u32;                      // 1: has beds. 2: with a fault in them. From bit 8: else how far they have slipped, half metres
fn middle_of(job: Job) -> vec3i { return corner_of(job.at, job.level) + (1 << (ROOT_BITS - 1u - job.level)); }
fn slipped(y: f32, z: f32) -> f32 { return select(0.0, SLIPS.x, y > 0.06) + select(0.0, SLIPS.y, z > -0.05); }
fn deep_of(job: Job) -> f32 {
    // The weight in the middle, if it lies near the surface: only such are asked.
    let value = clamp(2.0 * unpack2x16float(src[362]).y, -8.0, 8.0);
    var d = altitude(Spot(middle_of(job), vec3f(0.0))) - value * cell_size(job.level) + slipped(wide[168], wide[169]);
    for (var j = 0u; j < 4u; j++) { d += FOLDS[j].y * wide[170u + j]; }
    return d;
}
fn lay(job: Job, k: u32, l: u32) {
    let slot = l / TABLED;
    let size = select(slot, k, slot == 2u);
    let d = deep_of(job);
    let low = i32(floor(d / thickness(size))) - i32(TABLED / 2u);
    let here = bed_of(low + i32(l % TABLED), 70u + size);
    let there = bed_of(low + i32(l % TABLED) + 1, 70u + size);
    let two = select(vec2f(here.z, there.z), 0.5 + 0.5 * vec2f(here.y, there.y), slot == 2u);
    beds[l] = u32(round(here.x * 4095.0)) | (u32(round(two.x * 1023.0)) << 12u) | (u32(round(two.y * 1023.0)) << 22u);
    if (l % TABLED == 0u) { lowest[slot] = low; }
}
// Has the rock beds here, and does a fault run through the brick? A weight lies up to a cell outside the corners.
fn rock_of(k: u32) -> u32 {
    var bedded = 0.0;
    var least = vec2f(1e9);
    var most = vec2f(-1e9);
    for (var c = 0u; c < 8u; c++) {
        let kind = kind_of(vec4f(wide[40u + c], wide[48u + c], wide[56u + c], wide[64u + c]));
        bedded = max(bedded, kind.x);
        least = min(least, kind.yz);
        most = max(most, kind.yz);
    }
    let zone = fault_zone(k) + 0.25 * (most - least);
    let clear = (least > zone) | (most < -zone);
    return select(0u, 1u, bedded > 0.0) | select(2u, 0u, all(clear)) | (u32(2.0 * slipped(wide[56], wide[64])) << 8u);
}
fn bed_here(d: f32, slot: u32, size: u32, low: i32, soft: f32) -> f32 {
    let t = d / thickness(size);
    let i = floor(t);
    let word = beds[TABLED * slot + u32(clamp(i32(i) - low, 0, i32(TABLED) - 1))];
    let end = f32(word & 4095u) / 4095.0;
    return mix(f32((word >> 12u) & 1023u), f32(word >> 22u), smoothstep(end - soft, end + soft, t - i)) / 1023.0;
}
// `ledge_at` (field.wgsl), read from there.
fn ledge_here(d: f32, share: f32, k: u32, low: vec3i) -> f32 {
    var show = 1.0;
    if (k >= 1u) { show *= mix(0.12, 1.25, bed_here(d, 0u, 0u, low.x, 0.03)); }
    if (k >= 2u) { show *= mix(0.12, 1.25, bed_here(d, 1u, 1u, low.y, 0.03)); }
    return share * (2.0 * bed_here(d, 2u, k, low.z, 0.04) - 1.0) * show * LEDGES[k];
}

// What the wide waves make of a corner.
fn corner(list: u32, job: Job, l: u32) {
    let relief = relief_of(vec3f(wide[l], wide[8u + l], wide[16u + l]));
    let kind = kind_of(vec4f(wide[40u + l], wide[48u + l], wide[56u + l], wide[64u + l]));
    var fold = 0.0;
    for (var j = 0u; j < 4u; j++) { if (u32(FOLDS[j].x) >= FOLD_BITS - job.level) { fold += FOLDS[j].y * wide[88u + 8u * j + l]; } }
    corners[l] = vec2f(relief, rockiness_of(vec2f(wide[72u + l], wide[80u + l]), relief));
    kinds[l] = vec4f(kind, fold);
    if (KEEP_LAND) {
        let spot = Spot(corner_of(job.at + vec3i(vec3u(l & 1u, (l >> 1u) & 1u, l >> 2u)), job.level), vec3f(0.0));
        let least = land_from(job.level);
        var tone = 0.0;
        for (var j = 0u; j < 6u; j++) { if (WIDE[15u + j].x >= least) { tone += wide[120u + 8u * j + l]; } }
        fold = 0.0;
        for (var j = 0u; j < 4u; j++) { if (u32(FOLDS[j].x) >= folds_from(job.level)) { fold += FOLDS[j].y * wide[88u + 8u * j + l]; } }
        let rocky = select(0.0, wide[72u + l], WIDE[9].x >= least) + 0.4 * select(0.0, wide[80u + l], WIDE[10].x >= least);
        made[list].lands[l] = vec4f(relief, arid_of(spot, vec2f(wide[24u + l], wide[32u + l])), tone, fold);
        made[list].kinds[l] = vec4f(kind, rocky);
    }
}

// A wave along a row of weights. Within a cell of its lattice only x changes, so what the slopes round the row come to is
// worked out once for the cell, at its end before and its end behind: how the wave rises along x there, and the rest. The same
// as `noise` (field.wgsl), summed in another order.
struct Run { before : vec2f, behind : vec2f }
fn fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
fn between(run: Run, t: f32) -> f32 {
    return mix(run.before.x * t + run.before.y, run.behind.x * (t - 1.0) + run.behind.y, fade(t));
}
// The four slopes round a row at one end of a cell, weighed by how near each is. `f`: where the row runs between them.
fn across(ways: vec4u, f: vec2f) -> vec2f {
    let n = ways & vec4u(15u);
    let a = select(vec4f(1.0), vec4f(-1.0), (ways & vec4u(16u)) != vec4u(0u));
    let b = select(vec4f(1.0), vec4f(-1.0), (ways & vec4u(32u)) != vec4u(0u));
    let y = vec4f(f.x, f.x - 1.0, f.x, f.x - 1.0);
    let z = vec4f(f.y, f.y, f.y - 1.0, f.y - 1.0);
    let along = select(vec4f(0.0), a, n < vec4u(8u));
    let rest = select(a * y + b * z, b * select(z, y, n < vec4u(4u)), n < vec4u(8u));
    let w = vec2f(fade(f.x), fade(f.y));
    let share = vec4f((1.0 - w.x) * (1.0 - w.y), w.x * (1.0 - w.y), (1.0 - w.x) * w.y, w.x * w.y);
    return vec2f(dot(along, share), dot(rest, share));
}
// Where a place of whole steps lies in the lattice of a wave, as `noise_in` has it.
struct Cell { at : vec3i, t : vec3f }
fn cell_in(at: vec3i, bits: u32, seed: u32) -> Cell {
    let f = vec3f(at & vec3i((1 << bits) - 1)) / f32(1u << bits) + fract(f32(seed) * vec3f(0.618, 0.414, 0.732));
    let whole = floor(f);
    return Cell((at >> vec3u(bits)) + vec3i(whole), f - whole);
}
// One of `RUNS` along a row, from the slopes kept: in cell c, counted from the one where the brick begins.
fn kept_run(wave: u32, c: u32, from_: vec3i, steps: i32, yz: vec2u) -> Run {
    let whole = cell_in(from_, RUNS[wave].x, RUNS[wave].y).at.yz;
    let here = cell_in(from_ + vec3i(0, vec2i(yz) * steps), RUNS[wave].x, RUNS[wave].y);
    let o = 25u * wave + dot(vec2u(here.at.yz - whole), vec2u(1u, 5u));
    let ways = vec4u(waves[o], waves[o + 1u], waves[o + 5u], waves[o + 6u]) >> vec4u(6u * c);
    return Run(across(ways & vec4u(63u), here.t.yz), across((ways >> vec4u(6u)) & vec4u(63u), here.t.yz));
}
// Any wave, in a coarse brick: its slopes are asked for on the way. Takes it on to the weight at `at` and gives how far along its
// cell that lies.
struct Walk { run : Run, cell : i32 }
const NOWHERE = -2147483647;
fn run_on(walk: ptr<function, Walk>, at: vec3i, bits: u32, seed: u32) -> f32 {
    let here = cell_in(at, bits, seed);
    if (here.at.x != (*walk).cell) {
        if (here.at.x == (*walk).cell + 1) { (*walk).run.before = (*walk).run.behind; } else { (*walk).run.before = across(ways_at(here.at, seed), here.t.yz); }
        (*walk).run.behind = across(ways_at(here.at + vec3i(1, 0, 0), seed), here.t.yz);
        (*walk).cell = here.at.x;
    }
    return here.t.x;
}
fn ways_at(c: vec3i, seed: u32) -> vec4u {
    return vec4u(slope_of(c, seed), slope_of(c + vec3i(0, 1, 0), seed), slope_of(c + vec3i(0, 0, 1), seed), slope_of(c + vec3i(0, 1, 1), seed));
}
