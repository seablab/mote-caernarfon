//! uses field forest stones skin
// WHY: turns a brick's field into splats. Every cell the surface passes through gives one splat, pulled
// onto the surface. Normal and colour are worked out here, once, and so is the look of the parent at the same
// spot: a new splat starts out as a piece of its parent and slides from there to itself.
//
// In three steps. `cells` finds the cells of a brick and takes room for their splats. `splats` makes them, 64 at a time: each
// chunk has 64 threads of its own. `page` sums the brick up. In one step it took a sixth longer: the 256 threads of a brick made
// its splats in two rounds, few bricks have enough for the second, and all of them held the room that one splat needs while
// they looked for cells.

// The chunks to fill: which job, which of its chunks (from bit 12), how many splats (from bit 16); and where it lies.
struct Queue { x : atomic<u32>, y : u32, z : u32, count : atomic<u32>, list : array<vec2u> }
struct QueueRead { x : u32, y : u32, z : u32, count : u32, list : array<vec2u> }
const AT_ONCE = 4u;             // chunks a group of `splats` fills

@group(0) @binding(0) var<storage, read> lists : array<List>;          // each brick's job, and the stones that touch it
@group(0) @binding(1) var<storage, read> field : array<u32>;      // halves, two to a word
@group(0) @binding(2) var<storage, read_write> pages : array<Page>;
@group(0) @binding(3) var<storage, read_write> place : array<u32>;     // and the parent's look, from elder_from(F). `cells` leaves each splat's cell in it
@group(0) @binding(4) var<storage, read_write> look : array<vec2u>;
@group(0) @binding(5) var<storage, read_write> table : array<u32>;     // the page of each chunk, the chunks of each page, its solid blocks
@group(0) @binding(6) var<storage, read_write> nodes : array<Node>;
@group(0) @binding(7) var<storage, read_write> control : Control;
@group(0) @binding(8) var<uniform> F : Frame;
@group(0) @binding(9) var<storage, read_write> made : array<Made>;
@group(0) @binding(10) var<storage, read_write> queue : Queue;
@group(0) @binding(10) var<storage, read> turns : QueueRead;           // the same, for `splats`, which is dispatched from it
@group(0) @binding(11) var gis_mask : texture_2d<f32>;
@group(0) @binding(12) var gis_sampler : sampler;

const POINTS = 17u;
const MOST   = 512u;
const BAND   = 1.35;            // cells: all finer octaves together move the surface at most 0.75 in
const STANDS = 1.75;            // and out, with the stones still to come, which are half as large there
const SINK   = 1.3;             // cells: the hull stays this far below, so it never shows
const CLOSE  = 0.1;             // cells: a pull shorter than this ends on the surface. A place is kept in steps of 1/16
const CLOSE_THERE = 0.25;       // and on the parent's, whose cells are twice as large
const FROM_AFAR = 8u;           // below this level cells are kilometres, and the snow line lies within a part of one
const CLOSE_AFAR = 0.01;

fn weight(base: u32, c: vec3u) -> f32 { let o = base + c.x + SIDE * (c.y + SIDE * c.z); return half_at(field[o >> 1u], o); }

// Slope and value of the field at p, in cells.
fn sample(base: u32, p: vec3f) -> vec4f {
    let c = min(vec3u(p), vec3u(15u));
    let t = p - vec3f(c);
    let x = spline(t.x); let y = spline(t.y); let z = spline(t.z);
    let dx = spline_slope(t.x); let dy = spline_slope(t.y); let dz = spline_slope(t.z);
    var r = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        for (var j = 0u; j < 4u; j++) {
            let o = base + c.x + SIDE * (c.y + j + SIDE * (c.z + k));
            let word = o >> 1u;
            let row = four_at(field[word], field[word + 1u], field[word + 2u], o);
            let s = dot(row, x);
            r += vec4f(dot(row, dx) * y[j] * z[k], s * dy[j] * z[k], s * y[j] * dz[k], s * y[j] * z[k]);
        }
    }
    return r;
}

// The surface as it is drawn at a level: the ground, or a stone that stands out of it. `on` is that stone. Most stones of a brick lie
// nowhere near, so only those of `some` are asked, the bits of the block that p lies in, and those past the 32nd, of which there
// are seldom any. The others would be passed over here.
struct Surface { field : vec4f, on : i32 }
const STONE_REACH = 3.0;
fn with_stones(list: u32, some: u32, near: u32, ground: vec4f, p: vec3f, level: u32) -> Surface {
    var r = Surface(ground, -1);
    var bits = some;
    var next = 32u;
    while (bits != 0u || next < near) {
        var k = next;
        if (bits != 0u) { k = firstTrailingBit(bits); bits &= bits - 1u; } else { next++; }
        let size = lists[list].stones[k].size;
        if (size > level || size + SWALLOWED <= level) { continue; }
        let off = p - lists[list].stones[k].at;
        let bound = lists[list].stones[k].bound;
        let most = min(bound + STONE_REACH, stone_within(bound, r.field.w));
        if (most <= 0.0 || dot(off, off) > most * most) { continue; }
        let d = stone_at(lists[list].stones[k], p);
        if (d.w < r.field.w) { r = Surface(d, i32(k)); }
    }
    return r;
}
// The bits of the stones that reach a block, or `margin` beyond it: of the near ones, or of the far.
fn stones_near(list: u32, far: bool, block: vec3u, margin: f32) -> u32 {
    let low = vec3f(block * 4u) - margin;
    let high = vec3f(block * 4u + 4u) + margin;
    let count = select(lists[list].near, lists[list].far, far);
    var bits = 0u;
    for (var k = 0u; k < min(count, 32u); k++) {
        let i = select(k, ROOM_ - 1u - k, far);
        let at = lists[list].stones[i].at;
        let bound = lists[list].stones[i].bound;
        let most = max(bound + STONE_REACH, 1.23 * bound) + 0.01;       // `with_stones` and `skin` look no further
        let gap = at - clamp(at, low, high);
        if (dot(gap, gap) <= most * most) { bits |= 1u << k; }
    }
    return bits;
}
fn block_of(c: vec3u) -> u32 { let b = min(c >> vec3u(2u), vec3u(3u)); return b.x + 4u * (b.y + 4u * b.z); }

// The parent's surface, in cells of the child. Beyond the parent's edge it goes straight on.
fn elder_at(list: u32, some: u32, near: u32, job: Job, p: vec3f) -> Surface {
    let q = vec3f(vec3u(job.octant & 1u, (job.octant >> 1u) & 1u, job.octant >> 2u)) * 16.0 + p;
    let c = clamp(q, vec3f(0.0), vec3f(31.998));
    let v = sample(job.source * STRIDE, c * 0.5);
    return with_stones(list, some, near, vec4f(v.xyz, 2.0 * v.w + dot(v.xyz, q - c)), p, job.level - 1u);
}

// Where a brick is small beside a wave, its corners say enough for all splats between.
fn share_of(p: vec3f, c: u32) -> f32 {
    let w = select(1.0 - p / 16.0, p / 16.0, (vec3u(c, c >> 1u, c >> 2u) & vec3u(1u)) == vec3u(1u));
    return w.x * w.y * w.z;
}
// The land there in three parts, each asked for when it is needed: all at once they took a quarter of the room a splat has.
fn lands_between(list: u32, spot: Spot, p: vec3f, level: u32) -> vec4f {
    if (level < LAND_SMOOTH) { return vec4f(relief_at(spot), arid_at(spot), 0.0, 0.0); }
    var sum = vec4f(0.0);
    for (var c = 0u; c < 8u; c++) { sum += share_of(p, c) * made[list].lands[c]; }
    return sum;
}
fn kinds_between(list: u32, p: vec3f) -> vec4f {
    var sum = vec4f(0.0);
    for (var c = 0u; c < 8u; c++) { sum += share_of(p, c) * made[list].kinds[c]; }
    return sum;
}
fn tints_between(list: u32, p: vec3f) -> vec4f {
    var sum = vec4f(0.0);
    for (var c = 0u; c < 8u; c++) { sum += share_of(p, c) * made[list].tints[c]; }
    return sum;
}
// Of the shorter waves, those that may be long beside a brick, by its level: how long, in bits, and their seeds. Two of blotches, one of
// moss, two of ripples, one of patches of stones, and the tones.
const FINE = array<vec2u, 11>(vec2u(15u, 38u), vec2u(13u, 37u), vec2u(10u, 34u), vec2u(10u, 33u), vec2u(7u, 35u), vec2u(0u),
    vec2u(9u, 309u), vec2u(8u, 308u), vec2u(7u, 307u), vec2u(6u, 306u), vec2u(5u, 305u));
fn fine_wave(job: Job, l: u32) -> f32 {
    let k = l >> 3u;
    var wave = FINE[k];
    if (k == 5u) { wave = vec2u(PATCH_BITS - job.level, 400u + job.level); }
    if (wave.x < land_from(job.level) + select(0u, 1u, k == 3u || k == 4u) || job.level < BIGGEST) { return 0.0; }
    return noise_in(Spot(corner_of(job.at + vec3i(vec3u(l & 1u, (l >> 1u) & 1u, (l >> 2u) & 1u)), job.level), vec3f(0.0)), wave.x, wave.y);
}

// The beds a brick may meet, in nine lists: the tones of those of each size, how much thinner ones show within those of the two
// thickest, and the rust in the same two. Asked for at each splat, they took a quarter of the time a splat takes. In a word: where one ends,
// 12 bits, its number and the next one's, 10 bits each. A brick with a fault goes without: `beds_at`.
fn bed_size(slot: u32) -> u32 { return select(slot, (slot - 5u) & 1u, slot > 4u); }
fn first_bed(deep: f32, slot: u32) -> f32 { return floor(deep / thickness(bed_size(slot)) + select(0.0, RUST_LAG, slot > 6u)) - f32(BEDS_KEPT / 2u); }
fn bed_word(deep: f32, l: u32) -> u32 {
    let slot = l / BEDS_KEPT;
    let seed = select(70u, 80u, slot > 6u) + bed_size(slot);
    let i = i32(first_bed(deep, slot)) + i32(l % BEDS_KEPT);
    let here = bed_of(i, seed);
    let there = bed_of(i + 1, seed);
    let two = select(0.5 + 0.5 * vec2f(here.y, there.y), vec2f(here.z, there.z), slot == 5u || slot == 6u);
    return u32(round(here.x * 4095.0)) | (u32(round(two.x * 1023.0)) << 12u) | (u32(round(two.y * 1023.0)) << 22u);
}
fn bed_in(list: u32, slot: u32, d: f32, deep: f32, soft: f32) -> f32 {
    let t = d / thickness(bed_size(slot)) + select(0.0, RUST_LAG, slot > 6u);
    let i = floor(t);
    let word = made[list].beds[BEDS_KEPT * slot + u32(clamp(i - first_bed(deep, slot), 0.0, f32(BEDS_KEPT) - 1.0))];
    let end = f32(word & 4095u) / 4095.0;
    return mix(f32((word >> 12u) & 1023u), f32(word >> 22u), smoothstep(end - soft, end + soft, t - i)) / 1023.0;
}
// `beds_at` (field.wgsl), read from there.
fn beds_in(list: u32, s: Spot, high: f32, land: Land, h: f32) -> Beds {
    if (h > 16.0) { return Beds(vec2f(0.0), vec2f(0.0)); }
    let rock = made[list].rock;
    if ((rock & 2u) != 0u) { return beds_at(s, high, land, h); }
    let blotch = blotch_at(s, land);
    var r = blotched(blotch, land.kind.x, h);
    if (land.kind.x <= 0.0) { return r; }
    let deep = made[list].deep;
    let d = depth_at(s, high, land, h) + 0.5 * f32(rock >> 8u);
    var weight = 0.50 * laid_bare(blotch, land.kind.x);
    for (var k = 0u; k < BEDS; k++) {
        let keep = beds_kept(k, h);
        if (keep.x <= 0.0) { break; }
        r.tone += keep * weight * (2.0 * bed_in(list, k, d, deep, 0.03) - 1.0);
        if (k < 2u) {
            r.rust += keep * 0.6 * land.kind.x * (2.0 * bed_in(list, 7u + k, d, deep, 0.08) - 1.0);
            weight *= mix(0.12, 1.25, bed_in(list, 5u + k, d, deep, 0.03));         // of all thinner ones
        }
        weight *= 0.88;
    }
    return r;
}

// A cell's turn. The coarsest choice of eighth changes fastest, so the first cells in line are spread over
// the whole brick; which eighth comes first is scrambled by the path so far.
fn rank_of(c: vec3u, seed: u32) -> u32 {
    var path = seed;
    var rank = 0u;
    for (var l = 0u; l < 4u; l++) {
        let s = 3u - l;
        let o = ((c.x >> s) & 1u) | (((c.y >> s) & 1u) << 1u) | (((c.z >> s) & 1u) << 2u);
        rank |= (o ^ (hash(path) >> 29u)) << (3u * l);
        path = hash2(path, o + 1u);
    }
    return rank;
}

// The three rows of weights round a corner in one layer, each summed along x.
fn rows_at(base: u32, foot: vec2u, z: u32) -> vec3f {
    var r : vec3f;
    for (var y = 0u; y < 3u; y++) {
        let o = base + foot.x + SIDE * (foot.y + y + SIDE * z);
        let h = three_at(field[o >> 1u], field[(o >> 1u) + 1u], o);
        r[y] = h.x + 4.0 * h.y + h.z;
    }
    return r;
}
// The least and the most of the four corners of a cell in one layer.
fn level_at(foot: vec2u, z: u32) -> vec2f {
    let o = foot.x + POINTS * (foot.y + POINTS * z);
    let v = vec4f(point[o], point[o + 1u], point[o + POINTS], point[o + POINTS + 1u]);
    return vec2f(min(min(v.x, v.y), min(v.z, v.w)), max(max(v.x, v.y), max(v.z, v.w)));
}

// Lowers a column of corners to the stones that stand there. Each stone is asked once which corners of the column it reaches, and all
// columns ask the same one at a time. With the question put at each corner, stones took half of this step. Those deep in the
// ground are passed over: nothing below asks how deep they lie.
fn stones_over(list: u32, level: u32, near: u32, i: u32, from_: u32, to: u32) {
    let foot = vec2f(vec2u(i % POINTS, i / POINTS));
    var close = 0u;
    for (var k = 0u; k < near; k++) {
        let size = lists[list].stones[k].size;
        if (size > level || size + SWALLOWED <= level) { continue; }
        let at = lists[list].stones[k].at;
        let bound = lists[list].stones[k].bound;
        let aside = foot - at.xy;
        let most = bound + STONE_REACH;
        let up = most * most - dot(aside, aside);
        if (up <= 0.0) { continue; }
        let reach = sqrt(up);
        var z = u32(clamp(ceil(at.z - reach), f32(from_), f32(to)));
        let last = u32(clamp(floor(at.z + reach) + 1.0, f32(from_), f32(to)));
        if (z >= last) { continue; }
        let s = lists[list].stones[k];
        for (; z < last; z++) {
            let o = i + POINTS * POINTS * z;
            let value = point[o];
            let within = stone_within(bound, value);
            let off = vec3f(aside, f32(z) - at.z);
            if (value <= -BAND || within <= 0.0 || dot(off, off) > within * within) { continue; }
            let d = stone_at(s, vec3f(foot, f32(z))).w;
            if (abs(d) < STANDS) { close |= 1u << z; }
            point[o] = min(value, d);
        }
    }
    if (close != 0u) { atomicOr(&by_stones[i], close); }
}

var<workgroup> point : array<f32, 4913>;
var<workgroup> by_stones : array<atomic<u32>, 289>; // the corners close to the skin of a stone, a bit each
var<workgroup> mask : array<atomic<u32>, 128>;      // the cells that give a splat, by rank
var<workgroup> eights : array<u32, 16>;             // how many of them in each eight words of it, and before those
var<workgroup> before : array<u32, 16>;
var<workgroup> total : u32;
var<workgroup> chunks : array<u32, 8>;
var<workgroup> octants : atomic<u32>;
var<workgroup> fine : array<f32, 88>;               // the waves of `FINE` at the brick's corners
var<workgroup> hollow : array<atomic<u32>, 2>;      // a bit for each block of 4 x 4 x 4 cells that is not solid
// For each such block a bit for each of the first 32 stones that the block can meet.
var<workgroup> meeting : array<u32, 64>;

@compute @workgroup_size(256)
fn cells(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let list = group.x;
    let job = lists[list].job;
    let base = job.target_ * STRIDE;
    let seed = corner_hash(job.at, job.level);
    let near = lists[list].near;
    if (l < 192u) {
        let i = l & 63u;
        let bits = stones_near(list, l >= 128u, vec3u(i & 3u, (i >> 2u) & 3u, i >> 4u), select(0.25 + SLIDE, 0.0, l < 64u));
        if (l < 64u) { meeting[i] = bits; } else { made[list].touching[i][(l >> 6u) - 1u] = bits; }
    }
    workgroupBarrier();

    // The field at the 17 x 17 x 17 corners of the cells. Each thread takes a column of them: going up, a corner shares two of
    // its three layers of weights with the one before. The last 33 columns are shared out, three corners a thread: with a
    // second round of whole columns 223 threads waited as long again.
    for (var turn = 0u; turn < 2u; turn++) {
        var i = l;
        var from_ = 0u;
        var to = POINTS;
        if (turn == 1u) {
            i = 256u + l % 33u;
            from_ = 3u * (l / 33u);
            to = min(from_ + 3u, POINTS);
        }
        if (from_ >= to) { break; }
        let foot = vec2u(i % POINTS, i / POINTS);
        var a = rows_at(base, foot, from_);
        var b = rows_at(base, foot, from_ + 1u);
        for (var z = from_; z < to; z++) {
            let d = rows_at(base, foot, z + 2u);
            let s = a.x + 4.0 * a.y + a.z + 4.0 * b.x + 16.0 * b.y + 4.0 * b.z + d.x + 4.0 * d.y + d.z;
            point[i + POINTS * POINTS * z] = s / 216.0;
            a = b;
            b = d;
        }
        stones_over(list, job.level, near, i, from_, to);
    }
    workgroupBarrier();

    // Which cells the surface crosses, a column a thread. What only some cells need is asked after the whole column, one after
    // the other: asked on the way, all 32 columns that run together waited in every cell where one of them had to.
    let foot = vec2u(l & 15u, l >> 4u);
    var crossings = 0u;
    var close = 0u;
    var worth = 0u;
    var air = 0u;
    var under = level_at(foot, 0u);
    for (var z = 0u; z < 16u; z++) {
        let over = level_at(foot, z + 1u);
        let lo = min(under.x, over.x);
        let hi = max(under.y, over.y);
        if (hi >= -SINK) { air |= 1u << (z >> 2u); }
        if (lo < STANDS && hi > -BAND) { worth |= 1u << (z >> 3u); }
        if (lo < 0.0 && hi >= 0.0) { crossings |= 1u << z; }
        else if (lo < 1.0 && hi > -1.0) { close |= 1u << z; }
        under = over;
    }
    // A small stone can look out between the corners. Without those cells it was an arc or a few specks.
    for (close &= atomicLoad(&by_stones[foot.x + POINTS * foot.y]); close != 0u; close &= close - 1u) {
        let c = vec3u(foot, firstTrailingBit(close));
        let some = meeting[block_of(c)];
        let a = level_at(foot, c.z);
        let b = level_at(foot, c.z + 1u);
        let d = with_stones(list, some, near, vec4f(0.0, 0.0, 0.0, 0.5 * (min(a.x, b.x) + max(a.y, b.y))), vec3f(c) + 0.5, job.level);
        if (d.on >= 0 && abs(d.field.w) < 0.45 * dot(abs(d.field.xyz), vec3f(1.0))) { crossings |= close & (~close + 1u); }
    }
    for (var bits = crossings; bits != 0u; bits &= bits - 1u) {
        let rank = rank_of(vec3u(foot, firstTrailingBit(bits)), seed);
        atomicOr(&mask[rank >> 5u], 1u << (rank & 31u));
    }
    let eighth = (foot.x >> 3u) | ((foot.y >> 3u) << 1u);
    if (worth != 0u) { atomicOr(&octants, ((worth & 1u) << eighth) | ((worth >> 1u) << (eighth + 4u))); }
    let block = (foot.x >> 2u) + 4u * (foot.y >> 2u);
    if ((air & 3u) != 0u) { atomicOr(&hollow[0], ((air & 1u) | ((air & 2u) << 15u)) << block); }
    if ((air & 12u) != 0u) { atomicOr(&hollow[1], (((air >> 2u) & 1u) | ((air & 8u) << 13u)) << block); }
    workgroupBarrier();

    if (l < 16u) {
        var sum = 0u;
        for (var k = 0u; k < 8u; k++) { sum += countOneBits(atomicLoad(&mask[8u * l + k])); }
        eights[l] = sum;
    }
    // Meanwhile the others prepare the colours: they would only wait.
    else if (l < 104u) { fine[l - 16u] = fine_wave(job, l - 16u); }
    else if (l < 104u + 9u * BEDS_KEPT && (made[list].rock & 3u) == 1u) { made[list].beds[l - 104u] = bed_word(made[list].deep, l - 104u); }
    workgroupBarrier();
    if (l >= 16u && l < 24u) {
        let c = l - 16u;
        made[list].tints[c] = vec4f(fine[c] + 0.6 * fine[8u + c], fine[16u + c], RIPPLE * fine[24u + c] + RIPPLE_FINE * fine[32u + c], fine[40u + c]);
        made[list].lands[c].z += fine[48u + c] + fine[56u + c] + fine[64u + c] + fine[72u + c] + fine[80u + c];
    }
    if (l < 16u) {
        var sum = 0u;
        for (var k = 0u; k < l; k++) { sum += eights[k]; }
        before[l] = sum;
        if (l == 15u) {
            // Room for the splats. If the store is empty after all, the brick goes without some.
            sum += eights[15];
            let want = i32((min(sum, MOST) + CHUNK - 1u) / CHUNK);
            let top = atomicSub(&control.chunks, want);
            let got = clamp(top, 0, want);
            if (got < want) { atomicAdd(&control.chunks, want - got); }
            let count = min(sum, u32(got) * CHUNK);
            let turn = atomicAdd(&queue.count, u32(got));
            atomicMax(&queue.x, (turn + u32(got) + AT_ONCE - 1u) / AT_ONCE);
            for (var k = 0u; k < u32(got); k++) {
                let chunk = control.stacks[FAMILIES + FIELDS + u32(top) - 1u - k];
                chunks[k] = chunk;
                made[list].chunks[k] = chunk;
                table[chunks_from(F) + job.node * 8u + k] = chunk;
                table[chunk] = job.node;
                queue.list[turn + k] = vec2u(list | (k << 12u) | (min(count - k * CHUNK, CHUNK) << 16u), chunk);
            }
            total = count;
            made[list].count = count;
            table[hull_from(F) + 2u * job.node] = ~atomicLoad(&hollow[0]);     // a bit for each solid block of 4 cells
            table[hull_from(F) + 2u * job.node + 1u] = ~atomicLoad(&hollow[1]);
            nodes[job.node].state = BUILT | (atomicLoad(&octants) << 8u);
        }
    }
    workgroupBarrier();

    // Each cell's place is how many come before it, by rank.
    for (; crossings != 0u; crossings &= crossings - 1u) {
        let cell = vec3u(foot, firstTrailingBit(crossings));
        let rank = rank_of(cell, seed);
        let word = rank >> 5u;
        var i = before[word >> 3u] + countOneBits(atomicLoad(&mask[word]) & ((1u << (rank & 31u)) - 1u));
        for (var k = word & 0x78u; k < word; k++) { i += countOneBits(atomicLoad(&mask[k])); }
        if (i < total) { place[chunks[i / CHUNK] * CHUNK + i % CHUNK] = start_in_cell(cell, seed); }
    }
}

// Where a splat starts: somewhere in its cell, and from there pulled to the surface as the cell's corners have it. Mostly that is
// so close that one look at the field itself does the rest. The cell, 4 bits an axis, and the place in it, 6 bits an axis.
fn start_in_cell(cell: vec3u, seed: u32) -> u32 {
    let id = cell.x | (cell.y << 4u) | (cell.z << 8u);
    let dice = hash2(seed, id);
    var t = 0.1 + 0.8 * vec3f(unit(dice), unit(hash(dice)), unit(hash(dice + 1u)));
    let o = cell.x + POINTS * (cell.y + POINTS * cell.z);
    let a = vec4f(point[o], point[o + POINTS], point[o + POINTS * POINTS], point[o + POINTS * POINTS + POINTS]);
    let b = vec4f(point[o + 1u], point[o + POINTS + 1u], point[o + POINTS * POINTS + 1u], point[o + POINTS * POINTS + POINTS + 1u]);
    let along = b - a;
    let v = a + along * t.x;
    let low = mix(v.xz, v.yw, t.y);
    let rise = mix(along.xz, along.yw, t.y);
    let slope = vec3f(mix(rise.x, rise.y, t.z), mix(v.y - v.x, v.w - v.z, t.z), low.y - low.x);
    t -= slope * (mix(low.x, low.y, t.z) / max(dot(slope, slope), 0.05));
    let q = vec3u(clamp(t, vec3f(0.0), vec3f(0.999)) * 64.0);
    return id | (q.x << 12u) | (q.y << 18u) | (q.z << 24u);
}

var<workgroup> leans : array<vec3i, 256>;
var<workgroup> spots : array<vec3i, 256>;

@compute @workgroup_size(256)
fn splats(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
    let l = thread % CHUNK;
    let first = thread - l;
    let which = group.x * AT_ONCE + thread / CHUNK;
    let turn = turns.list[which];
    let list = turn.x & 0xfffu;
    let count = select(0u, turn.x >> 16u, which < turns.count);
    if (l < count) {
        let job = lists[list].job;
        let base = job.target_ * STRIDE;
        let h = cell_size(job.level);
        let corner = corner_of(job.at, job.level);
        let near = lists[list].near;
        let splat = turn.y * CHUNK + l;
        let id = place[splat];
        let cell = vec3u(id & 15u, (id >> 4u) & 15u, (id >> 8u) & 15u);
        let c = vec3f(cell);
        let some = made[list].touching[block_of(cell)][0];
        var p = c + (vec3f(vec3u(id >> 12u, id >> 18u, id >> 24u) & vec3u(63u)) + 0.5) / 64.0;
        // Down to the surface: a look at the field, and a pull, until a pull is short. That is twice for most. How the surface faces
        // where the last pull ends follows from how that changed over the pull before.
        var on = -1;
        var slope = vec3f(0.0);
        var last = vec3f(0.0);
        var left = 0.0;         // how far it is still off where it ends, because it may not leave its cell by more, nor the brick
        let close = select(CLOSE, CLOSE_AFAR, job.level < FROM_AFAR);
        for (var turn_ = 0u; turn_ < 5u; turn_++) {
            let s = with_stones(list, some, near, sample(base, p), p, job.level);
            let far = s.field.xyz * (s.field.w / max(dot(s.field.xyz, s.field.xyz), 0.05));
            let pull = clamp(p - far, max(c - 0.25, vec3f(0.0)), min(c + 1.25, vec3f(15.998))) - p;
            p += pull;
            let on_by = select(0.0, clamp(dot(pull, last) / max(dot(last, last), 1e-3), -0.5, 0.5), turn_ > 0u && s.on == on);
            slope = s.field.xyz + (s.field.xyz - slope) * on_by;
            last = pull;
            on = s.on;
            left = s.field.w + dot(s.field.xyz, pull);
            if (dot(far, far) < close * close) { break; }
        }
        let n = normalize(slope + vec3f(0.0, 1e-5, 0.0));
        // The same spot on the parent: along the parent's normal to where its field is zero. All that asks the fields comes before the
        // colours: a thread that holds both at once needs twice the room, and half as many run side by side.
        var slide = 0.0;
        var way = n;
        var q = p;
        var on_there = -1;
        if (job.source != NONE) {
            // The way is kept in few bits, and it leans no further from the splat's own than they allow: how far to go is
            // measured along the way as it is kept.
            let own_way = unpack_normal(pack_normal(n, 0.0));
            var kept_way = own_way;
            for (var turn_ = 0u; turn_ < 5u; turn_++) {
                let there = elder_at(list, some, near, job, q);
                let off = q - p;
                on_there = there.on;
                if (turn_ < 3u) {       // on ground that turns faster than this can follow, the way is left as it is in the end
                    way = normalize(there.field.xyz + vec3f(0.0, 1e-5, 0.0));
                    kept_way = elder_normal(pack_elder(own_way, vec3f(0.0), way, vec3f(0.0)), own_way);
                }
                let rise = dot(there.field.xyz, kept_way);
                slide = clamp(dot(there.field.xyz, off) / max(rise, 0.05) - there.field.w / max(rise, 0.2), -SLIDE, SLIDE);
                q = p + kept_way * slide;
                let on_by = q - p - off;
                if (dot(on_by, on_by) < CLOSE_THERE * CLOSE_THERE) { break; }
            }
        }
        var bend = 0.0;
        if (on >= 0) { bend = stone_bend(lists[list].stones[on], p); }
        var elder_bend = bend;
        if (job.source != NONE) {
            elder_bend = 0.0;
            if (on_there >= 0) { elder_bend = stone_bend(lists[list].stones[on_there], q); }
        }
        let bends = pack_bend(bend, elder_bend);

        let spot = Spot(corner, p * h);
        let high = altitude(spot) - left * h;           // of the ground, not of the splat
        var land : Land;
        land.from_ = land_from(job.level);
        land.folds_from = folds_from(job.level);
        let lands = lands_between(list, spot, p, job.level);
        land.relief = lands.x; land.arid = lands.y; land.tone = lands.z; land.fold = lands.w;
        let grain = grain_at(spot, h, land);
        let kinds = kinds_between(list, p);
        land.kind = kinds.xyz; land.rock = kinds.w;
        let rock = bareness_at(spot, h, land);
        let tints = tints_between(list, p);
        land.blotch = tints.x; land.moss = tints.y; land.ripple = tints.z; land.patch_ = tints.w;
        let moss = moss_at(spot, h, land);
        var place_ = place_of(spot, h, land, high, grain, rock, moss, beds_in(list, spot, high, land, h));
        if (F.dem_mode > 0.5) {
            let duv = dem_uv_spot(F, spot);
            let outer_w = dem_outer_weight(F, spot);
            // Temperate North Wales / Irish Sea world: never put white Alpine snow caps on 400-1050 m Eryri/Snowdonia hills!
            place_.snow = 0.0;
            place_.sand *= 0.12;
            if (outer_w > 0.001) {
                place_.sand *= (1.0 - outer_w);
                place_.rust = mix(place_.rust, vec2f(-0.34), outer_w * 0.72);
            }
            if (duv.z > 0.001) {
                let gis = textureSampleLevel(gis_mask, gis_sampler, duv.xy, 0.0);
                let high_m = select(high, altitude(spot), on >= 0);
                place_.alpine = mix(place_.alpine, smoothstep(380.0, 820.0, high_m), duv.z);
                let base_rock = clamp(place_.rock.x * 0.50 + 0.10 + gis.b * 0.72 + smoothstep(280.0, 760.0, high_m) * 0.52 - gis.g * 0.14, 0.06, 0.96);
                place_.rock = mix(place_.rock, vec2f(base_rock), duv.z * 0.78);
            }
        }
        let bare = bare_of(place_, spot, land, job.level);
        let ground = lie_of(place_, 0u, bare.x, n, job.level);
        let ground_there = lie_of(place_, 1u, bare.y, way, max(job.level, 1u) - 1u);
        let touching = vec2u(some, made[list].touching[block_of(cell)][1]);
        let own = skin(list, touching, ground, p, n, job.level, on);
        var there = own;
        if (job.source != NONE) { there = skin(list, touching, ground_there, q, way, job.level - 1u, on_there); }
        let colour = pack_colour(own.colour);
        let faces = pack_normals(n, own.rough, there.rough);
        place[splat] = pack_place(p / 16.0, slide);
        look[splat] = vec2u(faces, colour | bends);
        place[elder_from(F) + splat] = pack_elder(unpack_normal(faces), unpack_colour(colour), way, there.colour);
        leans[thread] = vec3i(n * 4096.0);
        spots[thread] = vec3i(p * 256.0);
    }
    workgroupBarrier();
    // Three threads for each of the axes: the normals' sum, and the least and the most of the places.
    if (l < 9u && count > 0u) {
        let k = l % 3u;
        let part = (turn.x >> 12u) & 7u;
        var sum = 0;
        var low = 1 << 20u;
        var high = 0;
        for (var i = 0u; i < count; i++) {
            if (l < 3u) { sum += leans[first + i][k]; }
            else { low = min(low, spots[first + i][k]); high = max(high, spots[first + i][k]); }
        }
        if (l < 3u) { made[list].parts[part].lean[k] = sum; }
        else if (l < 6u) { made[list].parts[part].low[k] = low; }
        else { made[list].parts[part].high[k] = high; }
    }
}

var<workgroup> sums : Part;
var<workgroup> least : atomic<i32>;

@compute @workgroup_size(64)
fn page(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let list = group.x;
    let count = made[list].count;
    let full = (count + CHUNK - 1u) / CHUNK;
    if (l < 3u) {
        var sum = 0;
        var low = 1 << 20u;
        var high = 0;
        for (var k = 0u; k < full; k++) {
            sum += made[list].parts[k].lean[l];
            low = min(low, made[list].parts[k].low[l]);
            high = max(high, made[list].parts[k].high[l]);
        }
        sums.lean[l] = sum;
        sums.low[l] = low;
        sums.high[l] = high;
    }
    if (l == 0u) { atomicStore(&least, 1 << 20u); }
    workgroupBarrier();

    let sum = vec3f(f32(sums.lean[0]), f32(sums.lean[1]), f32(sums.lean[2]));
    let axis = normalize(sum + vec3f(0.0, 1e-3, 0.0));
    var mine = 1 << 20u;
    for (var k = 0u; k * CHUNK + l < count; k++) {
        mine = min(mine, i32(dot(unpack_normal(look[made[list].chunks[k] * CHUNK + l].x), axis) * 65536.0));
    }
    atomicMin(&least, mine);
    workgroupBarrier();

    if (l == 0u) {
        let job = lists[list].job;
        let h = cell_size(job.level);
        let a = vec3f(f32(sums.low[0]), f32(sums.low[1]), f32(sums.low[2])) / 256.0;
        let b = vec3f(f32(sums.high[0]), f32(sums.high[1]), f32(sums.high[2])) / 256.0;
        let close = f32(atomicLoad(&least)) / 65536.0;
        var middle = (a + b) * 0.5;
        var reach = length(b - a) * 0.5 + 1.2 + SLIDE;
        if (count == 0u) { middle = vec3f(8.0); reach = 13.9; }
        pages[job.node] = Page(
            corner_of(job.at, job.level), 16.0 * h,
            middle * h, reach * h,
            axis, select(sqrt(max(0.0, 1.0 - close * close)), 2.0, close <= 0.05 || count == 0u),
            h, count, job.level, sqrt(max(0.0, 1.0 - dot(sum, sum) / pow(4096.0 * f32(max(count, 1u)), 2.0))),
        );
    }
}
