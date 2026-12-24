//! uses field forest stones
// WHY: lists the stones that touch a brick, before its field and splats are made. Looking them up for every
// point would cost a hundred times more: a brick has thousands of points and meets a handful of stones.
//
// A stone stands on the ground as it is one level before the stone's own. That ground is in the store, for
// the brick being made lies within it. Its place must come out the same in every brick that meets the stone,
// so it is never worked out from the brick, only from the number of its grid cell. (A formula for the height
// of the ground was tried: its small errors at every level came to a metre, and pebbles hung in the air.)

// The children of a brick find theirs together. Their searches overlap, and what lies beside them, where the ground is not as
// fine, takes long to look up: one child after another, that was done three times over.
override ONE : bool = false;            // a brick by itself, not a family: one that is split, or one of a check
override FOR_SPLITS : bool = false;
override THREADS : u32 = 256u;

@group(0) @binding(0) var<storage, read_write> lists : array<List>;    // each with its job
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read> field : array<u32>;      // halves, two to a word
@group(0) @binding(3) var<uniform> F : Frame;
@group(0) @binding(4) var<storage, read_write> stock : array<Stock>;      // of each family's parent
@group(0) @binding(5) var gis_mask : texture_2d<f32>;
@group(0) @binding(6) var gis_sampler : sampler;

var<workgroup> near_ : array<atomic<u32>, 8>;
var<workgroup> far_ : array<atomic<u32>, 8>;
var<workgroup> gone : array<atomic<u32>, 24>;
// The grid cells whose stones must be looked up anew, three words each: class and place, from the bricks' own; the field to
// look in, 27 bits, and its level; the family of `with_grown`, or none. Listed first and then dealt out, for they are few, and
// one takes as long as fifty of the others: the rest of the threads waited for the few that had met one. Only one in three has
// ground near it, so those are dealt out once more.
const ASKED = 677u;             // cells of all classes round a family, at most
var<workgroup> asked : array<array<u32, 3>, ASKED>;
var<workgroup> asks : atomic<u32>;
var<workgroup> looks : array<f32, 2031>;        // the `first_look` at each
var<workgroup> close_ : array<u32, ASKED>;      // those with ground near them, by their place in `asked`
var<workgroup> closes : atomic<u32>;

// The bricks whose stones are looked up together, and the first of their lists, which lie side by side.
struct Bricks { first : u32, count : u32, level : u32, at : vec3i, wide : i32 }
fn bricks_of(turn: u32) -> Bricks {
    let job = lists[MOST_KIDS + turn].job;
    if (ONE) { return Bricks(MOST_KIDS + turn, 1u, job.level, job.at, 1); }
    let kids = lists[MOST_KIDS + turn].kids;
    return Bricks(kids & 0xffffu, kids >> 16u, job.level + 1u, job.at * 2, 2);
}

fn floor_div(a: vec3i, b: i32) -> vec3i { return vec3i(floor(vec3f(a) / f32(b))); }

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let b = bricks_of(group.x);
    // A brick that is only split needs the stones its ground swallows, and all larger ones: whether a stone is
    // left out must be judged the same here. Once it was not, and rocks on rocks appeared three levels late.
    var last = min(b.level, SMALLEST);
    if (FOR_SPLITS) { last = b.level - min(b.level, SWALLOWED); }
    var turn = l;               // the places of all classes, dealt out over the threads
    for (var size = BIGGEST; size <= last; size++) {
        let finer = b.level - size;
        let times = 1 << finer;                     // cells of the brick in one of the class
        let wide = APART * times;
        let reach = i32(ceil(6.0 * f32(times))) + 2;
        // The grid cell the bricks' corner lies in, and how far in, in their cells.
        let home = (b.at * 2) >> vec3u(finer);
        let in_ = ((b.at * 2) & vec3i(times - 1)) * 8;
        let low = home + floor_div(in_ - reach, wide);
        let span = vec3u(home + floor_div(in_ + b.wide * CELLS + reach, wide) - low + 1);
        let all = span.x * span.y * span.z;
        for (; turn < all; turn += THREADS) {
            consider(b, size, low + vec3i(vec3u(turn % span.x, (turn / span.x) % span.y, turn / (span.x * span.y))), f32(times));
        }
        turn -= all;
    }
    workgroupBarrier();
    for (var i = l; i < atomicLoad(&asks); i += THREADS) {
        let size = asked[i][0] & 31u;
        let c = cell_of(b, i);
        let look = first_look(field_of(i, c), c, size);
        if (look.x == NO_STONE) { continue; }
        looks[3u * i] = look.x; looks[3u * i + 1u] = look.y; looks[3u * i + 2u] = look.z;
        close_[atomicAdd(&closes, 1u)] = i;
    }
    workgroupBarrier();
    for (var j = l; j < atomicLoad(&closes); j += THREADS) {
        let i = close_[j];
        let c = cell_of(b, i);
        let size = asked[i][0] & 31u;
        add(b, size, c, f32(1u << (b.level - size)), stand_at(field_of(i, c), c, size, vec3f(looks[3u * i], looks[3u * i + 1u], looks[3u * i + 2u])));
    }
    workgroupBarrier();
    if (l < b.count) {
        let slot = b.first + l;
        let n = atomicLoad(&near_[l]);
        let f = atomicLoad(&far_[l]);
        lists[slot].near = min(n, ROOM_ - ROOM_FAR);
        lists[slot].far = min(f, ROOM_FAR);
        lists[slot].lost = n + f - lists[slot].near - lists[slot].far;
    }
    // Most stones that lie on a larger one are left out, as rain and wind keep boulders clean, and all that are
    // stuck in one. So is every stone that only came along for this test and does not touch the brick.
    storageBarrier();
    for (var j = l; j < b.count * ROOM_; j += THREADS) {
        let i = j % ROOM_;
        let slot = b.first + j / ROOM_;
        let count = min(atomicLoad(&near_[j / ROOM_]), ROOM_ - ROOM_FAR);
        let last_far = ROOM_ - min(atomicLoad(&far_[j / ROOM_]), ROOM_FAR);
        if (i >= count && i < last_far) { continue; }
        let s = lists[slot].stones[i];
        let gap = s.at - clamp(s.at, vec3f(-1.0), vec3f(17.0));
        var out = dot(gap, gap) > (s.bound + 2.0) * (s.bound + 2.0);
        for (var k = 0u; k < ROOM_ && !out; k++) {
            if (k >= count && k < last_far) { continue; }
            let big = lists[slot].stones[k];
            if (big.size >= s.size) { continue; }
            let off = s.at - big.at;
            let most = big.bound + s.bound;
            if (dot(off, off) > most * most) { continue; }
            let d = stone_at(big, s.at).w / s.bound;
            // Only a stone four classes smaller knows the larger one as ground, and truly lies on it.
            let lies = big.size + SWALLOWED < s.size && d > -0.5 && fract(s.tint * 97.0) < PERCHED;
            out = d < 0.3 && !lies;
        }
        if (out) { atomicOr(&gone[3u * (j / ROOM_) + (i >> 5u)], 1u << (i & 31u)); }
    }
    workgroupBarrier();
    if (l < b.count) {
        let slot = b.first + l;
        let count = min(atomicLoad(&near_[l]), ROOM_ - ROOM_FAR);
        let last_far = ROOM_ - min(atomicLoad(&far_[l]), ROOM_FAR);
        var left = 0u;
        for (var i = 0u; i < count; i++) {
            if (is_gone(l, i)) { continue; }
            if (left < i) { lists[slot].stones[left] = lists[slot].stones[i]; }
            left++;
        }
        lists[slot].near = left;
        left = 0u;
        for (var i = ROOM_ - 1u; i >= last_far; i--) {
            if (is_gone(l, i)) { continue; }
            left++;
            if (ROOM_ - left > i) { lists[slot].stones[ROOM_ - left] = lists[slot].stones[i]; }
        }
        lists[slot].far = left;
    }
}
fn is_gone(brick: u32, i: u32) -> bool { return (atomicLoad(&gone[3u * brick + (i >> 5u)]) & (1u << (i & 31u))) != 0u; }

fn cell_of(b: Bricks, i: u32) -> vec3i {
    let word = asked[i][0];
    return ((b.at * 2) >> vec3u(b.level - (word & 31u))) + vec3i(vec3u(word >> 5u, word >> 9u, word >> 13u) & vec3u(15u)) - 2;
}
fn field_of(i: u32, c: vec3i) -> Below {
    let level = asked[i][1] >> 27u;
    return Below(asked[i][1] & 0x7ffffffu, level, c >> vec3u(1u + (asked[i][0] & 31u) - level), asked[i][2], level + 1u);
}

// The finest field in the store, up to the level before the class's own, over a grid cell of the class. The
// cell lies wholly within one brick of each of those levels. And the family of the finest split brick there, of level `last`:
// it may have let its own field go.
struct Below { field : u32, level : u32, at : vec3i, family : u32, last : u32 }
fn below(c: vec3i, size: u32) -> Below {
    var at = c >> vec3u(1u + size);
    let r = at - ROOT_LOW;
    var found = Below(NONE, 0u, at, NONE, 0u);
    if (any(r < vec3i(0)) || any(r >= ROOTS)) { return found; }
    var node = u32(r.x + ROOTS.x * (r.y + ROOTS.y * r.z));
    for (var level = 0u; level < size; level++) {
        let n = nodes[node];
        if (n.kids == NONE) { break; }
        // Split in this very frame: its field is not made yet when the splits look for their stones.
        if (FOR_SPLITS && nodes[n.kids * 8u].born >= F.time) { break; }
        if (n.field != NONE) { found.field = n.field; found.level = level; found.at = at; }
        found.family = n.kids;
        found.last = level;
        let o = (c >> vec3u(size - level)) & vec3i(1);
        node = n.kids * 8u + u32(o.x | (o.y << 1u) | (o.z << 2u));
        at = at * 2 + o;
    }
    return found;
}

// Slope and height at q, in cells of the class from the corner of its grid cell.
fn ground_at(b: Below, c: vec3i, size: u32, q: vec3f, relief: f32, rock: f32) -> vec4f {
    let times = f32(1u << (size - b.level));
    let p = clamp((vec3f(c * APART - b.at * (CELLS << (size - b.level))) + q) / times, vec3f(0.0), vec3f(16.0));
    let k = min(vec3u(p), vec3u(15u));
    let t = p - vec3f(k);
    let x = spline(t.x); let y = spline(t.y); let z = spline(t.z);
    let dx = spline_slope(t.x); let dy = spline_slope(t.y); let dz = spline_slope(t.z);
    var r = vec4f(0.0);
    for (var w = 0u; w < 4u; w++) {
        for (var v = 0u; v < 4u; v++) {
            let o = b.field * STRIDE + k.x + SIDE * (k.y + v + SIDE * (k.z + w));
            let word = o >> 1u;
            let row = four_at(field[word], field[word + 1u], field[word + 2u], o);
            let s = dot(row, x);
            r += vec4f(dot(row, dx) * y[v] * z[w], s * dy[v] * z[w], s * y[v] * dz[w], s * y[v] * z[w]);
        }
    }
    r.w *= times;
    // Where the ground has not been made that fine yet, its missing waves come from the recipe.
    for (var level = b.level + 1u; level < size; level++) {
        let h = f32(1u << (size - level));
        let finer = size - level;
        let g = (vec3f((c & vec3i((1 << finer) - 1)) * APART) + q) / (8.0 * h);
        let f = floor(g);
        r.w += h * octave(0.9 * noise((c >> vec3u(finer)) + vec3i(f), g - f, 200u + level), steepness(level, relief, rock, 0.0));
        // And the ledges cut at that level (HYowshi, pull request 5). Without them a stone on bedded rock stood up to a
        // cell and a half from where the brick next to it, whose ground was made that fine, had it.
        let k = ledge_level(level);
        if (k >= 0 && abs(r.w) < 4.0 * h) {
            let spot = Spot(c << vec3u(ROOT_BITS - 1u - size), q * cell_size(size));
            let kind = rock_kind(spot);
            if (kind.x > 0.0) {
                r.w -= h * ledge(spot, altitude(spot) - r.w * cell_size(size), folds(spot, 0u, 99u), kind, u32(k)) * mix(0.15, 1.0, relief);
            }
        }
        if (level == b.last && b.family != NONE) { r = with_grown(b.family, level, c, size, q, r); }
    }
    return r;
}

// A split brick lets its field go while none of its children is split, and the ground there is guessed from one level further down. The
// boulders that its field had taken in are written down with its family. Without them twice as many stones as on main, 8 in a
// hundred, were not where the bricks next to them had them once the ground there was split; with them 5.3, main has 4.3.
fn with_grown(family: u32, level: u32, c: vec3i, size: u32, q: vec3f, ground: vec4f) -> vec4f {
    var r = ground;
    let times = f32(1u << (size - level));
    let at = c >> vec3u(1u + size - level);
    let p = (vec3f(c * APART - at * (CELLS << (size - level))) + q) / times;
    for (var k = 0u; k < stock[family].grown; k++) {
        if (stock[family].stones[k].size + SWALLOWED != level) { continue; }
        let off = p - stock[family].stones[k].at;
        let most = stone_within(stock[family].stones[k].bound, r.w / times);
        if (most <= 0.0 || dot(off, off) > most * most) { continue; }
        let d = stone_at(stock[family].stones[k], p);
        if (d.w * times < r.w) { r = vec4f(d.xyz, d.w * times); }
    }
    return r;
}

fn consider(b: Bricks, size: u32, c: vec3i, times: f32) {
    // Straight down, or up, to the ground. The brick one level coarser than the class looked its own stones up when it was
    // split, from its exact field, and every brick near it takes them from there. Only ground not made that fine is asked here.
    let ground = below(c, size);
    if (ground.family != NONE && ground.last + 1u == size) {
        let i = dot(vec3u(c & vec3i(3)), vec3u(1u, 4u, 16u));
        let there = stock[ground.family].there;
        if ((there[i >> 5u] & (1u << (i & 31u))) == 0u) { return; }
        let k = before_in(there, i);
        if (k < ON_IT) { add(b, size, c, times, stock[ground.family].stands[k]); }
    } else if (ground.field != NONE && size - ground.level <= 8u && may_reach(b, size, c, times)) {
        let d = vec3u(c - ((b.at * 2) >> vec3u(b.level - size)) + 2);
        asked[atomicAdd(&asks, 1u)] = array(size | (d.x << 5u) | (d.y << 9u) | (d.z << 13u), ground.field | (ground.level << 27u),
            select(NONE, ground.family, ground.last == ground.level + 1u));
    }
}
// Can the stone of a grid cell reach the bricks at all, whatever the ground? From where it starts it goes straight up or down, and
// stays in its cell; how large it may be is known. That rules out half the cells there are to look up, for nearly nothing.
fn may_reach(b: Bricks, size: u32, c: vec3i, times: f32) -> bool {
    let s = start_in(c, size);
    let e = hash(s.last);
    let r = mix(LEAST_R, MOST_R, unit(e) * unit(hash(e)));
    let slant = max(abs(s.up), vec3f(1e-4));
    let toward = select(s.at, f32(APART) - s.at, s.up > vec3f(0.0)) / slant;     // how far up it goes before it leaves its cell
    let back = select(f32(APART) - s.at, s.at, s.up > vec3f(0.0)) / slant;       // and down
    let one = s.at + s.up * min(min(toward.x, toward.y), toward.z);
    let other = s.at - s.up * min(min(back.x, back.y), back.z);
    let corner = vec3f(c * APART * i32(times) - b.at * CELLS);
    let low = corner + min(one, other) * times;
    let high = corner + max(one, other) * times;
    let gap = max(max(low - vec3f(f32(b.wide * CELLS) + 1.0), vec3f(-1.0) - high), vec3f(0.0));
    // Half sunk, its middle lies up to 0.36 of its radius further. With a little for rounding.
    let most = (1.25 + 0.36) * r * times + 2.05 + 2.0 * times * select(0.0, 1.0, size < b.level);
    return dot(gap, gap) <= most * most;
}
// Puts a stone on the list of each brick it reaches.
fn add(b: Bricks, size: u32, c: vec3i, times: f32, stands: Stand) {
    if (stands.r == 0.0) { return; }
    var s = stone_of(stands, c, size, times);
    let off = s.at;
    for (var k = 0u; k < b.count; k++) {
        let slot = b.first + k;
        s.at = vec3f(c * APART * i32(times) - lists[slot].job.at * CELLS) + off;       // wraps round in a world this large; only the difference is used
        // Does it reach the brick, with its margin, or a smaller stone that does?
        let gap = s.at - clamp(s.at, vec3f(-1.0), vec3f(17.0));
        let most = s.bound + 2.0 + 2.0 * times * select(0.0, 1.0, size < b.level);
        if (dot(gap, gap) > most * most) { continue; }
        if (size + SWALLOWED >= b.level) {
            let place = atomicAdd(&near_[k], 1u);
            if (place < ROOM_ - ROOM_FAR) { lists[slot].stones[place] = s; }
        } else {
            let place = atomicAdd(&far_[k], 1u);
            if (place < ROOM_FAR) { lists[slot].stones[ROOM_ - 1u - place] = s; }
        }
    }
}
fn before_in(there: vec2u, i: u32) -> u32 {
    if (i < 32u) { return countOneBits(there.x & ((1u << i) - 1u)); }
    return countOneBits(there.x) + countOneBits(there.y & ((1u << (i - 32u)) - 1u));
}

// The stone of one grid cell of a class starts at a place in it, and is let down onto the ground, or up, in three steps. The
// first look: how far that is from the start, if there is a stone at all; and how mountainous and how rocky it is there.
const NO_STONE = 1e9;
struct Start { at : vec3f, up : vec3f, seed : u32, last : u32 }     // in cells of the class, from the grid cell's corner. And its first and last random number
fn start_in(c: vec3i, size: u32) -> Start {
    let seed = corner_hash(c, 700u + size);
    let a = hash(seed); let b = hash(a); let d = hash(b);
    let start = vec3f(unit(a), unit(b), unit(d)) * f32(APART);
    return Start(start, normalize(metres(Spot(c << vec3u(ROOT_BITS - 1u - size), start * cell_size(size)))), seed, d);
}
fn first_look(ground: Below, c: vec3i, size: u32) -> vec3f {
    let none = vec3f(NO_STONE, 0.0, 0.0);
    let s = start_in(c, size);
    let chance = unit(s.seed);
    let spot = Spot(c << vec3u(ROOT_BITS - 1u - size), s.at * cell_size(size));
    // Places are as many as grid cells, which lie closer where the grid stands askew.
    let askew = abs(s.up.x) + abs(s.up.y) + abs(s.up.z);
    // Most places stay empty, and it is cheapest to know that first: the kind of ground costs seven waves of noise, a
    // patch one, and this nothing. No ground takes more than `most_share`, and no patch more than twice that.
    let at_most = most_share(size) * askew;
    if (chance > 2.0 * at_most) { return none; }
    let in_patch = stone_patch(spot, size);
    if (chance > in_patch * at_most) { return none; }
    let relief = relief_at(spot);
    let rock = rockiness(spot, relief);
    var sand = arid_at(spot) * (1.0 - 0.8 * relief);
    let high_s = altitude(spot);
    var snow_s = snow_on(s.up, high_s);
    var welsh_stone_scale = 1.0;
    if (F.dem_mode > 0.5) {
        let duv = dem_uv_spot(F, spot);
        if (duv.z > 0.01) {
            let gis = textureSampleLevel(gis_mask, gis_sampler, duv.xy, 0.0);
            sand *= (1.0 - duv.z);
            snow_s *= (1.0 - duv.z);
            // In Caernarfon:
            //  1) ZERO big smooth boulders sticking out of the Menai Strait or River Seiont water (< 0.45 m ODN)!
            //  2) Keep crisp coastal shingle pebbles & beach cobbles (size >= 23u) along the tidal foreshore (0.4..2.3 m)!
            //  3) Keep inland Welsh meadows grassy & turf-like (only occasional mossy field stones, plus scree on Snowdonia crags).
            let above_water = smoothstep(0.42, 0.85, high_s);
            let shingle_band = above_water * (1.0 - smoothstep(2.4, 4.0, high_s));
            let upland_crag = max(gis.b, smoothstep(230.0, 460.0, high_s));
            if (size < 23u) {
                welsh_stone_scale = mix(1.0, mix(0.0, 0.65, upland_crag) * above_water, duv.z);
            } else if (size < 25u) {
                let dens = max(shingle_band * 1.15, max(upland_crag * 0.75, (1.0 - gis.g) * 0.10)) * above_water;
                welsh_stone_scale = mix(1.0, dens, duv.z);
            } else {
                let dens = max(shingle_band * 1.45, max(upland_crag * 0.85, mix(0.22, 0.12, gis.g))) * mix(0.12, 1.0, above_water);
                welsh_stone_scale = mix(1.0, dens, duv.z);
            }
        } else if (high_s < 0.45) {
            // Never spawn procedural rocks on open oceans anywhere on Planet Earth!
            return none;
        }
    }
    if (chance > stone_share(size, rock, sand, snow_s) * welsh_stone_scale * in_patch * askew) { return none; }
    let g = ground_at(ground, c, size, s.at, relief, rock);
    if (abs(g.w) > 2.5 * f32(APART)) { return none; }
    return vec3f(g.w / max(dot(g.xyz, s.up), 0.4), relief, rock);
}
// Then where it stands. None: a radius of 0.
fn stand_at(ground: Below, c: vec3i, size: u32, look: vec3f) -> Stand {
    let none = Stand(vec3f(0.0), 0.0, vec3f(0.0), 0.0);
    let s = start_in(c, size);
    let up = s.up;
    let rock = look.z;
    // It must land in its own grid cell, so every stone has one owner.
    var q = s.at - up * look.x;
    var g = vec4f(0.0);
    for (var step = 0u; step < 2u; step++) {
        g = ground_at(ground, c, size, q, look.y, rock);
        if (abs(g.w) > 2.5 * f32(APART)) { return none; }
        q -= up * (g.w / max(dot(g.xyz, up), 0.4));
    }
    // Near the end of its grid cell, and on steep ground, a stone shrinks to nothing. So if two bricks see the
    // ground a hair differently, they never disagree on whether there is a stone.
    let rise = select((q - f32(APART)) / min(up, vec3f(-1e-4)), q / max(up, vec3f(1e-4)), up > vec3f(0.0));
    let fall = select(q / -min(up, vec3f(-1e-4)), (f32(APART) - q) / max(up, vec3f(1e-4)), up > vec3f(0.0));
    let spare = min(min(min(rise.x, rise.y), rise.z), min(min(fall.x, fall.y), fall.z));
    let n = normalize(g.xyz);
    let full = smoothstep(0.0, 0.6, spare) * smoothstep(0.60, 0.74, dot(n, up));
    let e = hash(s.last); let f = hash(e); let m = hash(hash(hash(hash(f))));
    let r = full * mix(LEAST_R, MOST_R, unit(e) * unit(f));        // more small ones than large
    if (r < 0.5) { return none; }
    let blocky = unit(hash(m + 2u));
    return Stand(q, r, n, mix(2.0, 3.6, blocky * blocky * mix(0.5, 1.0, rock)));
}

// The stone itself, as a brick `times` finer sees it, its place from the corner of its grid cell: all but that and its size follow
// from the cell's numbers.
fn stone_of(on: Stand, c: vec3i, size: u32, times: f32) -> Stone {
    let r = on.r;
    let f = hash(hash(hash(hash(hash(corner_hash(c, 700u + size))))));
    let i = hash(f); let j = hash(i); let k = hash(j); let m = hash(k);
    var n = on.n;
    let thin = mix(0.50, 0.80, unit(i));
    let broad = mix(0.68, 0.98, unit(j));
    let side = beside(n);
    n = normalize(n + side * (vec2f(unit(k), unit(m)) - 0.5) * 0.7);
    let frame = beside(n);
    let angle = unit(hash(m)) * 6.2831853;
    let along_ = frame[0] * cos(angle) + frame[1] * sin(angle);
    let across = cross(n, along_);
    let lean = (unit(hash(m + 1u)) - 0.5) * 0.7;
    // Half sunk, more or less, and never so high that it would stand out of the bricks above the ground.
    let sunk = min(mix(-0.45, 0.1, unit(hash(m + 3u))), 1.7 / (r * thin) - 1.0);

    var s : Stone;
    let scale = 1.0 / (r * times);
    s.at = (on.at + n * (r * thin * sunk)) * times;
    s.bound = r * times * 1.25;
    s.x = (along_ + n * lean) * scale;
    s.y = across * scale / broad;
    s.z = (n + along_ * (0.3 * lean)) * scale / thin;
    s.power = on.power;
    s.tint = unit(hash(m + 4u));
    s.size = size;
    return s;
}

// The stones a field was made with, laid out as they were, so that it can be made again: the same to the bit, whatever the
// ground around has become since. Looked up again they would stand on today's ground, and some would come or go.
override RECALLED : u32 = 0u;       // the first of these lists
@compute @workgroup_size(1)
fn recall(@builtin(workgroup_id) group: vec3u) {
    let slot = RECALLED + group.x;
    let job = lists[slot].job;
    lists[slot].near = 0u;
    lists[slot].far = 0u;
    if (job.node == NONE) { return; }
    let family = nodes[job.node].kids;
    var near = 0u;
    var far = 0u;
    for (var k = 0u; k < stock[family].grown; k++) {
        let s = stock[family].stones[k];
        if (s.size + SWALLOWED == job.level) { lists[slot].stones[near] = s; near++; }
        else { lists[slot].stones[ROOM_ - 1u - far] = s; far++; }
    }
    lists[slot].near = near;
    lists[slot].far = far;
    lists[slot].lost = 0u;
}

// What a brick keeps as it is split, once its own field is made: the stones that stand on it, looked up here once for all
// the bricks around, and those its field was made with. One thread for each of its 64 grid cells.
var<workgroup> stood : array<Stand, 64>;
var<workgroup> there_ : array<atomic<u32>, 2>;
@compute @workgroup_size(64)
fn keep(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let slot = MOST_KIDS + group.x;
    let job = lists[slot].job;
    let family = nodes[job.node].kids;
    let size = job.level + 1u;
    if (size >= BIGGEST && size <= SMALLEST) {
        let c = job.at * 4 + vec3i(vec3u(l & 3u, (l >> 2u) & 3u, l >> 4u));
        let own = Below(job.target_, job.level, job.at, family, job.level);
        let look = first_look(own, c, size);
        if (look.x != NO_STONE) {
            stood[l] = stand_at(own, c, size, look);
            if (stood[l].r > 0.0) { atomicOr(&there_[l >> 5u], 1u << (l & 31u)); }
        }
    }
    workgroupBarrier();
    let there = vec2u(atomicLoad(&there_[0]), atomicLoad(&there_[1]));
    if ((there[l >> 5u] & (1u << (l & 31u))) != 0u) {
        let k = before_in(there, l);
        if (k < ON_IT) { stock[family].stands[k] = stood[l]; }
    }
    if (l != 0u) { return; }
    // Of the list, those that refine.wgsl made part of the ground, and at a level where beds are cut those it kept them off.
    let beds = ledge_level(job.level) >= 0;
    var grown = 0u;
    let near = lists[slot].near;
    for (var j = 0u; j < near + lists[slot].far; j++) {
        let s = lists[slot].stones[select(ROOM_ - 1u - (j - near), j, j < near)];
        if (s.size + SWALLOWED > job.level || (s.size + SWALLOWED < job.level && !beds)) { continue; }
        if (grown < GROWN) { stock[family].stones[grown] = s; }
        grown++;
    }
    stock[family].there = there;
    stock[family].grown = min(grown, GROWN);
    stock[family].lost = max(grown, GROWN) - GROWN + max(countOneBits(there.x) + countOneBits(there.y), ON_IT) - ON_IT;
}
