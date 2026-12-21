//! uses field forest stones
// WHY: lists the stones that touch a brick, before its field and splats are made. Looking them up for every
// point would cost a hundred times more: a brick has thousands of points and meets a handful of stones.
//
// A stone stands on the ground as it is one level before the stone's own. That ground is in the store, for
// the brick being made lies within it. Its place must come out the same in every brick that meets the stone,
// so it is never worked out from the brick, only from the number of its grid cell. (A formula for the height
// of the ground was tried: its small errors at every level came to a metre, and pebbles hung in the air.)

override FOR_SPLITS : bool = false;

@group(0) @binding(0) var<storage, read_write> lists : array<List>;    // each with its job
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read> field : array<u32>;      // halves, two to a word
@group(0) @binding(3) var<uniform> F : Frame;
@group(0) @binding(4) var gis_mask : texture_2d<f32>;
@group(0) @binding(5) var gis_sampler : sampler;

var<workgroup> near_ : atomic<u32>;
var<workgroup> far_ : atomic<u32>;
var<workgroup> gone : array<atomic<u32>, 3>;

fn floor_div(a: vec3i, b: i32) -> vec3i { return vec3i(floor(vec3f(a) / f32(b))); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let slot = select(group.x, MOST_KIDS + group.x, FOR_SPLITS);
    let job = lists[slot].job;
    // A brick that is only split needs the stones its ground swallows, and all larger ones: whether a stone is
    // left out must be judged the same here. Once it was not, and rocks on rocks appeared three levels late.
    let first = BIGGEST;
    var last = min(job.level, SMALLEST);
    if (FOR_SPLITS) { last = job.level - min(job.level, SWALLOWED); }
    let corner = job.at * CELLS;        // wraps round in a world this large; only differences of it are used
    var turn = l;               // the places of all classes, dealt out over the threads
    for (var size = first; size <= last; size++) {
        let finer = job.level - size;
        let times = 1 << finer;                     // cells of the brick in one of the class
        let wide = APART * times;
        let reach = i32(ceil(6.0 * f32(times))) + 2;
        // The grid cell the brick's corner lies in, and how far in, in cells of the brick.
        let home = (job.at * 2) >> vec3u(finer);
        let in_ = ((job.at * 2) & vec3i(times - 1)) * 8;
        let low = home + floor_div(in_ - reach, wide);
        let span = vec3u(home + floor_div(in_ + CELLS + reach, wide) - low + 1);
        let all = span.x * span.y * span.z;
        for (; turn < all; turn += 64u) {
            let c = low + vec3i(vec3u(turn % span.x, (turn / span.x) % span.y, turn / (span.x * span.y)));
            consider(slot, job.level, size, c, corner, f32(times));
        }
        turn -= all;
    }
    workgroupBarrier();
    if (l == 0u) {
        let n = atomicLoad(&near_);
        let f = atomicLoad(&far_);
        lists[slot].near = min(n, ROOM_ - ROOM_FAR);
        lists[slot].far = min(f, ROOM_FAR);
        lists[slot].lost = n + f - lists[slot].near - lists[slot].far;
    }
    // Most stones that lie on a larger one are left out, as rain and wind keep boulders clean, and all that are
    // stuck in one. So is every stone that only came along for this test and does not touch the brick.
    storageBarrier();
    let count = min(atomicLoad(&near_), ROOM_ - ROOM_FAR);
    let last_far = ROOM_ - min(atomicLoad(&far_), ROOM_FAR);
    for (var i = l; i < ROOM_; i += 64u) {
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
        if (out) { atomicOr(&gone[i >> 5u], 1u << (i & 31u)); }
    }
    workgroupBarrier();
    if (l == 0u) {
        var left = 0u;
        for (var i = 0u; i < count; i++) {
            if (is_gone(i)) { continue; }
            if (left < i) { lists[slot].stones[left] = lists[slot].stones[i]; }
            left++;
        }
        lists[slot].near = left;
        left = 0u;
        for (var i = ROOM_ - 1u; i >= last_far; i--) {
            if (is_gone(i)) { continue; }
            left++;
            if (ROOM_ - left > i) { lists[slot].stones[ROOM_ - left] = lists[slot].stones[i]; }
        }
        lists[slot].far = left;
    }
}
fn is_gone(i: u32) -> bool { return (atomicLoad(&gone[i >> 5u]) & (1u << (i & 31u))) != 0u; }

// The finest field in the store, up to the level before the class's own, over a grid cell of the class. The
// cell lies wholly within one brick of each of those levels.
struct Below { field : u32, level : u32, at : vec3i }
fn below(c: vec3i, size: u32) -> Below {
    var at = c >> vec3u(1u + size);
    let r = at - ROOT_LOW;
    var found = Below(NONE, 0u, at);
    if (any(r < vec3i(0)) || any(r >= ROOTS)) { return found; }
    var node = u32(r.x + ROOTS.x * (r.y + ROOTS.y * r.z));
    for (var level = 0u; level < size; level++) {
        let n = nodes[node];
        if (n.kids == NONE) { break; }
        // Split in this very frame: its field is not made yet when the splits look for their stones.
        if (FOR_SPLITS && nodes[n.kids * 8u].born >= F.time) { break; }
        found = Below(n.field, level, at);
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
    }
    return r;
}

fn consider(slot: u32, level: u32, size: u32, c: vec3i, corner: vec3i, times: f32) {
    let h = cell_size(size);
    let seed = corner_hash(c, 700u + size);
    let chance = unit(seed);
    let a = hash(seed); let b = hash(a); let d = hash(b);
    let start = vec3f(unit(a), unit(b), unit(d)) * f32(APART);         // in cells of the class, from the grid cell's corner
    let spot = Spot(c << vec3u(ROOT_BITS - 1u - size), start * h);
    let up = normalize(metres(spot));
    let relief = relief_at(spot);
    let rock = rockiness(spot, relief);
    // Places are as many as grid cells, which lie closer where the grid stands askew.
    let askew = abs(up.x) + abs(up.y) + abs(up.z);
    if (chance > 0.75 * stone_patch(spot, size) * askew) { return; }
    var sand = arid_at(spot) * (1.0 - 0.8 * relief);
    var high_s = altitude(spot);
    var snow_s = snow_on(up, high_s);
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
                // Suppress giant 1-3 m smooth alpine boulders on BOTH water and flat pastures; keep only on high Snowdonia/quarry crags
                welsh_stone_scale = mix(1.0, mix(0.0, 0.65, upland_crag) * above_water, duv.z);
            } else if (size < 25u) {
                // Coastal beach cobbles (15-40 cm): crisp along tidal shingle shore & crags, sparse on meadows, ZERO protruding above water!
                let dens = max(shingle_band * 1.15, max(upland_crag * 0.75, (1.0 - gis.g) * 0.10)) * above_water;
                welsh_stone_scale = mix(1.0, dens, duv.z);
            } else {
                // Fine gravel & beach pebbles (< 15 cm): photorealistic shingle beach right at viewer's feet, subtle scattered field stones inland!
                let dens = max(shingle_band * 1.45, max(upland_crag * 0.85, mix(0.22, 0.12, gis.g))) * mix(0.12, 1.0, above_water);
                welsh_stone_scale = mix(1.0, dens, duv.z);
            }
        } else if (high_s < 0.45) {
            // Never spawn procedural rocks on open oceans anywhere on Planet Earth!
            return;
        }
    }
    if (chance > stone_share(size, rock, sand, snow_s) * welsh_stone_scale * stone_patch(spot, size) * askew) { return; }

    // Straight down, or up, to the ground. It must land in its own grid cell, so every stone has one owner.
    let ground = below(c, size);
    if (ground.field == NONE || size - ground.level > 8u) { return; }
    var q = start;
    var g = vec4f(0.0);
    for (var step = 0u; step < 3u; step++) {
        g = ground_at(ground, c, size, q, relief, rock);
        if (abs(g.w) > 2.5 * f32(APART)) { return; }
        q -= up * (g.w / max(dot(g.xyz, up), 0.4));
    }
    // Near the end of its grid cell, and on steep ground, a stone shrinks to nothing. So if two bricks see the
    // ground a hair differently, they never disagree on whether there is a stone.
    let rise = select((q - f32(APART)) / min(up, vec3f(-1e-4)), q / max(up, vec3f(1e-4)), up > vec3f(0.0));
    let fall = select(q / -min(up, vec3f(-1e-4)), (f32(APART) - q) / max(up, vec3f(1e-4)), up > vec3f(0.0));
    let spare = min(min(min(rise.x, rise.y), rise.z), min(min(fall.x, fall.y), fall.z));
    var n = normalize(g.xyz);
    let full = smoothstep(0.0, 0.6, spare) * smoothstep(0.60, 0.74, dot(n, up));

    let e = hash(d); let f = hash(e); let i = hash(f); let j = hash(i); let k = hash(j); let m = hash(k);
    let r = full * mix(LEAST_R, MOST_R, unit(e) * unit(f));        // more small ones than large
    if (r < 0.5) { return; }
    let thin = mix(0.50, 0.80, unit(i));
    let broad = mix(0.68, 0.98, unit(j));
    let side = beside(n);
    n = normalize(n + side * (vec2f(unit(k), unit(m)) - 0.5) * 0.7);
    let frame = beside(n);
    let angle = unit(hash(m)) * 6.2831853;
    let along_ = frame[0] * cos(angle) + frame[1] * sin(angle);
    let across = cross(n, along_);
    let lean = (unit(hash(m + 1u)) - 0.5) * 0.7;
    let blocky = unit(hash(m + 2u));
    // Half sunk, more or less, and never so high that it would stand out of the bricks above the ground.
    let sunk = min(mix(-0.45, 0.1, unit(hash(m + 3u))), 1.7 / (r * thin) - 1.0);

    var s : Stone;
    let scale = 1.0 / (r * times);
    s.at = vec3f(c * APART * i32(times) - corner) + (q + n * (r * thin * sunk)) * times;
    s.bound = r * times * 1.25;
    s.x = (along_ + n * lean) * scale;
    s.y = across * scale / broad;
    s.z = (n + along_ * (0.3 * lean)) * scale / thin;
    s.power = mix(2.0, 3.6, blocky * blocky * mix(0.5, 1.0, rock));
    s.tint = unit(hash(m + 4u));
    s.size = size;
    // Does it reach the brick, with its margin, or a smaller stone that does?
    let gap = s.at - clamp(s.at, vec3f(-1.0), vec3f(17.0));
    let most = s.bound + 2.0 + 2.0 * times * select(0.0, 1.0, size < level);
    if (dot(gap, gap) > most * most) { return; }
    if (size + SWALLOWED >= level) {
        let place = atomicAdd(&near_, 1u);
        if (place < ROOM_ - ROOM_FAR) { lists[slot].stones[place] = s; }
    } else {
        let place = atomicAdd(&far_, 1u);
        if (place < ROOM_FAR) { lists[slot].stones[ROOM_ - 1u - place] = s; }
    }
}
