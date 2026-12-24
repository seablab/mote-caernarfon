//! uses field forest stones
// WHY: for `npm run check` only. The waves of the ground's colour come to a splat in two ways: those that are long beside its brick
// from sums made at the brick's corners (`FINE`, emit.wgsl), the others worked out at the splat (`grain_at`, field.wgsl). Which go where
// changes with the level, and once at the two finest levels one or two went nowhere: part of the rock's pattern went out as you
// knelt. The mean stays the same, so no picture of a whole place shows it. Here splats of every fine level say how light they are, and
// what each wave comes to where they lie. How much of each is in them follows from that (src/check/waves.ts).

const FIRST = 22u;              // level, and eight from there
const MOST_OF_EACH = 65536u;    // splats of a level

struct Sample { light : f32, waves : array<f32, 10> }       // the logarithm of how light it is; and the waves, from 4 mm up
@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read> pages : array<Page>;
@group(0) @binding(3) var<storage, read> place : array<u32>;
@group(0) @binding(4) var<storage, read> look : array<vec2u>;
@group(0) @binding(5) var<storage, read> table : array<u32>;
@group(0) @binding(6) var<storage, read_write> counts : array<atomic<u32>, 8>;
@group(0) @binding(7) var<storage, read_write> samples : array<Sample>;

// A few of every page, so that they lie all over what is drawn and not in one corner of it.
@compute @workgroup_size(4)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let e = group.x + 1024u * group.y;
    if (e >= arrayLength(&nodes)) { return; }
    let n = nodes[e];
    if ((n.state & BUILT) == 0u || n.level < FIRST || pages[e].count < 4u) { return; }
    let turn = atomicAdd(&counts[n.level - FIRST], 1u);
    if (turn >= MOST_OF_EACH) { return; }
    let k = i * (pages[e].count / 4u);
    let splat = table[chunks_from(F) + e * 8u + k / CHUNK] * CHUNK + k % CHUNK;
    let h = cell_size(n.level);
    let spot = Spot(corner_of(n.at, n.level), unpack_place(place[splat]) * 16.0 * h);
    var s : Sample;
    s.light = log(dot(unpack_colour(look[splat].y), vec3f(0.33)) + 1e-4);
    for (var bits = 0u; bits < 10u; bits++) { s.waves[bits] = kept(f32(1u << bits) * STEP, h).x * noise_in(spot, bits, 300u + bits); }
    samples[(n.level - FIRST) * MOST_OF_EACH + turn] = s;
}
