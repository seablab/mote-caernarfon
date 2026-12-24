//! uses field forest stones
// WHY: for `npm run check` only. A brick lets its field go and has it made again when it is needed, from its parent's and the
// stones it kept (`keep` and `recall`, gather.wgsl). What was made from the first one must fit what is made from the second,
// so they must be the same to the bit. This makes fields again that are still kept, by the engine's own passes, and compares.
// And with MISSING it makes those that were let go, in room of their own, so that the exact picture has every field.

override MISSING : bool = false;
struct Which { first : u32, count : u32, room : u32, places : u32 }     // MISSING: where the room for them begins, and how many it holds
struct Tally { order : vec3u, bricks : atomic<u32>, words : atomic<u32>, wrong : atomic<u32>, most : atomic<u32>, lost : atomic<u32>, levels : array<atomic<u32>, 32> }
@group(0) @binding(0) var<uniform> which : Which;                       // the nodes looked at this time
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read_write> lists : array<List>;
@group(0) @binding(3) var<storage, read_write> tally : Tally;
@group(0) @binding(4) var<storage, read> field : array<u32>;
@group(0) @binding(5) var<storage, read> again : array<u32>;
@group(0) @binding(6) var<storage, read_write> found : atomic<u32>;
@group(0) @binding(7) var<storage, read> stock : array<Stock>;

@group(0) @binding(8) var<uniform> F : Frame;       // forest.wgsl asks for it
@group(0) @binding(9) var<storage, read_write> whole : array<Node>;     // MISSING: the nodes, each with a field

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let e = which.first + id.x;
    if (id.x >= which.count || e >= arrayLength(&nodes)) { return; }
    let n = nodes[e];
    if ((n.state & BUILT) == 0u || n.kids == NONE || MISSING != (n.field == NONE)) { return; }
    var source = NONE;
    if (n.parent != NONE) { source = nodes[n.parent].field; if (source == NONE) { if (MISSING) { atomicAdd(&tally.lost, 1u); } return; } }
    var place = 0u;
    if (MISSING) {
        place = atomicAdd(&tally.bricks, 1u);
        if (place >= which.places) { return; }
        place += which.room;
        whole[e].field = place;
    }
    let i = atomicAdd(&found, 1u);
    if (!MISSING) { place = i; }
    let octant = u32(n.at.x & 1) | (u32(n.at.y & 1) << 1u) | (u32(n.at.z & 1) << 2u);
    lists[i].job = Job(place, source, octant, n.level, n.at, e);
    if (!MISSING) {
        let there = stock[n.kids].there;
        atomicMax(&tally.most, countOneBits(there.x) + countOneBits(there.y));
        atomicAdd(&tally.lost, stock[n.kids].lost);
    }
}

// Two jobs of one frame that make their fields in the same place: of one of the two bricks nothing is left, and what is made from it
// stands on another's ground. That brick is soon gone: among the fields kept in the end one was wrong where a hundred had been.
@group(0) @binding(10) var<storage, read> orders : array<u32>;      // `Plans`, choose.wgsl: how many bricks are split, and from 12 on made again
@compute @workgroup_size(64)
fn twins(@builtin(local_invocation_index) l: u32) {
    let splits = orders[0];
    let all = splits + orders[12];
    for (var i = l; i < all; i += 64u) {
        let place = made_at(i, splits);
        if (place >= FIELDS) { continue; }          // for this frame only, or for want of room not at all
        atomicAdd(&tally.bricks, 1u);
        for (var k = i + 1u; k < all; k++) { if (made_at(k, splits) == place) { atomicAdd(&tally.wrong, 1u); } }
    }
}
fn made_at(i: u32, splits: u32) -> u32 { return lists[MOST_KIDS + select(MOST_SPLITS + i - splits, i, i < splits)].job.target_; }

@compute @workgroup_size(1)
fn order() { tally.order = vec3u(atomicExchange(&found, 0u), 1u, 1u); }

@compute @workgroup_size(64)
fn compare(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let job = lists[group.x].job;
    let kept = nodes[job.node].field * WORDS;
    for (var i = l; i < WORDS; i += 64u) {
        if (field[kept + i] == again[job.target_ * WORDS + i]) { continue; }
        atomicAdd(&tally.words, 1u);
        if (atomicOr(&differs, 1u) == 0u) {
            atomicAdd(&tally.wrong, 1u);
            atomicAdd(&tally.levels[job.level], 1u);
        }
    }
    if (l == 0u) { atomicAdd(&tally.bricks, 1u); }
}
var<workgroup> differs : atomic<u32>;
