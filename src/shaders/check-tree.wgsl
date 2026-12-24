//! uses field forest
// WHY: for `npm run check` only. Families are handed out and taken back by thousands of threads at once. If two
// of them ever disagree, a brick sits in a place that is not its own, and a piece of ground is missing until
// somebody walks by. Here every brick is asked whether it and its children still know each other.

@group(0) @binding(3) var<uniform> F : Frame;       // only because forest.wgsl speaks of it
@group(0) @binding(0) var<storage, read> nodes : array<Node>;
@group(0) @binding(1) var<storage, read_write> tally : array<atomic<u32>, 5>;       // families, strangers, lost, held twice, misled about its children
@group(0) @binding(2) var<storage, read_write> held : array<atomic<u32>>;          // of each family, how many parents

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let e = id.x;
    if (e >= arrayLength(&nodes)) { return; }
    let n = nodes[e];
    if ((n.state & BUILT) == 0u) { return; }
    if (n.kids != NONE) {
        atomicAdd(&tally[0], 1u);
        if (atomicAdd(&held[n.kids], 1u) > 0u) { atomicAdd(&tally[3], 1u); }
        var kin = 0u;
        for (var o = 0u; o < 8u; o++) {
            let kid = nodes[n.kids * 8u + o];
            kin |= (select(0u, 1u, (kid.state & OPEN) != 0u) | select(0u, 256u, kid.kids != NONE)) << o;
            if (kid.parent != e || kid.level != n.level + 1u || any(kid.at != n.at * 2 + vec3i(vec3u(o & 1u, (o >> 1u) & 1u, o >> 2u)))) {
                atomicAdd(&tally[1], 1u);
            }
        }
        if (kin != n.kin) { atomicAdd(&tally[4], 1u); }
    }
    if (n.parent != NONE && nodes[n.parent].kids != e / 8u) { atomicAdd(&tally[2], 1u); }
}
