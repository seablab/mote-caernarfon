//! uses field forest
// WHY: for `npm run check` only. The skyline says which ground cannot be seen, and that is kept coarser. Here the
// finished picture is asked whether it was right: how many pixels show ground that was taken for hidden, and
// how many of those are coarser for it than anyone should notice.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read> pages : array<Page>;
@group(0) @binding(3) var<storage, read> seen : array<vec2u>;
@group(0) @binding(4) var<storage, read> owners : array<u32>;
@group(0) @binding(5) var<storage, read_write> tally : array<atomic<u32>, 4>;       // ground, hidden, hidden and coarse

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u32(F.width) || id.y >= u32(F.height)) { return; }
    let hit = seen[id.y * u32(F.width) + id.x];
    if (hit.y == 0u) { return; }
    atomicAdd(&tally[0], 1u);
    let page = owners[(hit.x & NUMBER) / CHUNK];
    let n = nodes[page];
    if ((n.state & HIDDEN) == 0u) { return; }
    atomicAdd(&tally[1], 1u);
    if (too_large(n.at, n.level, vec3f(0.0), 1.0) * slope_allows(pages[page], vec3f(0.0)) > 2.0) { atomicAdd(&tally[2], 1u); }
}
