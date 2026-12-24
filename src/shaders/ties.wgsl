// WHY: splats that are exactly as near as the one that has the pixel: the largest number gets it, so the picture does not
// hang on who came first. Only after nearest32.wgsl, when every splat has been written.

struct Pixel { number : atomic<u32>, nearness : atomic<u32> }
struct Ties { count : u32, list : array<array<u32, 3>> }      // pixel, number, nearness

@group(0) @binding(0) var<storage, read_write> seen : array<Pixel>;
@group(0) @binding(1) var<storage, read> ties : Ties;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= min(ties.count, arrayLength(&ties.list))) { return; }
    let tie = ties.list[id.x];
    // Something nearer may have come since.
    if (atomicLoad(&seen[tie[0]].nearness) == tie[2]) { atomicMax(&seen[tie[0]].number, tie[1]); }
}
