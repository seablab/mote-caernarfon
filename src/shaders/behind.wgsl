// WHY: leaves out pages that lie behind the hull, whole, before one of their splats is read. A splat finds out for itself that
// it is hidden (splat.wgsl), but to do so its place, its look and its parent's must come from memory, and that is most of
// what the splat pass costs: of the pages in the picture up to half are behind a hill or under a stone in front of them.
//
// The hull is first made smaller: how near it is at the least, over squares of 8, 16, 32 and 64 pixels. A page whose nearest
// place is further than that, over all squares it touches, has no splat in front of the hull.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var hull : texture_depth_2d;                      // near / depth of the hidden solid
@group(0) @binding(2) var by_8 : texture_storage_2d<r32float, write>;
@group(0) @binding(3) var by_16 : texture_storage_2d<r32float, write>;
@group(0) @binding(4) var by_32 : texture_storage_2d<r32float, write>;
@group(0) @binding(5) var by_64 : texture_storage_2d<r32float, write>;
@group(0) @binding(6) var least_ : texture_2d<f32>;                     // all four
@group(0) @binding(7) var<storage, read> pages : array<Page>;
@group(0) @binding(8) var<storage, read> in_picture : InPicture;
@group(0) @binding(9) var<storage, read> table : array<u32>;            // the chunks of each page, from chunks_from(F)
@group(0) @binding(10) var<storage, read_write> drawing : Drawing;
@group(0) @binding(11) var nearest_ : sampler;

var<workgroup> least : array<f32, 64>;

@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let size = vec2f(textureDimensions(hull));
    var low = 1.0;      // no hull is nearer
    // Four texels at a time, from the point between them. Beyond the picture's edge its last ones come again.
    for (var k = 0u; k < 16u; k++) {
        let four = textureGather(hull, nearest_, (vec2f(id.xy * 8u + 2u * vec2u(k & 3u, k >> 2u)) + 1.0) / size);
        low = min(low, min(min(four.x, four.y), min(four.z, four.w)));
    }
    least[i] = low;
    textureStore(by_8, id.xy, vec4f(low));
    workgroupBarrier();
    if (i < 16u) {
        let p = vec2u(i & 3u, i >> 2u);
        let at = p.y * 16u + p.x * 2u;
        textureStore(by_16, group.xy * 4u + p, vec4f(min(min(least[at], least[at + 1u]), min(least[at + 8u], least[at + 9u]))));
    } else if (i < 21u) {
        // A square of 32 pixels, and the last of these threads the one of 64.
        let all_ = i == 20u;
        let p = select(vec2u(i & 1u, (i >> 1u) & 1u), vec2u(0u), all_);
        let across = select(4u, 8u, all_);
        var most = 1.0;
        for (var k = 0u; k < across * across; k++) { most = min(most, least[(p.y * 4u + k / across) * 8u + p.x * 4u + k % across]); }
        if (all_) { textureStore(by_64, group.xy, vec4f(most)); } else { textureStore(by_32, group.xy * 2u + p, vec4f(most)); }
    }
}

// `reach`: of the ball round the middles of its splats. Only by its middle does a splat ask whether it is hidden. One too wide for
// that loop does not: wide.wgsl asks at each of its pixels, and part of it may stand clear.
fn hidden(page: Page, reach: f32) -> bool {
    let rel = from_eye(F, page.origin) + page.centre;
    let z = dot(rel, F.ahead);
    let nearest = z - reach;
    if (nearest <= F.near || F.radius * page.spacing * F.focal > F.widest * nearest) { return false; }
    // Where on the picture the cube round that ball lies. One that reaches over the edge is drawn: a splat with its middle out
    // there does not ask.
    let side = vec2f(dot(rel, F.right), -dot(rel, F.up));
    let furthest = z + reach;
    let a = (side - reach) * F.focal;
    let b = (side + reach) * F.focal;
    let lo = axis_of(F) + min(a / nearest, a / furthest);
    let hi = axis_of(F) + max(b / nearest, b / furthest);
    if (any(lo < vec2f(0.0)) || any(hi >= vec2f(F.width, F.height))) { return false; }
    // The smallest squares of which it surely touches no more than four each way.
    let size = max(hi.x - lo.x, hi.y - lo.y);
    if (size > 192.0) { return false; }
    let level = u32(size > 24.0) + u32(size > 48.0) + u32(size > 96.0);
    let from_ = vec2u(lo) >> vec2u(3u + level);
    let to = vec2u(hi) >> vec2u(3u + level);
    // All at once, for one after the other each would be waited for. Past the last one it comes again.
    var least_near = 1.0;
    for (var k = 0u; k < 16u; k++) {
        least_near = min(least_near, textureLoad(least_, min(from_ + vec2u(k & 3u, k >> 2u), to), level).x);
    }
    return least_near * nearest > F.near;
}

@compute @workgroup_size(64)
fn pick(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= in_picture.count) { return; }
    let entry = in_picture.list[id.x];
    let index = entry.x & 0x3fffffu;
    let count = (entry.x >> 22u) + 1u;
    if ((F.flags & DRAW_EVERY_PAGE) == 0u && hidden(pages[index], bitcast<f32>(entry.y))) { return; }
    let groups = (count + CHUNK - 1u) / CHUNK;
    let first = F.pages + atomicAdd(&drawing.work.batches, groups);
    for (var k = 0u; k < groups; k++) {
        drawing.list[first + k] = pack_batch(index, table[chunks_from(F) + index * 8u + k], min(CHUNK, count - k * CHUNK));
    }
}

// One dimension of a dispatch stops at 65,535 groups, so the batches are laid out in rows of 256.
@compute @workgroup_size(1)
fn finish() {
    drawing.work.x = 256u;
    drawing.work.y = (atomicLoad(&drawing.work.batches) + 255u) / 256u;
    drawing.work.z = 1u;
}
