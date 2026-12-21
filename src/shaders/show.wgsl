//! uses field forest
// WHY: the cut of the ground. A brick is drawn when its family is open and its own children are not. Like
// the choice itself this needs no walk down a tree: every brick looks at itself and its parent.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read_write> drawing : Drawing;      // footprint in metres and slide of each page, then the batches
@group(0) @binding(3) var<storage, read_write> blocks : array<u32>;     // page | block << 24
@group(0) @binding(4) var<storage, read> nodes : array<Node>;
@group(0) @binding(5) var<storage, read> table : array<u32>;            // the chunks of each page, and its solid blocks
@group(0) @binding(6) var<storage, read_write> control : Control;

// A brick's solid blocks go on a list of their own. They are drawn first, as depth nobody sees.
// Bits 30..31 of each entry hold the cube's scale (0: 1x1x1, 1: 2x2x2, 2: 4x4x4), merging full octants.
fn hang_hull(index: u32, page: Page, keep: vec2u) {
    var solid = vec2u(table[hull_from(F) + 2u * index], table[hull_from(F) + 2u * index + 1u]) & keep;
    if ((solid.x | solid.y) == 0u || !in_view(F, from_eye(F, page.origin) + page.size * 0.5, page.size * 0.8661)) { return; }
    if (solid.x == 0xffffffffu && solid.y == 0xffffffffu) {
        let at = atomicAdd(&drawing.work.hull_blocks, 1u);
        if (at < arrayLength(&blocks)) { blocks[at] = index | (2u << 30u); }
        return;
    }
    var octs = 0u;
    for (var o = 0u; o < 8u; o++) {
        let m = 0x00330033u << (((o & 1u) * 2u) + (((o >> 1u) & 1u) * 8u));
        let w = select(solid.y, solid.x, (o & 4u) == 0u);
        if ((w & m) == m) {
            octs |= 1u << o;
            if ((o & 4u) == 0u) { solid.x &= ~m; } else { solid.y &= ~m; }
        }
    }
    let count = countOneBits(octs) + countOneBits(solid.x) + countOneBits(solid.y);
    var at = atomicAdd(&drawing.work.hull_blocks, count);
    for (var bits = octs; bits != 0u; bits &= bits - 1u) {
        let o = firstTrailingBit(bits);
        let b = ((o & 1u) * 2u) | (((o >> 1u) & 1u) * 8u) | ((o >> 2u) * 32u);
        if (at < arrayLength(&blocks)) { blocks[at] = index | (b << 24u) | (1u << 30u); }
        at++;
    }
    for (var half_ = 0u; half_ < 2u; half_++) {
        for (var bits = solid[half_]; bits != 0u; bits &= bits - 1u) {
            if (at < arrayLength(&blocks)) { blocks[at] = index | ((firstTrailingBit(bits) + 32u * half_) << 24u); }
            at++;
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if (index >= F.pages) { return; }
    let n = nodes[index];
    if ((n.state & BUILT) == 0u) { return; }
    if (n.parent != NONE && (nodes[n.parent].state & OPEN) == 0u) { return; }
    let page = pages[index];
    if ((n.state & OPEN) != 0u) {
        // The hull hangs on the parents of what is drawn: coarse enough to be few, close enough to be useful.
        // Only for the eighths whose child is not open itself: an open child hangs its own, finer hull.
        var keep = vec2u(0u);
        for (var o = 0u; o < 8u; o++) {
            if ((nodes[n.kids * 8u + o].state & OPEN) == 0u) {
                let m = 0x00330033u << (((o & 1u) * 2u) + (((o >> 1u) & 1u) * 8u));
                if ((o & 4u) == 0u) { keep.x |= m; } else { keep.y |= m; }
            }
        }
        if ((keep.x | keep.y) != 0u) { hang_hull(index, page, keep); }
        return;
    }
    if (n.parent == NONE) { hang_hull(index, page, vec2u(0xffffffffu)); }
    if (page.count == 0u) { return; }

    let rel = from_eye(F, page.origin) + page.centre;
    let away = length(rel);
    if ((F.flags & DRAW_EVERY_PAGE) == 0u) {
        if (!in_view(F, rel, page.reach)) { return; }
        // Every normal in the page points away from every place the page could be seen from. While it slides
        // its normals are still on their way, so it is not judged by them.
        if (n.slide >= 1.0 && dot(rel, page.axis) > page.spread * away + page.reach) { return; }
    }

    let large = too_large(n.at, n.level, vec3f(0.0), control.strain) * slope_allows(page, vec3f(0.0));
    // Not late while it still slides in for its distance: then its children are not due yet.
    let due = n.slide >= 1.0 || F.time - n.born < 0.2;
    if (large > 1.1 && due && (n.state & HIDDEN) == 0u && in_sight(rel, page.reach, F.ahead) && n.level < DEEPEST && (n.state >> 8u) != 0u) {
        atomicAdd(&drawing.work.late, 1u);
        atomicMax(&drawing.work.worst, u32(large * 100.0));
    }

    var share = 1.0;
    if ((F.flags & DRAW_EVERY_SPLAT) == 0u) {
        let pixels = page.spacing * F.focal / max(away - page.reach, F.near);
        share = clamp((pixels / F.spacing) * (pixels / F.spacing), 0.0, 1.0);
    }
    let count = clamp(u32(ceil(share * f32(page.count))), 1u, page.count);
    let footprint = F.radius * page.spacing * sqrt(f32(page.count) / f32(count));
    drawing.list[index] = vec2u(bitcast<u32>(footprint), bitcast<u32>(n.slide));

    let groups = (count + CHUNK - 1u) / CHUNK;
    let first = F.pages + atomicAdd(&drawing.work.batches, groups);
    for (var k = 0u; k < groups; k++) {
        drawing.list[first + k] = pack_batch(index, table[chunks_from(F) + index * 8u + k], min(CHUNK, count - k * CHUNK));
    }
    atomicAdd(&drawing.work.splats, count);
    atomicAdd(&drawing.work.pages, 1u);
}
