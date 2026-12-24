//! uses field forest skyline
// WHY: the cut of the ground. A brick is drawn when its family is open and its own children are not. Like
// the choice itself this needs no walk down a tree: every brick looks at itself and its parent.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read_write> drawing : Drawing;      // footprint in metres and slide of each page
@group(0) @binding(3) var<storage, read_write> blocks : array<u32>;     // the hull's cubes: `hang`
@group(0) @binding(4) var<storage, read> nodes : array<Node>;
@group(0) @binding(5) var<storage, read> table : array<u32>;            // the chunks of each page, and its solid blocks
@group(0) @binding(6) var<storage, read_write> control : Control;
@group(0) @binding(7) var<storage, read_write> in_picture : InPicture;
@group(0) @binding(8) var<storage, read_write> skyline : array<atomic<i32>>;    // for the choice of the next frame

// A brick's solid blocks go on a list of their own. They are drawn first, as depth nobody sees. What that costs is the ground
// they cover, over and over: some fifty layers of them lie behind each other. But most of their faces have another solid block
// right before them, and no ray can meet those first. They are left out, and the depth is the same.
//
// Blocks are bits: x, y and z in twos from the lowest, 64 of them in two halves.
fn eighth(o: u32) -> vec2u {
    let m = 0x00330033u << (((o & 1u) * 2u) + (((o >> 1u) & 1u) * 8u));
    return select(vec2u(0u, m), vec2u(m, 0u), o < 4u);
}
fn solid_of(e: u32) -> vec2u { return vec2u(table[hull_from(F) + 2u * e], table[hull_from(F) + 2u * e + 1u]); }

// What an open brick hangs itself: not the eighths whose child is open too, for that one hangs its own, finer hull.
fn hung_by(e: u32) -> vec2u {
    let kin = nodes[e].kin;
    var keep = vec2u(0u);
    for (var o = 0u; o < 8u; o++) { if (((kin >> o) & 1u) == 0u) { keep |= eighth(o); } }
    return solid_of(e) & keep;
}

// The solid blocks that hang in the place beside brick `e`, one step along an axis, as if a brick of its own size held them.
// Bricks do not know their neighbours: the way leads up to the family that both belong to, and down again. Where the ground
// there is finer the answer is none: a few faces are then drawn for nothing.
fn hung_beside(e: u32, at: vec3i, axis: u32, step: i32) -> vec2u {
    var k = e;
    var rise = 0u;
    loop {
        if (k < ROOT_COUNT) { return vec2u(0u); }       // the roots do not lie in families of eight
        if (((at[axis] >> rise) & 1) != select(0, 1, step > 0)) { break; }
        k = nodes[k].parent;
        rise++;
    }
    k ^= 1u << axis;
    var there = at;
    there[axis] += step;
    var open = (nodes[k].state & OPEN) != 0u;
    while (open && rise > 0u) {
        rise--;
        let o = (there >> vec3u(rise)) & vec3i(1);
        k = nodes[k].kids * 8u + u32(o.x | (o.y << 1u) | (o.z << 2u));
        open = (nodes[k].state & OPEN) != 0u;
    }
    if (open) { return hung_by(k); }
    // Coarser there, or solid all through and never made: then the blocks of its parent hang there.
    let solid = solid_of(nodes[k].parent);
    var all_ = vec2u(0u);
    for (var o = 0u; o < 8u; o++) {
        let b = ((there * 2 + vec3i(vec3u(o & 1u, (o >> 1u) & 1u, o >> 2u))) >> vec3u(rise)) & vec3i(3);
        if (((solid[b.z >> 1u] >> u32(b.x | (b.y << 2u) | ((b.z & 1) << 4u))) & 1u) != 0u) { all_ |= eighth(o); }
    }
    return all_;
}

// An entry is a cube: the page in 22 bits, then a bit for each of the three faces towards the eye that is to be drawn, then
// which: 0 to 63 a block, from 64 an eighth of the brick, 72 all of it.
fn hang(at: u32, page: u32, faces: u32, cube: u32) {
    if (at < arrayLength(&blocks)) { blocks[at] = page | (faces << 22u) | (cube << 25u); }
}

fn hang_hull(index: u32, page: Page, n: Node) {
    let low = from_eye(F, page.origin);
    if (!in_view(F, low + page.size * 0.5, page.size * 0.8661)) { return; }
    var solid = solid_of(index);
    if ((n.state & OPEN) != 0u) { solid = hung_by(index); }
    if ((solid.x | solid.y) == 0u) { return; }
    // Along each axis the first so many blocks lie before the eye, by their middles, and are met from their far side.
    let turn = vec3u(clamp(ceil(low * -4.0 / page.size - 0.5), vec3f(0.0), vec3f(4.0)));
    // What hangs beside the brick, on its side towards the eye.
    var next : array<vec2u, 3>;
    for (var a = 0u; a < 3u; a++) {
        if ((turn[a] & 3u) == 0u) { next[a] = hung_beside(index, n.at, a, select(1, -1, turn[a] == 0u)); }
    }
    // For each axis the blocks that have a solid one right before them: the next one up for the first so many, the next one
    // down for the others.
    var hid : array<vec3u, 2>;
    for (var h = 0u; h < 2u; h++) {
        let s = solid[h];
        let up = vec3u(((s >> 1u) & 0x77777777u) | ((next[0][h] << 3u) & 0x88888888u), ((s >> 4u) & 0x0fff0fffu) | ((next[1][h] << 12u) & 0xf000f000u),
            (s >> 16u) | (select(next[2].x, solid.y, h == 0u) << 16u));
        let down = vec3u(((s << 1u) & 0xeeeeeeeeu) | ((next[0][h] >> 3u) & 0x11111111u), ((s << 4u) & 0xfff0fff0u) | ((next[1][h] >> 12u) & 0x000f000fu),
            (s << 16u) | (select(solid.x, next[2].y, h == 0u) >> 16u));
        let first = vec3u(extractBits(0xfu, 0u, turn.x) * 0x11111111u, extractBits(0xffffu, 0u, 4u * turn.y) * 0x00010001u,
            extractBits(0xffffffffu, 0u, 16u * min(max(turn.z, 2u * h) - 2u * h, 2u)));
        hid[h] = (up & first) | (down & ~first);
    }

    let bits = vec3u(1u, 2u, 4u);
    if (solid.x == 0xffffffffu && solid.y == 0xffffffffu) {
        let faces = dot(select(vec3u(0u), bits, (hid[0] & hid[1]) != vec3u(0xffffffffu)), vec3u(1u));
        if (faces != 0u) { hang(atomicAdd(&drawing.work.hull_blocks, 1u), index, faces, 72u); }
        return;
    }
    // Whole eighths as one cube each, and the blocks that are left.
    var left = array<u32, 2>(solid.x & ~(hid[0].x & hid[0].y & hid[0].z), solid.y & ~(hid[1].x & hid[1].y & hid[1].z));
    var whole : array<u32, 8>;
    var count = 0u;
    for (var o = 0u; o < 8u; o++) {
        let m = 0x00330033u << (((o & 1u) * 2u) + (((o >> 1u) & 1u) * 8u));
        let h = o >> 2u;
        if ((solid[h] & m) != m) { continue; }
        left[h] &= ~m;
        whole[o] = dot(select(vec3u(0u), bits, (hid[h] & vec3u(m)) != vec3u(m)), vec3u(1u));
        count += u32(whole[o] != 0u);
    }
    count += countOneBits(left[0]) + countOneBits(left[1]);
    if (count == 0u) { return; }
    var at = atomicAdd(&drawing.work.hull_blocks, count);
    for (var o = 0u; o < 8u; o++) {
        if (whole[o] != 0u) { hang(at, index, whole[o], 64u + o); at++; }
    }
    for (var h = 0u; h < 2u; h++) {
        for (var rest = left[h]; rest != 0u; rest &= rest - 1u) {
            let b = firstTrailingBit(rest);
            hang(at, index, dot((~hid[h] >> vec3u(b)) & vec3u(1u), bits), b + 32u * h);
            at++;
        }
    }
}

// The part of the skyline this ground makes.
fn raise(page: Page, rel: vec3f) {
    let b = bearing(rel);
    if (b.away < 2.0 * page.reach) { return; }
    // The middle of the patch lies on the ground. To its sides the ground may be lower: something off for that.
    // Ground that faces down has air under it: an arch, or a rock that leans out. One can look through there, so
    // what stands in that direction at about that distance hides nothing.
    let over = select(0u, WAYS * RINGS, dot(page.axis, normalize(-F.middle)) < -0.12);
    let top = i32(clamp(b.slope - 0.3 * page.uneven * page.reach / b.away, -30.0, 30.0) * FINE);
    let half_ = 0.4 * page.reach / b.away / 6.2831853 * f32(WAYS);
    let ring = ring_of(b.away);
    for (var w = i32(floor(b.way - half_)); w <= i32(floor(b.way + half_)); w++) {
        atomicMax(&skyline[over + (u32(w) & (WAYS - 1u)) * RINGS + ring], top);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if (index >= F.pages) { return; }
    // First what tells the bricks that are neither drawn nor hang a hull: half of them in flight.
    let state = nodes[index].state;
    if ((state & BUILT) == 0u) { return; }
    let parent = nodes[index].parent;
    if (parent != NONE && (nodes[parent].state & OPEN) == 0u) { return; }
    let n = nodes[index];
    let page = pages[index];
    if ((state & OPEN) != 0u) {
        // The hull hangs on the parents of what is drawn: coarse enough to be few, close enough to be useful.
        hang_hull(index, page, n);
        return;
    }
    if (parent == NONE) { hang_hull(index, page, n); }
    if (page.count == 0u) { return; }

    let rel = from_eye(F, page.origin) + page.centre;
    let away = length(rel);
    if (parent != NONE) { raise(page, rel); }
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
    // `reach` as emit.wgsl has it, less what it adds for the width of a splat, and for the slide as far as that is over.
    let middles = page.reach - page.spacing * (1.0 + SLIDE * n.slide);
    in_picture.list[atomicAdd(&drawing.work.pages, 1u)] = pack_in_picture(index, count, middles);
    atomicAdd(&drawing.work.splats, count);
}
