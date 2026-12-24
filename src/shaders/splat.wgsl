//! uses nearest
// WHY: the heart of the engine. Each splat writes the pixels it covers, and the nearest one wins: `offer`, in
// nearest64.wgsl or, on a card without 64-bit atomics, nearest32.wgsl.

struct Wide { corners : u32, count : atomic<u32>, first : u32, base : u32, ids : array<u32> }     // an indirect draw, and its list

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> drawing : DrawingRead;      // also the dispatch of this pass
@group(0) @binding(3) var<storage, read> place : array<u32>;          // and the parent's look, from elder_from(F)
@group(0) @binding(4) var<storage, read> look : array<vec2u>;
@group(0) @binding(5) var<storage, read_write> seen : array<Pixel>;
@group(0) @binding(6) var hull : texture_depth_2d;      // near / depth of the hidden solid
@group(0) @binding(7) var<storage, read_write> wide : Wide;             // splats left to wide.wgsl

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let batch = group.y * 256u + group.x;
    if (batch >= drawing.work.batches) { return; }
    let entry = drawing.list[F.pages + batch];
    if (i > (entry.y >> 24u)) { return; }
    let index = entry.x;
    let draw = drawing.list[index];
    let id = (entry.y & 0xffffffu) * CHUNK + i;
    let word = place[id];
    var rel = from_eye(F, pages[index].origin) + pages[index].size * unpack_place(word);
    // On its way from its parent's surface to its own.
    let slide = bitcast<f32>(draw.y);
    var normal = unpack_normal(look[id].x);
    if (slide < 1.0) {
        // It turns as it goes. Discs that already lean like the new stone stand on the ground like little walls.
        let way = elder_normal(place[elder_from(F) + id], normal);
        rel += way * (unpack_slide(word) * pages[index].spacing * (1.0 - slide));
        normal = normalize(mix(way, normal, slide));
    }
    let z = dot(rel, F.ahead);
    let footprint = bitcast<f32>(draw.x);
    // Ground that is still coarse may lie close: splats wider than the screen, or with their middle behind the
    // eye. A loop over their pixels would hold up everything, and leaving them out left holes at your feet.
    if (z < footprint || footprint * F.focal > F.widest * z) {
        if (z + footprint > F.near) {
            let w = atomicAdd(&wide.count, 1u);
            if (w < arrayLength(&wide.ids)) { wide.ids[w] = id; }
        }
        return;
    }
    let scale = F.focal / z;
    let at = axis_of(F) + vec2f(dot(rel, F.right), -dot(rel, F.up)) * scale;
    let r = footprint * scale;
    let size = vec2i(i32(F.width), i32(F.height));
    let row = u32(size.x);

    let home = vec2i(floor(at));
    let on_screen = all(home >= vec2i(0)) && all(home < size);
    // Behind something solid: nothing it could write would be seen.
    if (on_screen && textureLoad(hull, home, 0) * z > F.near) { return; }

    // Smaller than a pixel's corner: exactly one pixel, the one it falls in.
    if (r < 0.7072) {
        if (on_screen) { offer(u32(home.y) * row + u32(home.x), id, 1.0 / z); }
        return;
    }

    // Wider: a disc lying on the surface, bent if that is. Each pixel's ray meets it, which gives the true
    // outline and the true depth at that pixel. There is no second, rounder shape for small splats:
    // one stood further out at the edge of a marble, and the marble shrank where the two met.
    // One that faces away is not seen, unless it is bent and lies just over the edge: then its near side is.
    let bend = unpack_bend(look[id].y, slide) / pages[index].spacing;
    let far2 = dot(rel, rel);
    let d = dot(normal, rel);
    if (d >= min(bend * footprint, 1.0) * sqrt(far2)) { return; }

    // The pixels it can reach. A disc lies in a plane: ground seen at a shallow angle covers a thin ellipse, a third of the
    // square round it. A bent one sinks below its plane, by up to half its bend times the square of its reach.
    let side = vec2f(dot(rel, F.right), dot(rel, F.up));
    let n = vec2f(dot(normal, F.right), dot(normal, F.up));
    let n_ahead = dot(normal, F.ahead);
    let tilt = side / z;
    let faces = n - tilt * n_ahead;
    let sunk = 0.5 * bend * footprint;
    let nearest = z - footprint * (sqrt(max(0.0, 1.0 - n_ahead * n_ahead)) + sunk * abs(n_ahead));
    let across = sqrt(max(vec2f(0.0), 1.0 + tilt * tilt - faces * faces)) + sunk * abs(faces);
    let reach = min(vec2f(r), across * footprint * F.focal / nearest * 1.001 + 0.002);
    let lo = max(vec2i(ceil(at - reach - 0.5)), vec2i(0));
    let hi = min(vec2i(floor(at + reach - 0.5)), size - 1);

    // What `meet_splat` (common.wgsl) works out for a ray, written as sums from the splat's own middle on the screen, where all of
    // it is known: a third of the work for each pixel. And it is nearer the truth, for the small differences between two places of
    // one splat are no longer taken from two large numbers: seen at a shallow angle, some took pixels three times as far out as
    // they reach. `way`: from the middle to the pixel, as a slope. `g`: how much nearer the surface is there, in 1 / metres.
    let nearness = 1.0 / z;
    let step = 1.0 / F.focal;
    let k = bend * far2 - 2.0 * d;
    let turn = bend * side - n;
    let rise = 2.0 * nearness * (bend * d * side - (bend * far2 - d) * n);
    let base = d * nearness;
    let wide_ = max(hi - lo + 1, vec2i(0));
    var p = lo;
    // One loop, not two: the threads of a batch then wait for the one with most pixels, not for the most rows and in each row
    // for the most pixels.
    for (var left = wide_.x * wide_.y; left > 0; left--) {
        let pixel = p;
        p.x++;
        if (p.x > hi.x) { p = vec2i(lo.x, p.y + 1); }
        let way = vec2f(f32(pixel.x) + 0.5 - at.x, at.y - f32(pixel.y) - 0.5) * step;
        var g = dot(way, n) / d;
        if (bend > 0.0) {
            let turned = dot(way, turn);
            let under = base * base + dot(way, rise) + turned * turned - bend * k * dot(way, way);
            if (under < 0.0) { continue; }
            g = (turned + sqrt(under) + base) / k;
        }
        let there = nearness + g;
        let off = vec3f(way - side * g, z * g);
        // No splat may take a pixel whose middle it misses, not even the one its own middle is in: that put
        // teeth on every outline, and they jumped whenever detail changed.
        if (dot(off, off) <= footprint * footprint * there * there) {
            offer(u32(pixel.y) * row + u32(pixel.x), id, there);
        }
    }
}
