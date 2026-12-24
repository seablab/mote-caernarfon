//! uses nearest
// WHY: splats many pixels wide, drawn by the triangle hardware instead of a loop. They appear when ground is
// close and still coarse. Each is a square around the disc; the pixels inside write to the same
// picture as all others (`offer`), so the nearest still wins.

struct Wide { corners : u32, count : u32, first : u32, base : u32, ids : array<u32> }

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> drawing : DrawingRead;
@group(0) @binding(3) var<storage, read> owners : array<u32>;         // the page of each chunk, from 0
@group(0) @binding(4) var<storage, read> place : array<u32>;          // and the parent's look, from elder_from(F)
@group(0) @binding(5) var<storage, read> look : array<vec2u>;
@group(0) @binding(6) var<storage, read> wide : Wide;
@group(0) @binding(7) var<storage, read_write> seen : array<Pixel>;
@group(0) @binding(8) var hull : texture_depth_2d;

struct Disc {
    @builtin(position) at : vec4f,
    @location(0) @interpolate(flat) rel : vec3f,
    @location(1) @interpolate(flat) normal : vec3f,
    @location(2) @interpolate(flat) radius : f32,
    @location(3) @interpolate(flat) id : u32,
    @location(4) @interpolate(flat) bend : f32,
}

@vertex
fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Disc {
    let id = wide.ids[i];
    let index = owners[id / CHUNK];
    let page = pages[index];
    let word = place[id];
    let slide = bitcast<f32>(drawing.list[index].y);
    let own = unpack_normal(look[id].x);
    let way = elder_normal(place[elder_from(F) + id], own);
    let normal = normalize(mix(way, own, slide));
    let rel = from_eye(F, page.origin) + page.size * unpack_place(word) + way * (unpack_slide(word) * page.spacing * (1.0 - slide));
    let radius = bitcast<f32>(drawing.list[index].x);
    let q = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0))[v];

    var low = vec2f(-1.0);
    var high = vec2f(1.0);
    let z = dot(rel, F.ahead);
    if (z > radius * 1.05 + F.near) {       // wholly in front: a tighter square, from its nearest and furthest depth
        let side = vec2f(dot(rel, F.right), dot(rel, F.up));
        let scale = 2.0 * F.focal / vec2f(F.width, F.height);
        let a = (side - radius) * scale;
        let b = (side + radius) * scale;
        let shifted = vec2f(2.0 * F.shift.x / F.width, -2.0 * F.shift.y / F.height);
        low = max(low, min(a / (z - radius), a / (z + radius)) + shifted);
        high = min(high, max(b / (z - radius), b / (z + radius)) + shifted);
    }
    var out: Disc;
    if (i >= arrayLength(&wide.ids)) { out.at = vec4f(2.0, 2.0, 2.0, 1.0); return out; }
    out.bend = unpack_bend(look[id].y, slide) / page.spacing;
    out.at = vec4f(mix(low, high, q * 0.5 + 0.5), 0.5, 1.0);
    if (dot(normal, rel) >= min(out.bend * radius, 1.0) * length(rel) || any(low >= high)) { out.at = vec4f(2.0, 2.0, 2.0, 1.0); }      // faces away, or out of sight
    out.rel = rel;
    out.normal = normal;
    out.radius = radius;
    out.id = id;
    return out;
}

// At a triangle's edge the card also runs pixels outside it, whose writes are thrown away. They cover nothing and leave
// at once: in nearest32.wgsl one would try for ever to put its number in, and hang the card.
@fragment
fn show(in: Disc, @builtin(sample_mask) covered: u32) {
    if (covered == 0u) { return; }
    let ray = F.ahead + (F.right * (in.at.x - axis_of(F).x) + F.up * (axis_of(F).y - in.at.y)) / F.focal;
    let t = meet_splat(in.rel, in.normal, in.bend, in.radius, ray);
    if (t < F.near) { return; }
    let p = vec2u(in.at.xy);
    if (textureLoad(hull, p, 0) * t > F.near) { return; }
    offer(p.y * u32(F.width) + p.x, in.id, 1.0 / t);
}
