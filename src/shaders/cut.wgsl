// WHY: decides what to draw. Every page decides for itself, all at once: is it in view, does it face
// the eye, and how many of its splats can the pixels use. The rest of the frame costs only that much.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read_write> drawing : Drawing;      // footprint in metres and slide of each page
@group(0) @binding(3) var<storage, read_write> in_picture : InPicture;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if (index >= F.pages) { return; }
    let page = pages[index];
    let rel = from_eye(F, page.origin) + page.centre;
    let away = length(rel);

    if ((F.flags & DRAW_EVERY_PAGE) == 0u) {
        if (!in_view(F, rel, page.reach)) { return; }
        // Every normal in the page points away from every place the page could be seen from.
        if (dot(rel, page.axis) > page.spread * away + page.reach) { return; }
    }

    var share = 1.0;
    if ((F.flags & DRAW_EVERY_SPLAT) == 0u) {
        let pixels = page.spacing * F.focal / max(away - page.reach, F.near);
        share = clamp((pixels / F.spacing) * (pixels / F.spacing), 0.0, 1.0);
    }
    let count = clamp(u32(ceil(share * f32(page.count))), 1u, page.count);
    let footprint = F.radius * page.spacing * sqrt(f32(page.count) / f32(count));
    drawing.list[index] = vec2u(bitcast<u32>(footprint), bitcast<u32>(1.0));

    in_picture.list[atomicAdd(&drawing.work.pages, 1u)] = pack_in_picture(index, count, page.reach);
    atomicAdd(&drawing.work.splats, count);
}

@compute @workgroup_size(1)
fn finish() {
    in_picture.count = atomicLoad(&drawing.work.pages);
    in_picture.x = (in_picture.count + 63u) / 64u;
    in_picture.y = 1u;
    in_picture.z = 1u;
    drawing.work.hull_corners = 18u;
}
