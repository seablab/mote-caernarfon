// WHY: a pixel shows the colour of a splat whose middle may lie a pixel away. Here each pixel looks at its
// neighbours' splats where they truly are, lays a small plane through their colours, and reads it at its own
// middle. A plain mean is wrong wherever the splats happen to lie more to one side, and it changes when finer
// splats take over; the plane does neither. Splats of other surfaces are left out, so edges stay sharp: those
// at another distance, and those that face another way. Distance alone is not enough: from afar a pebble's
// edge is as far away as the ground behind it, and the two ran together.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var picture : texture_2d<f32>;
@group(0) @binding(2) var offsets : texture_2d<u32>;
@group(0) @binding(3) var smoothed : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u32(F.width) || id.y >= u32(F.height)) { return; }
    let p = vec2i(id.xy);
    let own = textureLoad(picture, p, 0);
    if (own.w == 0.0 || (F.flags & NO_FILTER) != 0u) { textureStore(smoothed, id.xy, own); return; }
    let last = vec2i(i32(F.width), i32(F.height)) - 1;
    var sum = vec3f(0.0);
    var weights = 0.0;
    var lean = vec2f(0.0);          // where the splats lie on the whole
    var spread = vec3f(0.0);        // xx, xy, yy
    var along_x = vec3f(0.0);
    var along_y = vec3f(0.0);
    var lowest = own.rgb;
    var highest = own.rgb;
    // Splats more than a pixel apart must reach further to meet. Otherwise each paints a flat patch, and the
    // picture changes when finer ones take over, though surface and colour are the same.
    let here = textureLoad(offsets, p, 0);
    let apart = f32(here.x >> 24u) / 16.0;
    let facing = unpack4x8snorm(here.y).xyz;
    let wide = select(1, 2, apart > 1.15);
    let reach = max(F.blend, 0.42 * min(apart, 2.2));
    for (var y = -wide; y <= wide; y++) {
        for (var x = -wide; x <= wide; x++) {
            let step = vec2i(x, y);
            let q = clamp(p + step, vec2i(0), last);
            let c = textureLoad(picture, q, 0);
            let there = textureLoad(offsets, q, 0);
            if (abs(c.w - own.w) > 0.04 * own.w) { continue; }
            let alike = clamp((dot(facing, unpack4x8snorm(there.y).xyz) - 0.35) * 3.0, 0.0, 1.0);
            if (alike <= 0.0) { continue; }
            let word = there.x;
            let off = (vec2f(f32(word & 4095u), f32((word >> 12u) & 4095u)) / 4095.0 - 0.5) * 16.0 + vec2f(step);
            let w = (exp(-0.5 * dot(off, off) / (reach * reach)) + 1e-4) * alike;
            sum += c.rgb * w;
            weights += w;
            lean += off * w;
            spread += vec3f(off.x * off.x, off.x * off.y, off.y * off.y) * w;
            along_x += c.rgb * (off.x * w);
            along_y += c.rgb * (off.y * w);
            lowest = min(lowest, c.rgb);
            highest = max(highest, c.rgb);
        }
    }
    let mean = sum / weights;
    let m = lean / weights;
    let v = spread / weights - vec3f(m.x * m.x, m.x * m.y, m.y * m.y) + vec3f(0.03, 0.0, 0.03);
    let cx = along_x / weights - mean * m.x;
    let cy = along_y / weights - mean * m.y;
    let d = 1.0 / (v.x * v.z - v.y * v.y);
    let plane = mean - (cx * v.z - cy * v.y) * d * m.x - (cy * v.x - cx * v.y) * d * m.y;
    textureStore(smoothed, id.xy, vec4f(clamp(plane, lowest, highest), own.w));
}
