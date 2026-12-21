// WHY: something solid underneath. Blocks of cells that lie wholly inside the ground are drawn as plain
// cubes, depth only. Splats can leave a gap; cubes cannot. Where the hull is nearer than the splat, there
// is a gap, and it is known for certain instead of guessed.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> blocks : array<u32>;

// Only the three faces that look at the eye: 18 corners for each cube.
@vertex
fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
    let entry = blocks[i];
    let page = pages[entry & 0xffffffu];
    let b = (entry >> 24u) & 63u;
    let unit = page.size * 0.25;
    let edge = unit * f32(1u << (entry >> 30u));
    let low = from_eye(F, page.origin) + unit * vec3f(vec3u(b & 3u, (b >> 2u) & 3u, b >> 4u));
    let axis = v / 6u;
    let q = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[v % 6u];
    var p = vec3f(0.0);
    p[axis] = select(0.0, 1.0, low[axis] + 0.5 * edge < 0.0);      // the face towards the eye
    p[(axis + 1u) % 3u] = q.x;
    p[(axis + 2u) % 3u] = q.y;
    let rel = low + edge * p;
    let z = dot(rel, F.ahead);
    // Moved by the frame's shift as the splats are: in clip space that is the shift times the depth.
    return vec4f((dot(rel, F.right) * F.focal + F.shift.x * z) * 2.0 / F.width, (dot(rel, F.up) * F.focal - F.shift.y * z) * 2.0 / F.height, F.near, z);
}
