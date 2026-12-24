// WHY: something solid underneath. Blocks of cells that lie wholly inside the ground are drawn as plain
// cubes, depth only. Splats can leave a gap; cubes cannot. Where the hull is nearer than the splat, there
// is a gap, and it is known for certain instead of guessed.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> blocks : array<u32>;

// Of the three faces that look at the eye only those that no other solid block hides: 18 corners for each cube. What an entry
// says: `hang`, show.wgsl.
@vertex
fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
    let entry = blocks[i];
    if (((entry >> (22u + v / 6u)) & 1u) == 0u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let page = pages[entry & 0x3fffffu];
    let cube = entry >> 25u;
    let unit = page.size * 0.25;
    var edge = unit;
    var b = vec3u(cube & 3u, (cube >> 2u) & 3u, cube >> 4u);
    if (cube >= 64u) { edge = 2.0 * unit; b = 2u * vec3u(cube & 1u, (cube >> 1u) & 1u, (cube >> 2u) & 1u); }
    if (cube == 72u) { edge = 4.0 * unit; }
    let low = from_eye(F, page.origin) + unit * vec3f(b);
    let axis = v / 6u;
    let q = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[v % 6u];
    var p = vec3f(0.0);
    p[axis] = select(0.0, 1.0, low[axis] + 0.5 * edge < 0.0);      // the face towards the eye
    // A hair wider than the cube: between two that only just meet, a few rays in a million went through.
    p[(axis + 1u) % 3u] = select(-0.002, 1.002, q.x > 0.5);
    p[(axis + 2u) % 3u] = select(-0.002, 1.002, q.y > 0.5);
    let rel = low + edge * p;
    let z = dot(rel, F.ahead);
    // Moved by the frame's shift as the splats are: in clip space that is the shift times the depth.
    return vec4f((dot(rel, F.right) * F.focal + F.shift.x * z) * 2.0 / F.width, (dot(rel, F.up) * F.focal - F.shift.y * z) * 2.0 / F.height, F.near, z);
}
