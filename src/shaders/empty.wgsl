// WHY: empties the picture store before the splats are drawn: zero is infinitely far away. The browser's own clear of a buffer
// takes twice as long: 0.09 ms against 0.04 at 1440 lines, 0.19 against 0.10 at 2160.

@group(0) @binding(0) var<storage, read_write> seen : array<vec4u>;       // two pixels each

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    seen[(group.y * 256u + group.x) * 64u + i] = vec4u(0u);
}
