//! uses chart
// WHY: makes a finished sun chart ready to be looked up: as a depth picture, which the card can compare and blend
// four texels at a time, and as tiles that know their highest and lowest place. Most pixels learn from one look
// at a tile that nothing is in the way, or that everything is.

@group(0) @binding(0) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(1) var<storage, read> heights : array<u32>;
@group(0) @binding(2) var<storage, read_write> rough : array<u32>;          // highest and lowest of a tile alone
@group(0) @binding(3) var tiles : texture_storage_2d_array<rg32float, write>;
@group(0) @binding(4) var<storage, read> due : array<u32, 8>;               // which charts
@group(0) @binding(5) var depths : texture_depth_2d_array;                  // the finished pictures
@group(0) @binding(6) var plain : sampler;

const TILES = SUN_SIZE / TILE;

@vertex
fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) which: u32) -> Corner {
    return Corner(vec4f(f32((v << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(v & 2u) * 2.0, 0.0, 1.0), which);
}
struct Corner { @builtin(position) at : vec4f, @location(0) @interpolate(flat) which : u32 }
@fragment
fn depth(in: Corner) -> @builtin(frag_depth) f32 {
    let p = vec2u(in.at.xy);
    let room = charts[in.which].room;
    let at = first_of(room) + p.y * SUN_SIZE + p.x;
    let here = height_in(heights[at], room);
    // A pinhole: one texel far under all eight round it. Splats that the sun sees from the side leave them between each other, on the
    // charts of over a kilometre up to 600 on one, and each let a spot of sun into a hill's shadow. It is closed up to the lowest of
    // the eight. Most texels are done after a look at the one beside them.
    var lowest = height_in(heights[at - 1u], room);
    if (lowest <= here + PINHOLE) { return f32(here) / FULL_HEIGHT; }
    for (var k = 0u; k < 9u; k++) {
        if (k != 4u) { lowest = min(lowest, height_in(heights[at + (k / 3u) * SUN_SIZE + k % 3u - SUN_SIZE - 1u], room)); }
    }
    return f32(select(here, lowest, lowest > here + PINHOLE)) / FULL_HEIGHT;
}
const PINHOLE = 4u * 16777216u / SUN_SIZE;      // four texels, in the steps of a height

@compute @workgroup_size(8, 8)
fn each(@builtin(global_invocation_id) id: vec3u) {
    // From the picture, not from the heights: there the pinholes are still open, and a tile with one in it, or beside one, would
    // send every pixel in its shadow through all the compares.
    let layer = charts[due[id.z]].lies >> 8u;
    var high = vec4f(0.0);
    var low = vec4f(1.0);
    for (var y = 1u; y < TILE; y += 2u) {
        for (var x = 1u; x < TILE; x += 2u) {
            let four = textureGather(depths, plain, vec2f(id.xy * TILE + vec2u(x, y)) / f32(SUN_SIZE), layer);
            high = max(high, four);
            low = min(low, four);
        }
    }
    let most = max(max(high.x, high.y), max(high.z, high.w));
    let least = min(min(low.x, low.y), min(low.z, low.w));
    rough[(id.z * TILES + id.y) * TILES + id.x] = pack2x16unorm(vec2f(least, most));
}

@compute @workgroup_size(8, 8)
fn spread(@builtin(global_invocation_id) id: vec3u) {
    var high = 0u;
    var low = 0xffffu;
    for (var k = 0; k < 9; k++) {
        let q = vec2i(id.xy) + vec2i(k % 3, k / 3) - 1;
        if (any(q < vec2i(0)) || any(q >= vec2i(i32(TILES)))) { low = 0u; continue; }
        let w = rough[(id.z * TILES + u32(q.y)) * TILES + u32(q.x)];
        high = max(high, w >> 16u);
        low = min(low, w & 0xffffu);
    }
    textureStore(tiles, id.xy, charts[due[id.z]].lies >> 8u, vec4f(f32(high), f32(low), 0.0, 0.0) / 65535.0);
}
