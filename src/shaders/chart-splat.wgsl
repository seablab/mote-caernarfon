//! uses field forest chart
// WHY: draws splats onto the charts. Like splat.wgsl, but nothing gets smaller with distance, and only the height
// is kept: the highest wins.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> nodes : array<Node>;
@group(0) @binding(3) var<storage, read> batches : array<vec2u>;
@group(0) @binding(4) var<storage, read> work : ChartWork;
@group(0) @binding(5) var<storage, read> place : array<u32>;          // and the parent's look, from elder_from(F)
@group(0) @binding(6) var<storage, read> look : array<vec2u>;
@group(0) @binding(7) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(8) var<storage, read_write> heights : array<atomic<u32>>;
struct ChartWork { x : u32, y : u32, z : u32, batches : u32 }

const WIDEST = 48.0;        // texels: ground still coarser than this gets its shadow when it is finer

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let batch = group.y * 256u + group.x;
    if (batch >= min(work.batches, arrayLength(&batches))) { return; }
    let entry = batches[batch];
    if (i > (entry.y >> 24u)) { return; }
    let index = entry.x & 0x3ffffffu;
    let which = entry.x >> 26u;
    let chart = charts[which];
    let size = select(TOP_SIZE, SUN_SIZE, which < SUN_CHARTS);
    let page = pages[index];
    let id = (entry.y & 0xffffffu) * CHUNK + i;
    let word = place[id];
    let words = look[id];
    var normal = unpack_normal(words.x);
    let slide = nodes[index].slide;
    var rel = from_eye(F, page.origin) + page.size * unpack_place(word);
    if (slide < 1.0) {
        let way = elder_normal(place[elder_from(F) + id], normal);
        rel += way * (unpack_slide(word) * page.spacing * (1.0 - slide));
        normal = normalize(mix(way, normal, slide));
    }
    let is_sun = which < SUN_CHARTS;
    let near_sun = select(0.0, 1.0 - smoothstep(512.0, 1024.0, chart.half_), is_sun);
    let facing = dot(normal, chart.towards);
    if (facing < mix(0.02, -0.06, near_sun)) { return; }
    let f_pos = max(facing, 0.025);
    let p = on_chart(chart, rel);
    let at = p.xy * f32(size);
    let thinned = near_sun * smoothstep(1.0, 0.45, page.spacing / chart.texel);
    let r0 = min(F.radius * max(page.spacing, chart.texel) / chart.texel, WIDEST);
    let r = min(max(r0, F.radius * max(page.spacing, chart.texel * mix(1.0, 1.25, thinned)) / chart.texel), WIDEST);
    // Along the plane of the disc: how much higher for a step to the right, and up. On a steep stone or thinned cliff
    // bed a disc projects narrower than a texel and slips between texel centres, leaving pinholes that leak sun specks
    // inside a shadow. Reaching inward by a texel closes them, on charts of less than a kilometre: ridges would grow wider.
    let n_xy = vec2f(dot(normal, chart.right), dot(normal, chart.up));
    let lean = -n_xy / f_pos;
    let lim = r0 * sqrt(max(0.0, 1.0 - f_pos * f_pos));
    let min_minor = mix(0.92, 1.18, thinned) * near_sun;
    let inward = select(1.0, f_pos / max(f_pos, min(min_minor / max(r, 1.0), 1.0)), is_sun);
    // The texels it can reach: a disc that leans covers a thin ellipse, not the square round it.
    let l = lean * inward;
    let reach = r * sqrt(max(vec2f(0.0), 1.0 - l * l / (1.0 + dot(l, l)))) * 1.001 + 0.002;
    let lo = max(vec2i(ceil(at - reach - 0.5)), vec2i(0));
    let hi = min(vec2i(floor(at + reach - 0.5)), vec2i(i32(size) - 1));
    let wide = max(hi - lo + 1, vec2i(0));
    let start = first_of(chart.room);
    var next = lo;
    // One loop, not two: a batch of threads then waits for the one with most texels, not for the most rows and the widest row.
    for (var left = wide.x * wide.y; left > 0; left--) {
        let texel = next;
        next.x++;
        if (next.x > hi.x) { next = vec2i(lo.x, next.y + 1); }
        let off = vec2f(texel) + 0.5 - at;
        let o2 = dot(off, off);
        let rise = dot(off, lean);
        let slope = select(rise, rise * inward, rise > 0.0);
        if (o2 + slope * slope > r * r) { continue; }
        let dz = clamp(rise, -lim, min(lim, sqrt(max(0.0, r0 * r0 - min(o2, r0 * r0)))));
        atomicMax(&heights[start + u32(texel.y) * size + u32(texel.x)], pack_height(p.z + dz / f32(size), chart.room));
    }
}
