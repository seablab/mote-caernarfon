//! uses chart sun asked
// WHY: makes a finished chart from above ready to be looked up. First its middle is filled from the next smaller
// chart, halved, so each knows the mean height of the ground at its own size. Then the skyline around each of its
// texels is worked out: a few looks nearby, and the rest is taken over from the next larger chart, which has done
// the same. So every place knows what rises around it from a step away to the far mountains, for a few looks.
//
// A rock high over a place is too far from it to lie in the same chart. So each chart is also told by the next larger
// one where there is a roof.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(2) var<storage, read> heights : array<u32>;
@group(0) @binding(3) var<uniform> which : vec4u;                           // the level being made
@group(0) @binding(4) var finer : texture_2d<f32>;                          // the mean heights one level down
@group(0) @binding(5) var made : texture_storage_2d<rgba16float, write>;      // the height as the way from the middle: 16 bits are finest there
@group(0) @binding(6) var own : texture_2d<f32>;                            // the same, when it is done
@group(0) @binding(7) var coarser : texture_2d_array<f32>;                  // two layers: the skyline one level up
@group(0) @binding(8) var above_ : texture_2d<f32>;                         // the mean heights one level up
@group(0) @binding(9) var out : texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(10) var level_ : sampler;
@group(0) @binding(11) var depths : texture_depth_2d_array;
@group(0) @binding(12) var tiles : texture_2d_array<f32>;
@group(0) @binding(13) var nearer : sampler_comparison;
@group(0) @binding(14) var<uniform> before : array<Chart, ON_HAND>;    // as they stood before this frame drew any
@group(0) @binding(15) var sun_rows : texture_2d<u32>;          // SunRow of each chart of the sun, then of those before them

// The same place on another chart, its height as well.
fn across(from_: Chart, to: Chart, p: vec3f) -> vec3f {
    let q = (p - 0.5) * 2.0 * from_.half_;
    return on_chart(to, from_.right * q.x + from_.up * q.y + from_.towards * q.z - from_.offset);
}
fn inside(p: vec3f) -> bool { return all(p.xy > vec2f(0.002)) && all(p.xy < vec2f(0.998)); }
// How far from its middle, in halves, a chart surely drew everything there is: a brick goes in only if all of it lies
// within one half (chart-cut.wgsl), so near that edge a large one may be left to the next chart.
const SEEN = 0.75;

@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) l: u32) {
    let c = charts[SUN_CHARTS + which.x % TOP_CHARTS];
    let h = height_in(heights[first_of(c.room) + id.y * TOP_SIZE + id.x], c.room);
    let uv = (vec2f(id.xy) + 0.5) / f32(TOP_SIZE);
    var r = vec4f(0.0);
    if (which.x > F.charts_from) {
        let f = charts[SUN_CHARTS + (which.x - 1u) % TOP_CHARTS];
        if (f.half_ > 0.0 && level_of(f) == which.x - 1u) {
            let q = across(c, f, vec3f(uv, 0.5));
            if (inside(q)) {
                let ft = q.xy * f32(TOP_SIZE) - 0.5;
                let base = vec2i(floor(ft));
                let frac_ = ft - vec2f(base);
                let last_ = vec2i(i32(TOP_SIZE) - 1);
                var highest = -1e9;
                for (var k = 0; k < 4; k++) {
                    let s = textureLoad(finer, clamp(base + vec2i(k & 1, k >> 1), vec2i(0), last_), 0);
                    if (s.y > 0.5) { highest = max(highest, s.x / s.y); }
                }
                if (highest > -1e8) {
                    var sum_z = 0.0;
                    var sum_g = 0.0;
                    var w_all = 0.0;
                    for (var k = 0; k < 4; k++) {
                        let c2 = vec2i(k & 1, k >> 1);
                        let s = textureLoad(finer, clamp(base + c2, vec2i(0), last_), 0);
                        let bw = select(1.0 - frac_.x, frac_.x, c2.x == 1) * select(1.0 - frac_.y, frac_.y, c2.y == 1);
                        // Across a cliff or an overhang's rim, keep the upper surface rather than hanging a false sunlit
                        // shelf halfway down the wall in mid-air.
                        if (s.y > 0.5 && s.x / s.y >= highest - 6.0 / f32(TOP_SIZE)) {
                            sum_z += bw * (s.x / s.y);
                            sum_g += bw * (s.z / s.y);
                            w_all += bw;
                        }
                    }
                    if (w_all > 0.25) {
                        let z = (sum_z / w_all + 0.5 - q.z) * f.half_ / c.half_;
                        r = vec4f(z, 1.0, sum_g / w_all, 0.0);
                    }
                }
            }
        }
    }
    // What this chart saw itself may stand over what the finer one saw: then its own light belongs to that top, not to
    // the ground below it.
    let z = f32(h) / FULL_HEIGHT;
    let topmost = h != 0u && (r.y == 0.0 || z - 0.5 > r.x + 6.0 / f32(TOP_SIZE));
    var n = vec3f(0.0);
    var lit_at = vec3f(0.0);
    var glow = 0.0;
    if (topmost) {
        // How much sun falls here, for the light the ground throws back. The way it faces is read from its neighbours.
        let a = around(c.room, vec2i(id.xy), vec2i(1, 0), h) / FULL_HEIGHT * f32(TOP_SIZE);
        let b = around(c.room, vec2i(id.xy), vec2i(0, 1), h) / FULL_HEIGHT * f32(TOP_SIZE);
        n = normalize(c.towards - c.right * a - c.up * b);
        let q = (vec3f(uv, z) - 0.5) * 2.0 * c.half_;
        lit_at = c.right * q.x + c.up * q.y + c.towards * q.z - c.offset + n * c.texel;
        glow = max(dot(n, F.sun), 0.0);
        if (glow > 0.0) { into_the_box(lit_at); }
    }
    workgroupBarrier();
    ask_for_all(l);
    workgroupBarrier();
    if (topmost) {
        if (glow > 0.0) { glow *= sun_free_of(lit_at, n, c.texel, 3u, atomicLoad(&asked_of)); }
        r = vec4f(z - 0.5, 1.0, glow, 0.0);
    }
    r.w = NO_ROOF;
    // Of the next coarser this is what it held before this frame: it is filled after this one. A high arch may leave an
    // intermediate chart with no ground at all, so the roof is passed down whether this chart has ground of its own or not,
    // without blending `NO_ROOF` into a real roof height or spreading a fake roof beyond its rim.
    //
    // Only what this chart cannot have seen for itself comes down: what stands outside the ball of bricks it draws
    // (`holds` in chart-cut.wgsl), or over ground it has none of. Inside, the larger chart's top is this one's own, halved,
    // and it keeps a boulder's top across every texel the boulder touches. Passed back down as a roof, it roofed the open
    // ground beside every boulder in the larger chart's squares, the next chart down took those squares on again, and
    // the boulder's shade had a band of other sky light that ended in steps.
    let g = before[SUN_CHARTS + (which.x + 1u) % TOP_CHARTS];
    if (g.half_ > 0.0 && level_of(g) == which.x + 1u) {
        let base_z = select(0.5, r.x + 0.5, r.y > 0.0);
        let q = across(c, g, vec3f(uv, base_z));
        if (inside(q)) {
            let gt = q.xy * f32(TOP_SIZE) - 0.5;
            let base = vec2i(floor(gt));
            let frac_ = gt - vec2f(base);
            let last_ = vec2i(i32(TOP_SIZE) - 1);
            var sum_h = 0.0;
            var w_h = 0.0;
            for (var k = 0; k < 4; k++) {
                let c2 = vec2i(k & 1, k >> 1);
                let s = textureLoad(above_, clamp(base + c2, vec2i(0), last_), 0);
                let bw = select(1.0 - frac_.x, frac_.x, c2.x == 1) * select(1.0 - frac_.y, frac_.y, c2.y == 1);
                let has_roof = s.w > NO_ROOF + 0.05;
                let has_top = s.y > 0.5 && (r.y == 0.0 || s.x / s.y + 0.5 > q.z + 3.0 / f32(TOP_SIZE));
                if (has_roof || has_top) {
                    let th = select(s.w, select(s.x / s.y, max(s.x / s.y, s.w), has_roof), has_top);
                    let here = vec3f(uv, base_z + (th + 0.5 - q.z) * (g.half_ / c.half_));
                    let seen = r.y > 0.0 && length(here - 0.5) * 2.0 < SEEN;
                    if (r.y == 0.0 || (th + 0.5 > q.z + 3.0 / f32(TOP_SIZE) && !seen)) {
                        sum_h += bw * th;
                        w_h += bw;
                    }
                }
            }
            if (w_h >= 0.5) {
                r.w = clamp(base_z - 0.5 + (sum_h / w_h + 0.5 - q.z) * (g.half_ / c.half_), NO_ROOF, 32.0);
            }
        }
    }
    textureStore(made, id.xy, r);
}
// Half the difference between the two neighbours along an axis, as far as there are any.
fn around(room: u32, p: vec2i, step: vec2i, own_: u32) -> f32 {
    let last = vec2i(i32(TOP_SIZE) - 1);
    let a = clamp(p - step, vec2i(0), last);
    let b = clamp(p + step, vec2i(0), last);
    let ha = height_in(heights[first_of(room) + u32(a.y) * TOP_SIZE + u32(a.x)], room);
    let hb = height_in(heights[first_of(room) + u32(b.y) * TOP_SIZE + u32(b.x)], room);
    return 0.5 * (f32(select(hb, own_, hb == 0u)) - f32(select(ha, own_, ha == 0u)));
}

@compute @workgroup_size(8, 8)
fn skyline(@builtin(global_invocation_id) id: vec3u) {
    let c = charts[SUN_CHARTS + which.x % TOP_CHARTS];
    let up_level = which.x + 1u;
    let g = charts[SUN_CHARTS + up_level % TOP_CHARTS];
    let uv = (vec2f(id.xy) + 0.5) / f32(TOP_SIZE);
    let here = textureLoad(own, id.xy, 0);
    var rise : array<f32, 8>;           // tangents
    if (here.y > 0.0) {
        let z = here.x / here.y + 0.5;
        if (g.half_ > 0.0 && level_of(g) == up_level && up_level < F.charts_from + TOP_CHARTS) {
            let q = across(c, g, vec3f(uv, z));
            if (inside(q)) {
                let a = textureSampleLevel(coarser, level_, q.xy, 0, 0.0);
                let b = textureSampleLevel(coarser, level_, q.xy, 1, 0.0);
                let there = textureSampleLevel(above_, level_, q.xy, 0.0);
                // That was seen from the height kept there. From higher up less is in the way; where the coarser
                // chart kept a boulder's top or a mote overhead instead, `there` stands above `q.z` and must not
                // raise every horizon into a wall.
                let lift = select(0.0, max(0.0, q.z - 0.5 - there.x / max(there.y, 0.01)) * f32(TOP_SIZE) / 4.0, there.y > 0.5);
                for (var i = 0u; i < 8u; i++) {
                    let s = select(b[i >> 1u], a[i >> 1u], (i & 1u) == 0u);
                    if (s > 0.0) { rise[i] = max(0.0, tan(min(s, 0.99) * 0.25 * TAU) - lift); }
                }
            }
        }
        for (var i = 0u; i < 8u; i++) {
            let way = way_of(i);
            for (var j = 0u; j < 3u; j++) {
                let far = array<f32, 3>(1.5, 2.3, 3.4)[j];
                let s = textureSampleLevel(own, level_, uv + way * (far / f32(TOP_SIZE)), 0.0);
                if (s.y > 0.5) { rise[i] = max(rise[i], (s.x / s.y + 0.5 - z) * f32(TOP_SIZE) / far); }
            }
        }
    }
    var a = vec4f(0.0);
    var b = vec4f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let s = atan(rise[i]) * 4.0 / TAU;
        if ((i & 1u) == 0u) { a[i >> 1u] = s; } else { b[i >> 1u] = s; }
    }
    textureStore(out, id.xy, 0, a);
    textureStore(out, id.xy, 1, b);
}
