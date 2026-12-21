//! uses field forest stones
// WHY: for `npm run check` only. A brick is only made where its parent expects a surface. If the parent is
// wrong, the top of a stone is missing for good, with ground right behind it, so it looks like no hole. Here
// every brick on screen that gave no splats is searched for a surface.

@group(0) @binding(0) var<storage, read> lists : array<List>;          // each with its job
@group(0) @binding(1) var<storage, read> pages : array<Page>;
@group(0) @binding(2) var<storage, read> fresh : array<u32>;       // halves, two to a word
@group(0) @binding(4) var<storage, read_write> tally : array<atomic<u32>, 4>;      // empty bricks, with a surface, deepest cut, lists overrun
@group(0) @binding(5) var<uniform> F : Frame;

var<workgroup> low : atomic<i32>;
var<workgroup> high : atomic<i32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let job = lists[group.x].job;
    if (l == 0u) { atomicStore(&low, 1 << 20u); atomicStore(&high, -(1 << 20u)); }
    workgroupBarrier();
    if (pages[job.node].count == 0u) {
        for (var i = l; i < 4913u; i += 256u) {
            let c = vec3u(i % 17u, (i / 17u) % 17u, i / 289u);
            var v = 0.0;
            for (var k = 0u; k < 27u; k++) {
                let o = vec3u(k % 3u, (k / 3u) % 3u, k / 9u);
                let w = select(vec3f(1.0), vec3f(4.0), o == vec3u(1u));
                let t = c + o;
                let at_ = group.x * STRIDE + t.x + SIDE * (t.y + SIDE * t.z);
                v += w.x * w.y * w.z * half_at(fresh[at_ >> 1u], at_);
            }
            v /= 216.0;
            for (var k = 0u; k < lists[group.x].near; k++) {
                let s = lists[group.x].stones[k];
                if (s.size <= job.level && s.size + SWALLOWED > job.level) { v = min(v, stone_at(s, vec3f(c)).w); }
            }
            atomicMin(&low, i32(v * 1000.0));
            atomicMax(&high, i32(v * 1000.0));
        }
    }
    workgroupBarrier();
    if (l == 0u) {
        if (lists[group.x].lost > 0u) { atomicAdd(&tally[3], 1u); }
        if (pages[job.node].count == 0u) {
            atomicAdd(&tally[0], 1u);
            if (atomicLoad(&low) < -50 && atomicLoad(&high) > 50) {       // more than a twentieth of a cell
                atomicAdd(&tally[1], 1u);
                atomicMax(&tally[2], u32(min(-atomicLoad(&low), atomicLoad(&high))));
            }
        }
    }
}

// For the checks of stones: every stone with a shape of its own in a brick on screen, wholly within that brick, and
// how far its surface stays from the ground and from every other stone. One that stays a cell away all round hangs
// in the air.
@group(0) @binding(6) var<storage, read_write> hung : array<atomic<u32>, 4>;      // stones, hanging, the widest gap (thousandths of a cell)
override LIFT : f32 = 0.0;      // 1: every stone lifted off the ground by its own size, to show the count can see one
fn ground_in(slot: u32, q: vec3f) -> f32 {
    let c = min(vec3u(clamp(q, vec3f(0.0), vec3f(16.0))), vec3u(15u));
    let t = clamp(q, vec3f(0.0), vec3f(16.0)) - vec3f(c);
    let x = spline(t.x); let y = spline(t.y); let z = spline(t.z);
    var r = 0.0;
    for (var k = 0u; k < 4u; k++) {
        for (var j = 0u; j < 4u; j++) {
            let o = slot * STRIDE + c.x + SIDE * (c.y + j + SIDE * (c.z + k));
            let word = o >> 1u;
            r += dot(four_at(fresh[word], fresh[word + 1u], fresh[word + 2u], o), x) * y[j] * z[k];
        }
    }
    return r;
}
@compute @workgroup_size(64)
fn hanging(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    let job = lists[group.x].job;
    let n = lists[group.x].near;
    for (var k = l; k < n; k += 64u) {
        var s = lists[group.x].stones[k];
        if (s.size > job.level || s.size + SWALLOWED <= job.level) { continue; }
        if (any(s.at - s.bound < vec3f(0.0)) || any(s.at + s.bound > vec3f(16.0))) { continue; }
        if (LIFT > 0.0) {
            let e = 0.25;
            let g = vec3f(ground_in(job.target_, s.at + vec3f(e, 0.0, 0.0)) - ground_in(job.target_, s.at - vec3f(e, 0.0, 0.0)),
                ground_in(job.target_, s.at + vec3f(0.0, e, 0.0)) - ground_in(job.target_, s.at - vec3f(0.0, e, 0.0)),
                ground_in(job.target_, s.at + vec3f(0.0, 0.0, e)) - ground_in(job.target_, s.at - vec3f(0.0, 0.0, e)));
            s.at += normalize(g + vec3f(0.0, 1e-6, 0.0)) * LIFT * 2.0 * s.bound;
            if (any(s.at - s.bound < vec3f(0.0)) || any(s.at + s.bound > vec3f(16.0))) { continue; }
        }
        var gap = 1e9;
        for (var d = 0u; d < 27u; d++) {
            if (d == 13u) { continue; }
            let dir = normalize(vec3f(vec3u(d % 3u, (d / 3u) % 3u, d / 9u)) - 1.0);
            var lo = 0.0;
            var hi = s.bound;
            for (var b = 0u; b < 12u; b++) {
                let m = 0.5 * (lo + hi);
                if (stone_at(s, s.at + dir * m).w < 0.0) { lo = m; } else { hi = m; }
            }
            let p = s.at + dir * hi;
            var rest = ground_in(job.target_, p);
            for (var j = 0u; j < n; j++) {
                let o = lists[group.x].stones[j];
                if (j != k && o.size <= job.level && o.size + SWALLOWED > job.level) { rest = min(rest, stone_at(o, p).w); }
            }
            gap = min(gap, rest);
        }
        atomicAdd(&hung[0], 1u);
        if (gap > 1.0) {
            atomicAdd(&hung[1], 1u);
            atomicMax(&hung[2], u32(min(gap, 1e6) * 1000.0));
        }
    }
}
