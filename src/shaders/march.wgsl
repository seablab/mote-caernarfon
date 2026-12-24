// WHY: finds where a ray meets the ground. Used for a walker's feet, and by the checks. The finest bricks keep
// no field, so here is only their parent's, or the finest one kept round there; whoever uses this file says in `exact` what to make of it, in `TALLEST` how many cells it may stand out, and in
// `PATIENCE` how many steps a ray may take.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
@group(0) @binding(2) var<storage, read> field : array<u32>;      // halves, two to a word

struct Leaf { source : u32, of_ : u32, level : u32, slide : f32, at : vec3i, low : vec3f, edge : f32, node : u32 }

// All places here are metres as seen from the eye, or they would be good to half a metre only.
//
// The brick that is drawn at p: the same choice the splats follow. An edge of 0 means outside the world.
fn leaf_at(p: vec3f) -> Leaf {
    var edge = ROOT_CELL * 16.0;
    let world = p - F.middle;
    let r = vec3i(floor(world / edge)) - ROOT_LOW;
    if (any(r < vec3i(0)) || any(r >= ROOTS)) { return Leaf(NONE, 0u, 0u, 1.0, r, p, 0.0, NONE); }
    var node = u32(r.x + ROOTS.x * (r.y + ROOTS.y * r.z));
    var at = r + ROOT_LOW;
    var source = NONE;
    var of_ = 0u;
    for (var level = 0u; level < DEEPEST; level++) {
        let n = nodes[node];
        if ((n.state & OPEN) == 0u) { break; }
        edge *= 0.5;
        at *= 2;
        let o = vec3i(select(vec3f(0.0), vec3f(1.0), p >= from_eye(F, corner_of(at + 1, level + 1u))));
        at += o;
        if (n.field != NONE) { source = n.field; of_ = level; }
        node = n.kids * 8u + u32(o.x | (o.y << 1u) | (o.z << 2u));
    }
    let level = nodes[node].level;
    return Leaf(source, of_, level, nodes[node].slide, at, from_eye(F, corner_of(at, level)), edge, node);
}

// Is p still in this leaf? Then the way down from the root need not be gone again: it is some twenty records, one read after the
// other, and a ray takes most of its steps, and all of the last ones, inside one brick.
fn holds(leaf: Leaf, p: vec3f) -> bool {
    let q = p - leaf.low;
    return all(q >= vec3f(0.0)) && all(q < vec3f(leaf.edge));
}

// The field at p of the brick `of_` levels down, the leaf's parent or one further up, as slope and value in cells of the leaf.
fn coarse(leaf: Leaf, p: vec3f) -> vec4f {
    let h = leaf.edge / 16.0;
    if (leaf.source == NONE) {
        let world = p - F.middle;
        return vec4f(normalize(world), base_height(world) / h);
    }
    let up = leaf.level - leaf.of_;
    let times = f32(1u << up);
    let part = vec3f(leaf.at & vec3i((1 << up) - 1)) * 16.0 / times;
    let q = clamp(part + (p - leaf.low) / (times * h), vec3f(0.0), vec3f(16.0));
    let c = min(vec3u(q), vec3u(15u));
    let t = q - vec3f(c);
    let x = spline(t.x); let y = spline(t.y); let z = spline(t.z);
    let dx = spline_slope(t.x); let dy = spline_slope(t.y); let dz = spline_slope(t.z);
    let base = leaf.source * STRIDE;
    var r = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        for (var j = 0u; j < 4u; j++) {
            let o = base + c.x + SIDE * (c.y + j + SIDE * (c.z + k));
            let word = o >> 1u;
            let row = four_at(field[word], field[word + 1u], field[word + 2u], o);
            let s = dot(row, x);
            r += vec4f(dot(row, dx) * y[j] * z[k], s * dy[j] * z[k], s * y[j] * dz[k], s * y[j] * z[k]);
        }
    }
    return vec4f(r.xyz, r.w * times);     // the slope is the same in either unit
}

struct Hit { t : f32, n : vec3f, cell : f32, slide : f32 }
const SKY = Hit(-1.0, vec3f(0.0), 0.0, 1.0);

// `side` is 1 to march through air to the ground, and -1 to march through the ground to the air.
fn march(from_: vec3f, ray: vec3f, first: f32, last: f32, side: f32) -> Hit {
    let speed = length(ray);
    let inverse = 1.0 / select(ray, vec3f(1e-9), abs(ray) < vec3f(1e-9));
    // Nothing is solid outside the world's cube: start where the ray enters it.
    let a = (vec3f(ROOT_LOW) * ROOT_CELL * 16.0 + F.middle - from_) * inverse;
    let b = (vec3f(ROOT_LOW + ROOTS) * ROOT_CELL * 16.0 + F.middle - from_) * inverse;
    let enter = max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z));
    let leave = min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z));
    if (enter > leave) { return SKY; }
    var t = max(first, enter + 1e-3);
    let end = min(last, leave);
    var old = t;
    var leaf = Leaf(NONE, 0u, 0u, 1.0, vec3i(0), vec3f(0.0), 0.0, NONE);
    for (var step = 0u; step < PATIENCE && t < end; step++) {
        let p = from_ + ray * t;
        if (!holds(leaf, p)) { leaf = leaf_at(p); }
        if (leaf.edge == 0.0) { break; }
        let h = leaf.edge / 16.0;
        // Far from the surface the parent's field is enough: no detail reaches in, no stone stands out so far.
        let rough = coarse(leaf, p).w;
        var d = select(-rough - DETAIL_REACH, rough - TALLEST, side > 0.0);
        if (rough < TALLEST + 0.5 && rough > -DETAIL_REACH - 0.5) { d = exact(leaf, p).w * side; }
        if (d <= 0.0) {
            var lo = old; var hi = t;
            for (var k = 0u; k < 9u; k++) {
                let mid = 0.5 * (lo + hi);
                let m = from_ + ray * mid;
                if (!holds(leaf, m)) { leaf = leaf_at(m); }
                if (exact(leaf, m).w * side <= 0.0) { hi = mid; } else { lo = mid; }
            }
            let m = from_ + ray * hi;
            if (!holds(leaf, m)) { leaf = leaf_at(m); }
            return Hit(hi, normalize(exact(leaf, m).xyz + vec3f(0.0, 1e-5, 0.0)), leaf.edge / 16.0, leaf.slide);
        }
        old = t;
        // Never further than the brick's far side plus a little, where the ground may be finer.
        let x = (leaf.low - from_) * inverse;
        let y = (leaf.low + leaf.edge - from_) * inverse;
        let out = min(min(max(x.x, y.x), max(x.y, y.y)), max(x.z, y.z));
        let stride = max(d * 0.42, 0.05) * h / speed;
        t = min(t + stride, max(out, t) + 0.02 * h / speed);
    }
    return SKY;
}

