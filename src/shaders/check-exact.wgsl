//! uses field forest stones skin light march
// WHY: for `npm run check` only, never for the screen: a picture of the ground worked out another way, one
// ray a pixel, so the checks can tell whether the splats leave holes or put anything in the wrong place.

@group(0) @binding(3) var picture : texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> slots : array<u32>;
@group(0) @binding(5) var<storage, read> fresh : array<u32>;        // fields of the bricks on screen, halves two to a word
@group(0) @binding(6) var<storage, read> lists : array<List>;
@group(0) @binding(7) var<uniform> top : vec4u;     // first row of this strip of the picture

const TALLEST = HIGHEST;
const PATIENCE = 6000u;         // a ray that passes low over kilometres of ground needs thousands
fn stones_on(list: u32, ground: vec4f, p: vec3f, level: u32) -> vec4f {
    var r = ground;
    for (var k = 0u; k < lists[list].near; k++) {
        let s = lists[list].stones[k];
        if (s.size > level || s.size + SWALLOWED <= level) { continue; }
        let d = stone_at(s, p);
        if (d.w < r.w) { r = d; }
    }
    return r;
}

fn own_field(slot: u32, q: vec3f) -> vec4f {
    let c = min(vec3u(q), vec3u(15u));
    let t = q - vec3f(c);
    let x = spline(t.x); let y = spline(t.y); let z = spline(t.z);
    let dx = spline_slope(t.x); let dy = spline_slope(t.y); let dz = spline_slope(t.z);
    var r = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        for (var j = 0u; j < 4u; j++) {
            let o = slot * STRIDE + c.x + SIDE * (c.y + j + SIDE * (c.z + k));
            let word = o >> 1u;
            let row = four_at(fresh[word], fresh[word + 1u], fresh[word + 2u], o);
            let s = dot(row, x);
            r += vec4f(dot(row, dx) * y[j] * z[k], s * dy[j] * z[k], s * y[j] * dz[k], s * y[j] * z[k]);
        }
    }
    return r;
}

// Half way through a slide the surface is half way between the parent's and the brick's own.
fn exact(leaf: Leaf, p: vec3f) -> vec4f {
    let old = coarse(leaf, p);
    let slot = slots[leaf.node];
    if (slot == 0u) { return old; }
    let q = clamp((p - leaf.low) / (leaf.edge / 16.0), vec3f(0.0), vec3f(16.0));
    let own = stones_on(slot - 1u, own_field(slot - 1u, q), q, leaf.level);
    if (leaf.slide >= 1.0 || leaf.level == 0u) { return own; }
    return mix(stones_on(slot - 1u, old, q, leaf.level - 1u), own, leaf.slide);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) place: vec3u) {
    let id = place + vec3u(0u, top.x, 0u);
    if (id.x >= u32(F.width) || id.y >= u32(F.height)) { return; }
    let ray = ray_of(vec2f(id.xy) + 0.5);
    let hit = march(vec3f(0.0), ray, F.near, 1e8, 1.0);
    var light = vec4f(sky(normalize(ray)), 0.0);
    if (hit.t > 0.0) {
        let p = ray * hit.t;
        let leaf = leaf_at(p);
        let slot = slots[leaf.node];
        var colour = vec3f(0.5);
        var rough = 0.93;
        if (slot > 0u) {
            let h = leaf.edge / 16.0;
            let q = (p - leaf.low) / h;
            let spot = Spot(corner_of(leaf.at, leaf.level), q * h);
            let place = place_at(spot, h, altitude(spot) - exact(leaf, p).w * h);
            let bare = bare_of(place, spot, land_at(spot), leaf.level);
            let count = vec2u(lists[slot - 1u].near, lists[slot - 1u].far);
            let all = select((vec2u(1u) << (count & vec2u(31u))) - 1u, vec2u(0xffffffffu), count > vec2u(31u));
            let s = skin(slot - 1u, all, lie_of(place, 0u, bare.x, hit.n, leaf.level), q, hit.n, leaf.level, stone_on(slot - 1u, q, leaf.level));
            colour = s.colour;
            rough = s.rough;
            if (hit.slide < 1.0 && leaf.level > 0u) {
                colour = mix(skin(slot - 1u, all, lie_of(place, 1u, bare.y, hit.n, leaf.level - 1u), q, hit.n, leaf.level - 1u, stone_on(slot - 1u, q, leaf.level - 1u)).colour, colour, hit.slide);
            }
        }
        light = vec4f(lit(colour, hit.n, rough, normalize(ray), normalize(p - F.middle)), F.deep / hit.t);
    }
    textureStore(picture, id.xy, light);
}

// For the checks of flight: how far each point lies from the ground as it is drawn, in metres, below zero inside it.
// In: a place as seen from the eye. Out: that distance, 1 if the brick there was made again (or the answer is only
// the parent's), and the brick's level.
@group(0) @binding(8) var<storage, read_write> places : array<vec4f>;
@compute @workgroup_size(64)
fn points(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&places)) { return; }
    let p = places[id.x].xyz;
    let leaf = leaf_at(p);
    if (leaf.edge == 0.0) { places[id.x] = vec4f(1e9, 0.0, 0.0, 0.0); return; }
    let v = exact(leaf, p);
    let known = select(0.0, 1.0, slots[leaf.node] > 0u);
    places[id.x] = vec4f(v.w * leaf.edge / 16.0 / max(length(v.xyz), 1e-3), known, f32(leaf.level), 0.0);
}

// The stone this point of the surface belongs to.
fn stone_on(list: u32, q: vec3f, level: u32) -> i32 {
    for (var k = 0u; k < lists[list].near; k++) {
        let s = lists[list].stones[k];
        if (s.size <= level && s.size + SWALLOWED > level && stone_at(s, q).w < 0.06) { return i32(k); }
    }
    return -1;
}
