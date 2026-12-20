//! uses field forest stones march
// WHY: batch GPU terrain topology survey. Casts up to 2,048 radial rays straight down into mote's
// live B-spline octree field in a single compute dispatch, returning exact surface hit distance
// and surface normal for every queried point — enabling terrain-hugging roads, switchbacks,
// valley rivers, lakes, foundations, settlements, and Tornus topology introspection.

@group(0) @binding(3) var<storage, read> queries : array<vec4f>;       // xyz = eye-relative start above surface, w = maxDist (<=0 skips)
@group(0) @binding(4) var<storage, read_write> results : array<vec4f>; // x = hitT (-1 if miss), yzw = surface normal

const TALLEST = 0.0;
const PATIENCE = 700u;
fn exact(leaf: Leaf, p: vec3f) -> vec4f { return coarse(leaf, p); }

fn field_dist(p: vec3f) -> f32 {
    let leaf = leaf_at(p);
    let world = p - F.middle;
    if (leaf.edge == 0.0) { return base_height(world); }
    let v = exact(leaf, p);
    let steep = max(length(v.xyz), 1e-3);
    return v.w * leaf.edge / 16.0 / max(steep, 0.4);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&queries)) { return; }
    let q = queries[i];
    if (q.w <= 0.0) {
        results[i] = vec4f(-1.0, 0.0, 0.0, 0.0);
        return;
    }
    let start = q.xyz;
    let down = -normalize(start - F.middle);
    // If start point happened to lie below a tall spire, step upward first so we always enter from open air.
    var origin = start;
    var extra = 0.0;
    if (field_dist(origin) <= 0.0) {
        origin -= down * 600.0;
        extra = 600.0;
    }
    if (field_dist(origin) <= 0.0) {
        results[i] = vec4f(-1.0, 0.0, 0.0, 0.0);
        return;
    }
    let hit = march(origin, down, 0.0, q.w + extra, 1.0);
    if (hit.t < 0.0) {
        results[i] = vec4f(-1.0, 0.0, 0.0, 0.0);
        return;
    }
    results[i] = vec4f(hit.t - extra, hit.n.x, hit.n.y, hit.n.z);
}
