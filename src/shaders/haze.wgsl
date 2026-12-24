//! uses air sky light
// WHY: the air as seen from the eye, worked out anew in every frame. Between the eye and the ground it is kept as a small solid
// picture: 160 x 90 rays, 32 steps deep. Each step holds the light the air has added up to there, and what it has left of the
// light behind. And the open sky is kept as a table of directions, 128 x 256: a pixel of sky took 20 steps through the air of
// its own before, and neighbours all found the same.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var through : texture_2d<f32>;
@group(0) @binding(2) var many : texture_2d<f32>;
@group(0) @binding(3) var level_ : sampler;
@group(0) @binding(4) var added : texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var left : texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var skies : texture_storage_2d_array<rgba16float, write>;     // see `sky_place`

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(added);
    let ray = normalize(ray_of((vec2f(id.xy) + 0.5) / vec2f(size.xy) * vec2f(F.width, F.height)));
    let up = normalize(-F.middle);
    let mu = dot(ray, up);
    let sun_mu = dot(F.sun, up);
    let nu = dot(ray, F.sun);
    let air = in_air(F.high, mu);
    // Behind the edge of the world the ray goes on as if there were none: mountains may stand there.
    var r = NO_GLOW;
    var last = F.haze_near;
    for (var k = 0u; k < size.z; k++) {
        let s = f32(k + 1u) / f32(size.z);
        let next = mix(F.haze_near, F.haze_far, s * s);
        let a = max(last, air.x);
        let b = min(next, air.y);
        if (b > a) { r = air_along(F.high, mu, sun_mu, nu, a, b, 3u, r, 0); }
        textureStore(added, vec3u(id.xy, k), vec4f(light_of(r, nu), 1.0));
        textureStore(left, vec3u(id.xy, k), vec4f(r.left, 1.0));
        last = next;
    }
}

@compute @workgroup_size(8, 8)
fn sky_from_here(@builtin(global_invocation_id) id: vec3u) {
    let ends = sky_ends(F.high);
    let row = f32(id.y) - SKY_EDGE;
    let part = select(row / SKY_EDGE, row / (SKY.y - 1.0 - SKY_EDGE), row > 0.0);
    let above = ends.edge + part * abs(part) * select(ends.down, ends.up, row > 0.0);
    let mu = sin(above);
    let sun_mu = dot(F.sun, normalize(-F.middle));
    let nu = mu * sun_mu + cos(above) * sqrt(max(1.0 - sun_mu * sun_mu, 0.0)) * cos(f32(id.x) / (SKY.x - 1.0) * PI);
    let air = in_air(F.high, mu);
    var r = NO_GLOW;
    if (air.y > air.x) { r = air_along(F.high, mu, sun_mu, nu, air.x, air.y, 20u, r, select(0, 1, air.x == 0.0)); }
    textureStore(skies, id.xy, 0, vec4f(r.gas, r.left.r));
    textureStore(skies, id.xy, 1, vec4f(r.dust, r.left.g));
    textureStore(skies, id.xy, 2, vec4f(r.many, r.left.b));
}
