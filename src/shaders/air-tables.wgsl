//! uses air sky
// WHY: the parts of the air's light that are the same every day, worked out once at the start (and when the haze is
// changed): how much sunlight gets through, light scattered more than once, and the light of the whole sky on the
// ground. After S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique" (2020).

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var through : texture_2d<f32>;
@group(0) @binding(2) var many : texture_2d<f32>;
@group(0) @binding(3) var level_ : sampler;
@group(0) @binding(4) var out : texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var outs : texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn pass_through(@builtin(global_invocation_id) id: vec3u) {
    let x = vec2f(id.xy) / vec2f(255.0, 63.0);
    let all_ = sqrt(AIR * (2.0 * SEA + AIR));
    let rho = x.y * all_;
    let high = rho * rho / (sqrt(rho * rho + SEA * SEA) + SEA);
    let least = AIR - high;
    let d = least + x.x * (rho + all_ - least);
    let mu = clamp(select((all_ * all_ - rho * rho - d * d) / (2.0 * (SEA + high) * d), 1.0, d < 1e-5), -1.0, 1.0);
    var lost = vec3f(0.0);
    var last = 0.0;
    for (var i = 0u; i < 60u; i++) {
        let s = f32(i + 1u) / 60.0;
        let next = d * s * s;
        lost += medium(height_after(high, mu, 0.5 * (last + next))).lost * (next - last);
        last = next;
    }
    textureStore(out, id.xy, vec4f(exp(-lost), 1.0));
}

fn over_sphere(i: u32, n: u32) -> vec3f {      // y is up
    let z = 1.0 - (2.0 * f32(i) + 1.0) / f32(n);
    let turn = f32(i) * 2.39996323;
    return vec3f(sqrt(1.0 - z * z) * cos(turn), z, sqrt(1.0 - z * z) * sin(turn));
}

@compute @workgroup_size(8, 8)
fn scatter_again(@builtin(global_invocation_id) id: vec3u) {
    let sun_mu = f32(id.x) / 31.0 * 2.0 - 1.0;
    let y = f32(id.y) / 31.0;
    let high = max(y * y * AIR, 0.001);
    let sun = vec3f(sqrt(max(0.0, 1.0 - sun_mu * sun_mu)), sun_mu, 0.0);
    var once = vec3f(0.0);
    var share = vec3f(0.0);
    for (var k = 0u; k < 64u; k++) {
        let d = over_sphere(k, 64u);
        let sea = to_sea(high, d.y);
        let end = select(in_air(high, d.y).y, sea, sea > 0.0);
        var left = vec3f(1.0);
        var last = 0.0;
        for (var i = 0u; i < 20u; i++) {
            let s = f32(i + 1u) / 20.0;
            let next = end * s * s;
            let t = 0.5 * (last + next);
            let h = height_after(high, d.y, t);
            let m = medium(h);
            let sun_here = ((SEA + high) * sun_mu + t * dot(d, sun)) / (SEA + h);
            let l = exp(-m.lost * (next - last));
            let part = left * (m.gas + m.dust) * (1.0 - l) / max(m.lost, vec3f(1e-7));
            once += part * sun_through(h, sun_here) / (4.0 * PI);
            share += part;
            left *= l;
            last = next;
        }
        if (sea > 0.0) {
            let sun_here = ((SEA + high) * sun_mu + sea * dot(d, sun)) / SEA;
            once += left * sun_through(0.0, sun_here) * max(sun_here, 0.0) * 0.25 / PI;
        }
    }
    once /= 64.0;
    share /= 64.0;
    textureStore(out, id.xy, vec4f(once / max(1.0 - share, vec3f(0.05)), 1.0));
}

// The sky over the ground, boiled down to three colours: what it is at the horizon, how it changes towards straight
// up, and how it changes towards the sun's side.
@compute @workgroup_size(8, 8)
fn whole_sky(@builtin(global_invocation_id) id: vec3u) {
    let sun_mu = f32(id.x) / 127.0 * 1.3 - 0.3;
    let y = f32(id.y) / 15.0;
    let high = max(y * y * AIR, 0.001);
    let sun = vec3f(sqrt(max(0.0, 1.0 - sun_mu * sun_mu)), sun_mu, 0.0);
    const N = 400u;
    var all_ = vec3f(0.0);
    var rising = vec3f(0.0);
    var sideways = vec3f(0.0);
    for (var k = 0u; k < N / 2u; k++) {
        let d = over_sphere(k, N);
        let end = in_air(high, d.y).y;
        let light = light_of(air_along(high, d.y, sun_mu, dot(d, sun), 0.0, end, 24u, NO_GLOW, 1), dot(d, sun));
        all_ += light;
        rising += light * (d.y - 0.5);
        sideways += light * d.x;
    }
    let part = 2.0 / f32(N);
    let up = rising * part * 12.0;
    textureStore(outs, id.xy, 0, vec4f(all_ * part - 0.5 * up, 1.0));
    textureStore(outs, id.xy, 1, vec4f(up, 1.0));
    textureStore(outs, id.xy, 2, vec4f(sideways * part * 3.0, 1.0));
}
