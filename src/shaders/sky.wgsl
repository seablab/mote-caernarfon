// WHY: light in the air, looked up and added along a ray. Used for the sky, for the haze before far mountains, and for
// the tables. Whoever uses this file declares `through` (what is left of a ray from space), `many` (light scattered
// more than once) and `level_` (a linear sampler).

fn inset(x: vec2f, size: vec2f) -> vec2f { return (clamp(x, vec2f(0.0), vec2f(1.0)) * (size - 1.0) + 0.5) / size; }

// What is left of sunlight at a height, where the sun's cosine with straight up is `mu`. The world itself is in the
// way of a sun that has set, half of its disc at a time.
fn horizon(h: f32) -> f32 { return -sqrt(h * (2.0 * SEA + h)) / (SEA + h); }
fn risen(high: f32, mu: f32) -> f32 { return smoothstep(-0.00465, 0.00465, mu - horizon(max(high, 0.0))); }
fn sun_through(high: f32, mu: f32) -> vec3f {
    let h = max(high, 0.0);
    let level = horizon(h);
    let part = risen(h, mu);
    if (part <= 0.0) { return vec3f(0.0); }
    let left = textureSampleLevel(through, level_, inset(through_place(h, max(mu, level + 1e-4)), vec2f(256.0, 64.0)), 0.0).rgb;
    return left * part;
}
fn many_at(high: f32, mu: f32) -> vec3f {
    return textureSampleLevel(many, level_, inset(vec2f(mu * 0.5 + 0.5, sqrt(clamp(high / AIR, 0.0, 1.0))), vec2f(32.0)), 0.0).rgb;
}

// Sunlight that met gas and dust on its way, light that had been scattered before, and what is left of the light behind.
struct Glow { gas : vec3f, dust : vec3f, many : vec3f, left : vec3f }
// What an eye sees of it: gas and dust throw the sun's light on by the angle, which is the same all along a ray.
fn light_of(r: Glow, nu: f32) -> vec3f { return SUN_POWER * (r.gas * gas_phase(nu) + r.dust * dust_phase(nu) + r.many); }
// The air along a piece of a ray, added to what lies before it. `mu`, `sun_mu`: cosines of the ray and the sun with
// straight up where the ray begins; `nu`: of the two with each other. `close`: where the steps are short, since the air is
// thickest there: 1 at the eye, -1 at the far end, 0 nowhere.
fn air_along(high: f32, mu: f32, sun_mu: f32, nu: f32, from_: f32, to: f32, steps: u32, before: Glow, close: i32) -> Glow {
    var r = before;
    var last = from_;
    for (var i = 0u; i < steps; i++) {
        let s = f32(i + 1u) / f32(steps);
        let next = mix(from_, to, select(select(s, s * s, close > 0), 1.0 - (1.0 - s) * (1.0 - s), close < 0));
        let t = 0.5 * (last + next);
        let h = height_after(high, mu, t);
        let m = medium(h);
        let sun_here = ((SEA + high) * sun_mu + t * nu) / (SEA + h);
        let left = exp(-m.lost * (next - last));
        let part = r.left * (1.0 - left) / max(m.lost, vec3f(1e-7));
        let sun = part * sun_through(h, sun_here);
        r.gas += sun * m.gas;
        r.dust += sun * m.dust;
        r.many += part * many_at(h, sun_here) * (m.gas + m.dust);
        r.left *= left;
        last = next;
    }
    return r;
}
const NO_GLOW = Glow(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(1.0));

// The whole sky as it looks from the eye, for a table of directions (haze.wgsl) that every pixel of sky asks. Across it: the
// way round from the sun's side, half a turn, since the other half mirrors it. Down it: the height above the edge of the world,
// with the rows closest together there, where the air is seen on edge and changes most: first what lies below the edge, down to
// straight below, then what lies above it, up to where the air ends. How strongly the angle to the sun counts is left to the
// pixel: that is sharp round the sun.
const SKY = vec2f(128.0, 256.0);
const SKY_EDGE = 64.0;          // the row of the edge
struct SkyEnds { edge : f32, up : f32, down : f32 }     // angles: of the edge over level, and from it each way to the last row
fn sky_ends(high: f32) -> SkyEnds {
    let edge = asin(horizon(max(high, 0.0)));
    var top = 0.5 * PI;
    if (high > AIR) { top = -asin(sqrt((high - AIR) * (2.0 * SEA + AIR + high)) / (SEA + high)); }
    return SkyEnds(edge, top - edge, 0.5 * PI + edge);
}
fn sky_place(high: f32, mu: f32, sun_mu: f32, nu: f32) -> vec2f {
    let ends = sky_ends(high);
    let above = asin(clamp(mu, -1.0, 1.0)) - ends.edge;
    let row = SKY_EDGE + select(-SKY_EDGE * sqrt(clamp(-above / ends.down, 0.0, 1.0)),
        (SKY.y - 1.0 - SKY_EDGE) * sqrt(clamp(above / ends.up, 0.0, 1.0)), above > 0.0);
    let round_ = acos(clamp((nu - mu * sun_mu) / sqrt(max((1.0 - mu * mu) * (1.0 - sun_mu * sun_mu), 1e-12)), -1.0, 1.0));
    return (vec2f(round_ / PI * (SKY.x - 1.0), row) + 0.5) / SKY;
}
