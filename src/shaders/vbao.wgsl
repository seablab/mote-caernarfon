// WHY: shades contact shadows, bounced colour, and a soft two-part glow around bright highlights in screen space
// after opaque structures, roads, flora, and water have been drawn, using a 32-sector visibility bitmask per slice
// and zero storage buffers.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var scene_in : texture_2d<f32>;
@group(0) @binding(2) var props_depth : texture_depth_2d;
@group(0) @binding(3) var scene_sampler : sampler;
@group(0) @binding(4) var scene_out : texture_storage_2d<rgba16float, write>;

const VBAO_PI = 3.14159265;

fn read_cz(q: vec2i, sc_near: f32) -> f32 {
    if (sc_near <= 0.0) { return -1.0; }
    let d32 = textureLoad(props_depth, q, 0);
    if (d32 > 0.0) {
        let p_cz = F.near / d32;
        let p_near = min((1.0 / p_cz) * F.deep, 60000.0);
        if (sc_near <= p_near * 1.015) {
            return p_cz;
        }
    }
    return F.deep / sc_near;
}

fn view_pos(q: vec2i, cz: f32, axis: vec2f) -> vec3f {
    let at = vec2f(q) + 0.5;
    let cx = (at.x - axis.x) * cz / F.focal;
    let cy = (axis.y - at.y) * cz / F.focal;
    return vec3f(cx, cy, -cz);
}

fn sector_bits(lo_rad: f32, hi_rad: f32) -> u32 {
    let b0 = u32(clamp(floor(lo_rad * (32.0 / VBAO_PI)), 0.0, 32.0));
    let b1 = u32(clamp(ceil(hi_rad * (32.0 / VBAO_PI)), 0.0, 32.0));
    if (b1 <= b0) { return 0u; }
    let span = b1 - b0;
    if (span >= 32u) { return 0xffffffffu; }
    return ((1u << span) - 1u) << b0;
}

fn tangent_angle(d: vec3f, t_surf: vec3f, n_slice: vec3f) -> f32 {
    let x = dot(d, t_surf);
    let y = dot(d, n_slice) - 0.032 * abs(x);
    if (y <= 0.0) {
        return select(VBAO_PI, 0.0, x >= 0.0);
    }
    return clamp(atan2(y, x), 0.0, VBAO_PI);
}

fn bloom_extract(rgb: vec3f, exp_scale: f32) -> vec3f {
    let c = max(rgb, vec3f(0.0)) * exp_scale;
    let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let threshold = 1.18;
    let knee = 0.52;
    let soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    let soft_w = (soft * soft) / (4.0 * knee + 1e-4);
    let contrib = max(lum - threshold, soft_w) / max(lum, 1e-4);
    return min(c * contrib, vec3f(7.5)) / max(exp_scale, 1e-4);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let w_u = u32(F.width);
    let h_u = u32(F.height);
    if (id.x >= w_u || id.y >= h_u) { return; }

    let p = vec2i(id.xy);
    let last = vec2i(i32(w_u) - 1, i32(h_u) - 1);
    let inv_size = 1.0 / vec2f(F.width, F.height);
    let uv = (vec2f(p) + 0.5) * inv_size;
    let own = textureLoad(scene_in, p, 0);
    var rgb = own.rgb;

    let axis = axis_of(F);
    let d32_own = textureLoad(props_depth, p, 0);
    let cz = read_cz(p, own.a);

    // 1. Visibility Bitmask Ambient Occlusion and single-bounce colour bleed on nearby geometry
    if (F.ao > 0.001 && cz > F.near && cz < 340.0) {
        let p_near = select(0.0, min((1.0 / max(F.near / max(d32_own, 1e-7), 1e-4)) * F.deep, 60000.0), d32_own > 0.0);
        let is_prop = d32_own > 0.0 && own.a <= p_near * 1.015;
        let step_n = select(2, 1, is_prop);

        let P = view_pos(p, cz, axis);
        let pr = clamp(p + vec2i(step_n, 0), vec2i(0), last);
        let pl = clamp(p - vec2i(step_n, 0), vec2i(0), last);
        let pu = clamp(p - vec2i(0, step_n), vec2i(0), last);
        let pd = clamp(p + vec2i(0, step_n), vec2i(0), last);

        let cz_r = read_cz(pr, textureLoad(scene_in, pr, 0).a);
        let cz_l = read_cz(pl, textureLoad(scene_in, pl, 0).a);
        let cz_u = read_cz(pu, textureLoad(scene_in, pu, 0).a);
        let cz_d = read_cz(pd, textureLoad(scene_in, pd, 0).a);

        let ok_r = cz_r > 0.0;
        let ok_l = cz_l > 0.0;
        let ok_u = cz_u > 0.0;
        let ok_d = cz_d > 0.0;

        let use_r = ok_r && (!ok_l || abs(cz_r - cz) < abs(cz - cz_l));
        let use_u = ok_u && (!ok_d || abs(cz_u - cz) < abs(cz - cz_d));

        var dx = vec3f(f32(step_n) * cz / F.focal, 0.0, 0.0);
        if (use_r) {
            dx = view_pos(pr, cz_r, axis) - P;
        } else if (ok_l) {
            dx = P - view_pos(pl, cz_l, axis);
        }

        var dy = vec3f(0.0, f32(step_n) * cz / F.focal, 0.0);
        if (use_u) {
            dy = view_pos(pu, cz_u, axis) - P;
        } else if (ok_d) {
            dy = P - view_pos(pd, cz_d, axis);
        }

        var N = cross(dx, dy);
        let n_len = length(N);
        if (n_len > 1e-7) {
            N /= n_len;
        } else {
            N = vec3f(0.0, 0.0, 1.0);
        }
        let V = normalize(-P);
        if (dot(N, V) < 0.0) { N = -N; }

        let world_r = clamp(0.42 + cz * 0.028, 0.42, 2.35);
        let px_radius = clamp(world_r * F.focal / cz, 2.5, 38.0);
        let thickness = clamp(0.22 + cz * 0.015, 0.22, 1.45);
        let max_range = world_r * 1.45;

        // Deterministic spatial low-discrepancy phase so a still eye gives a still picture
        let ign = fract(52.9829189 * fract(0.06711056 * f32(p.x) + 0.00583715 * f32(p.y)));
        let rad_phase = 0.28 + 0.24 * ign;
        let ang_base = (ign - 0.5) * 0.18;

        var vis_sum = 0.0;
        var bounce_acc = vec3f(0.0);

        for (var s = 0; s < 4; s++) {
            let phi = (f32(s) * 0.25) * VBAO_PI + ang_base;
            let dir_px = vec2f(cos(phi), sin(phi));
            let t_raw = vec3f(dir_px.x, -dir_px.y, 0.0);
            let t_slice = normalize(t_raw - V * dot(t_raw, V));
            let slice_n = cross(t_slice, V);

            let n_proj = N - slice_n * dot(N, slice_n);
            let n_weight = clamp(length(n_proj), 0.15, 1.0);
            let n_slice = n_proj / max(length(n_proj), 1e-4);
            let t_surf_raw = t_slice - n_slice * dot(t_slice, n_slice);
            let t_surf = t_surf_raw / max(length(t_surf_raw), 1e-4);

            var mask : u32 = 0u;

            for (var side = 0; side < 2; side++) {
                let sgn = select(1.0, -1.0, side == 1);
                for (var k = 0; k < 4; k++) {
                    let frac = (f32(k) + rad_phase) * 0.25;
                    let r_px = mix(1.35, px_radius, frac * frac);
                    let q = clamp(vec2i(round(vec2f(p) + dir_px * (sgn * r_px))), vec2i(0), last);
                    if (q.x == p.x && q.y == p.y) { continue; }

                    let sc_s = textureLoad(scene_in, q, 0);
                    let cz_s = read_cz(q, sc_s.a);
                    if (cz_s <= 0.0) { continue; }

                    let Ps = view_pos(q, cz_s, axis);
                    let df = Ps - P;
                    let dist = length(df);
                    if (dist < 0.015 || dist > max_range) { continue; }

                    let falloff = 1.0 - smoothstep(world_r * 0.72, max_range, dist);
                    let db = (Ps - V * (thickness / max(falloff, 0.25))) - P;

                    let a0 = tangent_angle(df, t_surf, n_slice);
                    let a1 = tangent_angle(db, t_surf, n_slice);
                    let lo = min(a0, a1);
                    let hi = max(a0, a1);
                    let mid = 0.5 * (lo + hi);
                    let lo_f = mix(mid, lo, falloff);
                    let hi_f = mix(mid, hi, falloff);

                    let bits = sector_bits(lo_f, hi_f);
                    let newly = bits & (~mask);
                    if (newly != 0u) {
                        let sector_share = f32(countOneBits(newly)) * (1.0 / 32.0);
                        let dir_unit = df / dist;
                        let ndotl = max(dot(N, dir_unit), 0.0);
                        bounce_acc += min(sc_s.rgb, vec3f(3.0) / max(F.exposure, 0.25)) * (sector_share * ndotl * falloff);
                        mask |= bits;
                    }
                }
            }

            let occ = f32(countOneBits(mask)) * (1.0 / 32.0) * n_weight;
            vis_sum += 1.0 - occ;
        }

        let dist_fade = (1.0 - smoothstep(150.0, 320.0, cz)) * select(0.52, 1.0, is_prop);
        let raw_vis = clamp(vis_sum * 0.25, 0.0, 1.0);
        let strength = clamp(F.ao, 0.0, 2.0) * dist_fade;
        let vis = clamp(mix(1.0, pow(raw_vis, 1.18), min(strength, 1.35)), 0.18, 1.0);

        // Multi-bounce approximation preserves warm local chroma inside masonry and street creases
        let lum_own = max(dot(rgb, vec3f(0.2126, 0.7152, 0.0722)), 1e-4);
        let tint = clamp(rgb / max(lum_own * 1.6, 0.12), vec3f(0.18), vec3f(0.82));
        let multi_vis = vis / max(vis + (vec3f(1.0) - vis) * (vec3f(0.32) + 0.48 * tint), vec3f(1e-3));

        // Direct sunlit highlights are occluded less strongly than ambient skylight
        let exp_lum = lum_own * F.exposure;
        let sun_guard = smoothstep(0.62, 1.65, exp_lum) * 0.42;
        let final_ao = mix(multi_vis, vec3f(1.0), sun_guard);

        let bounce_gain = 0.20 * min(strength, 1.25) * (1.0 - raw_vis);
        rgb = rgb * final_ao + bounce_acc * 0.25 * bounce_gain * mix(vec3f(0.55), tint + vec3f(0.25), 0.65);
    }

    // 2. Dual-lobe HDR highlight bloom (tight core glow plus wide atmospheric halo)
    if (F.bloom > 0.001) {
        let exp_s = max(F.exposure, 0.05);
        var tight = bloom_extract(own.rgb, exp_s) * 0.20;
        let r1 = inv_size * 2.5;
        tight += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( r1.x,  r1.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.20;
        tight += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f(-r1.x,  r1.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.20;
        tight += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( r1.x, -r1.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.20;
        tight += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f(-r1.x, -r1.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.20;

        var wide = vec3f(0.0);
        let r2 = inv_size * 9.5;
        let r3 = inv_size * 16.5;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( r2.x,  r2.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.14;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f(-r2.x,  r2.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.14;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( r2.x, -r2.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.14;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f(-r2.x, -r2.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.14;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( r3.x,  0.0 ), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.11;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f(-r3.x,  0.0 ), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.11;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( 0.0,   r3.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.11;
        wide += bloom_extract(textureSampleLevel(scene_in, scene_sampler, clamp(uv + vec2f( 0.0,  -r3.y), inv_size * 0.5, vec2f(1.0) - inv_size * 0.5), 0.0).rgb, exp_s) * 0.11;

        rgb += (tight * 0.055 + wide * 0.038) * clamp(F.bloom, 0.0, 2.5);
    }

    textureStore(scene_out, id.xy, vec4f(max(rgb, vec3f(0.0)), own.a));
}
