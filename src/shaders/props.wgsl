//! uses light chart sun dome air sky
// WHY: renders crisp 3D spawned objects, structures, roadways, flora, vehicles, AND physically-shaded
// animated alpine water (rivers, streams, lakes) directly into mote's HDR buffer with exact per-pixel
// terrain splat occlusion, planetary sun shadows, sky dome ambient light, ground bounce, PBR specular,
// emissive glow, Beer-Lambert submerged-pebble depth transparency, shoreline foam, and atmospheric haze.

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var terrain_pic : texture_2d<f32>;
@group(0) @binding(2) var<uniform> charts : array<Chart, ON_HAND>;
@group(0) @binding(3) var depths : texture_depth_2d_array;
@group(0) @binding(4) var tiles : texture_2d_array<f32>;
@group(0) @binding(5) var tops : texture_2d_array<f32>;
@group(0) @binding(6) var skylines : texture_2d_array<f32>;
@group(0) @binding(7) var level_ : sampler;
@group(0) @binding(8) var nearer : sampler_comparison;
@group(0) @binding(9) var through : texture_2d<f32>;
@group(0) @binding(10) var many : texture_2d<f32>;
@group(0) @binding(11) var whole : texture_2d_array<f32>;
@group(0) @binding(12) var added : texture_3d<f32>;
@group(0) @binding(13) var left_ : texture_3d<f32>;
@group(0) @binding(14) var pbr_albedo : texture_2d_array<f32>;
@group(0) @binding(15) var pbr_normal : texture_2d_array<f32>;
@group(0) @binding(16) var pbr_arm : texture_2d_array<f32>;
@group(0) @binding(17) var pbr_sampler : sampler;
@group(0) @binding(18) var scene_copy : texture_2d<f32>;
@group(0) @binding(19) var sun_rows : texture_2d<u32>;

struct PropVertex {
    @location(0) rel      : vec3f,  // metres from eye (computed in float64 on CPU for zero jitter)
    @location(1) normal   : vec3f,  // unit world normal
    @location(2) colour   : vec4f,  // rgb albedo (linear), a = roughness (0.05..1.0; negative = animated water!)
    @location(3) emissive : vec4f,  // opaque: rgb HDR emissive + a metallic; water: xyz flow vel (m/s) + a clarity
}

struct PropOut {
    @builtin(position) pos : vec4f,
    @location(0) rel       : vec3f,
    @location(1) normal    : vec3f,
    @location(2) colour    : vec4f,
    @location(3) emissive  : vec4f,
    @location(4) cz        : f32,
}

@vertex
fn vs_main(v: PropVertex) -> PropOut {
    let cx = dot(v.rel, F.right);
    let cy = dot(v.rel, F.up);
    let cz = dot(v.rel, F.ahead);
    let axis = axis_of(F);
    let clip_x = (2.0 * axis.x / F.width - 1.0) * cz + (2.0 * F.focal / F.width) * cx;
    let clip_y = (1.0 - 2.0 * axis.y / F.height) * cz + (2.0 * F.focal / F.height) * cy;
    var out : PropOut;
    out.pos = vec4f(clip_x, clip_y, F.near, cz);
    out.rel = v.rel;
    out.normal = v.normal;
    out.colour = v.colour;
    out.emissive = v.emissive;
    out.cz = cz;
    return out;
}

const PROP_NIGHT = vec3f(0.0013, 0.0019, 0.0034);

fn pbr_lit(albedo: vec3f, n: vec3f, roughness: f32, metallic: f32, view: vec3f, sun: vec3f, around: vec3f, mirrored: vec3f) -> vec3f {
    let rough = clamp(roughness, 0.05, 1.0);
    let metal = clamp(metallic, 0.0, 1.0);
    let v = -view;
    let l = F.sun;
    let h = normalize(l + v);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-3);
    let nh = max(dot(n, h), 0.0);
    let vh = clamp(dot(v, h), 0.0, 1.0);

    let is_glass = rough < 0.08 && metal < 0.05;
    let base_f0 = select(vec3f(0.04), vec3f(0.095), is_glass);
    let f0 = mix(base_f0, albedo, metal);
    let fresnel = f0 + (vec3f(1.0) - f0) * pow(clamp(1.0 - vh, 0.0, 1.0), 5.0);
    let a2 = rough * rough * rough * rough;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let spec_scalar = min(a2 / (3.14159 * denom * denom) / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)), 40.0);
    let diffuse_albedo = albedo * (1.0 - metal);

    let env_fresnel = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(clamp(1.0 - nv, 0.0, 1.0), select(5.0, 3.6, is_glass));
    let env_spec = mirrored * env_fresnel * mix(0.28, 1.0, 1.0 - rough * 0.72);

    return diffuse_albedo * (sun * nl * 0.3183 + around) + fresnel * sun * nl * spec_scalar + env_spec;
}

fn apply_haze(rel: vec3f, screen_xy: vec2f, view: vec3f, surface: vec3f) -> vec3f {
    let away = length(rel) * 0.001;
    if (F.high > 40.0) {
        let up_here = normalize(-F.middle);
        let mu = dot(view, up_here);
        let air = in_air(F.high, mu);
        let nu = dot(view, F.sun);
        let r = air_along(F.high, mu, dot(F.sun, up_here), nu, air.x, max(away, air.x), 12u, NO_GLOW, -1);
        return surface * r.left + light_of(r, nu);
    }
    let s = sqrt(clamp((away - F.haze_near) / (F.haze_far - F.haze_near), 0.0, 1.0)) * 32.0;
    let uv = screen_xy / vec2f(F.width, F.height);
    let w = vec3f(uv, (max(s, 1.0) - 0.5) / 32.0);
    let first = min(s, 1.0);
    return surface * mix(vec3f(1.0), textureSampleLevel(left_, level_, w, 0.0).rgb, first)
        + textureSampleLevel(added, level_, w, 0.0).rgb * first;
}

// World-locked 3D procedural value noise & hash for photorealistic stone masonry, slate shingles, timber, cobbles & foliage.
fn p_hash3(p: vec3f) -> f32 {
    let q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yxz + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn p_noise3(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(
            mix(p_hash3(i + vec3f(0.0, 0.0, 0.0)), p_hash3(i + vec3f(1.0, 0.0, 0.0)), u.x),
            mix(p_hash3(i + vec3f(0.0, 1.0, 0.0)), p_hash3(i + vec3f(1.0, 1.0, 0.0)), u.x),
            u.y,
        ),
        mix(
            mix(p_hash3(i + vec3f(0.0, 0.0, 1.0)), p_hash3(i + vec3f(1.0, 0.0, 1.0)), u.x),
            mix(p_hash3(i + vec3f(0.0, 1.0, 1.0)), p_hash3(i + vec3f(1.0, 1.0, 1.0)), u.x),
            u.y,
        ),
        u.z,
    );
}

struct PbrSample { col : vec3f, n : vec3f, arm : vec4f }

// Dual-scale rotated PBR lookup so long castle curtains, terraced houses, and slate roofs never tile visibly.
fn sample_pbr_stochastic(uv: vec2f, layer: i32, mip: f32, macro_noise: f32) -> PbrSample {
    let c1 = textureSampleLevel(pbr_albedo, pbr_sampler, uv, layer, mip).rgb;
    let n1 = textureSampleLevel(pbr_normal, pbr_sampler, uv, layer, mip).xyz * 2.0 - 1.0;
    let a1 = textureSampleLevel(pbr_arm, pbr_sampler, uv, layer, mip);

    // Rotate second lookup by 1 radian and scale by golden ratio 0.618, then rotate tangent normal back.
    let uv2 = vec2f(uv.x * 0.5403 - uv.y * 0.8415, uv.x * 0.8415 + uv.y * 0.5403) * 0.618 + vec2f(3.71, 7.13);
    let c2 = textureSampleLevel(pbr_albedo, pbr_sampler, uv2, layer, mip + 0.5).rgb;
    let n2_raw = textureSampleLevel(pbr_normal, pbr_sampler, uv2, layer, mip + 0.5).xyz * 2.0 - 1.0;
    let a2 = textureSampleLevel(pbr_arm, pbr_sampler, uv2, layer, mip + 0.5);
    let n2 = vec3f(n2_raw.x * 0.5403 + n2_raw.y * 0.8415, -n2_raw.x * 0.8415 + n2_raw.y * 0.5403, n2_raw.z);

    let w = smoothstep(0.32, 0.68, macro_noise);
    return PbrSample(mix(c1, c2, w), normalize(mix(n1, n2, w)), mix(a1, a2, w));
}

struct PropDetail { albedo : vec3f, normal : vec3f, rough : f32, ao : f32, emissive : vec3f, metallic : f32 }

// Generalizable Procedural Architectural Facade PBR Shader (0 extra triangles, 0 extra textures):
// Encoded when in.emissive.a in (-7.5, -0.5):
//   - edge_len = base_rough (> 0.0, metres along this wall face)
//   - u_wall   = emissive_in.x (0..edge_len, exact horizontal metres from wall corner)
//   - v_wall   = emissive_in.y (exact vertical metres from building ground level; < 0 = foundation skirt)
//   - wall_h   = emissive_in.z (exact eave height of this building in metres)
//   - style    = floor(-emissive_a + 0.05): 1=Welsh render, 2=Welsh stone, 3=Victorian brick, 4=Commercial, 5=Medieval half-timber
//   - role     = fract(-emissive_a): 0.0=street frontage (doors/shopfronts), 0.25=open side/rear (windows only), 0.50=party wall (solid)
fn shade_architectural_facade(
    rel: vec3f, view: vec3f, n: vec3f, up: vec3f,
    base_albedo: vec3f, edge_len: f32, style_f: f32, uv_h: vec3f,
) -> PropDetail {
    var out = PropDetail(base_albedo, n, 0.86, 1.0, vec3f(0.0), 0.0);
    let dist = length(rel);
    let raw_code = -style_f;
    let style = i32(floor(raw_code + 0.05));
    let role_frac = raw_code - f32(style);
    let is_party_wall = role_frac > 0.38;
    let is_street_wall = role_frac < 0.12;
    let u_wall = uv_h.x;
    let v_wall = uv_h.y;
    let wall_h = max(uv_h.z, 2.5);

    // Wall horizontal tangent (+u_wall) and vertical tangent (+v_wall)
    let t_raw = cross(up, n);
    let t_dir = normalize(select(vec3f(1.0, 0.0, 0.0), t_raw, dot(t_raw, t_raw) > 1e-5));
    let b_dir = normalize(cross(n, t_dir));

    let w_mod = rel + F.eye_rest + vec3f(F.eye_at & vec3i(16383)) * F.unit;
    let grime = p_noise3(w_mod * 0.16);
    let macro_stoch = p_noise3(w_mod * 0.34 + vec3f(4.2, 1.7, 8.9));

    // Base photographed Poly Haven PBR wall relief with rotated dual-scale anti-tiling
    let layer = select(select(select(5, 5, style == 2), 11, style == 3), 5, style >= 4);
    let tile_s = select(select(0.26, 0.30, style == 2), 0.38, style == 3);
    let uv_pbr = vec2f(u_wall, -v_wall) * tile_s;
    let mip = clamp(log2(max(1.0, dist * tile_s * 0.24)) - 0.6, 0.0, 7.0);
    let pbr = sample_pbr_stochastic(uv_pbr, layer, mip, macro_stoch);
    let tex_col = pbr.col;
    let tex_n   = pbr.n;
    let tex_arm = pbr.arm;

    let tex_lum = max(0.08, dot(tex_col, vec3f(0.299, 0.587, 0.114)));
    let pbr_strength = select(select(0.20, 0.58, style == 2), 0.72, style == 3);
    let wall_tex = mix(base_albedo, base_albedo * clamp(tex_col / tex_lum, vec3f(0.68), vec3f(1.34)), pbr_strength);
    let eave_ao = mix(0.72, 1.0, smoothstep(0.0, 0.58, wall_h - v_wall));
    let base_ao = mix(0.70, 1.0, smoothstep(-0.15, 0.68, v_wall));
    let wall_fade = 1.0 / (1.0 + dist * 0.0028);

    var wall_col = wall_tex * mix(0.90, 1.08, grime);
    let norm_amp = select(select(0.24, 0.44, style == 2), 0.66, style == 3) * wall_fade;
    var wall_n = normalize(t_dir * tex_n.x * norm_amp + b_dir * tex_n.y * norm_amp + n);
    var wall_rough = clamp(mix(0.86, tex_arm.g, pbr_strength * 0.75), 0.52, 0.96);
    var wall_ao = mix(1.0, pow(clamp(tex_arm.r, 0.0, 1.0), 1.2), pbr_strength * 0.85) * eave_ao * base_ao;
    var wall_emissive = vec3f(0.0);
    var wall_metal = 0.0;

    let win_fade = 1.0 - smoothstep(260.0, 560.0, dist);
    let detail_fade = 1.0 - smoothstep(48.0, 135.0, dist);

    // 1) Dressed Anglesey limestone corner quoins on external corners of stone, render, and brick buildings
    if (!is_party_wall && style <= 3 && edge_len >= 3.2 && v_wall > 0.40 && v_wall < wall_h - 0.26 && win_fade > 0.04) {
        let corner_d = min(u_wall, edge_len - u_wall);
        let q_course = floor(v_wall / 0.29);
        let q_long = (i32(q_course) & 1) == 0;
        let q_w = select(0.20, 0.33, q_long);
        if (corner_d < q_w) {
            let fv = fract(v_wall / 0.29);
            let joint = (1.0 - smoothstep(0.008, 0.032, min(fv, 1.0 - fv) * 0.29))
                + (1.0 - smoothstep(0.006, 0.024, q_w - corner_d));
            let jm = clamp(joint, 0.0, 1.0) * detail_fade;
            let quoin_tone = select(vec3f(0.39, 0.37, 0.34), wall_col * 0.84, style == 2) * mix(0.94, 1.06, grime);
            let q_blend = win_fade * 0.88;
            wall_col = mix(wall_col, quoin_tone * mix(1.0, 0.72, jm), q_blend);
            let side_sgn = select(-1.0, 1.0, u_wall > edge_len * 0.5);
            let bevel_x = smoothstep(q_w - 0.035, q_w, corner_d) * side_sgn * 0.32;
            let q_n = normalize(n - t_dir * bevel_x);
            wall_n = normalize(mix(wall_n, q_n, q_blend * 0.75));
            wall_rough = mix(wall_rough, 0.78, q_blend);
            wall_ao *= mix(1.0, 0.82, jm);
        }
    }

    // 2) Dressed Anglesey stone foundation plinth grounding hillside buildings cleanly
    if (v_wall < 0.42) {
        let plinth_col = mix(vec3f(0.14, 0.135, 0.125), wall_col * 0.55, 0.35);
        let edge_s = smoothstep(0.38, 0.42, v_wall);
        let cap_bevel = smoothstep(0.35, 0.39, v_wall) * (1.0 - edge_s);
        wall_col = mix(plinth_col, wall_col, edge_s);
        wall_n = normalize(mix(wall_n, normalize(n + b_dir * 0.42), cap_bevel * detail_fade));
        wall_rough = mix(0.90, wall_rough, edge_s);
        wall_ao *= mix(0.82, 1.0, edge_s);
    }

    // 3) Rainwater gutter and painted eaves fascia trim right beneath slate roofline
    if (v_wall > wall_h - 0.26) {
        let gutter_m = smoothstep(wall_h - 0.26, wall_h - 0.20, v_wall);
        let gutter_col = select(vec3f(0.055, 0.065, 0.075), vec3f(0.10, 0.07, 0.045), style == 5);
        wall_col = mix(wall_col, gutter_col, gutter_m * 0.90);
        wall_n = normalize(mix(wall_n, normalize(n - b_dir * 0.35), gutter_m * 0.75));
        wall_rough = mix(wall_rough, 0.44, gutter_m);
        wall_ao *= mix(1.0, 0.66, gutter_m);
    }

    // 4) Integer-subdivided Architectural Windows, 3D SDF Reveals, Sills, Lintels, Doors, and Timber Framing
    let corner_pad = 0.36;
    if (!is_party_wall && win_fade > 0.02 && edge_len >= 2.25 && wall_h >= 2.05 && u_wall > corner_pad && u_wall < edge_len - corner_pad && v_wall > 0.05 && v_wall < wall_h - 0.24) {
        let bay_target = select(select(2.55, 3.10, style == 4), 2.15, style == 5);
        let n_bays = max(1.0, floor((edge_len - 2.0 * corner_pad) / bay_target + 0.30));
        let bay_w = (edge_len - 2.0 * corner_pad) / n_bays;
        let u_rel = u_wall - corner_pad;
        let bay_idx = floor(u_rel / bay_w);
        let bu = u_rel - (bay_idx + 0.5) * bay_w;

        let storey_target = select(select(2.75, 3.25, style == 4), 2.55, style == 5);
        let usable_h = wall_h - 0.38;
        let n_floors = max(1.0, floor(usable_h / storey_target + 0.25));
        let sh = usable_h / n_floors;
        let floor_idx = floor(v_wall / sh);
        let vy = v_wall - floor_idx * sh;
        let bv = vy / sh;

        let cell_h = fract(sin(bay_idx * 127.1 + floor_idx * 311.7 + edge_len * 19.3 + wall_h * 43.7) * 43758.5453);
        let cell_h2 = fract(sin(bay_idx * 269.5 + floor_idx * 183.3 + edge_len * 37.1) * 28461.713);

        // Ray slope into recessed openings in local wall metres (t_dir = +u, b_dir = +v, -n = inward)
        let vn_in = max(dot(view, -n), 0.14);
        let du_dz = clamp(dot(view, t_dir) / vn_in, -2.4, 2.4);
        let dy_dz = clamp(dot(view, b_dir) / vn_in, -2.4, 2.4);
        let sun_n = dot(F.sun, n);
        let sun_u_slope = dot(F.sun, t_dir) / max(sun_n, 0.08);
        let sun_y_slope = dot(F.sun, b_dir) / max(sun_n, 0.08);

        // 1315 AD Medieval half-timbered oak posts and wall-plates
        if (style == 5) {
            let on_post = abs(abs(bu) - bay_w * 0.48) < 0.095 || bv < 0.085 || bv > 0.915;
            if (on_post) {
                let oak_col = vec3f(0.085, 0.058, 0.036) * mix(0.85, 1.15, grime);
                wall_col = mix(wall_col, oak_col, win_fade);
                wall_n = normalize(mix(wall_n, n, win_fade * 0.65));
                wall_rough = mix(wall_rough, 0.86, win_fade);
                wall_ao *= 0.86;
            }
        }

        let is_door_bay = is_street_wall && (floor_idx < 0.5) && (style != 4) && (edge_len >= 4.4) && ((i32(bay_idx) + i32(floor(edge_len))) % 2 == 0);
        let is_shopfront = is_street_wall && (floor_idx < 0.5) && (style == 4);

        if (is_shopfront) {
            // Victorian / Welsh high-street shopfront with smooth painted timber fascia, stallriser, mullions, and 3D recessed display glass
            let shop_hw = bay_w * 0.42;
            let in_fascia = abs(bu) < shop_hw + 0.08 && bv > 0.81 && bv < 0.96;
            let in_cornice = abs(bu) < shop_hw + 0.11 && ((bv >= 0.96 && bv < 0.985) || (bv > 0.79 && bv <= 0.81));
            let in_stallriser = abs(bu) < shop_hw + 0.04 && bv > 0.04 && bv <= 0.22;
            let in_shop_open = abs(bu) < shop_hw && bv > 0.22 && bv <= 0.79;
            let timber_col = select(vec3f(0.055, 0.088, 0.128), vec3f(0.115, 0.062, 0.052), cell_h > 0.5);
            if (in_cornice) {
                wall_col = mix(wall_col, timber_col * 1.12, win_fade);
                wall_n = normalize(mix(wall_n, normalize(n + b_dir * 0.38), win_fade));
                wall_rough = mix(wall_rough, 0.38, win_fade);
                wall_ao = mix(wall_ao, 0.76, win_fade);
            } else if (in_fascia) {
                let sign_band = abs(bu) < shop_hw * 0.76 && bv > 0.845 && bv < 0.925;
                let f_col = select(timber_col * 0.92, mix(timber_col * 0.75, vec3f(0.62, 0.54, 0.36), 0.18), sign_band);
                wall_col = mix(wall_col, f_col, win_fade);
                wall_n = normalize(mix(wall_n, n, win_fade));
                wall_rough = mix(wall_rough, 0.36, win_fade);
                wall_ao = mix(wall_ao, 0.86, win_fade);
            } else if (in_stallriser) {
                let panel_d = max(abs(abs(bu) - shop_hw * 0.48) - shop_hw * 0.36, abs(bv - 0.13) - 0.052);
                let in_p = panel_d < 0.0;
                let bevel_u = smoothstep(0.0, 0.022, abs(panel_d));
                wall_col = mix(wall_col, timber_col * select(0.76, 0.62, in_p), win_fade);
                wall_n = normalize(mix(wall_n, normalize(n + b_dir * (1.0 - bevel_u) * 0.25), win_fade));
                wall_rough = mix(wall_rough, 0.42, win_fade);
                wall_ao = mix(wall_ao, 0.78, win_fade);
            } else if (in_shop_open) {
                let shop_d = 0.14 * detail_fade;
                let bu_in = bu + du_dz * shop_d;
                let vy_in = vy + dy_dz * shop_d;
                let bv_in = vy_in / sh;
                let hit_jamb = abs(bu_in) >= shop_hw || bv_in <= 0.22 || bv_in >= 0.79;
                if (hit_jamb && detail_fade > 0.05) {
                    let j_side = abs(bu_in) - shop_hw > max(0.22 - bv_in, bv_in - 0.79) * sh;
                    let j_n = select(normalize(-sign(dy_dz) * b_dir + n * 0.18), normalize(-sign(du_dz) * t_dir + n * 0.18), j_side);
                    wall_col = mix(wall_col, timber_col * 0.78, win_fade);
                    wall_n = normalize(mix(wall_n, j_n, win_fade));
                    wall_rough = mix(wall_rough, 0.48, win_fade);
                    wall_ao = mix(wall_ao, 0.52, win_fade);
                } else {
                    let in_glass = abs(bu_in) < shop_hw - 0.075 && bv_in > 0.245 && bv_in < 0.765;
                    let on_mullion = detail_fade > 0.05 && (abs(bu_in) < 0.038 || abs(abs(bu_in) - shop_hw * 0.50) < 0.028 || abs(bv_in - 0.65) < 0.020);
                    if (!in_glass || on_mullion) {
                        wall_col = mix(wall_col, vec3f(0.74, 0.72, 0.68), win_fade);
                        wall_n = normalize(mix(wall_n, n, win_fade));
                        wall_rough = mix(wall_rough, 0.40, win_fade);
                        wall_ao = mix(wall_ao, 0.84, win_fade);
                    } else {
                        // 3D interior shop room depth + warm display lighting
                        let room_d = 2.6;
                        let rx = clamp(bu_in + du_dz * room_d, -shop_hw * 1.4, shop_hw * 1.4);
                        let ry = clamp((bv_in - 0.50) * sh + dy_dz * room_d, -1.3, 1.3);
                        let wall_hit = max(abs(rx) / max(shop_hw * 1.2, 0.5), abs(ry) / 1.2);
                        let room_shade = mix(0.42, 0.95, clamp(wall_hit, 0.0, 1.0));
                        let dusk = 1.0 - smoothstep(0.15, 0.62, dot(F.sun, up));
                        let warm_shop = vec3f(0.32, 0.22, 0.11) * mix(0.32, 1.05, dusk) * room_shade;
                        let int_col = vec3f(0.024, 0.026, 0.030) * room_shade;
                        wall_col = mix(wall_col, int_col, win_fade);
                        wall_n = normalize(mix(wall_n, n, win_fade));
                        wall_rough = mix(wall_rough, 0.045, win_fade);
                        wall_ao = mix(wall_ao, 0.62, win_fade);
                        wall_emissive = warm_shop * 0.42 * win_fade;
                    }
                }
            }
        } else if (is_door_bay) {
            // Complete ground-floor doorway bay: solid masonry around and above the lintel (never overlaps a sash window!)
            let door_hw = 0.48;
            let door_h = min(sh * 0.82, 2.14);
            let sur_hw = door_hw + 0.11;
            let lintel_top = door_h + 0.18;

            if (abs(bu) < sur_hw + 0.03 && v_wall >= door_h && v_wall <= lintel_top) {
                // Dressed projecting stone doorway lintel
                let lintel_col = vec3f(0.44, 0.42, 0.39) * mix(0.94, 1.06, grime);
                let bot_bevel = 1.0 - smoothstep(door_h, door_h + 0.035, v_wall);
                let top_bevel = smoothstep(lintel_top - 0.035, lintel_top, v_wall);
                wall_col = mix(wall_col, lintel_col, win_fade);
                wall_n = normalize(mix(wall_n, normalize(n + b_dir * (top_bevel * 0.42 - bot_bevel * 0.48)), win_fade));
                wall_rough = mix(wall_rough, 0.74, win_fade);
                wall_ao *= mix(1.0, 0.82, bot_bevel * win_fade);
            } else if (abs(bu) < sur_hw + 0.04 && v_wall <= 0.12) {
                // Worn granite threshold step
                wall_col = mix(wall_col, vec3f(0.28, 0.28, 0.27), win_fade);
                wall_n = normalize(mix(wall_n, normalize(n + b_dir * 0.45), win_fade));
                wall_rough = mix(wall_rough, 0.76, win_fade);
                wall_ao = mix(wall_ao, 0.74, win_fade);
            } else if (abs(bu) < sur_hw && v_wall > 0.12 && v_wall < door_h) {
                if (abs(bu) >= door_hw) {
                    // Dressed stone doorway architrave jambs
                    let inner_edge = 1.0 - smoothstep(door_hw, door_hw + 0.03, abs(bu));
                    let jamb_col = vec3f(0.52, 0.50, 0.47) * mix(0.94, 1.05, grime);
                    wall_col = mix(wall_col, jamb_col, win_fade);
                    wall_n = normalize(mix(wall_n, normalize(n - sign(bu) * t_dir * inner_edge * 0.45), win_fade));
                    wall_rough = mix(wall_rough, 0.72, win_fade);
                    wall_ao = mix(wall_ao, 0.86, win_fade);
                } else {
                    // 3D ray-recessed 14 cm doorway reveal + 4-panel painted Welsh timber door + glazed fanlight
                    let door_d = 0.14 * detail_fade;
                    let tu = select(1e5, (select(-door_hw, door_hw, du_dz > 0.0) - bu) / du_dz, abs(du_dz) > 1e-4);
                    let ty = select(1e5, (select(0.12, door_h, dy_dz > 0.0) - v_wall) / dy_dz, abs(dy_dz) > 1e-4);
                    let t_hit = min(min(max(tu, 0.0), max(ty, 0.0)), door_d);

                    if (t_hit < door_d - 1e-4 && detail_fade > 0.05) {
                        // Ray hit the 3D stone doorway reveal jamb or soffit
                        let hit_side = tu < ty;
                        let rev_n = select(normalize(-sign(dy_dz) * b_dir + n * 0.14), normalize(-sign(du_dz) * t_dir + n * 0.14), hit_side);
                        let cav = mix(0.84, 0.46, t_hit / max(door_d, 1e-3));
                        wall_col = mix(wall_col, vec3f(0.44, 0.42, 0.39), win_fade);
                        wall_n = normalize(mix(wall_n, rev_n, win_fade));
                        wall_rough = mix(wall_rough, 0.78, win_fade);
                        wall_ao = mix(wall_ao, cav, win_fade);
                    } else {
                        let bu_d = bu + du_dz * door_d;
                        let vw_d = v_wall + dy_dz * door_d;
                        let sun_lit = select(0.45,
                            smoothstep(door_hw + 0.02, door_hw - 0.03, abs(bu_d + sun_u_slope * door_d))
                            * smoothstep(door_h + 0.02, door_h - 0.03, vw_d + sun_y_slope * door_d),
                            sun_n > 0.02);

                        let fan_bot = door_h - 0.27;
                        let in_door_frame = abs(bu_d) > door_hw - 0.055 || vw_d > door_h - 0.045 || abs(vw_d - fan_bot) < 0.026;
                        if (in_door_frame) {
                            wall_col = mix(wall_col, vec3f(0.76, 0.75, 0.72), win_fade);
                            wall_n = normalize(mix(wall_n, n, win_fade));
                            wall_rough = mix(wall_rough, 0.42, win_fade);
                            wall_ao = mix(wall_ao, mix(0.48, 0.86, sun_lit), win_fade);
                        } else if (vw_d > fan_bot) {
                            // Glazed fanlight above front door with central bar and warm hallway glow
                            let on_bar = abs(bu_d) < 0.016 && detail_fade > 0.05;
                            if (on_bar) {
                                wall_col = mix(wall_col, vec3f(0.76, 0.75, 0.72), win_fade);
                                wall_n = normalize(mix(wall_n, n, win_fade));
                                wall_rough = mix(wall_rough, 0.42, win_fade);
                            } else {
                                let dusk = 1.0 - smoothstep(0.18, 0.62, dot(F.sun, up));
                                wall_col = mix(wall_col, vec3f(0.024, 0.032, 0.044), win_fade);
                                wall_n = normalize(mix(wall_n, n, win_fade));
                                wall_rough = mix(wall_rough, 0.045, win_fade);
                                wall_ao = mix(wall_ao, mix(0.46, 0.84, sun_lit), win_fade);
                                if (cell_h2 < 0.42) {
                                    wall_emissive = vec3f(0.28, 0.18, 0.08) * mix(0.12, 0.75, dusk) * win_fade;
                                }
                            }
                        } else {
                            // Heritage Welsh satin-enamel 4-panel timber door (smooth wood normal, zero bleeding stone bumps!)
                            var d_col = vec3f(0.055, 0.098, 0.158); // Welsh slate blue
                            if (cell_h < 0.25) { d_col = vec3f(0.048, 0.122, 0.072); }      // Snowdonia forest green
                            else if (cell_h < 0.50) { d_col = vec3f(0.185, 0.048, 0.048); } // Heritage oxblood red
                            else if (cell_h < 0.75) { d_col = vec3f(0.088, 0.062, 0.042); } // Dark stained oak

                            // 2x2 recessed SDF moulding panels with crisp 3D bevel normals
                            let pu = abs(bu_d) - 0.195;
                            let pv_hi = vw_d - (fan_bot - 0.42);
                            let pv_lo = vw_d - 0.52;
                            let d_u = abs(pu) - 0.115;
                            let d_v = min(abs(pv_hi) - 0.27, abs(pv_lo) - 0.25);
                            let box_sdf = max(d_u, d_v);
                            let in_mould = abs(box_sdf) < 0.022 && abs(bu_d) > 0.055;
                            let in_panel = box_sdf < -0.022 && abs(bu_d) > 0.055;

                            var door_n = n;
                            if (in_mould && detail_fade > 0.05) {
                                let s_m = sign(box_sdf);
                                let bx = select(0.0, sign(bu_d) * sign(pu) * s_m, d_u >= d_v);
                                let by = select(sign(select(pv_lo, pv_hi, abs(pv_hi) < abs(pv_lo))) * s_m, 0.0, d_u >= d_v);
                                door_n = normalize(n + (t_dir * bx + b_dir * by) * 0.46 * detail_fade);
                            }

                            // Polished brass letterbox plate and doorknob
                            let is_brass = detail_fade > 0.1 && (
                                (abs(bu_d) < 0.082 && abs(vw_d - 0.94) < 0.022)
                                || (length(vec2f(bu_d - 0.34, vw_d - 0.96)) < 0.026)
                            );
                            if (is_brass) {
                                wall_col = mix(wall_col, vec3f(0.68, 0.52, 0.22), win_fade);
                                wall_n = normalize(mix(wall_n, n, win_fade));
                                wall_rough = mix(wall_rough, 0.24, win_fade);
                                wall_metal = 0.86 * win_fade;
                                wall_ao = mix(wall_ao, mix(0.55, 0.92, sun_lit), win_fade);
                            } else {
                                let shade_p = select(select(1.0, 0.88, in_panel), 0.78, in_mould);
                                wall_col = mix(wall_col, d_col * shade_p, win_fade);
                                wall_n = normalize(mix(wall_n, door_n, win_fade));
                                wall_rough = mix(wall_rough, 0.36, win_fade);
                                wall_ao = mix(wall_ao, mix(0.46, 0.88, sun_lit) * select(1.0, 0.90, in_mould), win_fade);
                            }
                        }
                    }
                }
            }
        } else {
            // Classic Welsh / Georgian / Medieval Recessed Window with 3D Raymarched Stone Reveal, Sills, Lintels, and 3D Interior Mapping
            let win_hw = select(min(0.52, bay_w * 0.28), min(0.36, bay_w * 0.24), style == 5);
            let y_bot = select(0.26, 0.34, style == 5) * sh;
            let y_top = select(0.80, 0.76, style == 5) * sh;
            let win_yc = 0.5 * (y_bot + y_top);
            let win_hh = max(0.25, 0.5 * (y_top - y_bot));
            let wy = vy - win_yc;

            let sill_h = 0.115;
            let lintel_h = 0.155;
            let in_sill = abs(bu) < win_hw + 0.085 && wy >= -win_hh - sill_h && wy < -win_hh;
            let under_sill = abs(bu) < win_hw + 0.075 && wy >= -win_hh - sill_h - 0.085 && wy < -win_hh - sill_h;
            let in_lintel = abs(bu) < win_hw + 0.075 && wy > win_hh && wy <= win_hh + lintel_h;
            let in_opening = abs(bu) < win_hw && abs(wy) <= win_hh;

            if (in_sill) {
                let sill_col = select(vec3f(0.46, 0.44, 0.41), vec3f(0.11, 0.08, 0.05), style == 5) * mix(0.94, 1.06, grime);
                let top_shelf = smoothstep(-win_hh - 0.042, -win_hh, wy);
                let bot_lip = 1.0 - smoothstep(-win_hh - sill_h, -win_hh - sill_h + 0.028, wy);
                let sill_n = normalize(n + b_dir * (top_shelf * 0.52 - bot_lip * 0.42));
                wall_col = mix(wall_col, sill_col * mix(0.94, 1.08, top_shelf), win_fade);
                wall_n = normalize(mix(wall_n, sill_n, win_fade));
                wall_rough = mix(wall_rough, 0.72, win_fade);
                wall_ao *= mix(1.0, 0.85, bot_lip * win_fade);
            } else if (under_sill) {
                // Projecting stone sill drip shadow and subtle rainwater streak beneath sill corners
                let drip = 1.0 - smoothstep(-win_hh - sill_h - 0.085, -win_hh - sill_h, wy);
                let sun_high = clamp(dot(F.sun, b_dir), 0.0, 1.0);
                wall_ao *= mix(0.62, 1.0, clamp(drip + (1.0 - sun_high) * 0.45, 0.0, 1.0));
            } else if (in_lintel) {
                let lintel_col = select(vec3f(0.41, 0.39, 0.36), vec3f(0.10, 0.07, 0.045), style == 5) * mix(0.94, 1.06, grime);
                let bot_lip = 1.0 - smoothstep(win_hh, win_hh + 0.032, wy);
                let top_lip = smoothstep(win_hh + lintel_h - 0.028, win_hh + lintel_h, wy);
                // Subtle stone voussoir joints on Georgian / Victorian brick facades
                let voussoir = select(0.0, (1.0 - smoothstep(0.005, 0.018, abs(fract((bu + win_hw) / 0.21) - 0.5) * 0.21)) * detail_fade, style == 3);
                wall_col = mix(wall_col, lintel_col * mix(1.0, 0.80, voussoir), win_fade);
                wall_n = normalize(mix(wall_n, normalize(n + b_dir * (top_lip * 0.32 - bot_lip * 0.46)), win_fade));
                wall_rough = mix(wall_rough, 0.74, win_fade);
                wall_ao *= mix(1.0, 0.82, bot_lip * win_fade);
            } else if (in_opening) {
                // Ray-box intersection into 18 cm recessed masonry reveal
                let reveal_d = select(0.18, 0.13, style == 5) * mix(0.35, 1.0, detail_fade);
                let tu = select(1e5, (select(-win_hw, win_hw, du_dz > 0.0) - bu) / du_dz, abs(du_dz) > 1e-4);
                let ty = select(1e5, (select(-win_hh, win_hh, dy_dz > 0.0) - wy) / dy_dz, abs(dy_dz) > 1e-4);
                let t_hit = min(min(max(tu, 0.0), max(ty, 0.0)), reveal_d);

                if (t_hit < reveal_d - 1e-4 && detail_fade > 0.04) {
                    // Camera ray hit the 3D stone window reveal jamb, top lintel soffit, or inner stone sill!
                    let hit_side = tu < ty;
                    let arris = 1.0 - smoothstep(0.0, 0.028, t_hit);
                    let rev_raw = select(-sign(dy_dz) * b_dir, -sign(du_dz) * t_dir, hit_side);
                    let rev_n = normalize(mix(rev_raw, n, arris * 0.42));
                    let z_frac = t_hit / max(reveal_d, 1e-3);
                    let hit_u = bu + du_dz * t_hit;
                    let hit_y = wy + dy_dz * t_hit;
                    let sun_open = select(0.38,
                        smoothstep(win_hw + 0.015, win_hw - 0.025, abs(hit_u + sun_u_slope * t_hit))
                        * smoothstep(win_hh + 0.015, win_hh - 0.025, abs(hit_y + sun_y_slope * t_hit)),
                        sun_n > 0.02);
                    let rev_col = select(mix(wall_col * 0.92, vec3f(0.45, 0.43, 0.40), 0.45), vec3f(0.10, 0.07, 0.045), style == 5);
                    wall_col = mix(wall_col, rev_col, win_fade);
                    wall_n = normalize(mix(wall_n, rev_n, win_fade));
                    wall_rough = mix(wall_rough, 0.80, win_fade);
                    wall_ao = mix(wall_ao, mix(0.44, 0.88, 1.0 - z_frac * 0.55) * mix(0.55, 1.0, sun_open), win_fade);
                } else {
                    // Camera ray reached the inset sash window frame and glass plane at depth reveal_d
                    let bu_w = bu + du_dz * reveal_d;
                    let wy_w = wy + dy_dz * reveal_d;
                    let sun_reveal = select(0.42,
                        smoothstep(win_hw + 0.02, win_hw - 0.035, abs(bu_w + sun_u_slope * reveal_d))
                        * smoothstep(win_hh + 0.02, win_hh - 0.035, abs(wy_w + sun_y_slope * reveal_d)),
                        sun_n > 0.02);

                    let fw = 0.068;
                    let in_glass_box = abs(bu_w) < win_hw - fw && abs(wy_w) < win_hh - fw;
                    // Box-sash meeting rail at wy_w = 0 (upper sash steps forward 2.5 cm over lower sash)
                    let on_meeting = abs(wy_w) < 0.024;
                    let on_vbar = detail_fade > 0.05 && abs(bu_w) < 0.017;
                    let sub_y = abs(abs(wy_w) - win_hh * 0.50);
                    let on_hbar = detail_fade > 0.08 && style <= 3 && win_hh > 0.58 && sub_y < 0.014;
                    let frame_col = select(vec3f(0.80, 0.79, 0.76), vec3f(0.12, 0.09, 0.06), style == 5);

                    if (!in_glass_box || on_meeting || on_vbar || on_hbar) {
                        let fm = select(win_fade, win_fade * detail_fade, in_glass_box && !on_meeting);
                        let bevel_y = select(0.0, select(-0.35, 0.35, wy_w > 0.0), on_meeting);
                        let frame_n = normalize(n + b_dir * bevel_y);
                        wall_col = mix(wall_col, frame_col, fm);
                        wall_n = normalize(mix(wall_n, frame_n, fm));
                        wall_rough = mix(wall_rough, 0.38, fm);
                        wall_ao = mix(wall_ao, mix(0.46, 0.90, sun_reveal), fm);
                    } else {
                        // Polished float glass + 3D Interior Mapping ray-box virtual room behind the pane
                        let sash_shadow = select(mix(0.74, 1.0, smoothstep(-0.09, -0.024, -wy_w)), 1.0, wy_w > -0.024);

                        // Virtual 2.6 x 2.5 x 2.8 m interior room in window-local metres
                        let room_hw = 1.25;
                        let room_hh = 1.25;
                        let room_d = 2.65;
                        let tx_r = select(1e5, (select(-room_hw, room_hw, du_dz > 0.0) - bu_w) / du_dz, abs(du_dz) > 1e-4);
                        let ty_r = select(1e5, (select(-room_hh, room_hh, dy_dz > 0.0) - wy_w) / dy_dz, abs(dy_dz) > 1e-4);
                        let tz_r = min(min(max(tx_r, 0.05), max(ty_r, 0.05)), room_d);
                        let rx = bu_w + du_dz * tz_r;
                        let ry = wy_w + dy_dz * tz_r;

                        let hit_ceil = ty_r < tx_r && ty_r < room_d && dy_dz > 0.0;
                        let hit_floor = ty_r < tx_r && ty_r < room_d && dy_dz < 0.0;
                        let hit_wall = tx_r <= ty_r && tx_r < room_d;

                        let depth_atten = exp(-tz_r * 0.58);
                        var room_surf = mix(vec3f(0.11, 0.105, 0.095), vec3f(0.15, 0.135, 0.115), cell_h2); // back plaster wall
                        if (hit_ceil) {
                            room_surf = vec3f(0.19, 0.185, 0.175);
                        } else if (hit_floor) {
                            room_surf = vec3f(0.065, 0.046, 0.030);
                        } else if (hit_wall) {
                            // Side wall catches oblique daylight near the window!
                            room_surf = mix(vec3f(0.14, 0.13, 0.115), vec3f(0.18, 0.15, 0.12), cell_h) * (1.15 + 0.45 * depth_atten);
                        }
                        var int_col = room_surf * (0.20 + 0.72 * depth_atten) * mix(0.65, 1.0, sun_reveal) * sash_shadow;

                        // Translucent net/linen curtains near side jambs in ~34% of residential windows
                        let glass_hw = max(win_hw - fw, 0.12);
                        let curtain_edge = abs(bu_w) / glass_hw;
                        let has_curtain = style != 4 && style != 5 && cell_h > 0.66 && curtain_edge > 0.48;
                        if (has_curtain) {
                            let pleat = 0.88 + 0.12 * sin(bu_w * 58.0 + cell_h * 6.28);
                            let c_mix = smoothstep(0.48, 0.62, curtain_edge) * 0.82;
                            int_col = mix(int_col, vec3f(0.24, 0.23, 0.205) * pleat * mix(0.55, 1.0, sun_reveal), c_mix);
                        }

                        wall_col = mix(wall_col, int_col, win_fade);
                        // Slight micro-imperfection tilt per window pane so grazing sky reflections shimmer alive across terrace rows
                        let pane_tilt = (vec2f(cell_h, cell_h2) - 0.5) * 0.018;
                        let glass_n = normalize(n + t_dir * pane_tilt.x + b_dir * pane_tilt.y);
                        wall_n = normalize(mix(wall_n, glass_n, win_fade));
                        wall_rough = mix(wall_rough, select(0.045, 0.16, has_curtain), win_fade);
                        // Keep exterior AO from reveal sun shadow only so pbr_lit preserves crisp exterior sky reflections!
                        wall_ao = mix(wall_ao, mix(0.64, 0.96, sun_reveal), win_fade);

                        // Warm interior ceiling/table lamp falloff in ~18% of rooms (brightens naturally toward dusk)
                        if (cell_h < 0.18) {
                            let dusk = 1.0 - smoothstep(0.16, 0.62, dot(F.sun, up));
                            let bulb_glow = exp(-length(vec2f(rx * 0.7, ry - 0.35)) * 0.95);
                            wall_emissive = vec3f(0.38, 0.24, 0.10) * mix(0.14, 0.95, dusk) * (0.45 + 0.75 * bulb_glow) * win_fade;
                        }
                    }
                }
            }
        }
    }

    out.albedo = wall_col;
    out.normal = wall_n;
    out.rough = wall_rough;
    out.ao = clamp(wall_ao, 0.28, 1.0);
    out.emissive = wall_emissive;
    out.metallic = wall_metal;
    return out;
}

// Generalizable Procedural Roadway, Raised Granite Curb, Flagstone Sidewalk, Railway & Bridge PBR Shader!
// Encoded when in.emissive.a <= -9.5:
//   - road_width_m = base_rough (> 0.5)
//   - u_m          = uv_h.x (exact cumulative metres along centerline)
//   - v_norm       = uv_h.y (signed cross-section: |v|<=1 carriageway, 1..1.14 curb, 1.14..2.0 sidewalk, >2 verge skirt)
//   - flags        = uv_h.z (0=residential/local, 1=main urban/A-road with markings, 2=bridge deck)
//   - code         = round(-style_f): 10=UK Asphalt+Sidewalks, 11=Historic Cobble+Sidewalks, 12=Roman Via, 13=Narrow-Gauge Rail, 14=Bridge Stone Parapet
fn shade_roadway_surface(
    rel: vec3f, n: vec3f, up: vec3f,
    base_albedo: vec3f, road_width_m: f32, style_f: f32, uv_h: vec3f,
) -> PropDetail {
    var out = PropDetail(base_albedo, n, 0.84, 1.0, vec3f(0.0), 0.0);
    let dist = length(rel);
    let code = i32(round(-style_f));
    let u_m = uv_h.x;
    let v_norm = uv_h.y;
    let av = abs(v_norm);
    let hw = max(road_width_m * 0.5, 1.0);
    let v_m = v_norm * hw;
    let av_m = abs(v_m);
    let flags = uv_h.z;

    let ref_ax = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t_dir = normalize(cross(ref_ax, n));
    let b_dir = normalize(cross(n, t_dir));
    let detail_fade = 1.0 - smoothstep(55.0, 185.0, dist);
    let mark_fade = 1.0 - smoothstep(280.0, 720.0, dist);

    // 14: Continuous Dressed-Stone Bridge Parapet & Viaduct Fascia (zero discrete Lego boxes!)
    if (code == 14) {
        let uv_pbr = vec2f(u_m * 0.28, v_norm * 0.32);
        let mip = clamp(log2(max(1.0, dist * 0.07)) - 0.5, 0.0, 7.0);
        let tex_col = textureSampleLevel(pbr_albedo, pbr_sampler, uv_pbr, 5, mip).rgb;
        let tex_n   = textureSampleLevel(pbr_normal, pbr_sampler, uv_pbr, 5, mip).xyz * 2.0 - 1.0;
        let tex_arm = textureSampleLevel(pbr_arm, pbr_sampler, uv_pbr, 5, mip);
        let is_cap = dot(n, up) > 0.65;
        let cap_joint = select(1.0, 0.78, is_cap && fract(u_m / 1.15) < 0.045 * detail_fade);
        let stone_base = select(base_albedo, base_albedo * 1.18, is_cap) * cap_joint;
        let tex_lum = max(0.08, dot(tex_col, vec3f(0.299, 0.587, 0.114)));
        let grime = p_noise3(vec3f(u_m * 0.22, v_norm * 0.45, 0.3));
        out.albedo = stone_base * clamp(tex_col / tex_lum, vec3f(0.65), vec3f(1.35)) * mix(0.84, 1.10, grime);
        let n_pbr = normalize(t_dir * tex_n.x * 0.62 + b_dir * tex_n.y * 0.62 + n);
        out.normal = normalize(mix(n, n_pbr, detail_fade * 0.85));
        out.rough = clamp(mix(0.88, tex_arm.g, 0.75), 0.55, 0.96);
        out.ao = mix(1.0, pow(tex_arm.r, 1.2), 0.80);
        return out;
    }

    // 13: Welsh Highland Narrow-Gauge Railway (Dinorwig slate ballast + timber sleepers + metallic steel rails!)
    if (code == 13) {
        let uv_b = vec2f(u_m, v_m) * 0.55;
        let mip = clamp(log2(max(1.0, dist * 0.14)) - 0.6, 0.0, 7.0);
        let b_col = textureSampleLevel(pbr_albedo, pbr_sampler, uv_b, 4, mip).rgb;
        let b_n   = textureSampleLevel(pbr_normal, pbr_sampler, uv_b, 4, mip).xyz * 2.0 - 1.0;
        let ballast = mix(vec3f(0.085, 0.095, 0.115), b_col * vec3f(0.58, 0.62, 0.72), 0.62);
        var col = ballast;
        var rough = 0.90;
        var met = 0.0;
        var ao = 0.92;
        var out_n = normalize(mix(n, normalize(t_dir * b_n.x * 0.65 + b_n.y * b_dir * 0.65 + n), detail_fade));

        if (av <= 1.05) {
            // Timber sleepers every 0.68 m across gauge
            let sleeper_t = fract(u_m / 0.68);
            if (av_m < 0.72 && sleeper_t < 0.28 && detail_fade > 0.04) {
                let sw = detail_fade;
                col = mix(col, vec3f(0.055, 0.040, 0.028), sw);
                rough = mix(rough, 0.88, sw);
                ao = mix(ao, 0.74, sw);
            }
            // Twin gleaming narrow-gauge steel rails at +-0.32 m from centerline!
            let rail_dist = abs(av_m - 0.32);
            if (rail_dist < 0.055) {
                let rw = 1.0 - smoothstep(0.032, 0.055, rail_dist);
                col = mix(col, vec3f(0.54, 0.56, 0.60), rw);
                rough = mix(rough, 0.24, rw);
                met = mix(met, 0.88, rw);
                out_n = normalize(mix(out_n, up, rw * 0.8));
            }
        } else {
            // Turf embankment verge outside ballast shoulder
            col = mix(ballast * 0.85, vec3f(0.09, 0.12, 0.06), smoothstep(1.05, 1.85, av));
        }
        out.albedo = col;
        out.normal = out_n;
        out.rough = rough;
        out.ao = ao;
        out.metallic = met;
        return out;
    }

    // Buried outer embankment verge (|v| > 1.99): weathered masonry fascia on elevated bridges (flags>=1.5), grassy hillside turf on surface streets!
    if (av > 1.99) {
        if (flags >= 1.5) {
            let s_noise = p_noise3(vec3f(u_m * 0.65, v_m * 0.85, 0.4));
            out.albedo = vec3f(0.16, 0.155, 0.145) * mix(0.84, 1.12, s_noise);
            out.rough = 0.88;
            out.ao = 0.72;
            return out;
        }
        let v_blend = smoothstep(1.99, 2.12, av);
        let g_noise = p_noise3(vec3f(u_m * 0.45, v_m * 0.45, 0.9));
        let verge_col = mix(vec3f(0.18, 0.175, 0.16), vec3f(0.085, 0.125, 0.062) * mix(0.85, 1.15, g_noise), v_blend);
        out.albedo = verge_col;
        out.rough = 0.94;
        out.ao = mix(0.80, 0.96, v_blend);
        return out;
    }

    // Raised Granite Kerbstone (|v| in 1.0 .. 1.14) with 0.90 m mortar joints and bevelled top arris
    if (av > 1.0 && av <= 1.14) {
        let jf = fract(u_m / 0.90);
        let kerb_joint = 1.0 - (1.0 - smoothstep(0.0, 0.036, min(jf, 1.0 - jf) * 0.90)) * 0.42 * detail_fade;
        let k_noise = p_noise3(vec3f(u_m * 3.8, v_m * 6.0, 0.2));
        let kerb_base = select(vec3f(0.32, 0.315, 0.305), vec3f(0.36, 0.33, 0.28), code == 12);
        let gutter_bevel = mix(0.68, 1.06, smoothstep(1.0, 1.06, av));
        let damp_foot = 1.0 - smoothstep(1.0, 1.045, av);
        out.albedo = kerb_base * mix(0.90, 1.10, k_noise) * kerb_joint * gutter_bevel * mix(1.0, 0.78, damp_foot);
        out.rough = mix(0.78, 0.38, damp_foot * 0.75);
        out.ao = mix(0.68, 1.0, smoothstep(1.0, 1.055, av));
        return out;
    }

    // Paved British Concrete / Welsh Slate Flagstone Sidewalk (|v| in 1.14 .. 2.02)
    if (av > 1.14) {
        let sw_m = (av - 1.14) * 1.85;
        let slab_row = floor(sw_m / 0.62);
        let u_stag = u_m + (slab_row - 2.0 * floor(slab_row * 0.5)) * 0.45;
        let fu = fract(u_stag / 0.90);
        let fv = fract(sw_m / 0.62);
        let seam_u = min(fu, 1.0 - fu) * 0.90;
        let seam_v = min(fv, 1.0 - fv) * 0.62;
        let seam_m = min(seam_u, seam_v);
        let in_seam = (1.0 - smoothstep(0.008, 0.024, seam_m)) * detail_fade;
        let slab_id = floor(u_stag / 0.90) * 19.7 + slab_row * 53.3;
        let slab_var = 0.93 + 0.14 * fract(sin(slab_id * 12.9898) * 43758.5453);

        let uv_sw = vec2f(u_m, sw_m) * 0.42;
        let mip_sw = clamp(log2(max(1.0, dist * 0.10)) - 0.6, 0.0, 7.0);
        let sw_n = textureSampleLevel(pbr_normal, pbr_sampler, uv_sw, 2, mip_sw).xyz * 2.0 - 1.0;

        let sw_tone = select(vec3f(0.28, 0.285, 0.280), vec3f(0.25, 0.24, 0.225), code == 11);
        let sw_grain = p_noise3(vec3f(u_m * 7.5, sw_m * 7.5, 0.4));
        let sw_damp = smoothstep(0.58, 0.80, p_noise3(vec3f(u_m * 0.16, sw_m * 0.25, 4.3)));
        var col = sw_tone * slab_var * mix(0.92, 1.08, sw_grain) * mix(1.0, 0.82, sw_damp * 0.65);
        col = mix(col, col * 0.44, in_seam * 0.88);
        // Darken inner sidewalk edge slightly where walls or embankments meet pavement
        let wall_edge_ao = mix(1.0, 0.80, smoothstep(1.86, 2.00, av));
        out.albedo = col;
        out.normal = normalize(mix(n, normalize(t_dir * sw_n.x * 0.36 + b_dir * sw_n.y * 0.36 + n), detail_fade));
        out.rough = mix(mix(0.82, 0.44, sw_damp * 0.65), 0.95, in_seam);
        out.ao = mix(0.96, 0.64, in_seam) * wall_edge_ao;
        return out;
    }

    // === CARRIAGEWAY SURFACES (|v| <= 1.0) ===
    // 11: Historic Photographed Granite Cobblestone / Setts (1890 Victorian, 1315 AD Medieval, Walled Town Pedestrian!)
    if (code == 11) {
        let uv_c = vec2f(u_m, v_m) * 0.54;
        let mip_c = clamp(log2(max(1.0, dist * 0.14)) - 0.6, 0.0, 7.0);
        let c_col = textureSampleLevel(pbr_albedo, pbr_sampler, uv_c, 4, mip_c).rgb;
        let c_n   = textureSampleLevel(pbr_normal, pbr_sampler, uv_c, 4, mip_c).xyz * 2.0 - 1.0;
        let c_arm = textureSampleLevel(pbr_arm, pbr_sampler, uv_c, 4, mip_c);
        let wheel_rut = exp(-pow((av - 0.48) * 5.2, 2.0));
        let gutter = smoothstep(0.86, 1.0, av);
        let grime = p_noise3(vec3f(u_m * 0.18, v_m * 0.24, 0.1));
        out.albedo = c_col * vec3f(0.80, 0.79, 0.78) * mix(0.86, 1.12, grime) * mix(1.0, 0.86, wheel_rut) * mix(1.0, 0.76, gutter);
        out.normal = normalize(mix(n, normalize(t_dir * c_n.x * 0.85 + b_dir * c_n.y * 0.85 + n), detail_fade));
        out.rough = clamp(mix(c_arm.g, 0.58, wheel_rut * 0.45), 0.45, 0.95);
        out.ao = mix(1.0, pow(c_arm.r, 1.25), 0.85) * mix(1.0, 0.76, gutter);
        return out;
    }

    // 12: Roman Via Glareata / Dressed Stone Highway (200 AD Sarn Helen)
    if (code == 12) {
        let uv_r = vec2f(u_m, v_m) * 0.40;
        let mip_r = clamp(log2(max(1.0, dist * 0.10)) - 0.6, 0.0, 7.0);
        let r_col = textureSampleLevel(pbr_albedo, pbr_sampler, uv_r, 4, mip_r).rgb;
        let r_n   = textureSampleLevel(pbr_normal, pbr_sampler, uv_r, 4, mip_r).xyz * 2.0 - 1.0;
        let cart_rut = exp(-pow((av - 0.42) * 5.5, 2.0));
        let edge_wear = smoothstep(0.80, 1.0, av);
        let tone = mix(r_col * vec3f(0.82, 0.76, 0.64), vec3f(0.14, 0.125, 0.095), 0.35 + edge_wear * 0.45);
        out.albedo = tone * mix(1.0, 0.82, cart_rut);
        out.normal = normalize(mix(n, normalize(t_dir * r_n.x * 0.72 + b_dir * r_n.y * 0.72 + n), detail_fade));
        out.rough = mix(0.90, 0.78, cart_rut);
        out.ao = mix(0.96, 0.78, edge_wear);
        return out;
    }

    // 10: Modern UK Rolled Tarmac Asphalt Carriageway + Tire Wear + Crisp UK Lane & Kerb Markings!
    let macro_var = p_noise3(vec3f(u_m * 0.14, v_m * 0.18, 0.2));
    let med_grain = p_noise3(vec3f(u_m * 5.5, v_m * 5.5, 0.7));
    let fine_agg  = p_noise3(vec3f(u_m * 24.0, v_m * 24.0, 1.9));
    let uv_asph = vec2f(u_m, v_m) * 0.65;
    let mip_asph = clamp(log2(max(1.0, dist * 0.16)) - 0.5, 0.0, 7.0);
    let asph_n = textureSampleLevel(pbr_normal, pbr_sampler, uv_asph, 2, mip_asph).xyz * 2.0 - 1.0;

    // Realistic weathered charcoal-slate British asphalt (never flat black, never pale dirt!)
    let agg_mix = mix(0.86, 1.15, med_grain * 0.55 + fine_agg * 0.45);
    var col = vec3f(0.056, 0.060, 0.068) * mix(0.84, 1.18, macro_var) * mix(1.0, agg_mix, detail_fade * 0.85);
    var rough = mix(0.82, 0.90, med_grain);
    var ao = 1.0;

    // Dual lane tire-track polishing and North Wales damp rain-sheen breakup
    let track_a = exp(-pow((av - 0.34) * 7.5, 2.0));
    let track_b = exp(-pow((av - 0.68) * 7.5, 2.0));
    let tire_w = clamp(track_a + track_b, 0.0, 1.0) * smoothstep(3.2, 4.8, road_width_m);
    let damp_noise = p_noise3(vec3f(u_m * 0.085, v_m * 0.14, 3.1)) * 0.64 + p_noise3(vec3f(u_m * 0.29, v_m * 0.36, 6.7)) * 0.36;
    let damp_patch = smoothstep(0.50, 0.76, damp_noise + tire_w * 0.10);
    col *= mix(1.0, 0.84, tire_w) * mix(1.0, 0.70, damp_patch * 0.78);
    rough = mix(rough, 0.48, tire_w * 0.85);
    rough = mix(rough, 0.19, damp_patch * 0.82);

    // Shadowed kerb drainage gutter channel + periodic recessed cast-iron storm drain grates every 18 m
    let gutter_w = smoothstep(0.89, 1.0, av);
    let gutter_film = gutter_w * smoothstep(0.36, 0.72, damp_noise);
    col *= mix(1.0, 0.70, gutter_w);
    rough = mix(rough, 0.36, gutter_w * 0.70);
    rough = mix(rough, 0.11, gutter_film * 0.85);
    ao *= mix(1.0, 0.70, gutter_w);
    let drain_u = abs(fract(u_m / 18.0) - 0.5) * 18.0;
    if (detail_fade > 0.05 && drain_u < 0.24 && av_m > hw - 0.42 && av_m < hw - 0.08) {
        let bar = step(0.45, fract(u_m * 16.0));
        col = mix(col, select(vec3f(0.015, 0.018, 0.022), vec3f(0.11, 0.12, 0.13), bar > 0.5), detail_fade);
        rough = mix(rough, 0.42, detail_fade);
    }

    // Crisp UK Highway Paint Markings (weathered naturally with asphalt aggregate)
    let paint_wear = mix(0.80, 1.0, med_grain);
    let paint_w = mark_fade * paint_wear;
    if (paint_w > 0.02 && road_width_m >= 5.0) {
        // Dashed UK white centerline (3.0 m paint / 4.5 m gap)
        let dash_on = smoothstep(0.02, 0.05, fract(u_m / 7.5)) * (1.0 - smoothstep(0.38, 0.41, fract(u_m / 7.5)));
        let center_line = (1.0 - smoothstep(0.055, 0.095, av_m)) * dash_on;
        if (center_line > 0.01) {
            col = mix(col, vec3f(0.76, 0.77, 0.74), center_line * paint_w * 0.92);
            rough = mix(rough, 0.72, center_line * paint_w);
        }
        // Subtle UK double-yellow kerb waiting lines on urban main streets (flags >= 0.8) OR crisp white A-road edge lines!
        if (flags >= 0.8 && road_width_m >= 5.6) {
            let y1 = 1.0 - smoothstep(0.032, 0.058, abs(av_m - (hw - 0.18)));
            let y2 = 1.0 - smoothstep(0.032, 0.058, abs(av_m - (hw - 0.34)));
            let yel = max(y1, y2) * detail_fade;
            if (yel > 0.01) {
                col = mix(col, vec3f(0.68, 0.52, 0.09), yel * 0.88);
                rough = mix(rough, 0.68, yel);
            }
        }
        if (road_width_m >= 7.2) {
            let edge_l = (1.0 - smoothstep(0.045, 0.085, abs(av_m - (hw - 0.42)))) * mark_fade;
            col = mix(col, vec3f(0.72, 0.73, 0.70), edge_l * 0.65);
        }
    }

    var norm_amp : f32 = 0.28;
    if (damp_patch > 0.45 || gutter_film > 0.35) {
        norm_amp *= mix(1.0, 0.25, max(damp_patch, gutter_film));
    }
    out.albedo = col;
    out.normal = normalize(mix(n, normalize(t_dir * asph_n.x * norm_amp + b_dir * asph_n.y * norm_amp + n), detail_fade));
    out.rough = rough;
    out.ao = ao;
    return out;
}

// World-locked triplanar real photographed CC0 PBR sampling (Poly Haven texture_2d_array: limestone, sandstone,
// Roman masonry, Welsh slate roofs, terracotta tegulae, oak planks, red brick, cobbles & bark) + tangent-space normal maps.
fn detail_prop_surface(rel: vec3f, view: vec3f, n: vec3f, up: vec3f, base_albedo: vec3f, base_rough: f32, metallic: f32, emissive: vec3f) -> PropDetail {
    if (metallic <= -9.5) {
        return shade_roadway_surface(rel, n, up, base_albedo, base_rough, metallic, emissive);
    }
    if (metallic < -0.5) {
        return shade_architectural_facade(rel, view, n, up, base_albedo, base_rough, metallic, emissive);
    }
    var out = PropDetail(base_albedo, n, base_rough, 1.0, vec3f(0.0), metallic);
    if (metallic > 0.30 || base_rough < 0.55 || dot(emissive, emissive) > 0.05) { return out; }

    let dist = length(rel);
    let fade = 1.0 / (1.0 + dist * 0.0022);
    if (fade < 0.02) { return out; }

    // Planet-locked tangent frame (east, up, north) at 64 m wrap — sub-millimetre stable everywhere
    let w_mod = rel + F.eye_rest + vec3f(F.eye_at & vec3i(16383)) * F.unit;
    let ref_ax = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(up.y) > 0.9);
    let tx = normalize(cross(ref_ax, up));
    let tz = normalize(cross(up, tx));
    let px = dot(w_mod, tx);
    let py = dot(w_mod, up);
    let pz = dot(w_mod, tz);

    let slope_up = dot(n, up);
    let lum = dot(base_albedo, vec3f(0.299, 0.587, 0.114));
    let is_foliage = base_albedo.g > base_albedo.r * 1.04 && base_albedo.g > base_albedo.b * 1.45;
    let is_terracotta = base_albedo.r > 0.28 && base_albedo.r > base_albedo.g * 2.2 && base_albedo.r > base_albedo.b * 3.0;
    let is_red_brick = base_albedo.r > 0.16 && base_albedo.r <= 0.28 && base_albedo.r > base_albedo.g * 2.1;
    let is_wood = base_albedo.r < 0.175 && base_albedo.r > base_albedo.b * 1.65 && base_albedo.g > base_albedo.b * 1.25 && !is_foliage && !is_terracotta && !is_red_brick;
    let is_slate_roof = (slope_up > 0.25 && slope_up < 0.96 && !is_foliage && !is_wood)
        || (slope_up > 0.50 && base_rough >= 0.70 && base_rough <= 0.80 && metallic >= 0.03);

    // 1) Organic Dappled Leaf Foliage fallback (for any non-instanced bushes/hedges)
    if (is_foliage) {
        let lp = vec3f(px, py, pz);
        let c1 = p_noise3(lp * 1.8);
        let c2 = p_noise3(lp * 5.2 + vec3f(7.1, 2.3, 4.7));
        let cluster = c1 * 0.55 + c2 * 0.45;
        let sun_top = smoothstep(-0.35, 0.85, slope_up);
        let leaf_tint = mix(vec3f(0.68, 0.74, 0.56), vec3f(1.30, 1.28, 0.86), smoothstep(0.20, 0.82, cluster)) * mix(0.78, 1.15, sun_top);
        out.albedo = base_albedo * mix(vec3f(1.0), leaf_tint, 0.78 * fade);
        out.ao = mix(0.75, 1.0, cluster);
        return out;
    }

    // Triplanar surface coordinates & tangent basis (T, B, N)
    let use_z = abs(dot(n, tx)) > abs(dot(n, tz));
    let on_top = abs(slope_up) > 0.65;
    let h_axis = select(tx, tz, use_z);
    let face_u = select(select(px, pz, use_z), px, on_top);
    let face_v = select(py, pz, on_top);
    let t_dir = normalize(select(h_axis, tx, on_top) - n * dot(select(h_axis, tx, on_top), n));
    let b_dir = normalize(cross(n, t_dir));

    // Select real photographed Poly Haven PBR texture array layer & physical world tile scale (metres^-1)
    var layer : i32 = 5;    // default: castle_brick_02_white (Anglesey limestone)
    var tile_s : f32 = 0.28;
    var tint_mix : f32 = 0.72;

    if (is_wood) {
        layer = 10;         // brown_planks_05 (weathered oak timber)
        tile_s = 0.42;
        tint_mix = 0.55;
    } else if (is_slate_roof) {
        if (is_terracotta) {
            layer = 9;      // clay_roof_tiles_02 (Roman tegulae)
            tile_s = 0.45;
            tint_mix = 0.45;
        } else {
            layer = 8;      // castle_wall_slates tinted cleanly to deep North Wales Penrhyn/Dinorwig blue-grey slate!
            tile_s = 0.56;
            tint_mix = 0.90;
        }
    } else if (on_top) {
        layer = 4;          // cobblestone_02 (stone cobble roads & battlement flags)
        tile_s = 0.38;
        tint_mix = 0.55;
    } else if (is_red_brick) {
        layer = 11;         // castle_brick_02_red (Victorian brickwork)
        tile_s = 0.34;
        tint_mix = 0.45;
    } else if (lum < 0.08) {
        layer = 8;
        tile_s = 0.40;
        tint_mix = 0.90;
    } else if (lum < 0.21) {
        layer = 6;          // large_sandstone_blocks_01 (Edwardian brown sandstone bands & plinths)
        tile_s = 0.17;
        tint_mix = 0.62;
    } else if (base_albedo.r > base_albedo.b * 1.45 && lum < 0.40) {
        layer = 7;          // medieval_blocks_02 (Roman Segontium masonry)
        tile_s = 0.22;
        tint_mix = 0.48;
    } else {
        layer = 5;          // castle_brick_02_white (Anglesey limestone ashlar)
        tile_s = 0.17;
        tint_mix = 0.54;
    }

    let uv = vec2f(face_u, -face_v) * tile_s;
    let mip = clamp(log2(max(1.0, dist * tile_s * 0.24)) - 0.75, 0.0, 8.0);
    let grime = p_noise3(vec3f(px, py, pz) * 0.22);
    let stoch = p_noise3(vec3f(px, py, pz) * 0.36 + vec3f(5.3, 2.1, 9.4));
    let pbr = sample_pbr_stochastic(uv, layer, mip, stoch);
    let tex_col = pbr.col;
    let tex_n   = pbr.n;
    let tex_arm = pbr.arm;

    // Subtle macro weathering grime so long castle curtains and fort walls never repeat uniformly
    let weather = mix(0.80, 1.14, grime);
    let tex_lum = max(0.08, dot(tex_col, vec3f(0.299, 0.587, 0.114)));
    let guided = mix(tex_col, base_albedo * clamp(tex_col / tex_lum, vec3f(0.50), vec3f(1.70)), tint_mix) * weather;

    out.albedo = mix(base_albedo, guided, 0.94 * fade);
    let n_pbr = normalize(t_dir * tex_n.x * 1.25 + b_dir * tex_n.y * 1.25 + n * max(tex_n.z, 0.25));
    out.normal = normalize(mix(n, n_pbr, 0.88 * fade));
    out.rough = clamp(mix(base_rough, tex_arm.g, 0.82 * fade), 0.30, 0.98);
    out.ao = clamp(mix(1.0, pow(clamp(tex_arm.r, 0.0, 1.0), 1.35), 0.88 * fade), 0.32, 1.0);
    return out;
}

// World-locked capillary ripple height & gradient modulo 64m (sub-millimetre stable anywhere on Earth).
fn water_wave_grad(p: vec2f, t: f32, flow2: vec2f) -> vec2f {
    let speed = max(length(flow2), 0.25);
    let dir = select(vec2f(1.0, 0.0), flow2 / speed, length(flow2) > 0.05);
    let perp = vec2f(-dir.y, dir.x);
    let u = dot(p, dir);
    let v = dot(p, perp);
    var g = vec2f(0.0);
    // Four travelling capillary/gravity wave octaves
    let p1 = u * 1.15 + v * 0.35 - t * (1.8 + speed * 0.7);
    let p2 = u * 2.40 - v * 1.65 - t * (2.6 + speed * 0.9);
    let p3 = u * 5.20 + v * 4.30 - t * (4.1 + speed * 1.1);
    let p4 = u * 9.80 - v * 8.10 - t * (5.9 + speed * 1.3);
    g += vec2f(1.15, 0.35) * cos(p1) * 0.032;
    g += vec2f(2.40, -1.65) * cos(p2) * 0.020;
    g += vec2f(5.20, 4.30) * cos(p3) * 0.011;
    g += vec2f(9.80, -8.10) * cos(p4) * 0.006;
    return dir * g.x + perp * g.y;
}

@fragment
fn fs_main(in: PropOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (in.cz < F.near) { discard; }

    let px = vec2i(in.pos.xy);
    let terrain_pix = textureLoad(terrain_pic, px, 0);
    let terrain_near = terrain_pix.a;
    // Roads & sidewalks (colour.a >= 0, emissive.a <= -9.5) sit close to 1 m LiDAR splats whose f16 depth oscillates at
    // shallow walking angles; give road fragments a small grazing-angle bias against terrain_pic ONLY
    // (real hills/cliffs still occlude roads cleanly, and hardware depth32float is untouched for prop-vs-prop).
    let is_road_frag = in.colour.a >= 0.0 && in.emissive.a <= -9.5;
    let occ_cz = select(in.cz, max(F.near, in.cz - (0.42 + in.cz * 0.015)), is_road_frag);
    let my_near = min((1.0 / occ_cz) * F.deep, 60000.0);
    // Pixel-accurate occlusion behind Gaussian splat mountains, cliffs, boulders & pebbles
    if (terrain_near > 0.0 && my_near < terrain_near) { discard; }

    let view = normalize(in.rel);
    var n = normalize(in.normal);
    if (!front) { n = -n; }

    // === ANIMATED PHYSICALLY-SHADED ALPINE WATER (colour.a < 0.0) ===
    if (in.colour.a < 0.0) {
        let from_middle = in.rel - F.middle;
        let up = normalize(from_middle);
        let high = max(0.0, length(from_middle) * 0.001 - SEA);
        let sun_mu = dot(F.sun, up);
        var sun = SUN_POWER * sun_through(high, sun_mu);
        if (sun.x > 0.0 && (F.flags & NO_SHADOWS) == 0u) {
            sun *= sun_free(in.rel, n, 0.12, 12u);
        }

        // Exact water depth in metres above mote's real submerged Gaussian-splat riverbed!
        let terrain_z = select(in.cz + 18.0, F.deep / max(terrain_near, 1e-6), terrain_near > 0.0);
        let ray_depth = max(0.0, terrain_z - in.cz);
        let vertical_depth = ray_depth * max(0.18, abs(dot(view, n)));

        // Tangent frame for world-locked animated ripples
        let ref_axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
        let tx = normalize(cross(ref_axis, n));
        let tz = normalize(cross(n, tx));
        // Modulo-64m world-locked coordinate (zero 32-bit jitter at 6,371 km!)
        let w_mod = in.rel + F.eye_rest + vec3f(F.eye_at & vec3i(16383)) * F.unit;
        let p2 = vec2f(dot(w_mod, tx), dot(w_mod, tz));
        let flow2 = vec2f(dot(in.emissive.xyz, tx), dot(in.emissive.xyz, tz));
        let flow_speed = length(in.emissive.xyz);
        let dist_fade = 1.0 / (1.0 + in.cz * 0.008);
        let wg = water_wave_grad(p2, F.time, flow2) * (0.75 + 0.55 * min(flow_speed, 2.5)) * dist_fade;
        let wn = normalize(n - tx * wg.x - tz * wg.y);

        // Sky dome reflection + Real Screen-Space Reflections of Caernarfon Castle, Rigged Ships & Clouds!
        let at = inset(vec2f((sun_mu + 0.3) / 1.3, sqrt(clamp(high / AIR, 0.0, 1.0))), vec2f(128.0, 16.0));
        let base = textureSampleLevel(whole, level_, at, 0, 0.0).rgb + PROP_NIGHT;
        let rise = textureSampleLevel(whole, level_, at, 1, 0.0).rgb;
        let side = textureSampleLevel(whole, level_, at, 2, 0.0).rgb;
        let sunward = normalize(F.sun - up * sun_mu + up * 1e-5);
        let sky = sky_on(in.rel, wn, sunward, base, rise, side);
        let refl = reflect(view, wn);
        let refl_up = max(dot(refl, up), 0.0);
        var env_refl = max(base + rise * refl_up + side * dot(refl, sunward), vec3f(0.0)) * mix(0.45, 1.0, sky.share);

        // 14-step jittered exponential Screen-Space Reflection raymarch into scene_copy (zero horizontal banding!)
        let axis = axis_of(F);
        let ign = fract(52.9829189 * fract(0.06711056 * in.pos.x + 0.00583715 * in.pos.y));
        var ssr_hit = false;
        var ssr_col = env_refl;
        var ssr_w = 0.0;
        let refl_flat = normalize(reflect(view, n) + (wn - n) * 0.58);
        var prev_uv = in.pos.xy / vec2f(F.width, F.height);
        var prev_gap = -1.0;
        for (var k = 0; k < 14; k++) {
            let t_step = 2.0 * pow(1.44, f32(k) + ign);
            let q = in.rel + refl_flat * t_step;
            let qz = dot(q, F.ahead);
            if (qz <= F.near) { continue; }
            let qx = dot(q, F.right);
            let qy = dot(q, F.up);
            let sx = axis.x + (qx / qz) * F.focal;
            let sy = axis.y - (qy / qz) * F.focal;
            let u = sx / F.width;
            let v_uv = sy / F.height;
            if (u < 0.01 || u > 0.99 || v_uv < 0.01 || v_uv > 0.98 || sy >= in.pos.y - 1.5) { continue; }
            let cur_uv = vec2f(u, v_uv);
            let sc = textureSampleLevel(scene_copy, level_, cur_uv, 0.0);
            let q_near = min((1.0 / qz) * F.deep, 60000.0);
            let gap = sc.a - q_near * 0.84;
            if (sc.a > 0.0 && gap >= 0.0 && sc.a < q_near * 3.8) {
                var hit_rgb = sc.rgb;
                if (k > 0 && prev_gap < 0.0) {
                    let t_sec = clamp(-prev_gap / max(gap - prev_gap, 1e-4), 0.0, 1.0);
                    let ref_uv = mix(prev_uv, cur_uv, t_sec);
                    let sc_ref = textureSampleLevel(scene_copy, level_, ref_uv, 0.0);
                    if (sc_ref.a > 0.0) { hit_rgb = sc_ref.rgb; }
                }
                let edge_fade = smoothstep(0.01, 0.09, u) * smoothstep(0.99, 0.91, u) * smoothstep(0.01, 0.08, v_uv);
                ssr_col = hit_rgb;
                ssr_w = edge_fade * 0.78;
                ssr_hit = true;
                break;
            }
            prev_uv = cur_uv;
            prev_gap = gap;
        }
        if (!ssr_hit) {
            let sky_q = in.rel + refl_flat * 4000.0;
            let qz = dot(sky_q, F.ahead);
            if (qz > F.near) {
                let sx = axis.x + (dot(sky_q, F.right) / qz) * F.focal;
                let sy = axis.y - (dot(sky_q, F.up) / qz) * F.focal;
                let u = sx / F.width;
                let v_uv = sy / F.height;
                if (u > 0.02 && u < 0.98 && v_uv > 0.01 && v_uv < 0.92) {
                    let sc = textureSampleLevel(scene_copy, level_, vec2f(u, v_uv), 0.0);
                    if (sc.a <= 0.0001) {
                        ssr_col = sc.rgb;
                        ssr_w = 0.76 * smoothstep(0.02, 0.12, u) * smoothstep(0.98, 0.88, u);
                    }
                }
            }
        }
        let sky_refl = mix(env_refl, ssr_col, ssr_w);

        // Sun specular sparkles across the flowing water
        let v = -view;
        let h = normalize(F.sun + v);
        let nv = max(dot(wn, v), 0.01);
        let nh = max(dot(wn, h), 0.0);
        let nl = max(dot(wn, F.sun), 0.0);
        let fresnel = 0.02 + 0.98 * pow(clamp(1.0 - nv, 0.0, 1.0), 5.0);
        let rough_w = 0.055 + 0.04 * min(flow_speed, 2.0);
        let a2 = rough_w * rough_w * rough_w * rough_w;
        let denom = nh * nh * (a2 - 1.0) + 1.0;
        let glint = sun * nl * min(a2 / (3.14159 * denom * denom) * 0.25, 28.0);

        // Beer-Lambert depth absorption over the real submerged Gaussian-splat riverbed!
        let clarity = max(in.emissive.a, 0.35);
        let absorb = exp(-vertical_depth * vec3f(1.35, 0.48, 0.30) / clarity);
        // Deep water volume scatter tinted by albedo (`in.colour.rgb`)
        let deep_scatter = in.colour.rgb * (sun * max(dot(n, F.sun), 0.0) * 0.28 + sky.light / PI * 0.85);
        let bed_col = terrain_pix.rgb * mix(vec3f(0.58, 0.65, 0.70), vec3f(1.0), exp(-vertical_depth * 0.6));
        let under = mix(deep_scatter, bed_col, absorb);

        // Smooth outer-edge AND altitude handoff for inner Beer-Lambert estuary water into unified Planetary Ocean!
        let dist_water_fade = 1.0 - smoothstep(1800.0, 4200.0, in.cz);
        let mesh_alpha = clamp(-in.colour.a, 0.0, 1.0) * dist_water_fade;
        // Animated shoreline & boulder-wrap foam wherever real Gaussian-splat stones approach the surface
        let foam_noise = 0.5 + 0.5 * sin(p2.x * 4.5 + p2.y * 3.7 - F.time * (2.5 + flow_speed)) * cos(p2.x * 7.1 - p2.y * 6.3 + F.time * 1.9);
        let shore_foam = (1.0 - smoothstep(0.02, 0.26 + 0.14 * foam_noise, vertical_depth)) * smoothstep(0.001, 0.02, vertical_depth);
        let rapid_foam = smoothstep(1.35, 3.2, flow_speed) * smoothstep(0.52, 0.88, foam_noise) * 0.55;
        let foam = clamp(shore_foam * 0.85 + rapid_foam, 0.0, 0.92) * mesh_alpha;
        let foam_lit = vec3f(0.86, 0.90, 0.93) * (sun * nl * 0.3183 + sky.light / PI);

        let water_col = mix(under, sky_refl, fresnel) + glint;
        let final_water = mix(water_col, foam_lit, foam);
        // Feather razor-thin edge smoothly onto the bank AND dissolve cleanly into Planetary Ocean at open-water edges
        let edge_alpha = smoothstep(0.0, 0.045, vertical_depth) * mesh_alpha;
        let blended = mix(terrain_pix.rgb, apply_haze(in.rel, in.pos.xy, view, final_water), edge_alpha);
        return vec4f(blended, my_near);
    }

    // === OPAQUE PBR PROPS, ARCHITECTURE, ROADS, FLORA, VEHICLES ===
    let up_prop = normalize(in.rel - F.middle);
    let is_procedural_uv = in.emissive.a < -0.5;
    let det = detail_prop_surface(in.rel, view, n, up_prop, in.colour.rgb, in.colour.a, in.emissive.a, in.emissive.rgb);
    let albedo = det.albedo;
    let rough = det.rough;
    let emissive = select(in.emissive.rgb, det.emissive, is_procedural_uv);
    let metallic = select(in.emissive.a, det.metallic, is_procedural_uv);
    var prop_ao = det.ao;
    // Screen-Space Ground Contact AO where masonry walls, bridge piers & houses meet mote's terrain!
    if (terrain_near > 0.0) {
        let depth_gap = (my_near - terrain_near) / max(my_near, 1e-4);
        prop_ao *= mix(0.54, 1.0, smoothstep(0.0, 0.036, depth_gap));
    }
    n = det.normal;

    var hdr : vec3f;
    if ((F.flags & PLAIN_LIGHT) != 0u) {
        let up = normalize(in.rel - F.middle);
        let around = mix(vec3f(0.10, 0.09, 0.08), vec3f(0.30, 0.38, 0.52), dot(n, up) * 0.5 + 0.5) * prop_ao;
        let mirrored = sky_seen(reflect(view, n), 1.0 - smoothstep(0.1, 0.4, max(rough, 0.05))) * prop_ao;
        hdr = pbr_lit(albedo, n, rough, metallic, view, SUNLIGHT, around, mirrored) + emissive;
    } else {
        let from_middle = in.rel - F.middle;
        let up = normalize(from_middle);
        let high = max(0.0, length(from_middle) * 0.001 - SEA);
        let sun_mu = dot(F.sun, up);
        var sun = SUN_POWER * sun_through(high, sun_mu);
        let open = sun;
        if (dot(n, F.sun) > 0.0 && sun.x > 0.0 && (F.flags & NO_SHADOWS) == 0u) {
            sun *= sun_free(in.rel, n, 0.08, 12u);
        }

        let at = inset(vec2f((sun_mu + 0.3) / 1.3, sqrt(clamp(high / AIR, 0.0, 1.0))), vec2f(128.0, 16.0));
        let base = textureSampleLevel(whole, level_, at, 0, 0.0).rgb + PROP_NIGHT;
        let rise = textureSampleLevel(whole, level_, at, 1, 0.0).rgb;
        let side = textureSampleLevel(whole, level_, at, 2, 0.0).rgb;
        let sunward = normalize(F.sun - up * sun_mu + up * 1e-5);
        let sky = sky_on(in.rel, n, sunward, base, rise, side);
        let ground = mix(albedo, vec3f(0.27, 0.24, 0.20), 0.5) * (open * sky.bounce + (base + rise * 0.6) * PI * 0.7) * F.bounce;
        let around = ((sky.light + ground * (1.0 - sky.share)) / PI) * prop_ao;

        let m = reflect(view, n);
        let m_up = dot(m, up);
        let sky_dome = max(base + rise * max(m_up, 0.0) + side * dot(m, sunward), vec3f(0.0));
        // Double-pane window glazing and damp street films reflect crisp sky and cloud structure even inside narrow streets
        let glossy = 1.0 - smoothstep(0.06, 0.26, rough);
        let cloud_wisp = 1.0 + glossy * 0.28 * smoothstep(0.45, 0.85, p_noise3(m * 4.2 + vec3f(1.3, 2.7, 0.8))) * smoothstep(0.02, 0.35, m_up);
        let street_bounce = mix(vec3f(0.18, 0.17, 0.16), albedo + vec3f(0.10), 0.35) * (base + open * 0.05);
        let refl_env = select(sky_dome, mix(street_bounce, sky_dome * cloud_wisp * 1.45, smoothstep(-0.08, 0.18, m_up)), glossy > 0.05);
        let refl_vis = mix(sky.share * prop_ao, mix(0.45, 1.0, sky.share) * mix(0.55, 1.0, prop_ao), glossy);
        let mirrored = refl_env * refl_vis;
        let surface = pbr_lit(albedo, n, rough, metallic, view, sun, around, mirrored) + emissive;
        hdr = apply_haze(in.rel, in.pos.xy, view, surface);
    }

    return vec4f(hdr, my_near);
}
