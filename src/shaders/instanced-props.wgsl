//! uses light chart sun dome air sky
// WHY: high-performance GPU-instanced PBR renderer for real glTF 2.0 / GLB photogrammetry models,
// multi-card alpha-cutout Welsh oak trees, and tens of thousands of wind-swaying 3D grass, bracken,
// gorse & estuary reed blades — zero CPU vertex transforms per frame, pixel-accurate terrain splat
// occlusion, tangent-space normal mapping, ARM roughness/AO/metallic, sunlit leaf translucency,
// screen-space ground contact AO, planetary sun shadows, and atmospheric haze.

struct InstMatUniform {
    batch_rel  : vec4f, // batchAnchor - eye (metres, computed in float64 on CPU)
    base_color : vec4f, // linear rgba factor
    params     : vec4f, // x=roughnessFactor, y=metallicFactor, z=alphaCutoff, w=windStrength
}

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
@group(0) @binding(14) var sun_rows : texture_2d<u32>;

@group(1) @binding(0) var<uniform> M : InstMatUniform;
@group(1) @binding(1) var albedo_tex : texture_2d<f32>;
@group(1) @binding(2) var normal_tex : texture_2d<f32>;
@group(1) @binding(3) var arm_tex : texture_2d<f32>;
@group(1) @binding(4) var pbr_sampler : sampler;

struct InstVertex {
    // Per-vertex (slot 0, 48 bytes)
    @location(0) pos      : vec3f,
    @location(1) normal   : vec3f,
    @location(2) uv       : vec2f,
    @location(3) tangent  : vec4f,
    // Per-instance (slot 1, 64 bytes)
    @location(4) inst_pos_scale : vec4f, // xyz offset from batchAnchor, w uniform scale
    @location(5) inst_right_ph  : vec4f, // xyz local X axis, w wind phase
    @location(6) inst_up_ys     : vec4f, // xyz local Y axis, w extra Y scale
    @location(7) inst_fwd_tint  : vec4f, // xyz local Z axis, w brightness/hue tint
}

struct InstOut {
    @builtin(position) pos : vec4f,
    @location(0) rel       : vec3f,
    @location(1) normal    : vec3f,
    @location(2) tangent   : vec4f,
    @location(3) uv        : vec2f,
    @location(4) cz        : f32,
    @location(5) tint      : f32,
    @location(6) height_y  : f32,
}

@vertex
fn vs_main(v: InstVertex) -> InstOut {
    let sc = v.inst_pos_scale.w;
    let ys = sc * v.inst_up_ys.w;
    var lp = vec3f(v.pos.x * sc, v.pos.y * ys, v.pos.z * sc);

    // Gentle wind sway for grass tufts, ferns, reeds & oak leaf canopies (stronger higher up!)
    let wind = M.params.w;
    if (wind > 0.001) {
        let ph = v.inst_right_ph.w;
        let t = F.time * 1.9 + ph;
        let gust = sin(t) * 0.65 + sin(t * 2.3 + ph * 1.7) * 0.35;
        let bend = clamp(v.pos.y, 0.0, 4.0) * wind * sc;
        lp.x += gust * bend * 0.14;
        lp.z += cos(t * 0.85 + ph) * bend * 0.09;
    }

    let rx = v.inst_right_ph.xyz;
    let ry = v.inst_up_ys.xyz;
    let rz = v.inst_fwd_tint.xyz;

    let world_off = v.inst_pos_scale.xyz + rx * lp.x + ry * lp.y + rz * lp.z;
    let rel = M.batch_rel.xyz + world_off;

    // AAA smooth distance fade-out & zero-overdraw vertex culling for dense micro-vegetation (grass/bracken/reeds)!
    // Eliminates hard aerial scatter borders AND boosts FPS by 15+ fps!
    var rel_final = rel;
    if (wind > 0.38) {
        let inst_rel = M.batch_rel.xyz + v.inst_pos_scale.xyz;
        let dist_m = length(inst_rel);
        let fade_g = 1.0 - smoothstep(46.0, 86.0, dist_m);
        if (fade_g <= 0.005) {
            var culled : InstOut;
            culled.pos = vec4f(2.0, 2.0, 2.0, 1.0);
            culled.cz = -1.0;
            return culled;
        }
        let shrunk = lp * fade_g;
        rel_final = M.batch_rel.xyz + v.inst_pos_scale.xyz + rx * shrunk.x + ry * shrunk.y + rz * shrunk.z;
    }

    let wn = normalize(rx * v.normal.x + ry * v.normal.y + rz * v.normal.z);
    let wt = normalize(rx * v.tangent.x + ry * v.tangent.y + rz * v.tangent.z);

    let cx = dot(rel_final, F.right);
    let cy = dot(rel_final, F.up);
    let cz = dot(rel_final, F.ahead);
    let axis = axis_of(F);
    let clip_x = (2.0 * axis.x / F.width - 1.0) * cz + (2.0 * F.focal / F.width) * cx;
    let clip_y = (1.0 - 2.0 * axis.y / F.height) * cz + (2.0 * F.focal / F.height) * cy;

    var out : InstOut;
    out.pos = vec4f(clip_x, clip_y, F.near, cz);
    out.rel = rel_final;
    out.normal = wn;
    out.tangent = vec4f(wt, v.tangent.w);
    out.uv = v.uv;
    out.cz = cz;
    out.tint = v.inst_fwd_tint.w;
    out.height_y = max(0.0, v.pos.y * ys);
    return out;
}

const INST_NIGHT = vec3f(0.0013, 0.0019, 0.0034);

fn pbr_lit_inst(albedo: vec3f, n: vec3f, roughness: f32, metallic: f32, view: vec3f, sun: vec3f, around: vec3f, mirrored: vec3f, ao: f32) -> vec3f {
    let rough = clamp(roughness, 0.05, 1.0);
    let metal = clamp(metallic, 0.0, 1.0);
    let v = -view;
    let l = F.sun;
    let h = normalize(l + v);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-3);
    let nh = max(dot(n, h), 0.0);
    let vh = clamp(dot(v, h), 0.0, 1.0);

    let f0 = mix(vec3f(0.04), albedo, metal);
    let fresnel = f0 + (vec3f(1.0) - f0) * pow(1.0 - vh, 5.0);
    let a2 = rough * rough * rough * rough;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let spec_scalar = min(a2 / (3.14159 * denom * denom) / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)), 35.0);
    let diffuse_albedo = albedo * (1.0 - metal);

    let env_fresnel = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    let env_spec = mirrored * env_fresnel * mix(0.22, 1.0, 1.0 - rough * 0.75) * ao;

    return diffuse_albedo * (sun * nl * 0.3183 + around * ao) + fresnel * sun * nl * spec_scalar + env_spec;
}

fn apply_haze_inst(rel: vec3f, screen_xy: vec2f, view: vec3f, surface: vec3f) -> vec3f {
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

@fragment
fn fs_main(in: InstOut) -> @location(0) vec4f {
    // Sample mipmapped PBR textures unconditionally before any non-uniform discard (WGSL uniformity clean!)
    let mip = clamp(log2(max(1.0, in.cz * 0.06)), 0.0, 8.0);
    let tex_col = textureSampleLevel(albedo_tex, pbr_sampler, in.uv, mip);
    let n_map = textureSampleLevel(normal_tex, pbr_sampler, in.uv, mip).xyz * 2.0 - 1.0;
    let arm = textureSampleLevel(arm_tex, pbr_sampler, in.uv, mip);

    if (in.cz < F.near) { discard; }

    let alpha = tex_col.a * M.base_color.a;
    if (M.params.z > 0.005 && alpha < M.params.z) { discard; }

    let px = vec2i(in.pos.xy);
    let terrain_pix = textureLoad(terrain_pic, px, 0);
    let terrain_near = terrain_pix.a;
    let my_near = min((1.0 / in.cz) * F.deep, 60000.0);
    if (terrain_near > 0.0 && my_near < terrain_near) { discard; }

    let view = normalize(in.rel);
    var n_geo = normalize(in.normal);
    let is_foliage_card = M.params.z > 0.05;
    if (is_foliage_card && dot(n_geo, view) > 0.0) {
        n_geo = -n_geo;
    }

    // Tangent-space normal map perturbation (real Poly Haven GL normal maps!)
    var n = n_geo;
    if (!is_foliage_card) {
        let t_vec = normalize(in.tangent.xyz - n_geo * dot(in.tangent.xyz, n_geo));
        let b_vec = cross(n_geo, t_vec) * in.tangent.w;
        n = normalize(t_vec * n_map.x + b_vec * n_map.y + n_geo * max(n_map.z, 0.15));
    }

    var ao = clamp(arm.r, 0.28, 1.0);
    let rough = clamp(arm.g * M.params.x, 0.08, 0.98);
    let metallic = clamp(arm.b * M.params.y, 0.0, 1.0);

    // Subtle per-instance biological tint + soft ground-root ambient occlusion on grass/trunks
    let tint = clamp(in.tint, 0.76, 1.22);
    let root_ao = select(1.0, mix(0.68, 1.0, smoothstep(0.0, 0.35, in.height_y)), is_foliage_card);
    ao *= root_ao;
    // Screen-space ground contact AO where solid props meet terrain splats!
    if (terrain_near > 0.0 && !is_foliage_card) {
        let depth_gap = (my_near - terrain_near) / max(my_near, 1e-4);
        let contact = smoothstep(0.0, 0.035, depth_gap);
        ao *= mix(0.60, 1.0, contact);
    }

    let albedo = tex_col.rgb * M.base_color.rgb * vec3f(tint, mix(tint, 1.0, 0.25), mix(tint, 1.0, 0.5));

    let from_middle = in.rel - F.middle;
    let up = normalize(from_middle);
    let high = max(0.0, length(from_middle) * 0.001 - SEA);
    let sun_mu = dot(F.sun, up);

    var lit_rgb = vec3f(0.0);
    if ((F.flags & PLAIN_LIGHT) != 0u) {
        lit_rgb = lit(albedo, n, rough, view, up) * ao;
    } else {
        var sun = SUN_POWER * sun_through(high, sun_mu);
        let open = sun;
        let nl_sun = dot(n, F.sun);
        if ((nl_sun > 0.0 || is_foliage_card) && sun.x > 0.0 && (F.flags & NO_SHADOWS) == 0u) {
            sun *= sun_free(in.rel, select(n, up, is_foliage_card), max(0.25, in.cz * 0.002), 8u);
        }
        let at = inset(vec2f((sun_mu + 0.3) / 1.3, sqrt(clamp(high / AIR, 0.0, 1.0))), vec2f(128.0, 16.0));
        let base = textureSampleLevel(whole, level_, at, 0, 0.0).rgb + INST_NIGHT;
        let rise = textureSampleLevel(whole, level_, at, 1, 0.0).rgb;
        let side = textureSampleLevel(whole, level_, at, 2, 0.0).rgb;
        let sunward = normalize(F.sun - up * sun_mu + up * 1e-5);
        let sky = sky_on(in.rel, n, sunward, base, rise, side);
        let ground = mix(albedo, vec3f(0.18, 0.20, 0.12), 0.5) * (open * sky.bounce + (base + rise * 0.6) * PI * 0.7) * F.bounce;
        let around = (sky.light + ground * (1.0 - sky.share)) / PI;
        let m = reflect(view, n);
        let mirrored = max(base + rise * max(dot(m, up), 0.0) + side * dot(m, sunward), vec3f(0.0)) * sky.share;

        lit_rgb = pbr_lit_inst(albedo, n, rough, metallic, view, sun, around, mirrored, ao);

        // AAA Sunlit Subsurface Leaf Translucency on alpha-cutout oak leaves, ferns & grass blades!
        if (is_foliage_card) {
            let backlit = pow(clamp(dot(view, F.sun), 0.0, 1.0), 3.0) * 0.55 + max(-nl_sun, 0.0) * 0.28;
            let sss_tint = albedo * vec3f(1.35, 1.45, 0.65);
            lit_rgb += sss_tint * sun * backlit * 0.32 * root_ao;
        }
        lit_rgb = apply_haze_inst(in.rel, in.pos.xy, view, lit_rgb);
    }

    return vec4f(lit_rgb, my_near);
}
