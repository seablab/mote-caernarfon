//! uses light chart sun asked dome air sky
// WHY: closes gaps, then turns the winning splat of each pixel into light. One look-up a pixel: the
// material was worked out when the splat was made, so this costs the same whatever the world is made of.

struct Meter { gaps : atomic<u32>, open : atomic<u32> }

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read> seen : array<vec2u>;
@group(0) @binding(2) var<storage, read> look : array<vec2u>;
@group(0) @binding(3) var picture : texture_storage_2d<rgba16float, write>;      // light, and nearness
@group(0) @binding(4) var offsets : texture_storage_2d<rg32uint, write>;         // where the splat's middle is, and which way it faces
@group(0) @binding(5) var<storage, read> pages : array<Page>;
@group(0) @binding(6) var<storage, read> place : array<u32>;          // and the parent's look, from elder_from(F)
@group(0) @binding(7) var hull : texture_depth_2d;
@group(0) @binding(8) var<storage, read_write> meter : Meter;
@group(0) @binding(9) var<storage, read> drawing : DrawingRead;
@group(0) @binding(10) var<storage, read> owners : array<u32>;        // the page of each chunk, from 0
@group(0) @binding(11) var<storage, read_write> sight : array<atomic<u32>>;     // for choose.wgsl
@group(0) @binding(12) var<uniform> charts : array<Chart, ON_HAND>;          // from here on: what sun.wgsl, dome.wgsl and sky.wgsl read
@group(0) @binding(13) var depths : texture_depth_2d_array;
@group(0) @binding(14) var tiles : texture_2d_array<f32>;
@group(0) @binding(15) var tops : texture_2d_array<f32>;
@group(0) @binding(16) var skylines : texture_2d_array<f32>;
@group(0) @binding(17) var level_ : sampler;
@group(0) @binding(18) var nearer : sampler_comparison;
@group(0) @binding(19) var through : texture_2d<f32>;
@group(0) @binding(20) var many : texture_2d<f32>;
@group(0) @binding(21) var whole : texture_2d_array<f32>;       // the light of the whole sky: air-tables.wgsl
@group(0) @binding(22) var added : texture_3d<f32>;             // haze.wgsl
@group(0) @binding(23) var left_ : texture_3d<f32>;
@group(0) @binding(24) var sun_rows : texture_2d<u32>;          // SunRow of each chart of the sun, then of those before them
@group(0) @binding(25) var skies : texture_2d_array<f32>;       // the open sky from here: haze.wgsl
@group(0) @binding(26) var gis_mask : texture_2d<f32>;          // real-world Caernarfon GIS land-cover (R=water, G=woodland, B=slate/rock, A=urban)
@group(0) @binding(27) var pbr_albedo : texture_2d_array<f32>;  // real photographed CC0 PBR diffuse maps (sRGB -> linear)
@group(0) @binding(28) var pbr_normal : texture_2d_array<f32>;  // real photographed CC0 PBR OpenGL normal maps
@group(0) @binding(29) var pbr_arm : texture_2d_array<f32>;     // real photographed CC0 PBR ARM (R=AO, G=Roughness, B=Height)
@group(0) @binding(30) var pbr_sampler : sampler;
@group(0) @binding(31) var ortho_tex : texture_2d_array<f32>;   // 3-layer open satellite (0=NASA Blue Marble Earth, 1=64km Sentinel-2 Regional, 2=2km Sentinel-2 Core)

// Lightweight 2D procedural FBM for rolling North Wales Atlantic cumulus clouds & soft cloud shadows
fn cloud_hash2(p: vec2f) -> f32 {
    let q = fract(p * vec2f(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn cloud_noise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(cloud_hash2(i), cloud_hash2(i + vec2f(1.0, 0.0)), u.x),
        mix(cloud_hash2(i + vec2f(0.0, 1.0)), cloud_hash2(i + vec2f(1.0, 1.0)), u.x),
        u.y,
    );
}

fn cloud_fbm(p_in: vec2f) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.52;
    let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
    for (var i = 0; i < 4; i++) {
        sum += amp * cloud_noise2(p);
        p = rot * p * 2.04 + vec2f(17.3, 9.1);
        amp *= 0.5;
    }
    return sum;
}

struct GroundPbr { albedo : vec3f, normal : vec3f, ao : f32, rough : f32 }

// Dual-scale anti-tiled photographed PBR sampler (crisp 3.2m close-up + rotated 18m macro breakup -> ZERO visible grid!)
fn sample_ground_pbr(pe: f32, pn: f32, layer: i32, dist: f32, macro_mix: f32) -> GroundPbr {
    let uv0 = vec2f(pe, pn) * 0.30;
    // Rotated 37 deg macro UV eliminates any tiling repetition from aerial altitudes
    let uv1 = vec2f(pe * 0.798 - pn * 0.602, pe * 0.602 + pn * 0.798) * 0.055;
    let mip0 = clamp(log2(max(1.0, dist * 0.055)), 0.0, 8.0);
    let mip1 = clamp(log2(max(1.0, dist * 0.012)), 0.0, 8.0);
    let far_w = clamp(smoothstep(24.0, 260.0, dist) * 0.65 + macro_mix * 0.25, 0.15, 0.78);

    let a0 = textureSampleLevel(pbr_albedo, pbr_sampler, uv0, layer, mip0).rgb;
    let a1 = textureSampleLevel(pbr_albedo, pbr_sampler, uv1, layer, mip1).rgb;
    let n0 = textureSampleLevel(pbr_normal, pbr_sampler, uv0, layer, mip0).xyz * 2.0 - 1.0;
    let n1 = textureSampleLevel(pbr_normal, pbr_sampler, uv1, layer, mip1).xyz * 2.0 - 1.0;
    let arm0 = textureSampleLevel(pbr_arm, pbr_sampler, uv0, layer, mip0);
    let arm1 = textureSampleLevel(pbr_arm, pbr_sampler, uv1, layer, mip1);

    let albedo = mix(a0, a1, far_w);
    let n_ts = normalize(mix(n0, vec3f(n1.x * 0.798 + n1.y * 0.602, -n1.x * 0.602 + n1.y * 0.798, n1.z), far_w));
    let arm = mix(arm0, arm1, far_w);
    return GroundPbr(albedo, n_ts, clamp(arm.r, 0.45, 1.0), clamp(arm.g, 0.35, 0.98));
}

fn near_at(p: vec2i) -> f32 { return bitcast<f32>(seen[u32(p.y) * u32(F.width) + u32(p.x)].y); }

// What a pixel shows. A pixel is a gap when the hull is nearer than its splat, or when its splat lies well
// behind nearly all its neighbours. It then takes a neighbour's splat: the furthest of those that lie in
// front, which is the surface the gap belongs to and not something passing before it.
fn settle(p: vec2i) -> vec2u {
    let row = u32(F.width);
    let hit = seen[u32(p.y) * row + u32(p.x)];
    if ((F.flags & NO_CLOSING) != 0u) { return hit; }
    let mine = bitcast<f32>(hit.y);
    let solid = textureLoad(hull, p, 0) / F.near;
    var gap = mine < solid;
    let size = vec2i(i32(F.width), i32(F.height));
    var best = hit;
    var floor_ = solid;
    if (!gap) {
        if (p.x < 1 || p.y < 1 || p.x >= size.x - 1 || p.y >= size.y - 1) { return hit; }
        var before = 0u;
        for (var k = 0; k < 9; k++) {
            if (near_at(p + vec2i(k % 3, k / 3) - 1) > mine * 1.02 + 1e-5) { before++; }
        }
        if (before < 7u) { return hit; }
        gap = true;
        floor_ = mine * 1.02 + 1e-5;
    }
    atomicAdd(&meter.gaps, 1u);
    for (var reach = 1; reach <= 3; reach++) {
        var nearness = 1e9;
        for (var y = -reach; y <= reach; y++) {
            for (var x = -reach; x <= reach; x++) {
                let q = p + vec2i(x, y);
                if (any(q < vec2i(0)) || any(q >= size)) { continue; }
                let other = seen[u32(q.y) * row + u32(q.x)];
                let n = bitcast<f32>(other.y);
                if (n > floor_ && n < nearness) { nearness = n; best = other; }
            }
        }
        if (nearness < 1e9) { return best; }
    }
    // Rare: a crack beside ground that is still coarse. Look further, in eight directions.
    for (var reach = 5; reach <= 80; reach *= 2) {
        var nearness = 1e9;
        for (var k = 0; k < 9; k++) {
            let q = p + (vec2i(k % 3, k / 3) - 1) * reach;
            if (any(q < vec2i(0)) || any(q >= size)) { continue; }
            let other = seen[u32(q.y) * row + u32(q.x)];
            let n = bitcast<f32>(other.y);
            if (n > floor_ && n < nearness) { nearness = n; best = other; }
        }
        if (nearness < 1e9) { return best; }
    }
    atomicAdd(&meter.open, 1u);
    return hit;
}

const NIGHT = vec3f(0.0013, 0.0019, 0.0034);        // it is never quite dark

struct SurfaceLook { colour : vec3f, normal : vec3f, rough : f32, ao : f32, ocean_spec : vec3f }

fn caernarfon_surface(
    id: vec2u, hit_y: u32, splat: u32, slide: f32, rel: vec3f, base_n: vec3f, view: vec3f,
) -> SurfaceLook {
    let it = made_of(splat, slide);
    var colour = it.rgb;
    var n = base_n;
    var rough = it.a;
    var terrain_ao = 1.0;
    var ocean_spec_add = vec3f(0.0);

    // Screen-Space Micro-Crevice Ambient Occlusion across Gaussian splats (grounds slopes, banks & ruts!)
    if (F.dem_mode > 0.5 && id.x > 2u && id.y > 2u && id.x < u32(F.width) - 3u && id.y < u32(F.height) - 3u) {
        let my_n = bitcast<f32>(hit_y);
        if (my_n > 0.0) {
            let p_i = vec2i(id);
            let n_l = near_at(p_i + vec2i(-3, 0));
            let n_r = near_at(p_i + vec2i(3, 0));
            let n_u = near_at(p_i + vec2i(0, -3));
            let n_d = near_at(p_i + vec2i(0, 3));
            let avg_n = 0.25 * (n_l + n_r + n_u + n_d);
            let occ = clamp((avg_n - my_n) / max(my_n, 1e-4) * 5.5, 0.0, 0.28);
            terrain_ao = 1.0 - occ;
        }
    }

    // 3-Tier Whole-Planet Earth + 64 km North Wales + 2 km Core PBR / Satellite + Seamless Planetary Ocean!
    if (F.dem_mode > 0.5 && (F.flags & SHOW_PAGES) == 0u) {
        let index = owners[splat / CHUNK];
        let up_here = normalize(rel - F.middle);
        let R_EARTH = 6371000.0;
        let h_eye = F.high * 1000.0;
        let rad = length(rel - F.middle);
        let high_m = (h_eye * (2.0 * R_EARTH + h_eye) + 2.0 * dot(-F.middle, rel) + dot(rel, rel)) / (rad + R_EARTH);
        let cam_dist = length(rel);
        let duv = dem_uv_rel(F, rel);
        let luv = lidar_uv_rel(F, rel);
        let euv = earth_equirect_uv(F, up_here);

        let earth_mip = clamp(log2(max(cam_dist / 8000000.0, 1.0)), 0.0, 4.0);
        let reg_mip   = clamp(log2(max(cam_dist / 9000.0, 1.0)), 0.0, 4.0);
        let core_mip  = clamp(log2(max(cam_dist / 520.0, 1.0)), 0.0, 4.0);
        let earth_col = textureSampleLevel(ortho_tex, level_, euv, 0, earth_mip).rgb;
        let reg_col   = textureSampleLevel(ortho_tex, level_, duv.xy, 1, reg_mip).rgb;
        let core_col  = textureSampleLevel(ortho_tex, level_, luv.xy, 2, core_mip).rgb;

        let reg_blend = duv.z * smoothstep(300000.0, 105000.0, cam_dist);
        let global_earth_rgb = mix(earth_col, reg_col, reg_blend);
        let full_ortho_rgb = mix(global_earth_rgb, core_col, luv.z);

        let high_alt_sea = smoothstep(1800.0, 4200.0, cam_dist);
        let splat_err = pages[index].spacing * 0.65;
        let sea_elev_tol = 0.35 + splat_err;
        let sea_elev_band = 1.15 + splat_err * 0.85;
        let near_sea_level = 1.0 - smoothstep(sea_elev_tol, sea_elev_tol + sea_elev_band, high_m);
        let not_inner_estuary = max(1.0 - smoothstep(0.35, 0.95, luv.z), high_alt_sea);
        let water_chroma = smoothstep(-0.005, 0.032, global_earth_rgb.b - global_earth_rgb.r * 1.12);
        let low_land_cap = 1.0 - smoothstep(12.0 + splat_err * 1.5, 45.0 + splat_err * 2.5, high_m);
        let ocean_w = clamp(not_inner_estuary * max(near_sea_level * water_chroma, near_sea_level * (1.0 - smoothstep(0.0, 4.0, splat_err)) * (1.0 - smoothstep(0.18, 0.65, high_m))), 0.0, 1.0);
        let orbit_sea_w = smoothstep(25000.0, 85000.0, cam_dist);
        let ocean_final = mix(ocean_w, water_chroma * low_land_cap * not_inner_estuary, orbit_sea_w);

        let global_lift = clamp(pow(max(global_earth_rgb, vec3f(0.001)), vec3f(0.95)) * 1.08, vec3f(0.010), vec3f(0.95));
        colour = mix(colour, global_lift, 0.96);

        if (duv.z > 0.001) {
            let gis = textureSampleLevel(gis_mask, level_, duv.xy, 0.0);
            let slope_up = dot(n, up_here);
            let flat_ = smoothstep(0.50, 0.88, slope_up);
            let steep_ = 1.0 - smoothstep(0.45, 0.80, slope_up);

            let dem_from_eye = from_eye(F, F.dem_origin_at) + F.dem_origin_rest;
            let rel_dem = rel - dem_from_eye;
            let pe = dot(rel_dem, F.dem_east);
            let pn = dot(rel_dem, F.dem_north);
            let m_macro = 0.5 + 0.5 * sin(pe * 0.018 + sin(pn * 0.014) * 2.1) * cos(pn * 0.021 - cos(pe * 0.016) * 1.8);

            let p_grass  = sample_ground_pbr(pe, pn, 0, cam_dist, m_macro);
            let p_forest = sample_ground_pbr(pe, pn, 1, cam_dist, m_macro);
            let p_beach  = sample_ground_pbr(pe, pn, 2, cam_dist, m_macro);
            let p_rock   = sample_ground_pbr(pe, pn, 3, cam_dist, m_macro);
            let p_cobble = sample_ground_pbr(pe, pn, 4, cam_dist, m_macro);

            let wet_shore = (1.0 - smoothstep(-0.1, 2.5, high_m)) * max(gis.r, 1.0 - smoothstep(0.0, 2.1, high_m));
            let peak_slate = smoothstep(380.0, 820.0, high_m) * 0.72;
            let w_rock   = clamp(steep_ * 0.72 + peak_slate + gis.b * F.era_industrial * 0.75, 0.0, 1.0) * (1.0 - wet_shore * 0.7);
            let w_urban  = clamp(gis.a * F.era_urban * flat_, 0.0, 0.9) * (1.0 - wet_shore);
            let w_forest = clamp(gis.g * F.era_forest * flat_ * (1.0 - smoothstep(240.0, 420.0, high_m)), 0.0, 1.0) * (1.0 - w_urban) * (1.0 - wet_shore);
            let w_grass  = clamp(flat_ * (1.0 - wet_shore) * (1.0 - w_rock * 0.8) * (1.0 - w_urban * 0.85) * (1.0 - w_forest * 0.75), 0.0, 1.0);

            let heather_w = smoothstep(140.0, 320.0, high_m) * (1.0 - smoothstep(460.0, 720.0, high_m)) * flat_;
            let grass_albedo = mix(p_grass.albedo * vec3f(0.72, 0.92, 0.64), p_forest.albedo * vec3f(0.96, 0.80, 0.66), heather_w * 0.65);
            let beach_albedo = p_beach.albedo * mix(vec3f(0.44, 0.43, 0.40), vec3f(0.95, 0.92, 0.86), smoothstep(-0.4, 1.4, high_m));
            let rock_albedo  = p_rock.albedo * vec3f(0.68, 0.72, 0.82);
            let cob_albedo   = p_cobble.albedo * vec3f(0.86, 0.84, 0.80);

            let w_sum = max(w_grass + w_forest + wet_shore + w_rock + w_urban, 0.001);
            let blend_col = (
                grass_albedo * w_grass +
                p_forest.albedo * vec3f(0.85, 0.95, 0.75) * w_forest +
                beach_albedo * wet_shore +
                rock_albedo * w_rock +
                cob_albedo * w_urban
            ) / w_sum;

            let blend_nts = normalize(
                p_grass.normal * w_grass + p_forest.normal * w_forest + p_beach.normal * wet_shore +
                p_rock.normal * w_rock + p_cobble.normal * w_urban + vec3f(0.0, 0.0, 0.001)
            );
            let blend_ao = (p_grass.ao * w_grass + p_forest.ao * w_forest + p_beach.ao * wet_shore + p_rock.ao * w_rock + p_cobble.ao * w_urban) / w_sum;
            let blend_rough = (p_grass.rough * w_grass + p_forest.rough * w_forest + mix(0.32, p_beach.rough, smoothstep(-0.1, 1.2, high_m)) * wet_shore + p_rock.rough * w_rock + p_cobble.rough * w_urban) / w_sum;

            let hist_dist_fade = smoothstep(4500.0, 1350.0, cam_dist);
            let hist_pbr_w = luv.z * (1.0 - F.era_ortho) * (1.0 - ocean_final) * hist_dist_fade;
            let close_pbr_blend = max(hist_pbr_w, (1.0 - F.era_ortho) * smoothstep(3200.0, 450.0, cam_dist) * duv.z * (1.0 - ocean_final) * 0.60);
            colour = mix(colour, blend_col, close_pbr_blend);
            rough = mix(rough, blend_rough, max(close_pbr_blend, luv.z * 0.45));
            terrain_ao *= mix(1.0, blend_ao, close_pbr_blend * 0.85);

            if (F.era_ortho > 0.01) {
                let ortho_lift = clamp(pow(max(full_ortho_rgb, vec3f(0.001)), vec3f(0.94)) * 1.08, vec3f(0.010), vec3f(0.95));
                let detail_mod = mix(1.0, clamp(dot(blend_col, vec3f(0.3, 0.59, 0.11)) * 2.6 + 0.56, 0.78, 1.22), 1.0 / (1.0 + cam_dist * 0.014));
                let dry_w = smoothstep(-0.2, 1.1, high_m);
                let ortho_w = clamp(F.era_ortho * reg_blend * mix(0.22, 0.96, dry_w), 0.0, 0.96) * (1.0 - ocean_final);
                colour = mix(colour, ortho_lift * detail_mod, ortho_w);
                let greenness = clamp(full_ortho_rgb.g - max(full_ortho_rgb.r, full_ortho_rgb.b), 0.0, 0.4);
                rough = mix(rough, mix(0.76, 0.92, smoothstep(0.02, 0.14, greenness)), ortho_w * 0.65);
            }

            let norm_fade = (1.0 / (1.0 + cam_dist * 0.010)) * (1.0 - ocean_final);
            let t_east = normalize(F.dem_east - n * dot(F.dem_east, n));
            let t_north = normalize(cross(n, t_east));
            let n_pbr = normalize(t_east * blend_nts.x + t_north * blend_nts.y + n * max(blend_nts.z, 0.25));
            n = normalize(mix(n, n_pbr, (0.72 - F.era_ortho * 0.16) * duv.z * norm_fade));
        }

        if (ocean_final > 0.01) {
            let ref_ax = select(F.dem_east, F.dem_north, abs(dot(F.dem_east, up_here)) > 0.92);
            let t_e = normalize(ref_ax - up_here * dot(ref_ax, up_here));
            let t_n = normalize(cross(up_here, t_e));
            let w_scale = 1.0 / max(cam_dist * 0.004, 18.0);
            let wp_e = dot(rel, t_e) * w_scale;
            let wp_n = dot(rel, t_n) * w_scale;
            let sw1 = sin(wp_e * 1.4 + F.time * 0.8 + cos(wp_n * 1.1) * 1.3);
            let sw2 = cos(wp_n * 1.7 - F.time * 0.6 + sin(wp_e * 1.3) * 1.1);
            let n_sea = normalize(up_here + (t_e * sw1 + t_n * sw2) * 0.022 * (1.0 / (1.0 + cam_dist * 0.00025)));
            n = normalize(mix(n, n_sea, ocean_final));

            let deep_sea = vec3f(0.008, 0.032, 0.068);
            let shallow_sea = mix(vec3f(0.014, 0.056, 0.074), global_earth_rgb * 0.56, 0.58);
            let sea_col = mix(deep_sea, shallow_sea, clamp(reg_blend * 0.82, 0.0, 0.82));
            colour = mix(colour, sea_col, ocean_final);
            rough = mix(rough, 0.14, ocean_final);
            terrain_ao = mix(terrain_ao, 1.0, ocean_final);

            let sun_day = clamp(dot(up_here, F.sun) * 2.5 + 0.15, 0.02, 1.0);
            let ndotv = max(dot(n, -view), 0.02);
            let fres = 0.03 + 0.72 * pow(1.0 - ndotv, 4.0);
            let refl_dir = reflect(view, n);
            let refl_up = clamp(dot(refl_dir, up_here), 0.0, 1.0);
            let sky_refl = mix(vec3f(0.32, 0.48, 0.68), vec3f(0.14, 0.28, 0.52), refl_up) * 0.22 * sun_day;
            let h_vec = normalize(F.sun - view);
            let spec_glint = pow(max(dot(n, h_vec), 0.0), 96.0) * max(dot(up_here, F.sun), 0.0) * 1.15;
            ocean_spec_add = (sky_refl * fres + vec3f(1.0, 0.94, 0.82) * spec_glint) * ocean_final;
        }
    }
    return SurfaceLook(colour, n, rough, terrain_ao, ocean_spec_add);
}

fn sun_is_up(rel: vec3f) -> bool {
    let away = rel - F.middle;
    return risen(max(0.0, length(away) * 0.001 - SEA), dot(F.sun, normalize(away))) > 0.0;
}

// Light on a place in the open air. `rel` is seen from the eye, metres. In this order: what the charts hold of the sun and of
// what stands around; then the colour and the light of the sky; then the sunlit ground around, on which the rest waits as two
// colours; then the air between. The card gives every thread room for the most that any of them holds at once, whichever way
// it goes, and the less that is the more threads run side by side while others wait for the charts.
fn in_the_open(id: vec2u, hit_y: u32, rel: vec3f, base_n: vec3f, cell: f32, ask: u32, splat: u32, slide: f32, at: vec2f) -> vec3f {
    var free = 1.0;
    if (dot(base_n, F.sun) > 0.0 && sun_is_up(rel) && (F.flags & NO_SHADOWS) == 0u) { free = sun_free_of(rel, base_n, cell, 12u, ask); }
    let h = horizon_of(rel, base_n);
    let from_middle = rel - F.middle;
    let up = normalize(from_middle);
    let high = max(0.0, length(from_middle) * 0.001 - SEA);
    let sun_mu = dot(F.sun, up);
    let view = normalize(ray_of(at));
    let surf = caernarfon_surface(id, hit_y, splat, slide, rel, base_n, view);
    let colour = surf.colour;
    let n = surf.normal;
    let open = SUN_POWER * sun_through(high, sun_mu);
    var sun_direct = open * free;
    // Subtle drifting Welsh cumulus cloud shadows across Snowdonia & Menai valley
    if (F.dem_mode > 0.5) {
        let dem_from_eye = from_eye(F, F.dem_origin_at) + F.dem_origin_rest;
        let rel_dem = rel - dem_from_eye;
        let ce = dot(rel_dem, F.dem_east);
        let cn = dot(rel_dem, F.dem_north);
        let c_dens = cloud_fbm(vec2f(ce, cn) * 0.00028 + vec2f(F.time * 0.003, -F.time * 0.0015));
        let c_shadow = 1.0 - smoothstep(0.56, 0.80, c_dens) * 0.32;
        sun_direct *= c_shadow;
    }
    let from_ = inset(vec2f((sun_mu + 0.3) / 1.3, sqrt(clamp(high / AIR, 0.0, 1.0))), vec2f(128.0, 16.0));
    let base = textureSampleLevel(whole, level_, from_, 0, 0.0).rgb + NIGHT;
    let rise = textureSampleLevel(whole, level_, from_, 1, 0.0).rgb;
    let side = textureSampleLevel(whole, level_, from_, 2, 0.0).rgb;
    let sunward = normalize(F.sun - up * sun_mu + up * 1e-5);
    let sky = sky_light(h, rel, n, sunward, base, rise, side);
    // What the ground around throws back, from where the sun falls on it and from under the sky. Its colour is not
    // known here: half as this place, half as ground is on the whole. Obstacles whose shaded backs face this place
    // have already been left out of `sky.bounce`, and shaded obstacles reflect the local sky dome rather than the
    // sunset horizon hidden behind the hill, so they never glow warmer than the sky they block. Of that light little comes
    // back (0.45 of it, and from ground no paler than 0.45), so that shade deepens towards the rock that casts it.
    let tint = mix(colour, vec3f(0.27, 0.24, 0.20), 0.5) * F.bounce;
    let local_sky = mix(max(base + rise * 0.6, NIGHT), sky.light / max(sky.share * PI, 1e-3), smoothstep(0.02, 0.18, sky.share));
    let around = ((sky.light + tint * open * sky.bounce + min(tint, vec3f(0.45)) * local_sky * (PI * 0.45 * sky.ambient)) / PI) * surf.ao;
    let m = reflect(view, n);
    let mirrored = max(base + rise * max(dot(m, up), 0.0) + side * dot(m, sunward), vec3f(0.0)) * sky.share * surf.ao;
    var light = lit_by(colour, n, surf.rough, view, sun_direct, around, mirrored) + surf.ocean_spec;
    if (sky.lit > 0.0) { light += colour * tint * open * (sky.lit / PI) * glow_around(h.wide, h.close, rel, n) * surf.ao; }

    // The air between. From far out all of it lies in a thin layer before the ground, too thin for the solid picture:
    // its steps showed as rings.
    let away = length(rel) * 0.001;
    if (F.high > 40.0) {
        let up_here = normalize(-F.middle);
        let way = normalize(ray_of(at));
        let mu = dot(way, up_here);
        let air = in_air(F.high, mu);
        let nu = dot(way, F.sun);
        let r = air_along(F.high, mu, dot(F.sun, up_here), nu, air.x, max(away, air.x), 12u, NO_GLOW, -1);
        return light * r.left + light_of(r, nu);
    }
    let s = sqrt(clamp((away - F.haze_near) / (F.haze_far - F.haze_near), 0.0, 1.0)) * 32.0;
    let z = dot(rel, F.ahead);
    let uv = (axis_of(F) + vec2f(dot(rel, F.right), -dot(rel, F.up)) * F.focal / max(z, F.near)) / vec2f(F.width, F.height);
    let w = vec3f(uv, (max(s, 1.0) - 0.5) / 32.0);
    let first = min(s, 1.0);
    return light * mix(vec3f(1.0), textureSampleLevel(left_, level_, w, 0.0).rgb, first) + textureSampleLevel(added, level_, w, 0.0).rgb * first;
}

fn open_sky(view: vec3f) -> vec3f {
    if ((F.flags & MAGENTA_SKY) != 0u) { return vec3f(2.0, 0.0, 2.0); }
    let up = normalize(-F.middle);
    let mu = dot(view, up);
    let nu = dot(view, F.sun);
    let at = sky_place(F.high, mu, dot(F.sun, up), nu);
    let gas = textureSampleLevel(skies, level_, at, 0, 0.0);
    let dust = textureSampleLevel(skies, level_, at, 1, 0.0);
    let many_ = textureSampleLevel(skies, level_, at, 2, 0.0);
    let left = vec3f(gas.a, dust.a, many_.a);
    var light = light_of(Glow(gas.rgb, dust.rgb, many_.rgb, left), nu) + NIGHT * left;
    // The sun's disc, a little darker towards its edge.
    let off = length(view - F.sun) / SUN_WIDTH;
    if (to_sea(F.high, mu) < 0.0) {
        if (off < 1.0) { light += left * SUN_POWER * 14.0 * (0.4 + 0.6 * sqrt(1.0 - off * off)); }
        // And the glare it makes in any eye.
        light += left * SUN_POWER * (0.5 * exp(-0.45 * max(off - 1.0, 0.0)) + 0.03 * exp(-0.06 * off));
    }
    var sky_col = light;
    // Layered Atlantic North Wales cumulus clouds floating at 3.8 km above Eryri & the Menai Strait
    if (F.dem_mode > 0.5 && mu > 0.025 && F.high < 12.0) {
        let t_cloud = 3.8 / max(mu, 0.04);
        let hit_dir = view * t_cloud;
        let ce = dot(hit_dir, F.dem_east);
        let cn = dot(hit_dir, F.dem_north);
        let drift = vec2f(F.time * 0.012, -F.time * 0.006);
        let p_c = vec2f(ce, cn) * 0.14 + drift;
        let base_c = cloud_fbm(p_c);
        let detail_c = cloud_fbm(p_c * 2.4 + vec2f(base_c * 1.4, -base_c * 1.1));
        let cov = smoothstep(0.47, 0.78, base_c * 0.68 + detail_c * 0.36);
        // Sunlit warm cloud rims + soft cool slate undersides
        let sun_step = cloud_fbm(p_c + vec2f(dot(F.sun, F.dem_east), dot(F.sun, F.dem_north)) * 0.32);
        let lit_top = clamp(0.45 + (base_c - sun_step) * 2.2 + max(nu, 0.0) * 0.35, 0.20, 1.15);
        let sun_tint = SUN_POWER * sun_through(3.8, max(dot(F.sun, up), 0.06)) * 0.14;
        let silver = vec3f(1.02, 0.98, 0.92) * sun_tint * lit_top;
        let shade_c = mix(sky_col * 0.85, vec3f(0.18, 0.22, 0.29) * max(sun_tint.x, 0.15), 0.55);
        let cloud_rgb = mix(shade_c, silver + shade_c * 0.45, smoothstep(0.25, 0.95, lit_top));
        let horizon_fade = smoothstep(0.025, 0.20, mu);
        sky_col = mix(sky_col, cloud_rgb, cov * horizon_fade * 0.78);
    }
    return sky_col;
}

// What a splat is made of: its colour, and how rough it is.
fn made_of(splat: u32, slide: f32) -> vec4f {
    let words = look[splat];
    var colour = unpack_colour(words.y);
    if (slide < 1.0) { colour = mix(elder_colour(place[elder_from(F) + splat], colour), colour, slide); }
    if ((F.flags & SHOW_PAGES) != 0u) {
        let k = hash(owners[splat / CHUNK]);
        colour = vec3f(unit(k), unit(hash(k)), unit(hash(k + 7u))) * 0.8 + 0.1;
    }
    return vec4f(colour, unpack_rough(words.x, slide));
}
// The light of the first steps, for the marbles and for checks of shape and colour: light.wgsl.
fn plainly(id: vec2u, hit_y: u32, splat: u32, n: vec3f, slide: f32, at: vec2f, rel: vec3f) -> vec3f {
    let view = normalize(ray_of(at));
    let surf = caernarfon_surface(id, hit_y, splat, slide, rel, n, view);
    return lit(surf.colour, surf.normal, surf.rough, view, normalize(rel - F.middle)) * surf.ao + surf.ocean_spec;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) l: u32) {
    let inside = id.x < u32(F.width) && id.y < u32(F.height);
    let at = vec2f(id.xy) + 0.5;
    var hit = vec2u(0u);
    if (inside) { hit = settle(vec2i(id.xy)) & vec2u(NUMBER, 0xffffffffu); }
    // What the pixel shows is worked out before anything is lit: the group must know where all its places are first.
    var slide = 1.0;
    var n = vec3f(0.0);
    var lit_at = vec3f(0.0);
    var cell = 0.0;
    if (hit.y != 0u) {
        let index = owners[hit.x / CHUNK];
        slide = bitcast<f32>(drawing.list[index].y);
        let own = unpack_normal(look[hit.x].x);
        let way = elder_normal(place[elder_from(F) + hit.x], own);
        n = own;
        if (slide < 1.0) { n = normalize(mix(way, own, slide)); }
        // The splat's true middle, as seen from the eye.
        let spacing = pages[index].spacing;
        let where_ = place[hit.x];
        let rel = from_eye(F, pages[index].origin) + pages[index].size * unpack_place(where_) + way * (unpack_slide(where_) * spacing * (1.0 - slide));
        // And from this pixel's middle, in pixels: 12 bits an axis over +-8.
        let scale = F.focal / max(dot(rel, F.ahead), F.near);
        let middle = axis_of(F) + vec2f(dot(rel, F.right), -dot(rel, F.up)) * scale;
        let off = vec2u(round(clamp((middle - at) / 16.0 + 0.5, vec2f(0.0), vec2f(1.0)) * 4095.0));
        let size = u32(clamp(spacing * scale * 16.0, 0.0, 255.0));
        textureStore(offsets, id.xy, vec4u(off.x | (off.y << 12u) | (size << 24u), pack4x8snorm(vec4f(n, 0.0)), 0u, 0u));
        // One pixel in sixteen says what it shows. A brick is some twenty pixels wide.
        if (((id.x + 4u * id.y) & 15u) == (F.turn & 15u)) { atomicStore(&sight[index], F.clock); }
        // The light is that of the splat's own place, where the filter takes it to be. Coarse ground close by has
        // splats tens of pixels wide: those ask per pixel, or a shadow's edge steps in whole splats until the fine comes.
        let nearness = bitcast<f32>(hit.y);
        lit_at = select(rel, ray_of(at) / nearness, spacing * F.focal * nearness > 2.5);
        cell = spacing * (2.0 - slide);
        if ((F.flags & (PLAIN_LIGHT | NO_SHADOWS)) == 0u && dot(n, F.sun) > 0.0) { into_the_box(lit_at); }
    }
    workgroupBarrier();
    ask_for_all(l);
    workgroupBarrier();
    if (!inside) { return; }
    var light = vec3f(0.0);
    if (hit.y == 0u) {
        let view = normalize(ray_of(at));
        if ((F.flags & PLAIN_LIGHT) != 0u) { light = sky(view); } else { light = open_sky(view); }
        textureStore(offsets, id.xy, vec4u(0u));
    } else if ((F.flags & PLAIN_LIGHT) != 0u) {
        light = plainly(id.xy, hit.y, hit.x, n, slide, at, lit_at);
    } else {
        light = in_the_open(id.xy, hit.y, lit_at, n, cell, atomicLoad(&asked_of), hit.x, slide, at);
    }
    textureStore(picture, id.xy, vec4f(light, min(bitcast<f32>(hit.y) * F.deep, 60000.0)));
}
