//! uses field forest stones
// WHY: makes a brick's field from its parent's. Cubic B-spline refinement is exact: without the detail
// the child holds the very same surface, which is why no seam or step can open between two levels.

override LIST_BASE : u32 = 0u;

@group(0) @binding(0) var<storage, read> lists : array<List>;          // each with its job
@group(0) @binding(1) var<storage, read_write> field : array<u32>;      // halves, two to a word
@group(0) @binding(2) var<uniform> F : Frame;
@group(0) @binding(3) var dem_tex : texture_2d<f32>;
@group(0) @binding(4) var gis_mask : texture_2d<f32>;
@group(0) @binding(5) var gis_sampler : sampler;
@group(0) @binding(6) var lidar_tex : texture_2d<f32>;
@group(0) @binding(7) var earth_dem : texture_2d<f32>;

// Mountains, and how rocky it is, at the corners of the brick. Where the brick is small beside their waves that
// is enough for all points between: asking at each of them took twice as long as all the rest.
var<workgroup> corners : array<vec2f, 8>;
var<workgroup> kinds : array<vec4f, 8>;        // of the rock, and its long folds: only where ledges are cut
var<workgroup> made : array<f32, 256>;         // the weights, for the even points to write in pairs
// One workgroup makes the whole brick: the 11 x 11 x 11 parent weights needed are loaded once into shared memory,
// then subdivided along X into 19 x 11 x 11 (`bufX`), and along Y and Z when each weight is made (15.4 KB total).
var<workgroup> src : array<f32, 1331>;
var<workgroup> bufX : array<f32, 2299>;
const RELIEF_SMOOTH = 10u;      // a brick is 4 km wide, the shortest wave 33
const FOLD_BITS = ROOT_BITS + 6u;       // as in emit.wgsl
const ROCK_SMOOTH = 22u;        // a brick is a metre wide, the shortest wave 8

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
    // The bricks' jobs and lists come first, then those of the bricks that are split.
    let list = LIST_BASE + group.x;
    let job = lists[list].job;
    if (job.level >= RELIEF_SMOOTH && l < 8u) {
        let spot = Spot(corner_of(job.at + vec3i(vec3u(l & 1u, (l >> 1u) & 1u, l >> 2u)), job.level), vec3f(0.0));
        let relief = relief_at(spot);
        corners[l] = vec2f(relief, 0.0);
        if (job.level >= ROCK_SMOOTH) { corners[l].y = rockiness(spot, relief); }
        if (ledge_level(job.level) >= 0) { kinds[l] = vec4f(rock_kind(spot), folds(spot, FOLD_BITS - job.level, 99u)); }
    }
    if (job.source != NONE) {
        let half_ = vec3u(job.octant & 1u, (job.octant >> 1u) & 1u, job.octant >> 2u) * 8u;
        let src_base = job.source * STRIDE;
        for (var p = l; p < 1331u; p += 256u) {
            let lx = p % 11u;
            let ly = (p / 11u) % 11u;
            let lz = p / 121u;
            let o = src_base + (half_.x + lx) + SIDE * ((half_.y + ly) + SIDE * (half_.z + lz));
            src[p] = half_at(field[o >> 1u], o);
        }
    }
    workgroupBarrier();
    if (job.source != NONE) {
        for (var p = l; p < 2299u; p += 256u) {
            let ux = p % SIDE;
            let ly = (p / SIDE) % 11u;
            let lz = p / (SIDE * 11u);
            let row = (lz * 11u + ly) * 11u;
            let k = ux >> 1u;
            if ((ux & 1u) == 0u) {
                bufX[p] = 0.5 * (src[row + k] + src[row + k + 1u]);
            } else {
                bufX[p] = 0.125 * (src[row + k] + src[row + k + 2u]) + 0.75 * src[row + k + 1u];
            }
        }
    }
    workgroupBarrier();
    for (var base_i = 0u; base_i < STRIDE; base_i += 256u) {
        let index = base_i + l;
        var value = 0.0;
        if (index < WEIGHTS) { value = weight(index, list, job); }
        made[l] = value;
        workgroupBarrier();
        // Two weights to a word, which is all a card without 16-bit floats can write: each even point writes its own
        // and the next one's. The second half of a brick's last word is padding.
        if ((l & 1u) == 0u && index < STRIDE) {
            field[job.target_ * WORDS + (index >> 1u)] = pack2x16float(vec2f(nearest_half(made[l]), nearest_half(made[l + 1u])));
        }
        workgroupBarrier();
    }
}

fn sub_y(ux: u32, uy: u32, lz: u32) -> f32 {
    let ky = uy >> 1u;
    let base_yz = ux + SIDE * (ky + 11u * lz);
    if ((uy & 1u) == 0u) { return 0.5 * (bufX[base_yz] + bufX[base_yz + SIDE]); }
    return 0.125 * (bufX[base_yz] + bufX[base_yz + 2u * SIDE]) + 0.75 * bufX[base_yz + SIDE];
}

fn weight(index: u32, list: u32, job: Job) -> f32 {
    let ux = index % SIDE;
    let uy = (index / SIDE) % SIDE;
    let uz = index / (SIDE * SIDE);
    let i = vec3i(vec3u(ux, uy, uz)) - 1;

    var value : f32;
    if (job.source == NONE) {
        // Weights that give back the round shape itself, not its mean over a cell of 262 km: that lies 3.6 km lower.
        let g = vec3f(job.at * CELLS + i) * ROOT_CELL;
        let c = vec2f(ROOT_CELL, 0.0);
        let around = base_height(g + c.xyy) + base_height(g - c.xyy) + base_height(g + c.yxy) + base_height(g - c.yxy)
            + base_height(g + c.yyx) + base_height(g - c.yyx);
        value = (2.0 * base_height(g) - around / 6.0) / ROOT_CELL;
    } else {
        // Even lattice points (`u` odd) sit on a parent's point: 1 6 1 over 8. Odd ones (`u` even) between two: 1 1 over 2.
        let kz = uz >> 1u;
        var sum = 0.0;
        if ((uz & 1u) == 0u) {
            sum = 0.5 * (sub_y(ux, uy, kz) + sub_y(ux, uy, kz + 1u));
        } else {
            sum = 0.125 * (sub_y(ux, uy, kz) + sub_y(ux, uy, kz + 2u)) + 0.75 * sub_y(ux, uy, kz + 1u);
        }
        let f = vec3f(i) / 16.0;
        var land = vec2f(0.0);
        var high = 0.0;
        if (job.level >= RELIEF_SMOOTH) {
            land = mix(mix(mix(corners[0], corners[1], f.x), mix(corners[2], corners[3], f.x), f.y),
                mix(mix(corners[4], corners[5], f.x), mix(corners[6], corners[7], f.x), f.y), f.z);
        }
        if (job.level < ROCK_SMOOTH) {      // a cell is a whole number of steps here
            let spot = Spot(corner_of(job.at, job.level) + i * (1 << (ROOT_BITS - 4u - job.level)), vec3f(0.0));
            if (job.level < RELIEF_SMOOTH) { land.x = relief_at(spot); }
            if (job.level >= 14u) { land.y = rockiness(spot, land.x); } else { high = altitude(spot) - sum * 2.0 * cell_size(job.level); }
        }
        // Far from the surface no detail will ever matter.
        let near_ = abs(sum) < 4.0 || job.level < 14u;
        value = sum * 2.0;

        // 3-Tier Real Planet Earth Elevation: Whole-Planet Earth -> 64 km Regional DEM -> 1.0 m LiDAR Core!
        var dem_w = 0.0;
        var lidar_w = 0.0;
        var dem_uv = vec2f(0.0);
        var lidar_uv = vec2f(0.0);
        var earth_uv = vec2f(0.0);
        var spot_here = Spot(vec3i(0), vec3f(0.0));
        var h_planet = 0.0;
        if (F.dem_mode > 0.5 && job.level >= 1u) {
            if (job.level <= 26u) {
                spot_here = Spot(corner_of(job.at, job.level) + i * (1 << (ROOT_BITS - 4u - job.level)), vec3f(0.0));
            } else {
                spot_here = Spot(corner_of(job.at, job.level), vec3f(i) * cell_size(job.level));
            }
            let duv = dem_uv_spot(F, spot_here);
            dem_uv = duv.xy;
            dem_w = duv.z;
            let luv = lidar_uv_spot(F, spot_here);
            lidar_uv = luv.xy;
            lidar_w = luv.z;
            earth_uv = earth_equirect_uv(F, normalize(metres(spot_here)));
            let h_earth_raw = textureSampleLevel(earth_dem, gis_sampler, earth_uv, 0.0).r;
            // Clamp sea surface cleanly to 0.0m across all global oceans so coastlines are glassy & zero-staircase!
            var h_e = max(h_earth_raw, 0.0);
            if (dem_w > 0.001) {
                var h_reg = textureSampleLevel(dem_tex, gis_sampler, dem_uv, 0.0).r;
                if (job.level < 14u) {
                    let tap = min(0.04, 0.35 * cell_size(job.level) / (2.0 * max(F.dem_half, 1.0)));
                    let h1 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv + vec2f(tap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let h2 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv - vec2f(tap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let h3 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv + vec2f(0.0, tap), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let h4 = textureSampleLevel(dem_tex, gis_sampler, clamp(dem_uv - vec2f(0.0, tap), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    h_reg = h_reg * 0.4 + (h1 + h2 + h3 + h4) * 0.15;
                }
                // Outside inner 2km LiDAR estuary core, clamp marine waters cleanly to 0.0m for seamless planetary ocean!
                h_e = mix(h_e, max(h_reg, 0.0), dem_w);
            }
            if (lidar_w > 0.001) {
                var h_l = textureSampleLevel(lidar_tex, gis_sampler, lidar_uv, 0.0).r;
                if (job.level < 17u) {
                    let ltap = min(0.05, 0.35 * cell_size(job.level) / max(F.lidar_size_m, 1.0));
                    let l1 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv + vec2f(ltap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let l2 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv - vec2f(ltap, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let l3 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv + vec2f(0.0, ltap), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    let l4 = textureSampleLevel(lidar_tex, gis_sampler, clamp(lidar_uv - vec2f(0.0, ltap), vec2f(0.0), vec2f(1.0)), 0.0).r;
                    h_l = h_l * 0.4 + (l1 + l2 + l3 + l4) * 0.15;
                }
                // Inside 2km core, retain real submerged River Seiont seabed (<0m) beneath our Beer-Lambert SSR estuary water!
                h_e = mix(h_e, h_l, lidar_w);
            }
            h_planet = h_e;
        }

        // Preserve crisp micro-terrain strictly on dry land; suppress procedural noise on oceans & coarse planetary levels!
        var detail_scale = 1.0;
        if (F.dem_mode > 0.5) {
            if (job.level <= 14u) {
                detail_scale = 0.0;
            } else if (h_planet <= 0.35 && lidar_w < 0.5) {
                detail_scale = 0.0;
            } else if (dem_w > 0.001) {
                let gis = textureSampleLevel(gis_mask, gis_sampler, dem_uv, 0.0);
                let micro = mix(0.85, 1.25, gis.b) * (1.0 - 0.25 * gis.a * F.era_urban);
                detail_scale = mix(0.55, micro, dem_w);
            } else {
                detail_scale = 0.55;
            }
        }

        if (near_) { value += detail(job.level, job.at, i, steepness(job.level, land.x, land.y, high)) * detail_scale; }
        let k = ledge_level(job.level);
        if (k >= 0 && near_ && detail_scale > 0.05) {
            let kind = mix(mix(mix(kinds[0], kinds[1], f.x), mix(kinds[2], kinds[3], f.x), f.y),
                mix(mix(kinds[4], kinds[5], f.x), mix(kinds[6], kinds[7], f.x), f.y), f.z);
            var apart = 1.0;
            for (var j = 0u; j < lists[list].near + lists[list].far; j++) {
                let s = lists[list].stones[select(ROOM_ - 1u - (j - lists[list].near), j, j < lists[list].near)];
                if (s.size + SWALLOWED >= job.level) { continue; }
                let off = vec3f(i) - s.at;
                let most = s.bound + 4.0;
                if (dot(off, off) < most * most) { apart = min(apart, smoothstep(1.0, 3.5, stone_at(s, vec3f(i)).w)); }
            }
            if (kind.x * apart > 0.0) {
                let spot = Spot(corner_of(job.at, job.level), vec3f(i) * cell_size(job.level));
                let bent = kind.w + folds(spot, 0u, FOLD_BITS - job.level);
                value -= ledge(spot, altitude(spot) - value * cell_size(job.level), bent, kind.xyz, u32(k)) * mix(0.25, 1.0, land.x) * apart * detail_scale;
            }
        }
        if (job.level == LIFTED && F.dem_mode < 0.5) { value -= lift(land.x) / cell_size(LIFTED); }

        // Anchor Levels 1..14 EVERYWHERE on Planet Earth to our 3-Tier Real-Earth Topography!
        if (F.dem_mode > 0.5 && job.level >= 1u && job.level <= 14u) {
            let cell_m = cell_size(job.level);
            // Smoothly ramp height into levels 1..3 so root bricks never snap abruptly
            let lvl_w = select(1.0, 0.35 * f32(job.level), job.level <= 2u);
            let d_real = (altitude(spot_here) - h_planet * lvl_w) / cell_m;
            value = d_real;
        }

        // Levels 15..18: inside 1.0 m LiDAR core refine to laser precision; on open oceans keep smooth 0.0m sea level!
        if (F.dem_mode > 0.5 && job.level >= 15u && job.level <= 18u) {
            let cell_m = cell_size(job.level);
            if (lidar_w > 0.001) {
                let d_lidar = (altitude(spot_here) - h_planet) / cell_m;
                let w_lvl = select(lidar_w, lidar_w * 0.72, job.level == 18u);
                value = mix(value, d_lidar, w_lvl);
            } else if (h_planet <= 0.15) {
                value = altitude(spot_here) / cell_m;
            }
        }
        // The stones that have grown large enough become ground.
        for (var k = 0u; k < lists[list].near; k++) {
            let s = lists[list].stones[k];
            if (s.size + SWALLOWED == job.level) { value = min(value, stone_at(s, vec3f(i)).w); }
        }
    }
    return clamp(value, -60.0, 60.0);
}
