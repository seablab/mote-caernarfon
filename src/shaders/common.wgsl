// WHY: the records and packings every pass shares. The host reads the layout of Frame and Page
// from this text (src/gpu/layout.ts), so no offset is ever counted by hand.

struct Frame {
    eye_at  : vec3i,    // where the eye is: whole steps of `unit` metres from the world's middle
    focal   : f32,      // pixels per unit of tangent
    eye_rest : vec3f,   // and what is left over, metres
    unit    : f32,
    right   : vec3f,
    width   : f32,      // picture size in pixels
    up      : vec3f,
    height  : f32,
    ahead   : vec3f,
    near    : f32,
    sun     : vec3f,    // towards the sun
    radius  : f32,      // footprint of a splat, in spacings
    spacing : f32,      // a page is thinned until its splats are this many pixels apart
    widest  : f32,      // splats with a larger radius, in pixels, are drawn by the triangle hardware
    pages   : u32,
    flags   : u32,
    middle  : vec3f,    // of the world, as seen from the eye. Good to half a metre
    deep    : f32,      // nearness in the finished picture is times this, to fit 16 bits
    feet    : vec3f,    // where the walker's feet look down from, as seen from the eye
    blend   : f32,      // reach of the filter, in pixels
    down    : vec3f,
    detail  : f32,      // ground cells may look this many pixels wide
    soon    : vec3f,    // where the eye will be in a moment, as seen from where it is
    time    : f32,      // seconds
    soon_ahead : vec3f,
    turn    : u32,      // counts frames
    course  : vec3f,    // level direction of travel, for the rays that look along the way
    arc     : f32,      // how fast it goes round the world, radians a second
    speed   : vec3f,    // the eye's, metres a second
    clock   : u32,      // counts frames in which the eye moved
    rise    : f32,      // how fast it climbs, metres a second
    budget  : u32,      // families of bricks made in a frame
    haze    : f32,      // dust in the air, times what is usual
    charts_from : u32,  // level of the smallest chart: chart.wgsl
    high    : f32,      // the eye above the sea, kilometres
    haze_near : f32,    // the stretch the haze is worked out for, kilometres from the eye
    haze_far : f32,
    exposure : f32,     // the eye gets used to the dark
    sky_charts : u32,   // 0: so far away that the skyline does not matter
    bounce  : f32,      // light thrown back by the ground, times what is true
    shift   : vec2f,    // the picture is moved by under a pixel each frame, for the upscaler: pixels
    chunks  : u32,      // the scene's chunks of 64 splats: where the second part of a shared store begins
    // Of the charts, a bit for each: reading a record by its index costs as much as a sample of a picture.
    tops_sure : u32,    // from above: it is there, and the eye within a fifth of its half from its middle
    tops_new  : u32,    // from above: still coming in
    suns_held : u32,    // the sun's: there is one, or one is still going out with none in its place
    suns_new  : u32,    // still coming in, or going out
    suns_two  : u32,    // the one before is still there, going out
    suns_gone : u32,    // and that one alone counts
    suns_apart : u32,   // it lies so far off the next smaller one that some places are near the rim of both (`are_apart`, sun.wgsl)
    suns_hollow : u32,  // its middle was left out for a smaller chart
    suns_were_hollow : u32,     // the same of the one before
    suns_due  : u32,    // drawn anew in this frame
    tops_due  : u32,
    sun_quick : f32,    // how much the sun is being dragged, 0 to 1. 0 while it stands or only the day goes by
    tops_right : vec3f, // the axes the charts from above are drawn along: the same for all of them until the eye has flown
    dem_mode : f32,     // 0 = stock procedural planet, 1 = real-world Caernarfon EPSG:27700 DEM patch
    tops_up   : vec3f,  // five kilometres. One drawn before that leans a little against them (`on_top`, dome.wgsl)
    dem_half : f32,     // half-width of DEM patch, metres
    tops_towards : vec3f,
    era_forest : f32,   // 0..1 live era woodland cover weight
    dem_origin_at : vec3i,      // DEM patch centre on planet surface (alt=0), in steps of 1/256 m
    era_pasture : f32,          // 0..1 live era cleared agricultural pasture weight
    dem_origin_rest : vec3f,    // sub-step rest of DEM patch centre, metres
    era_urban : f32,            // 0..1 live era urban town & road footprint weight
    dem_east : vec3f,           // unit vector along BNG +Easting on planet sphere
    era_industrial : f32,       // 0..1 live era industrial slate quay & Dinorwig quarry scar weight
    dem_north : vec3f,          // unit vector along BNG +Northing on planet sphere
    lidar_size_m : f32,         // side length of 1m LiDAR square (2048 m), 0 if disabled
    dem_up : vec3f,             // unit vector along DEM patch zenith
    era_ortho : f32,
    lidar_min_m : vec2f,        // SW corner of nested 1m Wales LiDAR patch relative to DEM centre, metres
    ao : f32,                   // screen-space visibility bitmask occlusion strength, times what is usual
    bloom : f32,                // dual-lobe highlight glow strength, times what is usual
    earth_trig : vec4f,         // (sinLat0, cosLat0, sinLon0, cosLon0) anchoring Whole-Planet Earth to dem_up
}

// Where the view's axis meets the picture, in pixels from its corner: the middle, moved by this frame's shift
// (src/gpu/upscaler.ts). Every pass that goes between a pixel and a direction asks here, or the passes would draw
// one frame at two places.
fn axis_of(f: Frame) -> vec2f { return 0.5 * vec2f(f.width, f.height) + f.shift; }

const DRAW_EVERY_PAGE  = 1u;    // no culling
const DRAW_EVERY_SPLAT = 2u;    // no thinning
const SHOW_PAGES       = 4u;    // colour by page instead of by material
const MAGENTA_SKY      = 8u;    // a sky that cannot be mistaken for ground, to find holes by eye
const NO_CLOSING       = 16u;   // leave gaps open
const NO_FILTER        = 32u;   // each pixel takes its own splat's colour, unblended
const NO_SLIDING       = 64u;   // detail switches at once, as before step 3
const PLAIN_LIGHT      = 256u;  // a sun that nothing hides, and no air: light.wgsl
const NO_SHADOWS       = 512u;

// Splats are stored in chunks of 64. A splat's number is its chunk times 64 plus its place there.
const CHUNK = 64u;
const NUMBER = 0x7fffffffu;     // a splat's number in the picture, without the mark nearest32.wgsl puts on it

// No pass binds more than eight storage buffers, which every card offers, so things that are read together share a
// store, each in a part of its own that starts at a fixed place. Where it lies by splat or chunk comes first, so the
// passes that read only that part read it as before.
// The place store: where each splat lies (`pack_place`), from 0, then how its parent looked (`pack_elder`).
fn elder_from(f: Frame) -> u32 { return f.chunks * CHUNK; }
// The chunk table: the page of each chunk, from 0. The ground keeps two more parts after it: the chunks of each page,
// eight a page, and its solid blocks, a bit for each, two words a page.
fn chunks_from(f: Frame) -> u32 { return f.chunks; }
fn hull_from(f: Frame) -> u32 { return f.chunks + 8u * f.pages; }

// A page is a patch of up to 512 splats in up to 8 chunks. The first part of any length covers it evenly.
struct Page {
    origin  : vec3i,    // corner of the cube that holds the page, in steps of Frame.unit
    size    : f32,      // edge of that cube, metres
    centre  : vec3f,    // sphere around the page, metres from that corner
    reach   : f32,
    axis    : vec3f,    // mean normal
    spread  : f32,      // sine of the widest angle between the axis and a normal in the page
    spacing : f32,      // metres between neighbours when every splat is drawn
    count   : u32,
    owner   : u32,      // the thing it belongs to
    uneven  : f32,      // how far its normals scatter: 0 for a plane
}

// From the eye to a place. The large numbers are taken from each other while they are whole, so nothing is lost.
// Beyond the reach of that (the far side of a world) half a metre does not matter.
fn from_eye(f: Frame, at: vec3i) -> vec3f {
    let far = vec3f(at) - vec3f(f.eye_at);
    return select(vec3f(at - f.eye_at), far, abs(far) > vec3f(1.0e9)) * f.unit - f.eye_rest;
}

// Project an eye-relative position onto the real-world DEM patch UV (0..1) and smooth border blend weight (0..1).
fn dem_uv_rel(f: Frame, rel_from_eye: vec3f) -> vec3f {
    if (f.dem_mode < 0.5) { return vec3f(0.0); }
    let dem_from_eye = from_eye(f, f.dem_origin_at) + f.dem_origin_rest;
    let rel = rel_from_eye - dem_from_eye;
    let e = dot(rel, f.dem_east);
    let n = dot(rel, f.dem_north);
    let half_ = max(f.dem_half, 1.0);
    let u = e / (2.0 * half_) + 0.5;
    let v = 0.5 - n / (2.0 * half_);
    let border = max(abs(u - 0.5), abs(v - 0.5));
    let w = 1.0 - smoothstep(0.45, 0.50, border);
    return vec3f(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), w);
}

// Project an eye-relative position onto the nested 1.0 m LiDAR / high-res core ortho UV (0..1) and edge feather weight (0..1).
fn lidar_uv_rel(f: Frame, rel_from_eye: vec3f) -> vec3f {
    if (f.dem_mode < 0.5 || f.lidar_size_m < 1.0) { return vec3f(0.0); }
    let dem_from_eye = from_eye(f, f.dem_origin_at) + f.dem_origin_rest;
    let rel = rel_from_eye - dem_from_eye;
    let e = dot(rel, f.dem_east);
    let n = dot(rel, f.dem_north);
    let u = (e - f.lidar_min_m.x) / f.lidar_size_m;
    let v = 1.0 - (n - f.lidar_min_m.y) / f.lidar_size_m;
    let border = max(abs(u - 0.5), abs(v - 0.5));
    let w = 1.0 - smoothstep(0.45, 0.50, border);
    return vec3f(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), w);
}

// Project any unit radial direction on mote's sphere onto Whole-Planet Earth equirectangular UV (0..1):
// u = (lon + 180) / 360, v = (90 - lat) / 180, rotated so (lat0, lon0) sits cleanly at dem_up!
fn earth_equirect_uv(f: Frame, dir_unit: vec3f) -> vec2f {
    let x = dot(dir_unit, f.dem_east);
    let y = dot(dir_unit, f.dem_north);
    let z = dot(dir_unit, f.dem_up);
    let sLat = f.earth_trig.x;
    let cLat = f.earth_trig.y;
    let sLon = f.earth_trig.z;
    let cLon = f.earth_trig.w;
    // Standard Earth ECEF local ENU basis at (lat0, lon0)
    let up_e    = vec3f(cLat * cLon, cLat * sLon, sLat);
    let east_e  = vec3f(-sLon, cLon, 0.0);
    let north_e = vec3f(-sLat * cLon, -sLat * sLon, cLat);
    let p_e = x * east_e + y * north_e + z * up_e;
    let lat = asin(clamp(p_e.z, -1.0, 1.0));
    let lon = atan2(p_e.y, p_e.x);
    let u = fract(lon / 6.28318530718 + 0.5);
    let v = clamp(0.5 - lat / 3.14159265359, 0.0005, 0.9995);
    return vec2f(u, v);
}

fn in_view(f: Frame, rel: vec3f, reach: f32) -> bool {
    let z = dot(rel, f.ahead);
    if (z < f.near - reach) { return false; }
    let tx = 0.5 * f.width / f.focal;
    let ty = 0.5 * f.height / f.focal;
    let x = abs(dot(rel, f.right)) - z * tx;
    let y = abs(dot(rel, f.up)) - z * ty;
    return x <= reach * sqrt(1.0 + tx * tx) && y <= reach * sqrt(1.0 + ty * ty);
}

// What the cut decides and the later passes read.
struct Work {
    x       : u32,              // indirect dispatch of the splat pass
    y       : u32,
    z       : u32,
    batches : atomic<u32>,      // chunks, or parts of one, to draw
    splats  : atomic<u32>,
    pages   : atomic<u32>,
    hull_corners : u32,         // indirect draw of the hull
    hull_blocks  : atomic<u32>,
    hull_first   : u32,
    hull_base    : u32,
    late    : atomic<u32>,      // pages on screen whose cells are too large by more than a tenth
    worst   : atomic<u32>,      // how many times too large the worst one is, in hundredths
}
// The same, for the passes after the cut, which only read it.
struct WorkRead {
    x : u32, y : u32, z : u32, batches : u32, splats : u32, pages : u32,
    hull_corners : u32, hull_blocks : u32, hull_first : u32, hull_base : u32, late : u32, worst : u32,
}
// What the cut decides, in one store: `Work`, then in `list` the footprint and slide of each page, from 0, and the
// batches to draw, from F.pages. The splat pass and the hull are dispatched and drawn from `Work` itself.
struct Drawing { work : Work, list : array<vec2u> }
struct DrawingRead { work : WorkRead, list : array<vec2u> }

// The pages in the picture, before those behind the hull are left out (behind.wgsl): each a page in 22 bits, above it the
// number of its splats to draw, less one; and how far from the page's middle the middles of its splats lie at most, metres.
// The pass that goes through them is dispatched from the head.
struct InPicture { x : u32, y : u32, z : u32, count : u32, list : array<vec2u> }
fn pack_in_picture(page: u32, count: u32, reach: f32) -> vec2u { return vec2u(page | ((count - 1u) << 22u), bitcast<u32>(reach)); }

// A batch is a page, and a chunk with the number of its splats to draw (less one) above it.
fn pack_batch(page: u32, chunk: u32, live: u32) -> vec2u { return vec2u(page, chunk | ((live - 1u) << 24u)); }

// Place: 8 bits an axis inside the page's cube. Above it, how far along its parent's normal the splat must go
// to lie on its parent's surface: 8 bits for +-SLIDE cells. Its own normal would not do: the side of a stone
// that is new here looks level, and would never meet the ground.
const SLIDE = 2.5;
fn pack_place(p: vec3f, slide: f32) -> u32 {
    let q = vec3u(clamp(p, vec3f(0.0), vec3f(0.99999)) * 256.0);
    let s = bitcast<u32>(i32(round(clamp(slide / SLIDE, -1.0, 1.0) * 127.0))) & 255u;
    return q.x | (q.y << 8u) | (q.z << 16u) | (s << 24u);
}
fn unpack_slide(w: u32) -> f32 { return f32(bitcast<i32>(w) >> 24u) / 127.0 * SLIDE; }
fn unpack_place(w: u32) -> vec3f {
    return (vec3f(f32(w & 255u), f32((w >> 8u) & 255u), f32((w >> 16u) & 255u)) + 0.5) / 256.0;
}

// Normal: octahedral, 12 bits an axis. Above it the roughness, 4 bits, and the parent's, 4 bits.
fn pack_normal(n: vec3f, rough: f32) -> u32 { return pack_normals(n, rough, rough); }
fn pack_normals(n: vec3f, rough: f32, elder: f32) -> u32 {
    let m = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let flip = (1.0 - abs(m.yx)) * select(vec2f(-1.0), vec2f(1.0), m >= vec2f(0.0));
    let o = select(m, flip, n.z < 0.0) * 0.5 + 0.5;
    let q = vec2u(round(clamp(o, vec2f(0.0), vec2f(1.0)) * 4095.0));
    return q.x | (q.y << 12u) | (u32(round(clamp(rough, 0.0, 1.0) * 15.0)) << 24u) | (u32(round(clamp(elder, 0.0, 1.0) * 15.0)) << 28u);
}
fn unpack_normal(w: u32) -> vec3f {
    let o = vec2f(f32(w & 4095u), f32((w >> 12u) & 4095u)) / 4095.0 * 2.0 - 1.0;
    let z = 1.0 - abs(o.x) - abs(o.y);
    let t = max(-z, 0.0);
    return normalize(vec3f(o + select(vec2f(t), vec2f(-t), o >= vec2f(0.0)), z));
}
fn unpack_rough(w: u32, slide: f32) -> f32 { return mix(f32(w >> 28u), f32((w >> 24u) & 15u), slide) / 15.0; }

// Colour: linear light stored as its square root, which spends the 8 bits where the eye needs them.
fn pack_colour(c: vec3f) -> u32 { return pack4x8unorm(vec4f(sqrt(clamp(c, vec3f(0.0), vec3f(1.0))), 0.0)); }
fn unpack_colour(w: u32) -> vec3f { let c = unpack4x8unorm(w).rgb; return c * c; }

// Above the colour: how much the splat bends, as 1 / radius in its own cells, 4 bits, and as its parent had it, 4 bits.
fn pack_bend(own: f32, elder: f32) -> u32 {
    let q = vec2u(round(sqrt(clamp(vec2f(own, elder), vec2f(0.0), vec2f(1.0))) * 15.0));
    return (q.x << 24u) | (q.y << 28u);
}
fn unpack_bend(w: u32, slide: f32) -> f32 {
    let b = vec2f(f32((w >> 24u) & 15u), f32(w >> 28u)) / 15.0;
    return mix(b.y * b.y, b.x * b.x, slide);
}

// Where a ray (length 1 along the view) meets a splat, as a depth; 0 if it misses. A splat is a disc on the
// ground, and a piece of a ball on a stone. Flat discs stuck out over the edge of a small stone like scales,
// and its outline jumped whenever finer splats took over. `bend` in 1 / metres.
fn meet_splat(rel: vec3f, normal: vec3f, bend: f32, reach: f32, ray: vec3f) -> f32 {
    var t = 0.0;
    if (bend <= 0.0) {
        let slope = dot(normal, ray);
        if (slope > -1e-5) { return 0.0; }
        t = dot(normal, rel) / slope;
    } else {
        let radius = 1.0 / bend;
        let middle = rel - normal * radius;
        let along = dot(ray, middle) / dot(ray, ray);
        let past = middle - ray * along;
        let inside = radius * radius - dot(past, past);
        if (inside < 0.0) { return 0.0; }
        t = along - sqrt(inside / dot(ray, ray));
    }
    let off = ray * t - rel;
    return select(0.0, t, dot(off, off) <= reach * reach);
}

// The parent's look, in one word, as the difference from the splat's own: 7 bits an axis for how the normal
// leans, 6 bits a channel for the colour. Small differences are kept finely and large ones coarsely (the
// steps grow with the square). The whole look in 32 bits was too coarse: smooth sand flickered while it slid.
// Even steps with a low limit cut off the large ones: moss jumped to rock.
const LEAN = 1.2;
const TINT = 0.6;
fn beside(n: vec3f) -> mat2x3f {
    let a = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.7)));
    return mat2x3f(a, cross(n, a));
}
fn in_steps(x: f32, range: f32, most: f32) -> u32 {
    let y = sign(x) * sqrt(min(abs(x) / range, 1.0));
    return u32(round((y * 0.5 + 0.5) * most));
}
fn from_step(w: u32, range: f32, most: f32) -> f32 {
    let y = f32(w) / most * 2.0 - 1.0;
    return y * abs(y) * range;
}
fn pack_elder(own_n: vec3f, own_c: vec3f, n: vec3f, c: vec3f) -> u32 {
    let b = beside(own_n);
    let m = n / max(dot(n, own_n), 0.5);
    let d = sqrt(clamp(c, vec3f(0.0), vec3f(1.0))) - sqrt(own_c);
    return in_steps(dot(m, b[0]), LEAN, 126.0) | (in_steps(dot(m, b[1]), LEAN, 126.0) << 7u)
         | (in_steps(d.x, TINT, 62.0) << 14u) | (in_steps(d.y, TINT, 62.0) << 20u) | (in_steps(d.z, TINT, 62.0) << 26u);
}
fn elder_normal(w: u32, own: vec3f) -> vec3f {
    return normalize(own + beside(own) * vec2f(from_step(w & 127u, LEAN, 126.0), from_step((w >> 7u) & 127u, LEAN, 126.0)));
}
fn elder_colour(w: u32, own: vec3f) -> vec3f {
    let c = max(sqrt(own) + vec3f(from_step((w >> 14u) & 63u, TINT, 62.0), from_step((w >> 20u) & 63u, TINT, 62.0), from_step(w >> 26u, TINT, 62.0)), vec3f(0.0));
    return c * c;
}

fn hash(x: u32) -> u32 {
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
fn hash2(a: u32, b: u32) -> u32 { return hash(a ^ (hash(b) + 0x9e3779b9u)); }
fn unit(h: u32) -> f32 { return f32(h >> 8u) / 16777216.0; }
