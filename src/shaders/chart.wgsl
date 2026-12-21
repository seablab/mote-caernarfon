// WHY: which places the sun and the sky reach. The world is drawn a second time as it looks from very far away:
// once as the sun sees it, once from straight above. Such a picture keeps only heights towards the one who looks,
// and is called a chart. Charts are nested around the eye, each twice as wide as the one before, and a brick goes
// into one of them only: the smallest that holds it. Its splats are then about as large as the chart's texels.
// So a place is in the sun if it is clear in every chart it lies in: what shades it may be a pebble at hand or a
// mountain 200 km away.
//
// The sun is half a degree wide. Seen over the distance at which a chart's bricks lie that is always the same few
// texels. Shadows come out sharp near what casts them and soft far from it, at one cost.
//
// A chart stays where it was drawn until it is drawn anew, some frames later, and its texels lie on a grid fixed
// to the world. So no shadow moves because the eye does. The host decides when: src/gpu/charts.ts. A chart drawn
// anew comes in over a few frames from the one before it, which is kept in a layer after those of the charts of its kind.

const SUN_CHARTS = 20u;
const TOP_CHARTS = 18u;
const ALL_CHARTS = 38u;             // the sun's, then those from above
const ON_HAND    = 76u;             // and after them all again, as they were before they were last drawn: a new one
                                    // comes in over a few frames, or every shadow and every sky it changes jumps
const SUN_KEPT   = 16u;             // layers after the charts that keep the ones going out, of the sun's
const TOP_KEPT   = 18u;             // and of those from above. When none is free a new one shows at once
const SUN_SIZE   = 2048u;           // texels along an edge
const TOP_SIZE   = 1024u;
const TILE       = 8u;              // texels: a tile knows the highest and lowest of its texels and its neighbours'
const FIRST_HALF = 0.5;             // metres: half the edge of the chart of level 0. Level 1 is twice that
const OVERLAP    = 0.55;            // a chart also takes bricks this far inside the next smaller one's edge, so
                                    // none is missing while one of the two is newer than the other
const SUN_WIDTH  = 0.00465;         // the sun's radius, seen from a distance of 1

struct Chart {
    right  : vec3f,
    half_  : f32,                   // half its edge, metres. 0: there is none yet
    up     : vec3f,
    texel  : f32,                   // metres
    towards : vec3f,                // the one who looks
    room   : u32,                   // where it is being drawn, in words. NOT_DUE: not in this frame
    offset : vec3f,                 // from the middle of the chart to the eye
    level  : u32,
    shown  : f32,                   // how far this one has come in, 0 to 1. The rest is the one before, at ALL_CHARTS + its
                                    // index, whose `room` is the layer that keeps it
    hole   : f32,                   // 1 when its middle was left out for a smaller chart, 0 when it holds the whole middle
}
const NOT_DUE = 0xffffffffu;
const NO_ROOF = -0.5;       // on a chart from above, a height below all others

// On a chart: to the right and up, 0 to 1 over its edge, and height, 0 to 1 over the same length.
fn on_chart(c: Chart, rel: vec3f) -> vec3f {
    let p = rel + c.offset;
    return vec3f(dot(p, c.right), dot(p, c.up), dot(p, c.towards)) / (2.0 * c.half_) + 0.5;
}
// 0 is kept for "nothing there".
fn pack_height(z: f32) -> u32 { return u32(clamp(z, 0.0001, 0.99999) * 4294967040.0); }
