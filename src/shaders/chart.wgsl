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
// anew comes in over a few frames from the one before it: it is drawn into another layer, and the one before keeps its own.

const SUN_CHARTS = 20u;
const TOP_CHARTS = 18u;
const ALL_CHARTS = 38u;             // the sun's, then those from above
const ON_HAND    = 76u;             // and after them all again, as they were before they were last drawn: a new one
                                    // comes in over a few frames, or every shadow and every sky it changes jumps
const SUN_KEPT   = 16u;             // more layers than charts, for the ones going out, of the sun's
const TOP_KEPT   = 14u;             // and of those from above: no flight, fall or walk replayed used more. When none is
                                    // free a new one shows at once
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
    room   : u32,                   // where it is being drawn, in words, and in the lowest 8 bits the number of this drawing
                                    // there (`height_in`). NOT_DUE: not in this frame
    offset : vec3f,                 // from the middle of the chart to the eye
    lies   : u32,                   // its level in the lowest 8 bits, and above them the layer its pictures lie in. Beside
                                    // `offset`, which all who look anything up read anyway
    shown  : f32,                   // how far this one has come in, 0 to 1. The rest is the one before, at ALL_CHARTS + its index
    hole   : f32,                   // 1 when its middle was left out for a smaller chart, 0 when it holds the whole middle
    // A chart from above is looked up with these alone (dome.wgsl): where the eye is on it, metres from its middle along its own
    // axes, and in one word its level (NO_TOP: there is none), its layer, and how it leans against the axes all of them share.
    eye_on : vec3f,
    top    : u32,                   // 5 bits, 5 bits, and twice 11 bits with a sign
}
const NOT_DUE = 0xffffffffu;
const NO_TOP = 31u;
const MOST_LEAN = 0.25;             // radians, the most those 11 bits say: 1600 km of flight. Only the two widest charts serve for
                                    // longer, and on them all that is ever looked up lies within three texels of the eye
fn level_of(c: Chart) -> u32 { return c.lies & 0xffu; }

// What the sun's charts are looked up with (sun.wgsl): each axis over the chart's edge, and beside it what to add, so a place on
// the chart is one sum. The third axis follows from the other two. These lie in a small picture, a row of three texels for each
// chart and then for each of those before them: three loads cost a third of what ten numbers do that are read from an array by an
// index, and where every thread asks another chart far less than that.
struct SunRow {
    right  : vec4f,
    up     : vec4f,
    drift  : u32,                   // how far shadows have moved on it since it was drawn, for each step of height: twice 16 bits
    holds  : u32,                   // the ball in which the next smaller chart holds all there is: its middle and how large, 8 bits each.
                                    // 0: it takes in all of HELD_BY_NEXT
    high   : f32,                   // what to add to the height
    layer  : u32,
}
fn half_of(level: u32) -> f32 { return bitcast<f32>((level + 126u) << 23u); }       // half a chart's edge: FIRST_HALF times 2 to the level
const DRIFT_UNIT = 0.03125;
const HELD_BY_NEXT = 0.38;          // of a chart's half: the next smaller chart holds every brick this far from the middle
const HELD       = 0.92;            // of a chart's half: so near its middle it holds every brick that is not the next smaller one's
const NO_ROOF = -0.5;       // on a chart from above, a height below all others

// On a chart: to the right and up, 0 to 1 over its edge, and height, 0 to 1 over the same length.
fn on_chart(c: Chart, rel: vec3f) -> vec3f {
    let p = rel + c.offset;
    return vec3f(dot(p, c.right), dot(p, c.up), dot(p, c.towards)) / (2.0 * c.half_) + 0.5;
}
// While it is drawn, a chart's heights lie in a store of 32-bit words, the highest wins. The store is not wiped before each
// drawing: that took 0.07 ms a frame in flight, and twice that in the slowest. Above the 24 bits of a height stands the number
// of the drawing. All that is left from earlier drawings in the same place has a lower one: it loses to anything new, and
// whoever reads tells it by that.
const FULL_HEIGHT = 16777215.0;
fn pack_height(z: f32, room: u32) -> u32 { return (room << 24u) | u32(clamp(z, 0.0001, 0.99999) * FULL_HEIGHT); }
// 0: nothing was drawn there.
fn height_in(word: u32, room: u32) -> u32 { return select(0u, word & 0xffffffu, (word >> 24u) == (room & 0xffu)); }
fn first_of(room: u32) -> u32 { return room & 0xffffff00u; }
