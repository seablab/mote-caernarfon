// WHY: the skyline: for each of 512 directions round the eye and 64 distances, how high the ground up to there
// reaches, as a slope; and after that table another, of the ground that faces down. Of all ground in the store only an
// eighth can be seen; the rest lies behind a hill, or below the horizon. It is kept much coarser (choose.wgsl). This only
// ranks what is made and never decides what is drawn, so to be wrong here costs a little sharpness and nothing else.
//
// Each brick that is drawn raises it (show.wgsl), and the choice of the next frame goes by it. That is a frame late: the eye
// is taken to stand higher by what it flies in 0.06 s, which is more.

const WAYS = 512u;
const RINGS = 64u;
struct Bearing { way : f32, slope : f32, away : f32 }
fn bearing(rel: vec3f) -> Bearing {
    let up = normalize(-F.middle);
    let side = beside(up);
    // From a little above the eye, and more when it moves: what it is about to look over counts as seen.
    let high = dot(rel, up) - 1.0 - 0.06 * length(F.speed);
    let flat_ = vec2f(dot(rel, side[0]), dot(rel, side[1]));
    let away = max(length(flat_), 1e-3);
    return Bearing((atan2(flat_.y, flat_.x) / 6.2831853 + 0.5) * f32(WAYS), high / away, away);
}
fn ring_of(away: f32) -> u32 { return u32(clamp(log2(away) * 2.5 + 2.0, 0.0, f32(RINGS - 1u))); }
const FINE = 65536.0;           // the table holds whole numbers
