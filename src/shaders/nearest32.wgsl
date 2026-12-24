// WHY: what nearest64.wgsl does, for cards without 64-bit atomics (Apple's M1): the same picture, bit for bit, still in
// one pass. Whoever uses this file declares `seen`, an array of `Pixel`, cleared to zero, and binds `ties`.
//
// Two words cannot be written at once, and writing the number after winning on nearness tears: a splat further away,
// held up in between, puts its number over the winner's. So a number is only ever exchanged for the one that was there
// before the splat won. `held` is read first. If a nearer splat was here by then, the maximum says so. If it comes
// later it changes the number, and the exchange fails. A splat leaves only when it has put its number in or a nearer one
// is known, and the nearest of all knows of none. A number comes to a pixel once, so `held` cannot come back. No splat
// waits for another: an exchange fails only because somebody else's went through.
//
// Splat 0 would look like an empty pixel, so every number put in carries the bit `PUT`. Readers take it off with `NUMBER`.
//
// Two splats may be exactly as near, in one pixel of a thousand. The first keeps the pixel, the others go on a list, and
// ties.wgsl then gives it to the largest number, as the 64-bit maximum does.

struct Pixel { number : atomic<u32>, nearness : atomic<u32> }
struct Ties { count : atomic<u32>, list : array<array<u32, 3>> }      // pixel, number, nearness

@group(0) @binding(9) var<storage, read_write> ties : Ties;

const PUT = 0x80000000u;
// Three were the most ever seen. The end is there for a card that throws writes away without saying so: a wrong pixel
// is better than a machine that hangs.
const MOST_TRIES = 1024u;

// Atomics on two places have no order between them in WGSL. A number is below 2^30, so this is `pixel` and nothing else, but
// the card must have `held` before it knows where to look for the nearness.
fn after(pixel: u32, held: u32) -> u32 { return pixel + (held & 0x40000000u); }

fn offer(pixel: u32, id: u32, nearness: f32) {
    let key = bitcast<u32>(nearness);
    if (atomicLoad(&seen[pixel].nearness) > key) { return; }
    let number = id | PUT;
    var held = atomicLoad(&seen[pixel].number);
    let before = atomicMax(&seen[after(pixel, held)].nearness, key);
    if (before == key) {
        let k = atomicAdd(&ties.count, 1u);
        if (k < arrayLength(&ties.list)) { ties.list[k] = array<u32, 3>(pixel, number, key); }
    }
    if (before >= key) { return; }
    for (var tries = 0u; tries < MOST_TRIES; tries++) {
        let put = atomicCompareExchangeWeak(&seen[pixel].number, held, number);
        if (put.exchanged) { return; }
        held = put.old_value;
        // Read by changing nothing: a plain load may be served from a cache that has not heard of the nearer splat yet.
        if (atomicOr(&seen[after(pixel, held)].nearness, 0u) != key) { return; }
    }
}
