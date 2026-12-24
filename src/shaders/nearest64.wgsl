// WHY: the nearest splat wins a pixel in a single 64-bit write: nearness in the high word, the splat's number in the
// low word. Whoever uses this file declares `seen`, an array of `Pixel`, cleared to zero, which is infinitely far away.
//
// The atomics have no load and return nothing, so nothing here can wait for, or depend on, another splat.

alias Pixel = atomic<vec2u>;

fn offer(pixel: u32, id: u32, nearness: f32) { atomicStoreMax(&seen[pixel], vec2u(id, bitcast<u32>(nearness))); }
