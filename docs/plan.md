# mote: a world made of splats

The plan as it was written for the owner on 2026-12-16, before the first line of code, with notes where later steps chose
otherwise. "You" is the owner. What was built and measured since is in [log.md](log.md).

## Context

You want a separate, experimental and highly novel procedural engine: worlds defined by signed distance fields and
drawn with Gaussian splats, with full detail near and far, real motion, light, shadow and transparency, and matter that
is simulated with the same splats. It has to be fast from the core up and run as a WebGPU web app.

Why now: your triangle engine spent half its frame on shadows and most of its effort on pops, cracks and one special
representation per kind of thing. Splats have no mesh to crack or morph, and Chrome now has the 64-bit atomics that a
fast splat renderer needs.

**Your decisions (2026-12-16).** A new repository; the game and its terrain stay untouched.
Crisp solids, soft nature. First proof: orbit to pebble, no pop, no crack. Strong desktop cards first (RTX 3070/3080).
A few proven files may be copied; all splat, field and light code is written new.

## The idea

A ray tracer finds the same surface point again every frame. Here the field is evaluated once, the hit is kept as a
splat, and later frames only move it onto the screen.

1. **Made, not trained.** Splats come straight from the field. Material, normal and filtering are worked out once, when a
   splat is made, never per pixel per frame.
2. **Draw only what the pixels can use.** Splats live in pages of 256, ordered so that the first part of any length covers
   the patch evenly.
3. **Every splat knows its parent's look** and slides from that to its own, so a change of detail cannot pop.
4. **Something solid underneath.** A hidden hull of fully solid cells catches every gap and hides what is behind it.
5. **Light lives on the matter.** Sun, sky and bounce are stored on the splats and refreshed at their own rate. Step 6 chose otherwise: light is worked out for each pixel from charts of the ground, so nothing lags (log, 2026-12-18).
6. **Everything that moves is the same thing:** a page with its own transform, or a free particle in the same format.

Borrowed: thinning pages to pixel density (Dreams, 2015), sliding between parent and child (Hierarchical 3DGS, 2024),
nearest-wins 64-bit writes (Nanite). The closest relative is Unbound, whose developer says it makes splats from visible
field bricks anew every frame; its renderer is not published. I found none that keeps them, as rules 1, 3 and 5 do.

## What is already known

Measured today on your RTX 3080, Chrome 159, 2560x1440:

| Test | Result |
| --- | --- |
| 10.5 M splats, 3-pixel footprint, one 64-bit pass | 1.31 ms |
| The same with two 32-bit passes (the old way) | 2.03 ms |
| Shade every pixel from its splat | 0.28 ms (card was shared, so likely pessimistic) |
| 1 M sun rays through a distance volume | 0.33 ms (card was shared) |

Simulated on the CPU, small pictures, synthetic terrain. Good enough to choose a design, not proof:

- **Pops**, change per frame out of 255 (your limit is 3): hard switch 17.8 raw. Sliding splats, with a filter that uses
  each splat's true position, 3.6 raw and 0.9 after temporal accumulation, the same as a still picture.
- **Gaps:** with a radius of 1.1 cells, 0.001 % of the ground; the hull finds 99 to 100 % of gaps, almost no false alarms.
- **Edges:** round splats draw a 3-pixel bar at 175 % of its true area. Splats clipped at their edge draw it at 100 %.
- **Shallow angles:** with one-pixel cells, level of detail alone gives 13 splats a pixel at eye height. Rule 2 brings it
  to about 2.

## Language and tools

TypeScript, raw WebGPU and hand-written WGSL, served by Vite. No engine framework. Nearly all work runs in shaders and
the host makes about 60 GPU calls a frame, so the host language costs almost nothing.

- **Why not Rust:** wgpu cannot request the 64-bit feature in a browser (issue open, no version planned). Rust compiled to
  WASM comes in later, for physics.
- **Why not native:** in the one direct test found, Chrome matched native at this kind of work. A desktop app can ship
  the same code in Electron 46, now in beta. Native would add async compute and hardware ray tracing; nothing here needs them.
- **Needs** Chrome or Edge 157 or newer with `subgroups` and `texture-formats-tier1`. Other browsers get a plain message. No
  slower second path is built. (`atomic-vec2u-min-max` was needed too until `nearest32.wgsl` drew the same picture without it.)

## How a frame works

Drawn at 1440p, shown at 4K. Budgets are targets for the RTX 3080. The first ones added up to 8.3 ms, so 120 fps was the aim and
60 the floor.

**Reviewed after step 6 (2026-12-18).** The owner found the speed of step 6 good and asked for the targets to be looked at again.
They are now what the passes measured then, standing at the start (`npm run bench`), with a little room: **11 ms, so 90 fps is the
aim, and 60 is still the floor.** Light became one pass with shading, from charts instead of rays, and the hull costs far more than
planned: it is the largest pass, and the first place to look when time is short.

| Pass | What it does | First budget | Measured after step 6 | Budget now |
| --- | --- | ---: | ---: | ---: |
| Cut | Every loaded page decides alone: in view, how many splats, how far it has slid, which children to ask for | 0.3 ms | 0.5 ms | 0.5 ms |
| Build | Refine field bricks and emit their splats, nearest need first, capped | 2.0 ms | what is left | what is left |
| Hull | Solid cells as plain cubes, depth only, then a depth pyramid that hides pages behind it | 0.4 ms | 2.1 to 2.8 ms | 3.0 ms |
| Splat | Skip what is behind the hull; nearest splat wins each pixel in one 64-bit write | 2.0 ms | 1.2 ms | 2.0 ms |
| Close | A pixel where the hull is nearer than the splat is a gap: fill it from its neighbours | 0.2 ms | in shade | in shade |
| Light and shade | Charts drawn a few at a time; each pixel looks up sun, sky and bounce, and closes gaps (was: rays from a share of the splats, then one look-up a pixel) | 1.9 ms | 2.1 ms, 2.5 near rock, 3.5 to 3.8 while the sun is dragged | 2.5 ms, 4.0 dragged |
| Filter | Splats blended at their true positions | none | 0.5 to 0.75 ms | 0.8 ms |
| Upscale | 1440p to 4K, each sample placed at its splat's true position | 1.5 ms | not built | 1.5 ms |

**After the performance pass (2026-12-22)** a frame at 1440 lines takes 4.6 ms standing at the start and 6.5 to 7.5 ms in
flight, so every pass is inside the first budgets' sum of 8.3 ms again. The numbers of each pass are in
[performance-pass.md](performance-pass.md); the table above is as it was after step 6.

- **Nothing waits for the CPU.** Pages ask for their own children on the GPU.
- **Field:** bricks of 16 cells, child = refine(parent) + gain x new detail, so an asteroid and an Earth cost the same for a
  brick. Hard shapes (walls, steps) are short exact lists for each brick, cut down from parent to child.
- **Splat, 20 bytes:** 4 position and edge (all the splat pass reads), 4 normal and roughness, 4 colour, 4 the parent's look,
  4 light. About 36 M splats; 1.5 GB in total with bricks, light volumes and screen buffers.

## First proof: seven steps

One session each. Every step ends with a page you open and a test you do by hand.

| # | Build | Your test | It fails if |
| --- | --- | --- | --- |
| 1 | **Ten million splats.** Repo, page, splat and shade passes, GPU times on screen | Fly through a field of lit marbles and read the numbers | 10.5 M splats take over 2 ms |
| 2 | **Solid ground.** One hillside: bricks, pages, hull, gap closing. Key T shows the exact ray-marched truth | Walk it under a bright magenta sky, and flip T | Any magenta in the ground, or it looks blobbier than the truth |
| 3 | **Detail that follows you.** Pages choose, ask, build and retire on the GPU; sliding; pop meter | Small world (800 m): fall from orbit to 2 m, stop anywhere, climb back | Pop meter over 3, a hole, or a frame over 16 ms |
| 4 | **Down to the pebble.** Detail and stones at every size; colour and roughness filtered when made | Kneel at one pebble, then pull back to orbit from it | The hillside changes colour or brightness on the way |
| 5 | **Earth size.** Whole-number positions, look-ahead, a governor that holds the budget | 100 m up at 1 km/s, then brake hard | A frame over 16 ms, or the picture jitters |
| 6 | **Sunlight.** Sun, sky and bounce on the splats, crisp near shadows, simple sky | Drag the sun from noon to dusk, at 2 m and from orbit | Shadows lag, swim or crawl |
| 7 | **The flight.** Upscaler to 4K and cleanup | Fall from orbit to the pebble and decide: go on, change or stop | You see a pop, a crack or a soft pebble |

**Step 2 decides the engine.** Dreams drew everything with splats first and gave it up for solids because of "microscopic
holes". If holes or softness survive step 2, solids are ray-marched from the same bricks, as Dreams does, and splats
keep everything soft, moving or far. Steps 3 to 7 stand either way.

### Notes for the builder

1. Depth key is the bits of 1/distance in the high word, splat ID in the low word, `atomicStoreMax`, cleared to zero with
   `clearBuffer`. Repeat today's numbers on an idle card at 5, 10 and 20 M splats, plus shading and rays.
2. The field is a density, not a distance: pull each splat onto the surface with two steps of -d/|grad d|. Page order needs no
   sort: a fixed rank for each cell, a bit mask in rank order, a bit count for the slot. Radius 1.1 cells / sqrt(share drawn).
   Hull = 4x4x4-cell blocks wholly inside the solid. The truth view marches the same bricks and feeds the hole meter.
3. One flat pass over the loaded pages, no tree walk: draw a page if it is fine enough and its parent is not. A parent keeps
   drawing the eighths whose child is late, so late is never a hole. All children of one parent share one slide weight,
   complete before the switch. Page table and free list live on the GPU.
4. Each level scatters rounded stones 8 to 30 cells wide, so boulders and gravel come from one rule. Average eight material
   samples a splat; the spread of normals becomes roughness. Meter: mean colour of one hillside at six distances, limit 2.
5. A brick's address is its level and three whole-number cell indices. Subtract the camera in whole numbers, then convert.
   When building runs over, the target splat size grows smoothly across the whole view.
6. (Built instead: nested height charts from the sun and from above, see the log of 2026-12-18.) Nested 128-cubed distance volumes, each twice as large, for soft and far shadows; the splat pass run once from the sun for
   crisp ones within about 40 m. Refresh a splat's light every 8 frames near, 32 far. With a 24-minute day that lags the
   sun by 0.13 degrees, less than its own disc.
7. Depth and motion come from the winning splat's ID, never from a random choice, or the history flickers.

## After the proof

Each gets its own plan. Suggested order:

1. **Crisp solids.** A stone house and a door at one metre: exact shapes, clipped splats, and an exact hit wherever a splat
   grows larger than two pixels.
2. **Soft nature.** One tree, then a forest with wind and a moving sun. Coarse levels keep coverage and normal spread.
   Canopies shade through a density channel in the light volumes, near leaves through the sun's splat map. Least proven.
3. **Living matter.** Calm water, rivers and seas are a wave surface made of splats; particles take over where water breaks
   and give their volume back. Plan for 100,000 particles and aim for 200,000 in 3 to 4 ms (an estimate). Clear water and
   glass get a second nearest-wins layer.
4. **Dig and break.** Edits in the field; pieces that fall as pages with their own transform.
5. **Bodies.** Characters bound to bones, physics in Rust and WASM.

## Risks

| Risk | What we know | Found out | Way out |
| --- | --- | --- | --- |
| Solids look holey or soft | Dreams gave up on it, with pixel-sized splats on a PS4 and no hull underneath | Step 2 | Ray-march the same bricks |
| Building cannot keep up at speed | Estimate 2 to 3 ms at 1 km/s | Step 5 | Larger splats while moving fast |
| Page table on the GPU misbehaves | New code, hard to debug | Step 3 | Choose pages on the CPU, one frame late |
| Upscaler flickers on soft splats | Known from papers | Soft nature | Keep solids exact; about 1 ms of denoising |
| Dense leaves overload memory writes | Reported by the Witcher 4 team (second-hand notes) | Soft nature | Skip against the hull, draw front to back |
| Chrome and Edge only | Safari and Firefox lack the 64-bit feature | Known | Accept for now |

## Step 1 in detail

A new repository, ready for you to commit and put on GitHub:

- `src/main.ts`, `src/camera.ts`, `src/gpu/device.ts` (features, limits, errors shown in red on the page),
  `src/gpu/frame.ts`, `src/gpu/timing.ts`, `src/shaders/common.wgsl`, `splat.wgsl`, `shade.wgsl`
- `scripts/gpu-check.ts`, `README.md`, `AGENTS.md`, `docs/log.md` (every measurement and decision, dated)

Proven pieces of your other projects, each when its step needs it (as built, only the first and the last were taken, and
both were rewritten):

- Step 1: the check that runs shaders in real Chrome (now `scripts/chrome.ts`)
- Step 3: a pop gauge (written new instead: `pops.wgsl`)
- Step 7: the port of the upscaler with its MIT notice, `LICENSE-pmndrs-upscaler.txt`, with the water and mesh-class parts
  taken out

## How it is checked

- `npm run dev` opens the engine at http://localhost:5200. Your hand test decides each step.
- `npm run check` type-checks, compiles every shader in real Chrome and runs small numeric tests.
- On screen: milliseconds per pass, splats drawn, pages built, holes against the truth view, the pop meter.
- Every look constant has a console lever, such as `mote.radius(1.1)`.
- Timed runs only start when the card is idle.

## Sources

[Chrome 157-160 notes](https://developer.chrome.com/blog/new-in-webgpu-157-160) ·
[wgpu issue 10435](https://github.com/gfx-rs/wgpu/issues/10435) ·
[Dreams developer on holes and hulls](https://www.resetera.com/threads/this-was-built-in-dreams-on-a-base-ps4-my-jaw-is-on-the-floor.177884/page-5) ·
[Hierarchical 3DGS](https://arxiv.org/abs/2406.12080) ·
[Claybook](https://media.gdcvault.com/gdc2018/presentations/Aaltonen_Sebastian_GPU_Based_Clay.pdf) ·
[Nanite Foliage](https://dev.epicgames.com/documentation/unreal-engine/nanite-foliage)
