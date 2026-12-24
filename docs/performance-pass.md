# Performance pass, December 2026

What was done on 21 and 22 December 2026 against main at `30d4bf3`, piece by piece: what each piece changes, what it brought,
which files it touches, what was tried and left out, and what was learned about where the time goes. The short story, the
checks and the tests by hand are in [log.md](log.md).

Figures: RTX 3080, Chrome 159, 2560 x 1440, unless a line says otherwise. "Before" is main, or the state just before the piece
where that is said.

## In short

| | Main | Now |
| --- | ---: | ---: |
| **A whole frame at 1920 x 1080, ms**: the middle one, where the slowest twentieth begins, the worst |  |  |
| Standing at the start | 6.0, 7.4, 7.8 | 2.9, 3.7, 3.9 |
| 12 m up, 60 m/s | 11.8, 13.5, 15.8 | 5.2, 6.0, 6.6 |
| 12 m up, full speed (680 m/s) | 12.2, 14.1, 14.8 | 5.6, 6.2, 6.5 |
| 100 m up, 780 m/s | 10.8, 12.6, 13.6 | 4.9, 5.5, 5.8 |
| Running, 15 m/s | 11.8, 13.1, 14.5 | 5.3, 5.8, 6.6 |
| **At 2560 x 1440** |  |  |
| Standing at the start | 9.4, 10.8, 11.4 | 4.6, 5.5, 6.0 |
| 12 m up, 60 m/s | 15.1, 16.7, 17.9 | 6.9, 8.1, 9.1 |
| 12 m up, full speed (680 m/s) | 15.9, 17.4, 18.4 | 7.5, 8.1, 8.4 |
| 100 m up, 780 m/s | 14.0, 15.4, 16.4 | 6.5, 7.2, 7.7 |
| Running, 15 m/s | 14.9, 16.2, 17.5 | 7.0, 7.7, 8.3 |
| **At 3840 x 2160 with every pixel drawn** |  |  |
| Standing at the start | 18.1, 20.8, 21.8 | 9.2, 10.2, 10.9 |
| 12 m up, 60 m/s | 23.9, 26.0, 27.4 | 11.4, 12.9, 14.1 |
| 12 m up, full speed (680 m/s) | 25.9, 27.9, 28.9 | 12.7, 13.3, 13.8 |
| 100 m up, 780 m/s | 22.1, 24.3, 25.6 | 10.6, 11.3, 11.7 |
| Running, 15 m/s | 23.9, 25.3, 26.9 | 11.8, 12.4, 12.7 |
| **Making a family of eight bricks**, µs | 14.0 | 5.1 |
| **What the card holds** at 1440 lines, and at 4K, GB | 5.13, 5.41 | 4.33, 4.60 |
| **From opening the page to flying**: a first visit, a second one, s | 5.48, 1.60 | 3.83, 1.25 |
| **What the script throws away** a frame, KB | 87 | 26 |

Three rules held throughout:

- Bricks that touch must agree on the edge they share, and ground made again must come out as it did the first time.
- No hole and no artifact that main does not have.
- What must help by reasoning stays even where nothing can be measured. What measures slower goes, and is listed below.

The ground is no longer the same as on main to the last bit. How far apart the two lie is said with each piece.

## The pieces

### Memory

**Fields made again instead of kept.** The idea is HYowshi's (pull request 5), and the credit stays there. A brick's field,
13.7 KB of weights, was kept as long as the brick was split. Now it is kept only while one of its children is itself split, or
while somebody walks on it. When it is needed again it is made again from its parent's, which is always kept then, so it is
always one step and never a chain.

The field must come out as it did the first time. Two things see to that. The stones that went into it are written down with
the family when it is first made (`Stock` in `stones.wgsl`, 1,232 bytes a family), and nothing is looked up again. And where a
neighbour needs to know which stones stand on the ground of a brick whose field is gone, it reads them from the same list. The
list has room for 28 of those and for 5 that became ground; in 0.9 million fields the most were 23 and 4, and the check fails
if one is ever left out.

*Why the pull request tore holes*, measured now: it kept only every fourth level's field. A stone that asks for the ground it
stands on then landed on ground up to three levels coarser. Of 108,708 fields made again while standing at the start, 12,234
came out different (11 %), of those at your feet 13.5 %, after a low flight 7.6 %; all of them on the levels that carry
stones. A brick made from such a field no longer agrees with its neighbour. With every field there to look in, 0 of 108,702
differ. So the idea was sound, and what was missing was the list of stones.

| | Main | Now |
| --- | ---: | ---: |
| Fields | 1,616 MB | 722 MB |
| Stones written down | | 141 MB |
| The whole ground store | 3.80 GB | 3.05 GB |

The check "Fields made again are the same to the bit" makes some 4,800 of them anew and compares every weight, and does the
same after four starts of a fast flight. A second one, "A brick is its parent refined, to the bit", reads back what
`refine.wgsl` wrote and works out the same on its own: 219,488 weights. Both fail when the shader is broken on purpose.

Files: `choose`, `gather`, `refine`, `emit`, `forest`, `stones`, `march` (shaders), `ground.ts`, `scene.ts`, `check.ts`,
`light.ts`, new `check/again.ts` and `check-again.wgsl`.

**Four layers fewer from above.** 18 spare layers held charts that were going out, and at most 14 were ever in use (nine
flights through the real scheduler). 67 MB. File: `chart.wgsl`.

### Making ground

A family is the eight children of a brick. Flying, 384 of them are made in every frame, which was the largest part of the
worst frames. One microsecond a family is about 0.37 ms a frame.

| µs a family | Main | Now |
| --- | ---: | ---: |
| Fields made again, one a family |  | 0.25 |
| Stones of the bricks that split | 0.19 | 0.21 |
| Their fields | 1.06 | 0.46 |
| Stones of the eight children | 1.12 | 0.57 |
| Their fields | 4.48 | 1.62 |
| Cells and splats | 7.14 | 2.03 |
| **All of it** | **14.0** | **5.1** |

- **Stones refused early, and sorted first.** The highest share of stones any ground allows is known before the seven waves of
  noise that decide on one, so most places are refused before any noise. The few places that must be looked up anew are listed
  first and then dealt out over the threads. The eight children of a brick look together, since their searches overlap.
- **Ledges under stones** (HYowshi, pull request 5). Not a saving but a fault: beside coarser ground a stone's place left out
  the ledges of bedded rock.
- **Noise only where it is used, both weights of a word at once, cells by column.**
- **A brick refined by rows.** Each thread makes two rows of weights from end to end. Along a row a wave changes its shape
  only where the row passes into the next cell of the wave's lattice. The slopes at the lattice points are worked out once a
  brick. What only some bricks need (beds, stones, very coarse levels) has a loop of its own. The bricks that are split, of
  which a frame has too few to fill the card, are made by two groups each.
- **Splats in three steps.** Finding the cells, making the splats and adding up were one pass whose threads all held the room
  of the most costly part. Apart, more of them run at once. A splat asks only the stones near its block of cells, pulls itself
  to the surface until it is within 0.1 cell (its place is stored in steps of 1/16), and reads the beds and the wide waves
  from what the brick prepared.

How far the ground moved: levels without beds are the same but for 10 to 50 weights in a million; with beds 78 to 95 % of the
weights are the same and none is off by more than 0.016 of a cell. Splats lie as near to their surface as before or nearer. 58
to 64 % keep the same place, 28 to 34 % moved by one step (1/16 cell). No level is lighter or darker by more than 0.1 of 255.
For that the light which mountains lose to waves too fine to show was set anew (`UNEVEN_LAND`, 0.9 to 0.82): without it,
mountains seen from 40 km up moved by 2.1 of 255 on the way to orbit, where the check allows 2. They move by 1.9 now.

Files: `refine`, `gather`, `emit`, `field`, `stones`, `choose`, `skin` (shaders), `ground.ts`, new `check/waves.ts` and
`check-waves.wgsl`.

### Shading

The largest pass of a standing frame. What cost most was not looking things up but the arithmetic of 20 charts of the sun and
of up to 14 from above, for every pixel.

- **Charts asked once for 64 pixels** (`asked.wgsl`). The pixels of a group put a box round the places they show, and each
  chart is asked once whether anything in it could shade the box. A pixel then looks only at the charts that said yes. The
  answer is the same by construction. The texels of the charts from above do the same.
- **Fewer reads of the charts, less held across them.** The card gives every thread room for the most that any of them holds
  at once. The sun is asked first and alone, then what stands around, then colour and light.
- **The sun's looks.** The records of the sun's charts are in a small picture. One place is worked out straight towards the
  sun and every chart starts from it, where each had started from its own.
- **Sunlit ground around.** What it throws back was read from the charts texel by texel, at four places round every pixel. Now
  all four are sampled at once, and only where one of them has a roof or a step beside it are its four texels judged one by
  one. No pixel moves by more than 0.6 of 255, and the whole by 0.0001.
- **One set of axes for the charts from above.** A place is turned into them once, not for each of up to a dozen looks. They
  change every five kilometres of flight; a chart drawn before that leans a little against them, and its record says by how
  much. With that made good no pixel is off by more than 0.2 of 255 after a flight of 60 km; without it, by 1.2.
- **A table for the open sky.** 128 x 256 directions, made once a frame; a pixel of sky took 20 steps through the air. Looking
  at the sky alone: 1.0 to 1.1 ms before, 0.22 now. No value is off by more than 0.1 of 255.

| Shading, ms | Main | Now |
| --- | ---: | ---: |
| Standing at the start | 3.23 | 1.20 |
| Looking at your feet | 4.71 | 1.67 |
| 60 m up | 4.55 | 1.78 |
| 2 km up | 3.30 | 1.33 |
| From orbit | 0.57 | 0.40 |
| 12 m up, 60 m/s | 4.29 | 1.62 |
| 12 m up, full speed | 5.14 | 2.00 |
| 4K, standing | 8.09 | 3.00 |
| 4K, 12 m up, 60 m/s | 9.62 | 3.64 |

Files: `shade`, `sun`, `dome`, `chart`, `chart-top`, `sky`, `haze`, `air-tables`, `common` (shaders), new `asked.wgsl`,
`charts.ts`, `air.ts`, `frame.ts`, `check-shade.wgsl`, `check/light.ts`.

### Shadows, for the eye

**Flashes at the rim.** Near its rim a chart can miss the ground of a place while the bricks beside it stand over it. What
stands in that ring is now left to the next chart, wherever that one is sure to hold it. In fast flight 33 of 24,384 points
flash dark on main, 1 now. The new check is "Shadows do not flash while the eye moves" and fails on main.

**Light spots in shadows.** They had one cause: splats that the sun sees from the side leave single empty texels in the
charts, and the sun shone through. A texel that lies far under all eight round it is now lifted to the lowest of them. 1,174
such pinholes on 35 pictures before, none now. Over 17 views, held against charts of twice the resolution: 1.1 light spots a
view where main has 1.8, and of a million pixels 1 is dark that should be lit, 76 on main.

**Zooming out to orbit from inside a shadow.** Four faults, one of them brought in by this pass's own first cure for the
flashes and found only because the owner asked about this flight. A chart drawn again before its last drawing had come in
dropped the one before; two neighbours that each held half of a shadow let half the sun through; the smallest chart was
retired with its newest drawing although the one before still showed; and between two charts, neither of which held a rock,
there was a gap that main has too. Old and new charts are now put together separately and then blended by how much each has
come in. Patches of 8 x 8 pixels in which the charts change the sun by a quarter or more in one frame, over the whole flight:

| From | Main | Now |
| --- | ---: | ---: |
| Beside a boulder | 27 | 1 |
| A slope in the shade | 61 | 0 |
| Below a cliff | 67 | 0 |
| Hills in the evening | 140 | 2 |
| Open ground at noon | 7 | 0 |

**A moving sun.** Every chart that was drawn anew cut the edge of a shadow into other texels, and the shadow stepped. Now the
last drawing is followed along with the sun by a shift (`drift`) and drawn anew a sixth as often, ahead of the sun; how high
the thing stands that throws the shadow decides how far its edge moves. With the day running (24 minutes long), the light on
the mean place goes to and fro by 1.5 % of the sun in two seconds in the afternoon and by 2.7 % in the evening; before by 9.3
and 7.0. With the sun dragged by hand the jumps are 2 to 10 times fewer.

Files: `sun`, `chart`, `chart-sun`, `chart-cut`, `common` (shaders), `charts.ts`, `check/light.ts`, new `check/charts.ts`.

### The charts

Drawing them, milliseconds a frame in live flight: all frames, then where the slowest twentieth begins.

| Flight | Before | Asked less and spread | And drawn ahead of the eye |
| --- | ---: | ---: | ---: |
| Walking | 0.85, 1.95 | 0.58, 1.23 | 0.41, 1.10 |
| Low, 60 m/s | 1.09, 3.15 | 0.67, 1.35 | 0.54, 1.15 |
| 300 m/s | 1.42, 3.35 | 0.84, 1.75 | 0.66, 1.53 |
| 150 m up, 480 m/s | 0.92, 2.22 | 0.60, 1.15 | 0.44, 1.0 |

- **Asked less.** Most bricks lie in none of the two or three charts that are drawn in a frame, and a bit says so instead of a
  record. When several charts are due at once they are spread over frames, but for those that would flash. The store of
  heights is not wiped any more, and layers that are kept are not copied.
- **Drawn ahead of the eye.** A chart is drawn a little ahead in the direction of the flight, so it serves longer: a quarter
  less in every flight.
- **The plan on the processor**: 36 to 9 µs a frame, and it tells the card the same (9,860 frames compared).

Files: `chart-cut`, `chart-splat`, `chart-sun`, `chart-top`, `chart` (shaders), `charts.ts`, `layout.ts`.

A trap on main, and not a saving: the list of what the charts draw gave a page number 20 bits, too few for a store above 2.28
times `ROOM`, and shadows would have been drawn from the wrong bricks. It has 26 now.

### The other passes

| Pass | Before | Now | What changed |
| --- | ---: | ---: | --- |
| Choosing what to split | 0.62 | 0.19 | Marks of one word a family instead of whole records; `skyline.wgsl` split off; the horizon is raised by `show`, which sees every brick anyway |
| Hull | 1.48 | 0.45 | Faces between two full blocks are not drawn |
| Splats | 1.51 | 0.93 | The test of a pixel against a splat as sums along the row; pages behind the hull left out (`behind.wgsl`) |
| Feet | 0.86 | 0.40 | A ray that is still in the same brick does not come down from the root again |
| Filter | 0.49 | 0.48 | Both pictures of a neighbour asked for at once |
| Upscaler, 4K | 0.98 | 0.84 | Its window worked out by axis |
| Emptying the picture's store | 0.086 | 0.042 | `empty.wgsl` |

Milliseconds, standing at the start. Files: `choose`, `forest`, `show`, `check-tree`, `hull`, `cut`, `splat`, `march`,
`filter`, `upscale` (shaders), new `skyline.wgsl`, `behind.wgsl`, `empty.wgsl`, `check/hull.ts`, `ground.ts`, `frame.ts`,
`marbles.ts`.

### The processor's side and the start

- **Rubbish.** The script threw away 87 KB a frame on main, 26 now, so the collector comes round a third as often. All that is
  read back from the card comes in one go. A fault found on the way, also on main: with the readouts hidden, the counts that
  the shadows wait for stood still, and shadows of new stones came late.
- **A shorter start.** Every program is asked for together with its module and all at once; the shading, which takes longest
  to compile, goes first. The first ground does not wait for the rhythm of the display. A first visit takes 3.83 s from
  opening the page to flying, where main takes 5.48, a second one 1.25 instead of 1.60.
- **Seen or not.** The page makes its first ground at once, also in a tab that was opened in the background.
- What is left of a first visit is mostly the shading's program: Chrome's compiler takes 1.75 s for it. No single part of it
  is to blame. Alone it takes 1.60 s (2.80 on main), and without the sun's charts, the largest part, still 1.33.

Files: `main.ts`, `loading.ts`, `programs.ts`, `frame.ts`, `charts.ts`, `upscaler.ts`, `ground.ts`, `scene.ts`, `governor.ts`,
`walker.ts`, `layout.ts`.

## What the closing review found

When all of it was in, two readers who had not written it went through the whole difference, one the shaders and one the
script, and the flights along recorded paths were flown once more. All of these are cured, in the pieces above. Main has none
of them unless it says so.

- **Slabs of other ground as a fast flight sets out.** A brick on the walker's way could get a place for its field and be
  dropped in the same frame. The place went straight to the next one, two fields were made into it at once, and a slab of
  other ground stood in the meadow for a moment: 6,971 and 45,305 holes on a way where main has 150. No check had seen it, for
  the place is soon free again: over 12 starts 100 pairs of jobs shared a place, and one wrong field was left in the end. The
  check on fields made again now counts such pairs after every frame of four starts. (`choose.wgsl`)
- **Two waves of colour gone at the two finest levels.** Kneeling, or standing with every line of a 4K screen drawn, the waves
  of 62 and 31 mm were neither in the sums at a brick's corners nor added at the splat, and up to a sixth of the rock's
  pattern went out as the finest ground came in. The new check "Every wave of the ground's colour is there at every level"
  takes the colours of up to 65,000 splats a level apart into their waves. (`field.wgsl`)
- **Stones at the edge of coarser ground.** Where a brick has let its field go, the bricks beside it guess the ground under
  its stones from one level further down. The boulders that the lost field had taken in were missing from that guess: 8.0 % of
  such stones were not where the finer ground had them later, 4.3 % on main. With the boulders, which the family's list knows,
  it is 5.3 %. (`gather.wgsl`)
- **Charts after a long stand.** All counted as old at once, so the first step drew ten in one frame: 3.0 ms, now 1.0.
  (`charts.ts`)
- **Two threads wrote the two halves of one vector**, which not every card can do apart (`stones.wgsl`). A page of splats too
  wide for their own loop could be left out although a part of one stood clear of the hull (`behind.wgsl`).
- **The start.** The governor took the card's pace behind the start-up screen for the display's, and where the card has no
  room the browser's own words covered the plain page.
- **On main too, cured on the way:** a page opened in the background lost its start-up screen after one frame; `?room=` above
  4.26 left no ground at all where buffers hold 4 GB; and where the store's size was no multiple of 64, passes over all bricks
  looked at the last ones twice.

## What limits the passes

For whoever works on them next. All of it measured on the one card, most of it more than once.

- **Occupancy.** The card gives every thread the registers that the most demanding line of the whole program needs. At 64 or
  fewer all 32 batches fit on a core, at 80 about 24, at 96 18 to 20, at 128 16. What only a few threads need belongs in a
  pass or at least in a loop of its own. Shared memory counts the same way.
- **The size of a program costs nothing at run time** (the shading padded from 125 to 181 KB runs the same), only at the
  start.
- **Values kept across a look-up for a rare case cost every thread.** Fetch them again in the rare branch.
- **Two versions with equal results differ by 0.05 to 0.1 ms** by chance of the compiler. A gain that small needs a reason.
- **An indexed record**: where neighbouring threads ask for the same one, a uniform is best, better than a storage buffer by
  0.15 to 0.46 ms in the shading. Where every thread asks for another, a small picture is three to five times faster.
- **What a single operation costs says little about the whole pass.** By itself a look into a storage buffer was the cheaper
  one. Try it in the pass.
- **`atomicLoad` is dear.** Chrome turns it into an `or` with nought. Where a pass only reads, bind the store a second time as
  a plain array.
- **Short dispatches last as long as their slowest group.** If only a few threads meet the costly case, list the cases first
  and deal them out again.
- **Passes that visit every node** are limited by memory: 44 MB of records take 0.06 ms.
- **Shadows walk 20 charts by arithmetic, not by look-ups.** 400 steps of arithmetic a pixel with nothing looked up at all.
- **Where the shading goes now**, flying low (2.1 ms), each part left out on its own: the sun 0.77, what stands around 0.47,
  the light of the sky from eight directions 0.35, sunlit ground around 0.29; 0.60 finds out what a pixel shows.
- **Never judge by the page's counter in a Chrome that is not on the screen.** Without a window, or behind another one, Chrome
  is not told of every beat of the screen: a page that does nothing at all gets 75 to 85 frames a second there, and 120 of 120
  in a window in front. Two versions of which one needs half the time then look the same. Read the card's times, or look at a
  window in front, and run an empty page beside it.
- **Do not switch off Chrome's frame limit to get round that.** The card's answers about the rock under the eye stop coming,
  and the eye sinks into the ground.
- **A frozen frame of a flight cannot show what fewer drawings save.** Measure live flights, and compare figures only within
  one run: two flights never take quite the same path.

## Tried and left out

| What | Why it is not in |
| --- | --- |
| Hull cubes by index, in batches | 0.02 to 0.05 ms slower |
| Gap test that stops early | No gain |
| Shadow tiles in 16 bits | A shader may not write a picture of that kind without asking the card for one more feature |
| Rows of the charts from above in a small picture too | 5 to 6 % slower: neighbours ask for the same chart |
| Their records in a storage buffer | 0.15 to 0.46 ms slower |
| Tiles that remember which charts mattered | Nothing in flight |
| Each splat lit once and shared by its pixels | 1.7 to 2.1 pixels a splat, and the bookkeeping cost more |
| All looks at the far sunlit ground at once; two opposite directions together | 0.01 to 0.09 ms slower: more is held at once |
| Slopes of the noise kept a brick (first form) | Slower; came back in another form with the rows |
| Fields let go half a second or a second later | Nothing: 5.14 and 5.15 µs a family against 5.17 |
| Three frames on the way during the start | As two |
| Stores emptied ahead during the start | 15 ms |
| Charts that serve longer the faster the eye goes | Half their cost in very fast flight, but shadows jumped in the zoom out |
| The second of two charts held back a frame | Flashes flying low |
| Empty bricks foretold | A quarter give no splat, but only 0 to 2 % can be known before the field is made |
| Lift of the sun's look of 2 texels instead of 1.6 | Four times as many light spots |
| The tilt of guessed waves under stones beside coarser ground | Next to nothing: 4.1 % misplaced instead of 4.3 |

## Open

- **More ground a frame.** `MOST_FAMILIES` (384) is reached in every flight. With a family at a third of its cost, part of the
  gain could be spent on ground that arrives sooner. Not changed: it is a choice between smoothness and detail.
- **The far mean heights in 6 bytes a texel instead of 8**: 67 MB, for a second look-up.
- **Making ground before the shading is compiled**: at most 0.33 s on a first visit.
- **Slopes of the shorter colour waves prepared by the idle threads of `cells`**: perhaps 0.15 µs a family.
- **Charts from above while the day runs** are drawn anew every 0.0018 radians of the sun. Twice that would halve their
  drawings, if the light thrown back by the ground does not step for it.

## For the trees

Tried on copies on 22 December, the branch's working files against this pass: 23 files clash, in 114 places. Against main
alone it is one. Most of it lies in `charts.ts`, `frame.ts`, `ground.ts`, `shade`, `dome` and `sun`, where the two have to be
put together by what they mean; the others are a few lines each. What to know first:

- **The chart of what moves** is not one of the `SUN_CHARTS`. Here a place asks only the charts whose bit is set in
  `asked_of`, and finds them through `sun_rows`. So that chart needs a row, a bit and a question of its own in `may_shade`.
  `sun_free_of` adds up the charts as they are and as they were separately; it belongs into both. The branch's own handling of
  the ring round a hole and of a chart that retires is no longer needed.
- **Soft crowns in a chart.** `may_shade` may say no only where nothing at all could shade. A crown that lets part of the
  light through must count there, or whole groups of pixels miss its shade.
- **The store of heights is not wiped any more.** A height carries the number of its drawing, and what is older counts as
  nothing (`height_in`). Sums, such as the density of far crowns in the same store, cannot do that and must be cleared by
  themselves.
- **Layers.** Nothing is copied: a new chart takes a free layer (`freeSlot`). A layer with a fixed owner must not count as
  free.
- **Pinholes.** `depth` in `chart-sun.wgsl` closes single empty texels with their neighbours' height. Gaps between leaves one
  texel wide would be closed too.
- **The hull** draws only the faces that `show` marks, the ones without a solid block before them, and `show` decides that for
  a cube that stands still. A trunk that sways must mark all three of its faces. A page has 22 bits there.
- **The list of what the charts draw** has 26 bits for the page and 6 for the chart, so a chart's number must stay below 64.
- **`emit`** is three passes: what belongs to a brick as a whole goes into `cells` or `page`, what belongs to a splat, such as
  the green of far woods, into `splats`.
- **The store.** `ROOM.fields` is 24,576 now, not 57,344. A share of 2.6 takes about 4 GB before the trees, not 4.9.
- `show` binds 8 storage buffers, the most allowed.
