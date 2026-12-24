//! uses field forest stones skyline
// WHY: decides what ground exists and what is drawn, for every brick at once, with nothing asked of the
// processor. In order: choose, control, retire, accept, orders; then the bricks are made; then commit.
//
// The measure is always the same: how many times too large do a brick's cells look. The worst come first,
// so near ground comes before far ground, and coarse ground beside fine ground, which would crack, comes
// before both. It is measured from where the eye is and from where it is about to be.

// A plan is one word: how badly the brick wants children (its bucket + 1, or 0), and flags.
// The bricks are made by dispatches whose sizes are written here by `order` and read straight from here. Nothing that
// makes bricks binds this store: a dispatch may not be read from a store that the same dispatch writes to.
struct Plans { orders : array<u32, 24>, each : array<u32> }
const PLAN_WISH = 127u;
const PLAN_OPEN = 256u;
const PLAN_DROP = 512u;
const PLAN_HIDDEN = 1024u;
const PLAN_LET_GO = 2048u;      // of the field only
const PLAN_FOOT = 4096u;
const PLAN_READY = 8192u;       // it would open now if it had its children
const PLAN_NEWS = 16384u;       // it opens, closes, or the skyline judges it another way

@group(0) @binding(0) var<uniform> F : Frame;
@group(0) @binding(1) var<storage, read_write> nodes : array<Node>;
@group(0) @binding(2) var<storage, read_write> plans : Plans;          // indirect dispatches, then a plan for each brick
@group(0) @binding(3) var<storage, read_write> control : Control;      // and the stacks of free places
@group(0) @binding(4) var<storage, read_write> pages : array<Page>;
@group(0) @binding(5) var<storage, read_write> table : array<u32>;     // the chunks of each page, 8 for each, from chunks_from(F)
@group(0) @binding(6) var<storage, read_write> lists : array<List>;    // the jobs of the bricks made, then of those split
@group(0) @binding(7) var<storage, read_write> skyline : array<atomic<i32>>;
// The same store for those who read what nobody is writing: an `atomicLoad` goes all the way to the memory for each number.
@group(0) @binding(7) var<storage, read_write> skyline_done : array<i32>;
@group(0) @binding(8) var<storage, read_write> sight : array<atomic<u32>>;     // when each brick was last on screen, by F.clock

const AHEAD      = 1.05;        // ground is made this much before it is needed, beside what motion asks for
const OUT        = 0.55;        // far ground out of sight may be this much coarser; close round the eye it stays whole
const SLIDE_OVER = 0.82;        // the slide is done when the parent's cells are this much too large
const LATE_SLIDE = 0.16;        // seconds a late brick takes to slide in, less when it is badly late
const KEEP_SEEN  = 0.9;         // ground in view is let go below this need, however full the store
const KEEP_MOST  = 2.0;         // and ground out of view below this, at most, before all of it gets coarser: 3.6 times
                                // too coarse. At 6, turning round in a short store found ground behind the eye far too
                                // coarse, and holes at rest. Where the store is short for good, it wants more room
const SEEN_FIRST = 24u;         // buckets ground in view is served before ground out of view: 16 times its need

// Will a walker ask for the ground here (feet.wgsl)? It looks down round the feet, and along the way for the next 0.8 s. Its
// answers come from the field of the bricks whose children are drawn, so those bricks keep it.
fn under_foot(centre: vec3f, half_: f32) -> bool {
    let below = F.feet + F.down * max(0.0, dot(centre - F.feet, F.down));
    let way = 0.8 * (F.course * F.arc * length(F.middle) - F.down * F.rise);
    let along = dot(way, way);
    let next = 0.03 * sqrt(along);      // how far it all moves until these fields are asked for
    if (length(max(abs(below - centre) - half_, vec3f(0.0))) < 0.8 + next) { return true; }
    let near_ = way * clamp(dot(centre, way) / max(along, 1e-6), 0.0, 1.0);
    return length(max(abs(near_ - centre) - half_, vec3f(0.0))) < 0.2 + next;
}

// A place for the field of `e`, which is made again there. All it needs is kept: a brick with children has a parent that keeps
// its field. `most` lists are free for this.
fn again(e: u32, most: u32) {
    let n = nodes[e];
    let i = atomicAdd(&control.again, 1u);
    if (i >= most) { return; }
    let top = atomicSub(&control.fields, 1);
    if (top <= 0) { atomicAdd(&control.fields, 1); lists[MOST_KIDS + MOST_SPLITS + i].job = Job(FIELDS, NONE, 0u, 0u, n.at, NONE); return; }     // into a place that is made anew after
    let field = control.stacks[FAMILIES + u32(top - 1)];
    let source = select(NONE, nodes[n.parent].field, n.parent != NONE);
    lists[MOST_KIDS + MOST_SPLITS + i].job = Job(field, source, octant_of(n), n.level, n.at, e);
    nodes[e].field = field;
}
fn octant_of(n: Node) -> u32 { return u32(n.at.x & 1) | (u32(n.at.y & 1) << 1u) | (u32(n.at.z & 1) << 2u); }

fn roots_first(e: u32) -> vec3i {
    return vec3i(vec3u(e % 4u, (e / 4u) % 4u, e / 16u)) + ROOT_LOW;
}

@compute @workgroup_size(64)
fn init(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let root_families = ROOT_COUNT / 8u;
    if (i < FAMILIES - root_families) { control.stacks[i] = FAMILIES - 1u - i; }
    if (i < FIELDS) { control.stacks[FAMILIES + i] = FIELDS - 1u - i; }
    if (i < CHUNKS) { control.stacks[FAMILIES + FIELDS + i] = CHUNKS - 1u - i; }
    if (i < ROOT_COUNT) {
        nodes[i] = Node(roots_first(i), 0u, NONE, NONE, NONE, 0u, -10.0, 1.0, 0u, 0u);
        lists[i].job = Job(FIELDS + i, NONE, 0u, 0u, roots_first(i), i);
    }
    if (i == 0u) {
        atomicStore(&control.families, i32(FAMILIES - root_families));
        atomicStore(&control.fields, i32(FIELDS));
        atomicStore(&control.chunks, i32(CHUNKS));
        atomicStore(&control.kids, ROOT_COUNT);
        atomicStore(&control.splits, 0u);
        atomicStore(&control.dropping, 0u);
        control.keep = 0.2;
        control.strain = 1.0;
    }
}

// The highest slope a patch of ground reaches: at its near edge, its far edge or its middle. A ball around it
// would count far too much level ground as seen.
fn highest(page: Page, rel: vec3f) -> f32 {
    let up = normalize(-F.middle);
    let out = normalize(rel - up * dot(rel, up) + vec3f(1e-5));
    let along = normalize(out - page.axis * dot(out, page.axis) + out * 1e-3) * page.reach;
    let b = bearing(rel);
    return max(b.slope, max(bearing(rel + along).slope, bearing(rel - along).slope)) + 0.8 * page.uneven * page.reach / b.away;
}
// From "how high in this ring" to "how high in all nearer rings". A thread for each ring: one thread for a whole direction
// waited for 512 numbers one after the other.
const LOWEST = i32(-30.0 * FINE);
var<workgroup> rings : array<i32, RINGS>;
@compute @workgroup_size(64)
fn skyline_out(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) r: u32) {
    var airy = false;
    for (var k = max(r, 3u) - 3u; k <= min(r + 3u, RINGS - 1u); k++) {
        airy = airy || skyline_done[(WAYS + group.x) * RINGS + k] > i32(-31.0 * FINE);
    }
    rings[r] = select(skyline_done[group.x * RINGS + r], LOWEST, airy);
    workgroupBarrier();
    var most = LOWEST;
    for (var k = 0u; k < r; k++) { most = max(most, rings[k]); }
    skyline_done[group.x * RINGS + r] = most;
}

// 1 for ground that can be seen, about a half for what soon may be, an eighth for what stays hidden.
fn in_the_open(rel: vec3f, reach: f32, top: f32) -> f32 {
    let b = bearing(rel);
    if (b.away < 2.0 * reach) { return 1.0; }
    let half_ = reach / b.away / 6.2831853 * f32(WAYS);
    if (half_ > 12.0) { return 1.0; }
    var lowest = 1 << 30u;
    let ring = ring_of(b.away - reach);
    for (var w = i32(floor(b.way - half_)); w <= i32(floor(b.way + half_)); w++) {
        lowest = min(lowest, skyline_done[(u32(w) & (WAYS - 1u)) * RINGS + ring]);
    }
    let below = f32(lowest) / FINE - top;
    if (below <= 0.0) { return 1.0; }
    // How long until it comes into view? Either the eye rises as far as it lies below the skyline, or it passes over
    // whatever hides it, which is nearer than it is.
    let speed = length(F.speed);
    let seconds = min(below * b.away * 0.3 / (speed + 3.0), b.away / (speed + 0.1));
    return mix(mix(1.0, 0.5, clamp(seconds * 4.0, 0.0, 1.0)), 0.12, clamp(seconds * 0.5 - 0.1, 0.0, 1.0));
}

// How far a brick has come from its parent's looks to its own. The slide is a matter of distance: it starts where the family
// opens and ends well before one of its members opens in turn. A family that came late slides in over time instead.
fn slide_of(n: Node) -> f32 {
    if (n.parent == NONE || (F.flags & NO_SLIDING) != 0u) { return 1.0; }
    let parent = too_large(n.at >> vec3u(1u), n.level - 1u, vec3f(0.0), control.strain) * slope_allows(pages[n.parent], vec3f(0.0));
    let far = clamp((parent - 1.0) / SLIDE_OVER, 0.0, 1.0);
    let grown = clamp((F.time - n.born) * max(parent, 1.0) / LATE_SLIDE, 0.0, 1.0);
    let slide = min(far * far * (3.0 - 2.0 * far), grown);
    return select(slide, 1.0, slide > 0.995);
}

@compute @workgroup_size(64)
fn choose(@builtin(global_invocation_id) id: vec3u) {
    let e = id.x;
    let n = nodes[e];
    if ((n.state & BUILT) == 0u) { plans.each[e] = 0u; return; }
    // From here on `n.slide` is where it stood in the last picture: what opens or closes goes by that.
    let slide = slide_of(n);
    if (slide != n.slide) { nodes[e].slide = slide; }

    // From three places: here, there, and half way, so that passing by close is not missed.
    let half_way = 0.5 * F.soon;
    let large = vec3f(too_large(n.at, n.level, vec3f(0.0), control.strain), too_large(n.at, n.level, F.soon, control.strain),
        too_large(n.at, n.level, half_way, control.strain));
    // Most bricks have no children and look fine enough from everywhere. They want nothing, and their page is not read: all
    // that follows only makes a need smaller.
    if (n.kids == NONE && max(large.x, max(large.y, large.z)) * AHEAD <= 1.0) {
        plans.each[e] = select(0u, PLAN_NEWS, (n.state & HIDDEN) != 0u);
        return;
    }

    let page = pages[e];
    let now = large.x * slope_allows(page, vec3f(0.0));
    let soon = max(large.y * slope_allows(page, F.soon), large.z * slope_allows(page, half_way));
    let h = cell_size(n.level);
    let centre = from_eye(F, corner_of(n.at, n.level)) + 8.0 * h;
    let reach = 13.9 * h;
    var need = max(now, soon) * AHEAD;
    // The same ball round its splats as show.wgsl asks about, or a brick at the edge of the picture would be wanted
    // by one and not by the other.
    var ball = vec4f(centre, reach);
    if (page.count > 0u) { ball = vec4f(from_eye(F, page.origin) + page.centre, max(page.reach, reach)); }
    let seen_now = in_sight(ball.xyz, ball.w, F.ahead);
    let in_view = seen_now || in_sight(ball.xyz - F.soon, ball.w, F.soon_ahead);
    let bubble = clamp(F.deep * 6.0, 10.0, 25.0);
    let away_ball = length(ball.xyz);
    // A full store takes its room from ground out of view first: `keep` rises to `KEEP_MOST` for that, but never past
    // `KEEP_SEEN` for what is in view. Taken from both alike, the whole store filled, and then the ground on screen
    // grew coarser again, a second or two after it had come.
    // Close round the eye counts as in view: let go there, it came back coarse enough to leave holes at a runner's feet.
    let keep = select(control.keep, min(control.keep, KEEP_SEEN), in_view || away_ball < 2.2 * bubble);
    if (!in_view) {
        need *= mix(1.0, OUT, smoothstep(bubble, 2.2 * bubble, away_ball));
    }
    // What was on screen a moment ago is not hidden, whatever the skyline says: that is an estimate, and caves and
    // arches fool it. Close round the eye stays ready too, so turning your head never waits on nearby stones or their
    // shadows. The clock stands while the eye is still, or bricks would come and go for ever.
    if ((n.state & OPEN) != 0u) {
        var last = 0u;
        for (var o = 0u; o < 8u; o++) { last = max(last, atomicLoad(&sight[n.kids * 8u + o])); }
        atomicStore(&sight[e], last);
    }
    let before = need;
    if (need > 0.12 && away_ball > 2.2 * bubble && F.clock - atomicLoad(&sight[e]) > 40u) {
        if (page.count > 0u) {
            let patch_ = from_eye(F, page.origin) + page.centre;
            need *= in_the_open(patch_, page.reach, highest(page, patch_));
        } else {
            let b = bearing(centre);
            need *= in_the_open(centre, reach, b.slope + 0.62 * reach / b.away);       // half the height of the brick, and a little
        }
    }
    let can_split = n.level < DEEPEST && (n.state >> 8u) != 0u;

    let kid_open = n.kids != NONE && (n.kin & 0xffu) != 0u;
    let grandkids = n.kids != NONE && (n.kin >> 8u) != 0u;
    let was_open = (n.state & OPEN) != 0u;
    var open = was_open;
    if (was_open) {
        // What is in sight is not shut by `keep` or the skyline, so pages do not pop back after stopping; but it must
        // always close before its own slide begins, or fine and coarse ground part at silhouette edges and leave cracks.
        open = (now >= 0.97 && n.slide >= 0.999 && (seen_now || need >= keep)) || kid_open;
    } else if (n.kids != NONE && now > 1.0 && need >= keep && n.slide >= 0.999) {
        open = n.parent == NONE || (nodes[n.parent].state & OPEN) != 0u;
    }
    let foot = under_foot(centre, 8.0 * h);
    let hidden = need < before;
    var plan = select(0u, PLAN_OPEN, open) | select(0u, PLAN_HIDDEN, hidden) | select(0u, PLAN_FOOT, foot)
        | select(0u, PLAN_READY, now > 1.0 && n.slide >= 0.999 && !hidden)
        | select(0u, PLAN_NEWS, open != was_open || hidden != ((n.state & HIDDEN) != 0u));
    if (n.kids != NONE) {
        let unwanted = !open && !was_open && need < keep;
        if (unwanted) { atomicAdd(&control.dropping, 1u); }
        // Its family goes, or its field comes back, or its field goes: never two of them. A place taken for the field of a brick that
        // `retire` lets go in the same frame went straight to the next one, and two bricks were made into it at once: slabs of
        // other ground stood in a meadow on the way of a fast flight.
        if (unwanted && !grandkids) { plan |= PLAN_DROP; }
        else if (n.field == NONE) { if (foot) { again(e, MOST_SPLITS); } }
        else if (!grandkids && !foot) { plan |= PLAN_LET_GO; }
    }

    // Only children that would be kept: with `keep` above 1, ground out of view was made and let go again in every frame.
    if (n.kids == NONE && can_split && need > max(1.0, keep)) {
        // Worst first, but what is in view before what is not: served by need alone, the ground on screen waited
        // until the store was full of ground behind the eye, and rocks came in for seconds.
        let bucket = min(63u, u32(log2(need) * 6.0) + select(0u, SEEN_FIRST, in_view));
        atomicAdd(&control.wish[bucket], 1u);
        plan |= bucket + 1u;
    }
    plans.each[e] = plan;
}

var<workgroup> wished : array<i32, 64>;
@compute @workgroup_size(64)
fn govern(@builtin(local_invocation_index) i: u32) {
    // All at once: one thread waited for them one after the other.
    wished[i] = i32(atomicLoad(&control.wish[i]));
    workgroupBarrier();
    if (i != 0u) { return; }
    var all = 0;
    var seen = 0;
    for (var b = 0u; b < 64u; b++) {
        all += wished[b];
        if (b >= SEEN_FIRST) { seen += wished[b]; }
    }

    // How full is the fullest store, counting what is waiting to be made and what is already on its way out?
    // Lowering `keep` or `strain` while a long queue was building, or raising `strain` while old trees were still
    // peeling off one level a frame, bounced detail back a second after stopping.
    let dropping = i32(atomicLoad(&control.dropping));
    let room = min(f32(atomicLoad(&control.families)) / f32(FAMILIES),
        min(f32(atomicLoad(&control.fields)) / f32(FIELDS), f32(atomicLoad(&control.chunks)) / f32(CHUNKS)));
    let free_after = room + f32(dropping - all) / f32(FAMILIES);
    // Past `KEEP_SEEN` only while the store itself is nearly full, not while much is waiting: on a long queue alone, ground
    // out of view grew six times coarser in a store a third full, and at 90 % full, where the store usually stands, turning
    // round found the ground behind the eye three times too coarse. It comes back quickly.
    let short_ = room < 0.03;
    if (free_after < 0.10 || short_) { control.keep = max(control.keep, min(select(KEEP_SEEN, KEEP_MOST, short_), control.keep + 0.05)); }
    if (free_after > 0.18 && room > 0.14) {
        control.keep = select(max(0.15, control.keep - 0.01), max(KEEP_SEEN, control.keep * 0.98), control.keep > KEEP_SEEN);
    }
    // Cells grow larger everywhere only when ground in view waits for room that nothing on its way out will free, and
    // ground out of view has already given what it can. Waiting for the drops to stop as well, a store that was always
    // turning never grew coarser, and settled with a few bricks in view left behind.
    if (short_ && seen > dropping && control.keep >= KEEP_MOST - 0.01) { control.strain = min(4.0, control.strain * 1.008); }
    // Back to finer cells only when the queue is clear and there is room to hold them without bouncing back.
    if (all == 0 && room > 0.08) { control.strain = max(1.0, control.strain * 0.997); }

    // Half speed in the last four per cent while old off-screen trees are still peeling off one level a frame;
    // full speed once they are gone so settling finishes promptly.
    // A split may take two fields: its parent's, made again, and its own where a walker comes.
    let spare = max(0, min(atomicLoad(&control.families), min(atomicLoad(&control.fields) / 2, atomicLoad(&control.chunks) / 64)));
    atomicStore(&control.again, min(atomicLoad(&control.again), MOST_SPLITS));
    let pace = select(i32(F.budget), max(32, i32(F.budget) / 2), room < 0.04 && (control.keep < KEEP_MOST - 0.01 || dropping > 32));
    let budget = max(0, min(pace, spare));
    var bar = 64u;
    var left = budget;
    for (var b = 63; b >= 0; b--) {
        let n = wished[b];
        // An empty bucket changes nothing. It once set the places of the last one served to none, and a lone brick,
        // the last that waited, was never made.
        if (n > 0 && (bar == 64u || left > 0)) {
            bar = u32(b);
            atomicStore(&control.left, min(n, left));
            left = max(0, left - n);
        }
    }
    control.bar = bar;
    control.waiting = u32(max(0, all - budget));
    atomicStore(&control.splits, 0u);
    atomicStore(&control.kids, 0u);
}

// The stacks lie in Control beside their counts, so a count comes in as the place it gave: a pointer into Control
// would alias the stacks.
fn give_back(at: i32, base: u32, value: u32) {
    control.stacks[base + u32(at)] = value;
}

@compute @workgroup_size(64)
fn retire(@builtin(global_invocation_id) id: vec3u) {
    let e = id.x;
    let plan = plans.each[e];
    if ((plan & (PLAN_DROP | PLAN_LET_GO)) == 0u) { return; }
    let family = nodes[e].kids;
    // Not while one of them asks for children of its own, which it may where its parent counts as hidden and it
    // does not. Its place would be given away and filled in the same frame.
    for (var o = 0u; o < 8u; o++) { if ((plans.each[family * 8u + o] & PLAN_WISH) != 0u) { return; } }
    if (nodes[e].field != NONE) {
        give_back(atomicAdd(&control.fields, 1), FAMILIES, nodes[e].field);
        nodes[e].field = NONE;
    }
    if ((plan & PLAN_DROP) == 0u) { return; }
    for (var o = 0u; o < 8u; o++) {
        let kid = family * 8u + o;
        let chunks = (pages[kid].count + CHUNK - 1u) / CHUNK;
        for (var k = 0u; k < chunks; k++) { give_back(atomicAdd(&control.chunks, 1), FAMILIES + FIELDS, table[chunks_from(F) + kid * 8u + k]); }
        pages[kid].count = 0u;
        nodes[kid].state = 0u;
    }
    give_back(atomicAdd(&control.families, 1), 0u, family);
    nodes[e].kids = NONE;
}

@compute @workgroup_size(64)
fn accept(@builtin(global_invocation_id) id: vec3u) {
    let e = id.x;
    let plan = plans.each[e];
    let wish = plan & PLAN_WISH;
    if (wish == 0u || wish - 1u < control.bar) { return; }
    if (wish - 1u == control.bar && atomicSub(&control.left, 1) <= 0) { return; }
    let n = nodes[e];
    let family = control.stacks[u32(atomicSub(&control.families, 1) - 1)];
    let turn = atomicAdd(&control.splits, 1u);
    // Its field serves its children, made in this frame, from a place of its own behind theirs. It is kept only for a walker.
    var field = FIELDS + MOST_KIDS + turn;
    if ((plan & PLAN_FOOT) != 0u) {
        field = control.stacks[FAMILIES + u32(atomicSub(&control.fields, 1) - 1)];
        nodes[e].field = field;
    }
    nodes[e].kids = family;
    nodes[e].kin = 0u;
    // It is made from its parent's, which is made again where it was let go. Up to eight of a family split at once: the
    // first one here sees to it. `resolve` then says where it lies.
    if (n.parent != NONE && nodes[n.parent].field == NONE) {
        let bit = 1i << ((e >> 3u) & 15u);
        if ((atomicOr(&skyline[2u * WAYS * RINGS + (e >> 7u)], bit) & bit) == 0) { again(n.parent, 2u * MOST_SPLITS); }
    }
    // Those worth making get lists side by side: gather.wgsl fills them together.
    let worth = (n.state >> 8u) & 255u;
    var i = atomicAdd(&control.kids, countOneBits(worth));
    lists[MOST_KIDS + turn].job = Job(field, NONE, octant_of(n), n.level, n.at, e);
    lists[MOST_KIDS + turn].kids = i | (countOneBits(worth) << 16u);
    for (var o = 0u; o < 8u; o++) {
        let kid = family * 8u + o;
        let at = n.at * 2 + vec3i(vec3u(o & 1u, (o >> 1u) & 1u, o >> 2u));
        pages[kid].count = 0u;
        atomicStore(&sight[kid], atomicLoad(&sight[e]));
        let made = ((worth >> o) & 1u) != 0u;
        nodes[kid] = Node(at, n.level + 1u, e, NONE, NONE, select(BUILT, 0u, made), F.time, select(0.0, 1.0, (F.flags & NO_SLIDING) != 0u), 0u, 0u);
        plans.each[kid] = 0u;       // it was of the brick that had this place before
        if (made) {
            lists[i].job = Job(FIELDS + i, field, o, n.level + 1u, at, kid);
            i++;
        }
    }
}

@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= atomicLoad(&control.splits)) { return; }
    let parent = nodes[lists[MOST_KIDS + id.x].job.node].parent;
    if (parent != NONE) { lists[MOST_KIDS + id.x].job.source = nodes[parent].field; }
}

@compute @workgroup_size(1)
fn order() {
    let splits_now = atomicLoad(&control.splits);
    let kids_now = atomicLoad(&control.kids);
    plans.orders[0] = splits_now; plans.orders[1] = 1u; plans.orders[2] = 1u;
    plans.orders[3] = kids_now; plans.orders[4] = 1u; plans.orders[5] = 1u;
    plans.orders[6] = kids_now; plans.orders[7] = 1u; plans.orders[8] = 1u;
    plans.orders[9] = splits_now; plans.orders[10] = 1u; plans.orders[11] = 1u;
    plans.orders[12] = min(atomicLoad(&control.again), 2u * MOST_SPLITS); plans.orders[13] = 1u; plans.orders[14] = 1u;
    plans.orders[15] = 2u * splits_now; plans.orders[16] = 1u; plans.orders[17] = 1u;
    plans.orders[18] = 2u * plans.orders[12]; plans.orders[19] = 1u; plans.orders[20] = 1u;
    atomicStore(&control.again, 0u);
    control.made += splits_now;
    atomicStore(&control.dropping, 0u);
    for (var b = 0u; b < 64u; b++) { atomicStore(&control.wish[b], 0u); }
}

// Puts the plans into effect, a family at a time. Only where there is news: written anew for every brick in every frame, it was
// the second dearest step of choosing, and next to nothing had changed.
@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) id: vec3u) {
    let first = id.x * 8u;
    var news = 0u;
    for (var o = 0u; o < 8u; o++) { news |= plans.each[first + o]; }
    if ((news & (PLAN_NEWS | PLAN_WISH | PLAN_DROP)) == 0u) { return; }
    let parent = nodes[first].parent;       // of all eight. The roots lie in eights too, but have none
    var kin = 0u;
    for (var o = 0u; o < 8u; o++) {
        let e = first + o;
        let state = nodes[e].state;
        if ((state & BUILT) == 0u) { continue; }
        let plan = plans.each[e];
        let kids = nodes[e].kids;
        var open = (plan & PLAN_OPEN) != 0u;
        // Given its family in this frame (`accept` runs after `choose`), it opens now if `choose` would open it in the next:
        // waiting a frame, a brick that came into view late was drawn at its old coarseness once more, while its children
        // were ready. They come in looking like it, and slide. Its parent's plan, not its state, which this pass writes.
        // Not below the skyline: kept coarse on purpose, it waits, and its children are judged by the skyline before they show.
        if (!open && (plan & PLAN_WISH) != 0u && (plan & PLAN_READY) != 0u && kids != NONE) {
            open = parent == NONE || (plans.each[parent] & PLAN_OPEN) != 0u;
        }
        let next = (state & ~(OPEN | HIDDEN)) | select(0u, OPEN, open) | select(0u, HIDDEN, (plan & PLAN_HIDDEN) != 0u);
        if (next != state) { nodes[e].state = next; }
        kin |= (select(0u, 1u, open) | select(0u, 256u, kids != NONE)) << o;
    }
    // What the parent must know of them, for `choose` and show.wgsl: read from eight records, that was as much as all the rest.
    if (parent != NONE) { nodes[parent].kin = kin; }
}
