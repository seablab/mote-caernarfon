/**
 * WHY: decides how much new ground is made in each frame, on whatever card this is and whatever else that card is
 * busy with. Making is the one cost that can wait, so it gets the time a frame has left over within a beat of the
 * screen; but while ground on screen is still too coarse it always gets `seenMs`, even in a frame that is over the
 * beat already. At 4K every frame was, making fell to its least, and rocks came in for more than twelve seconds.
 *
 * It never changes how fine the ground is. It once made the cells larger while frames ran long or ground came late,
 * and finer again after: the owner saw ground come in sharp, blur while walking and sharpen once more, and at 4K,
 * where no frame was ever short enough to sharpen it, cells three times too large stayed for good after a walk.
 * How fine the ground is comes from `mote.detail` and the room in the store alone.
 */
const SOFT = 0.85;          // of the time between two pictures of the screen: above it, less is made
const PATIENCE = 40;        // frames before it gives up on every beat of a fast screen, or tries again
const LONGEST = 13;         // ms: every second beat never waits longer than this for the ground
const FEWEST = 32;          // families a frame: ground out of view still arrives
const PER_FAMILY = 0.006;   // ms to make a family, measured on an RTX 3080, until the card says otherwise
const FOLLOW = 0.25;        // of the way to what it wants, each frame: smooth, but within a few frames
const SETTLING = 90;        // frames of making before the timer's mean of it is believed: the first ones are slow

export class Governor {
    /** Families that may be made in the next frame. */
    families: number;
    /** Ms of making in a frame, at least, while ground on screen is too coarse: `mote.making(6)`. At 4K, 3 ms took 9 s
     * to finish the ground on screen after a cold start and 3.4 s after a stop; 6 ms, 6.2 s and 1.3 s, for 2.5 ms more
     * a frame while moving. */
    seenMs = 6;
    /** Ms to make one family on this card, learned from the making pass while it is timed. */
    perFamily = PER_FAMILY;
    /** Milliseconds between two pictures of the screen, as far as known. */
    private beat = 1000 / 60;
    private readonly gaps: number[] = [];
    /** Every second beat of the screen will do: the card cannot keep up with each. */
    private halved = false;
    private against = 0;
    /** Families asked for in frames with ground waiting, as a running mean beside the timer's for the making pass. */
    private asked = 0;
    private timed = 0;

    constructor(most: number) { this.families = most; }

    /** Once a frame: milliseconds since the last one. */
    tick(gap: number): void {
        if (gap <= 2 || gap > 100) return;
        this.gaps.push(gap);
        if (this.gaps.length < 60) return;
        // The screen's own beat is the shortest gap that comes often.
        this.beat = Math.max(4, this.gaps.sort((a, b) => a - b)[6]!);
        this.gaps.length = 0;
    }

    /**
     * What the last frame took on the card. `waiting`: is there ground to be made? `late`: what share of the bricks
     * on screen is still too coarse. `making`: the making pass's running mean, ms, when the passes are timed.
     */
    hear(ms: number, most: number, waiting: boolean, late: number, making?: number): void {
        // What one family costs here: the timer's running mean over the same running mean of what was asked for.
        // The first frames take far longer, and the mean remembers them for a while: believed at once, making was
        // reckoned twenty times dearer than it is and starved for two seconds.
        this.asked += ((waiting ? this.families : 0) - this.asked) * 0.06;
        if (making !== undefined && waiting) this.timed++;
        if (making !== undefined && making > 0.05 && this.asked >= FEWEST && this.timed > SETTLING) {
            this.perFamily = Math.min(0.06, Math.max(0.001, making / this.asked));
        }
        // With nothing waiting nothing was made: the whole frame is the rest of it. Kept up to date all the same, or
        // the first frame of new ground after a quiet spell would make all it may at once.
        const rest = waiting ? Math.max(0, ms - this.families * this.perFamily) : ms;
        // Too slow for every beat even without making anything? Then every other beat, and ground in that.
        const quick = SOFT * this.beat;
        const doubts = this.halved ? rest < 0.7 * quick : this.beat < 12 && rest > quick;
        this.against = doubts ? this.against + 1 : Math.max(0, this.against - 1);
        if (this.against > PATIENCE) { this.halved = !this.halved; this.against = 0; }
        const soft = this.halved ? Math.min(LONGEST, quick * 2) : quick;
        let room = soft - rest;
        if (late > 0) room = Math.max(room, this.seenMs);
        const want = Math.min(most, Math.max(FEWEST, room / this.perFamily));
        this.families += (want - this.families) * FOLLOW;
    }
}
