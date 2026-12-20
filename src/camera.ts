/**
 * WHY: a free camera to fly by hand. Keys are read by their place on the keyboard, not their letter, so
 * the same fingers work on every layout.
 */
import { isTypingInUi } from './tornusBridge.ts';

export type Vec3 = [number, number, number];

export interface View { eye: Vec3; right: Vec3; up: Vec3; ahead: Vec3; fov: number }

const MOVES: Readonly<Record<string, Vec3>> = {
    KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyD: [1, 0, 0], KeyA: [-1, 0, 0], Space: [0, 1, 0], KeyC: [0, -1, 0],
    ArrowUp: [0, 0, 1], ArrowDown: [0, 0, -1], ArrowRight: [1, 0, 0], ArrowLeft: [-1, 0, 0],
};
const STEEPEST = 1.553;         // just short of straight up or down
const MOUSE = 0.0021;           // radians for each pixel of mouse travel

const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const along = (a: Vec3, s: number, b: Vec3, t: number): Vec3 => [a[0] * s + b[0] * t, a[1] * s + b[1] * t, a[2] * s + b[2] * t];

export class Camera {
    eye: Vec3 = [0, 0, 0];
    /** Away from the ground. On a round world it follows the eye. */
    up: Vec3 = [0, 1, 0];
    /** Level direction of the gaze, always square to `up`. */
    heading: Vec3 = [0, 0, 1];
    pitch = 0;
    fov = Math.PI / 3;
    /** Metres a second, set with the wheel. */
    speed = 12;
    /** Multiplies the speed. A scene raises it far from the ground. */
    pace = 1;
    /** On foot the keys move along the ground, and something else sets the height. */
    walking = false;
    /** The world is round and its middle is the origin. */
    round = false;

    /** May bend the wanted motion before each step: keeps the eye out of the ground. */
    guide: ((camera: Camera, wish: Vec3) => Vec3) | null = null;
    /** The last word on the motion itself, for rock that is about to be hit. */
    halt: ((camera: Camera) => void) | null = null;

    /** Keys held down, by their place on the keyboard. */
    readonly held = new Set<string>();
    readonly motion: Vec3 = [0, 0, 0];
    /** What the keys ask for, eased in and out, before anything bends it. */
    private readonly drive: Vec3 = [0, 0, 0];
    /** Turning, as the change of the gaze in a second. */
    readonly swing: Vec3 = [0, 0, 0];
    private gaze: Vec3 | null = null;
    /** Takes the mouse away from the gaze, for as long as it says yes. */
    grab: ((x: number, y: number) => boolean) | null = null;

    look(from: Vec3, to: Vec3): void {
        this.eye = [...from];
        this.settle();
        const d: Vec3 = unit([to[0] - from[0], to[1] - from[1], to[2] - from[2]]);
        const rise = dot(d, this.up);
        this.pitch = Math.asin(Math.max(-1, Math.min(1, rise)));
        const level = along(d, 1, this.up, -rise);
        if (Math.hypot(...level) > 1e-4) this.heading = unit(level);
        this.motion.fill(0);
        this.drive.fill(0);
        this.swing.fill(0);
        this.gaze = null;
    }

    /** Keeps `up` pointing away from the ground and the heading level. */
    private settle(): void {
        if (this.round) this.up = unit(this.eye);
        const level = along(this.heading, 1, this.up, -dot(this.heading, this.up));
        this.heading = Math.hypot(...level) > 1e-4 ? unit(level) : unit(cross(this.up, Math.abs(this.up[0]) > 0.8 ? [0, 1, 0] : [1, 0, 0]));
    }

    /** Turns to the right, radians. */
    turn(angle: number): void {
        this.heading = unit(along(this.heading, Math.cos(angle), cross(this.heading, this.up), Math.sin(angle)));
    }

    view(): View {
        const c = Math.cos(this.pitch), s = Math.sin(this.pitch);
        return {
            eye: this.eye, fov: this.fov,
            ahead: along(this.heading, c, this.up, s),
            right: cross(this.heading, this.up),
            up: along(this.heading, -s, this.up, c),
        };
    }

    /** Moves by the held keys. Speed eases in over a fifth of a second, and out a little quicker. */
    step(seconds: number): void {
        const { right, ahead } = this.view();
        const forward = this.walking ? this.heading : ahead;
        let want: Vec3 = [0, 0, 0];
        for (const code of this.held) {
            const m = MOVES[code];
            if (!m) continue;
            want = along(want, 1, right, m[0]);
            want = along(want, 1, forward, m[2]);
            if (!this.walking) want = along(want, 1, this.up, m[1]);
        }
        const length = Math.hypot(...want);
        const fast = this.held.has('ShiftLeft') || this.held.has('ShiftRight') ? 5 : 1;
        const pace = length > 0 ? this.speed * this.pace * fast / length : 0;
        const ease = 1 - Math.exp(-seconds * (this.walking ? 12 : length > 0 ? 5.5 : 9));
        for (let k = 0; k < 3; k++) this.drive[k]! += (want[k]! * pace - this.drive[k]!) * ease;
        // What bends the motion follows from measurements, and they tremble. So the motion goes after it softly.
        const bent = this.guide?.(this, [...this.drive]) ?? this.drive;
        const follow = this.guide ? 1 - Math.exp(-seconds * 16) : 1;
        for (let k = 0; k < 3; k++) this.motion[k]! += (bent[k]! - this.motion[k]!) * follow;
        this.halt?.(this);
        for (let k = 0; k < 3; k++) this.eye[k]! += this.motion[k]! * seconds;
        this.settle();
        const gaze = this.view().ahead;
        if (this.gaze && seconds > 0) {
            for (let k = 0; k < 3; k++) this.swing[k]! += ((gaze[k]! - this.gaze[k]!) / seconds - this.swing[k]!) * Math.min(1, seconds * 20);
        }
        this.gaze = gaze;
    }

    /** Listens on the picture: click to look around with the mouse, or drag; Escape lets the mouse go. */
    attach(canvas: HTMLCanvasElement): void {
        const turn = (event: PointerEvent): void => {
            this.turn(event.movementX * MOUSE);
            this.pitch = Math.max(-STEEPEST, Math.min(STEEPEST, this.pitch - event.movementY * MOUSE));
        };
        // The end of a drag is also a click; only a still one takes the mouse.
        let pressed: [number, number] = [0, 0];
        canvas.addEventListener('pointerdown', (event) => { pressed = [event.clientX, event.clientY]; });
        canvas.addEventListener('click', (event) => {
            if (document.pointerLockElement === canvas || Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]) > 4) return;
            // Raw mouse movement where the system offers it. Refusal is fine: dragging still works.
            void Promise.resolve(canvas.requestPointerLock({ unadjustedMovement: true }))
                .catch(() => Promise.resolve(canvas.requestPointerLock()).catch(() => undefined));
        });
        canvas.addEventListener('pointermove', (event) => {
            if (this.grab?.(event.movementX, event.movementY)) return;
            if (document.pointerLockElement === canvas || (event.buttons & 1) !== 0) turn(event);
        });
        canvas.addEventListener('wheel', (event) => {
            event.preventDefault();
            this.speed = Math.max(0.1, Math.min(2000, this.speed * Math.exp(-Math.sign(event.deltaY) * 0.18)));
        }, { passive: false });
        window.addEventListener('keydown', (event) => {
            if (isTypingInUi(event)) return;
            if (event.ctrlKey || event.metaKey || event.altKey) return;
            if (!(event.code in MOVES) && !event.code.startsWith('Shift')) return;
            // A button that was just clicked keeps the focus, and Space belongs to it. The other keys still steer.
            if (event.code === 'Space' && event.target instanceof HTMLButtonElement) return;
            this.held.add(event.code);
            event.preventDefault();
        });
        window.addEventListener('keyup', (event) => this.held.delete(event.code));
        window.addEventListener('blur', () => this.held.clear());
    }
}
