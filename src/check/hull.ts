/**
 * WHY: the hull leaves out every face that has a solid block right before it (show.wgsl). One left out wrongly is a hole in the
 * one thing that must have none, and it shows only where a splat is missing too: nobody would see it go wrong. So what the card
 * listed is read back and held against the bricks, face by face.
 */
import type { View } from '../camera.ts';
import type { Renderer } from '../gpu/frame.ts';
import { COMMON, shaderText } from '../gpu/programs.ts';
import { structLayout } from '../gpu/layout.ts';
import type { Ground } from '../world/ground.ts';

export interface Tight {
    bricks: number; cubes: number;
    /** Faces towards the eye: drawn, left out, and drawn though something hides them. */
    drawn: number; hidden: number; spare: number;
    /** Neither drawn nor hidden, and cubes where the ground is not solid. */
    holes: number; loose: number;
}

const inField = (name: string): number => Number(new RegExp(`const ${name}\\s*=\\s*([\\d.]+)`).exec(shaderText('field'))![1]);

/** For the frame drawn last, with nothing made or moved since. */
export async function hullHoldsTight(renderer: Renderer, ground: Ground, view: View, read: (buffer: GPUBuffer, bytes?: number) => Promise<ArrayBuffer>): Promise<Tight> {
    const node = structLayout(shaderText('forest'), 'Node'), work = structLayout(COMMON, 'WorkRead');
    const forest = shaderText('forest');
    const bit = (name: string): number => Number(new RegExp(`const ${name}\\s*=\\s*(\\d+)u`).exec(forest)![1]);
    const BUILT = bit('BUILT'), OPEN = bit('OPEN');
    const n = new Int32Array(await read(ground.ground!.nodes));
    const table = new Uint32Array(await read(ground.table)), solidFrom = ground.chunkCount + 8 * ground.pageCount;
    const count = new Uint32Array(await read(renderer['drawing']!, work.size))[work.fields['hull_blocks']!.offset / 4]!;
    const cubes = new Uint32Array(await read(renderer['blocks'], count * 4));
    const at = (e: number, field: string, k = 0): number => n[e * node.size / 4 + node.fields[field]!.offset / 4 + k]!;
    const open = (e: number): boolean => (at(e, 'state') & OPEN) !== 0;

    // What each brick hangs: bits of its solid blocks, by level and place.
    interface Brick { level: number; at: number[]; low: number; high: number; faces: Uint8Array | null }
    const byPlace = new Map<string, Brick>(), byNode = new Map<number, Brick>();
    for (let e = 0; e < ground.pageCount; e++) {
        const parent = at(e, 'parent');
        if ((at(e, 'state') & BUILT) === 0 || (parent !== -1 && !open(parent)) || (parent !== -1 && !open(e))) continue;
        const brick: Brick = { level: at(e, 'level'), at: [0, 1, 2].map((k) => at(e, 'at', k)), low: table[solidFrom + 2 * e]!, high: table[solidFrom + 2 * e + 1]!, faces: null };
        if (open(e)) {
            for (let o = 0; o < 8; o++) {
                if (!open(at(e, 'kids') * 8 + o)) continue;     // that one hangs its own
                const m = 0x00330033 << ((o & 1) * 2 + ((o >> 1) & 1) * 8);
                if (o < 4) brick.low &= ~m; else brick.high &= ~m;
            }
        }
        byPlace.set(`${brick.level} ${brick.at.join(' ')}`, brick);
        byNode.set(e, brick);
    }
    const holds = (b: Brick, x: number, y: number, z: number): boolean => (((z < 2 ? b.low : b.high) >>> (x + 4 * y + 16 * (z & 1))) & 1) !== 0;
    /** Does a solid block hang there, of this level or a coarser one? The place counts blocks of that level. */
    const solid = (level: number, p: number[]): boolean => {
        for (let up = 0; up <= level; up++) {
            const [x, y, z] = p.map((v) => v >> up) as [number, number, number];
            const b = byPlace.get(`${level - up} ${x >> 2} ${y >> 2} ${z >> 2}`);
            if (b && holds(b, x & 3, y & 3, z & 3)) return true;
        }
        return false;
    };

    const rootSize = inField('ROOT_CELL') * 16;
    const size = (b: Brick): number => rootSize / 2 ** b.level;
    /** The middle of blocks `from` to `from + wide` of a brick along an axis, as seen from the eye, in blocks. */
    const middle = (b: Brick, axis: number, from: number, wide: number): number => b.at[axis]! * 4 + from + wide / 2 - view.eye[axis]! / size(b) * 4;
    const t: Tight = { bricks: 0, cubes: count, drawn: 0, hidden: 0, spare: 0, holes: 0, loose: 0 };
    for (const entry of cubes) {
        const b = byNode.get(entry & 0x3fffff), which = entry >>> 25;
        if (!b) { t.loose++; continue; }
        b.faces ??= new Uint8Array(64);
        const wide = which < 64 ? 1 : which < 72 ? 2 : 4;
        const from = which < 64 ? [which & 3, (which >> 2) & 3, which >> 4] : which < 72 ? [which & 1, (which >> 1) & 1, (which >> 2) & 1].map((v) => 2 * v) : [0, 0, 0];
        for (let i = 0; i < wide ** 3; i++) {
            const p = [i % wide, Math.floor(i / wide) % wide, Math.floor(i / wide ** 2)].map((v, k) => v + from[k]!) as [number, number, number];
            if (!holds(b, ...p)) t.loose++;
            for (let axis = 0; axis < 3; axis++) {
                // Its face towards the eye is the face of those of its blocks that lie nearest the eye.
                const nearest = middle(b, axis, from[axis]!, wide) < 0 ? from[axis]! + wide - 1 : from[axis]!;
                if (((entry >>> (22 + axis)) & 1) !== 0 && p[axis] === nearest) b.faces[p[0] + 4 * p[1] + 16 * p[2]]! |= 1 << axis;
            }
        }
    }

    const focal = 0.5 * renderer.height / Math.tan(view.fov * 0.5);
    const tx = 0.5 * renderer.width / focal, ty = 0.5 * renderer.height / focal;
    const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((sum, v, k) => sum + v * b[k]!, 0);
    for (const b of byNode.values()) {
        const rel = [0, 1, 2].map((k) => (b.at[k]! + 0.5) * size(b) - view.eye[k]!), reach = size(b) * 0.866;
        const z = dot(rel, view.ahead);
        const inView = z > -reach && Math.abs(dot(rel, view.right)) - z * tx < reach * Math.hypot(1, tx) && Math.abs(dot(rel, view.up)) - z * ty < reach * Math.hypot(1, ty);
        if (!inView || (b.low | b.high) === 0) continue;
        t.bricks++;
        for (let i = 0; i < 64; i++) {
            const p = [i & 3, (i >> 2) & 3, i >> 4] as [number, number, number];
            if (!holds(b, ...p)) continue;
            for (let axis = 0; axis < 3; axis++) {
                const seen = middle(b, axis, p[axis]!, 1);
                if (Math.abs(seen) < 1e-3) continue;        // right beside the eye: either face will do, and neither is seen
                const next = p.map((v, k) => b.at[k]! * 4 + v);
                next[axis]! += seen < 0 ? 1 : -1;
                const hidden = solid(b.level, next), drawn = ((b.faces?.[i] ?? 0) & (1 << axis)) !== 0;
                if (drawn) t.drawn++;
                if (drawn && hidden) t.spare++;
                if (!drawn && hidden) t.hidden++;
                if (!drawn && !hidden) t.holes++;
            }
        }
    }
    return t;
}
