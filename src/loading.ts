/**
 * WHY: the first thing a visitor sees. A start takes seconds: the card is asked, over ninety shader modules and
 * programs are compiled, and the first ground is made. So the page says which of those is happening and how far it
 * has come, instead of staying black. When mote cannot run, the page about it (index.html) says why in plain words.
 */
import { NoGpu } from './gpu/device.ts';
import { compiling } from './gpu/programs.ts';
import { byId } from './panel.ts';

type Step = 'card' | 'shaders' | 'ground';

/** Where each step starts and ends on the bar. The ground takes longest at 4K; the shaders on a first visit. */
const SPANS: Readonly<Record<Step, readonly [number, number]>> = { card: [0, 0.04], shaders: [0.04, 0.5], ground: [0.5, 1] };
const SAID: Readonly<Record<Step, string>> = {
    card: 'Checking the graphics card', shaders: 'Compiling shaders', ground: 'Building the first ground',
};
/** Shader modules and programs a start on the ground asks for (`compiling`), counted once. It only paces the bar. */
const PROGRAMS = 104;

export class Loading {
    private readonly root = byId('loading');
    private readonly bar = byId<HTMLProgressElement>('bar');
    private readonly said = byId('said');
    private step: Step = 'card';
    private watching = 0;

    /** Moves on to `step`, marking those before it done. */
    begin(step: Step, detail = ''): void {
        if (this.step === 'shaders') this.detail('shaders', `${compiling.made} of ${compiling.asked}`);
        this.step = step;
        const order = Object.keys(SPANS);
        for (const item of this.root.querySelectorAll<HTMLLIElement>('#steps li')) {
            const at = order.indexOf(item.dataset.step!) - order.indexOf(step);
            item.dataset.state = at < 0 ? 'done' : at === 0 ? 'now' : 'later';
        }
        this.said.textContent = SAID[step];
        this.detail(step, detail);
        this.share(0);
        clearInterval(this.watching);
        if (step === 'shaders') {
            this.watching = window.setInterval(() => {
                this.detail('shaders', `${compiling.made} of ${Math.max(PROGRAMS, compiling.asked)}`);
                this.share(compiling.made / Math.max(PROGRAMS, compiling.asked));
            }, 100);
        }
    }

    /** How far the current step has come, 0 to 1. The bar never goes back. */
    share(done: number): void {
        const [from, to] = SPANS[this.step];
        this.bar.value = Math.max(this.bar.value, from + (to - from) * Math.min(1, Math.max(0, done)));
    }

    /** A few words beside a step. */
    detail(step: Step, text: string): void {
        const output = this.root.querySelector<HTMLOutputElement>(`#steps li[data-step="${step}"] output`);
        if (output && output.value !== text) output.value = text;
    }

    /** Fades the screen out over the world, which is drawn by now. */
    async finish(): Promise<void> {
        clearInterval(this.watching);
        this.bar.value = 1;
        this.said.textContent = 'Ready';
        const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
        this.root.classList.add('leaving');
        if (!reduced) await new Promise((done) => { setTimeout(done, 500); });
        this.root.hidden = true;
    }

    /** Shows why mote cannot run: the page about it for a browser or card that cannot, plain words for anything else. */
    fail(error: unknown): void {
        clearInterval(this.watching);
        const root = document.documentElement;
        const why = byId('why');
        if (error instanceof NoGpu) {
            root.classList.add('cannot');
            why.textContent = error.message;
            why.hidden = false;
            byId('smaller').hidden = !error.roomy;
            return;
        }
        this.root.hidden = true;
        const message = error instanceof Error ? error.message : String(error);
        const box = byId('trouble');
        box.textContent = `mote could not start: ${message}\n\nReloading the page may help. If it does not, the source and issues are at https://github.com/3merillon/mote`;
        box.hidden = false;
    }
}
