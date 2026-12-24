/**
 * WHY: one place that asks the browser for the graphics card, says in plain words what is missing, and
 * makes sure no GPU error stays hidden. WebGPU reports most mistakes only as events nobody sees.
 */

/** Used where it is there. Without it splats win their pixels in two words: src/shaders/nearest32.wgsl. */
const ATOMICS64 = 'atomic-vec2u-min-max';

/** No slower path is built for browsers without these: see docs/plan.md, "Language and tools". */
const REQUIRED: Readonly<Record<string, string>> = {
    'subgroups': 'subgroups',
    'texture-formats-tier1': 'the wider set of texture formats',
    'float32-filterable': 'smooth look-ups of 32-bit textures',
};

/** As large as the card allows: the ground store is sized to fit them (`?room=`). */
const AS_LARGE = ['maxBufferSize', 'maxStorageBufferBindingSize'] as const satisfies readonly (keyof GPUSupportedLimits)[];

/**
 * What mote needs beyond the WebGPU defaults, which every card offers; everything else it uses is within them.
 * The device is asked for exactly these, never more, so a pass that needs more fails on the card it is made on
 * and not only on someone else's. Asking for all the card had hid this, and a card with too few storage buffers
 * showed only "Invalid PipelineLayout". Storage buffers are not here: no pass binds more than the default eight in
 * one shader stage (emit.wgsl and choose.wgsl bind eight each), because stores read together share one buffer in
 * parts. A pass that needs a ninth shares a store too, rather than raising a limit here.
 */
const NEEDED: readonly { limit: 'maxComputeWorkgroupStorageSize' | 'maxSampledTexturesPerShaderStage'; least: number; words: (n: number) => string }[] = [
    // emit.wgsl's shared arrays come to 24.6 KB; the 17 x 17 x 17 points of a brick's field alone are 19.2. The default is 16.
    { limit: 'maxComputeWorkgroupStorageSize', least: 25 * 1024, words: (n) => `${Math.floor(n / 1024)} KB shared by one workgroup` },
    // shade.wgsl binds upstream's 12 sampled textures plus Caernarfon's 5 GIS/PBR/satellite textures (17 total; default is 16).
    { limit: 'maxSampledTexturesPerShaderStage', least: 18, words: (n) => `${n} sampled textures per shader stage` },
];

/**
 * Said after a failure when the card offered is Intel's or AMD's, the makers of built-in graphics. On a laptop with a
 * second, faster card the browser may be drawing on the built-in one, which lacks what mote needs while the fast card
 * has it, and mote cannot ask for the other card (see `openGpu`). Reported from a laptop with an RTX 2060, 2026-12-20.
 */
export function builtInHint(vendor: string, windows: boolean): string {
    if (vendor !== 'intel' && vendor !== 'amd') return '';
    const how = windows
        ? ' In Windows, open Settings > System > Display > Graphics, set the browser to High performance, then quit the browser fully and open it again.'
        : '';
    return ` If this computer also has a faster graphics card, as many laptops do, the browser may be using the built-in one.${how}`;
}

/**
 * Said on the panel while mote runs, when the card is Intel's or AMD's and has no 64-bit atomics. Until splats could do
 * without them (nearest32.wgsl) such a card was turned away with the hint above; now it would only be slow, and nobody
 * would know why. Apple's M1 lacks them too, but no Mac with one has a second card.
 */
export function slowCardHint(vendor: string, windows: boolean, atomics64: boolean): string {
    const hint = atomics64 ? '' : builtInHint(vendor, windows);
    return hint && `This graphics card has no 64-bit atomics, as faster ones do.${hint}`;
}

/** This browser or card cannot run mote: the page says why, and what mote needs. `roomy`: a smaller store might do. */
export class NoGpu extends Error {
    readonly roomy: boolean;
    constructor(message: string, roomy = false) {
        super(message);
        this.roomy = roomy;
    }
}

export interface Gpu {
    readonly device: GPUDevice;
    readonly card: string;
    /** Whether passes can be timed on the card. */
    readonly timed: boolean;
    /** Whether splats win their pixels with 64-bit atomics. */
    readonly atomics64: boolean;
    /** What the panel says when the browser may have picked the slower of two cards, or nothing (`slowCardHint`). */
    readonly hint: string;
    /** Every error the card or browser has reported, oldest first. */
    readonly errors: string[];
}

/** `?atomics=32`: draw as a card without 64-bit atomics would, to compare the two on one card. */
const narrow = new URLSearchParams(globalThis.location?.search).get('atomics') === '32';

export async function openGpu(onError: (message: string) => void): Promise<Gpu> {
    if (!navigator.gpu) {
        throw new NoGpu('This browser has no WebGPU.');
    }
    // No wish for the fast card here: Chrome on Windows ignores it and says so in the console.
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new NoGpu('The browser did not offer a graphics card. Check that hardware acceleration is on in its settings.');

    // Read before the checks below, so a browser without `info` must still reach their plain message.
    const maker = (adapter.info as GPUAdapterInfo | undefined)?.vendor ?? '';
    const windows = navigator.userAgent.includes('Windows');
    const hint = builtInHint(maker, windows);
    const missing = Object.entries(REQUIRED).filter(([name]) => !adapter.features.has(name));
    if (missing.length > 0) {
        throw new NoGpu(`This browser or graphics card lacks ${missing.map(([name, words]) => `${words} (${name})`).join(', ')}.${hint}`);
    }

    const short = NEEDED.filter(({ limit, least }) => adapter.limits[limit] < least);
    if (short.length > 0) {
        const offered = short.map(({ limit, words }) => words(adapter.limits[limit])).join(' and ');
        throw new NoGpu(`This browser lets the graphics card use ${offered}; mote needs ${short.map(({ least, words }) => words(least)).join(' and ')}.${hint}`);
    }

    const timed = adapter.features.has('timestamp-query');
    const atomics64 = adapter.features.has(ATOMICS64) && !narrow;
    const device = await adapter.requestDevice({
        requiredFeatures: [...Object.keys(REQUIRED), ...(timed ? ['timestamp-query'] : []), ...(atomics64 ? [ATOMICS64] : [])] as GPUFeatureName[],
        requiredLimits: {
            ...Object.fromEntries(AS_LARGE.map((name) => [name, adapter.limits[name]])),
            ...Object.fromEntries(NEEDED.map(({ limit, least }) => [limit, least])),
        },
    }).catch((error: unknown) => {
        throw new NoGpu(`The graphics card would not start for mote: ${error instanceof Error ? error.message : String(error)}`);
    });

    const errors: string[] = [];
    const report = (message: string): void => {
        errors.push(message);
        onError(message);
    };
    device.addEventListener('uncapturederror', (event) => report(event.error.message));
    void device.lost.then((info) => {
        if (info.reason !== 'destroyed') report(`The graphics card stopped drawing (${info.message || 'no reason given'}). Reload the page to start again.`);
    });
    const { vendor, architecture } = adapter.info;
    return { device, card: [vendor, architecture].filter(Boolean).join(' ') || 'unknown', timed, atomics64, hint: slowCardHint(maker, windows, adapter.features.has(ATOMICS64)), errors };
}
