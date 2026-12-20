/**
 * WHY: Tornus pre-commit verifier for mote.
 * TypeScript edits are already type-checked in-memory by Tornus (`esbuild` + `tsc`), so pure `.ts`
 * changes return instantaneously. Whenever any `.wgsl` shader file changed, this launches Chrome
 * headlessly against Vite and compiles every shader module on the real WebGPU device so broken WGSL
 * never reaches the live browser and Tornus gets the exact file:line:col compiler error to self-repair.
 */
import { openPage, ready } from './chrome.ts';
import { serve } from './serve.ts';

const changed = (process.env.TORNUS_CHANGED_FILES ?? '').trim().split(/\s+/).filter(Boolean);
const touchedWgsl = changed.length === 0 || changed.some((f) => f.endsWith('.wgsl'));

if (!touchedWgsl) {
    process.exit(0);
}

const server = await serve();
try {
    const page = await openPage(`${server.url}?fresh=1&height=360&room=0.5`, { width: 640, height: 360 });
    try {
        await ready(page, 25);
        const errs = await page.evaluate<string[]>('window.mote?.errors ?? []');
        const allErrors = [...page.trouble, ...errs];
        if (allErrors.length > 0) {
            console.error('WGSL / WebGPU shader verification failed:\n' + allErrors.join('\n'));
            process.exit(1);
        }
        console.log(`WGSL verified clean in Chrome WebGPU (${changed.join(', ') || 'all shaders'}).`);
    } finally {
        await page.close();
    }
} finally {
    await server.close();
}
process.exit(0);
