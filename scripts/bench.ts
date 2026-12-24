/**
 * WHY: `npm run bench`. Times the passes in real Chrome. A card that is busy with something else gives
 * wrong numbers and gets in the owner's way, so this looks first and leaves a busy card alone.
 */
import { execFileSync } from 'node:child_process';
import type { Report } from '../src/bench/bench.ts';
import { openPage, ready } from './chrome.ts';
import { serve } from './serve.ts';

/** Percent busy, the highest of a few looks, or null where the tool is missing. */
async function load(): Promise<number | null> {
    let most = 0;
    for (let i = 0; i < 5; i++) {
        try {
            const text = execFileSync('nvidia-smi', ['--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], { encoding: 'utf8' });
            most = Math.max(most, Number(text.trim().split('\n')[0]));
        } catch {
            return null;
        }
        await new Promise((done) => { setTimeout(done, 300); });
    }
    return most;
}

const before = await load();
if (before !== null && before > 20 && !process.argv.includes('--anyway')) {
    console.log(`The card is ${before} % busy with something else, so nothing was measured.`);
    process.exit(2);
}

const server = await serve();
try {
    const page = await openPage(`${server.url}bench.html`, { exactTimes: true });
    try {
        await ready(page, 900);      // an M1 Max takes some 4 minutes
        const report = await page.evaluate<Report>('window.report');
        console.log(`${report.card}, ${report.size}, ${new Date().toLocaleDateString('sv-SE')}\n`);
        console.log('| View | Splats | Cut ms | Splat ms | M splats / ms | Shade ms |\n| --- | ---: | ---: | ---: | ---: | ---: |');
        for (const r of report.rows) {
            console.log(`| ${r.name} | ${(r.splats / 1e6).toFixed(2)} M | ${r.cut.toFixed(2)} | ${r.splat.toFixed(2)} | ${(r.splats / 1e6 / r.splat).toFixed(1)} | ${r.shade.toFixed(2)} |`);
        }
        const names = Object.keys(report.ground[0]?.ms ?? {});
        console.log(`\n| Ground | Splats | Bricks | ${names.join(' | ')} |\n| --- | ---: | ---: | ${names.map(() => '---:').join(' | ')} |`);
        for (const g of report.ground) console.log(`| ${g.name} | ${(g.splats / 1e6).toFixed(1)} M | ${g.bricks} | ${names.map((n) => g.ms[n]!.toFixed(2)).join(' | ')} |`);
        const passes = Object.keys(report.upscale[0]?.ms ?? {});
        console.log(`\n| 4K screen | Drawn | Bricks | Splats | Whole frame ms | ${passes.join(' | ')} |\n| --- | --- | ---: | ---: | ---: | ${passes.map(() => '---:').join(' | ')} |`);
        for (const u of report.upscale) console.log(`| ${u.name} | ${u.drawn} | ${u.bricks} | ${(u.splats / 1e6).toFixed(1)} M | ${u.whole.toFixed(2)} | ${passes.map((n) => u.ms[n]!.toFixed(2)).join(' | ')} |`);
        console.log('\n| Rays | Count | ms | M rays / ms |\n| --- | ---: | ---: | ---: |');
        for (const r of report.rays) console.log(`| ${r.name} | ${(r.rays / 1e6).toFixed(2)} M | ${r.ms.toFixed(2)} | ${(r.rays / 1e6 / r.ms).toFixed(1)} |`);
        for (const text of [...report.errors, ...page.trouble]) console.log(`\nERROR ${text}`);
    } finally {
        await page.close();
    }
} finally {
    await server.close();
}
await new Promise((done) => { setTimeout(done, 2500); });     // let this run's own load fade
const after = await load();
if (before === null) console.log('\nCould not see whether the card was idle.');
else console.log(`\nOther load on the card: ${before} % before, ${after} % after.`);
process.exit(0);
