/**
 * WHY: `npm run check`. Runs src/check/check.ts in real Chrome on the real card and prints what it found, then opens
 * the page a visitor opens and checks that it starts. Anything the browser said in its console fails the run too.
 * `npm run check -- flight` runs only the checks with that word in their name.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { openPage, ready } from './chrome.ts';
import { serve } from './serve.ts';

interface Outcome { name: string; pass: boolean; detail: string }

const only = process.argv[2]?.toLowerCase();
const named = (name: string): boolean => !only || only.split('|').some((w) => name.toLowerCase().includes(w));

/** The page a visitor opens (index.html): behind its start-up screen until the ground is in, then the world and the panel,
 * which links to the source and the author and shuts to a circle by its title bar (a click or H) with the mark never
 * moving; the eye flies, on the ground; the frame rate in its corner has a switch; not a word in the console. */
const PAGE = 'The page starts flying, behind its loading screen; its title bar shuts and opens the panel; the console stays silent';
async function checkPage(url: string): Promise<Outcome> {
    const began = Date.now();
    const page = await openPage(url);
    try {
        await ready(page, 120);
        const seconds = (Date.now() - began) / 1000;
        const { wrong, above } = await page.evaluate<{ wrong: string[]; above: number }>(`(async () => {
            const wrong = [];
            const at = (id) => document.getElementById(id);
            const seen = (id) => !at(id).hidden && getComputedStyle(at(id)).display !== 'none';
            const expect = (truth, words) => { if (!truth) wrong.push(words); };
            expect(!seen('loading'), 'the loading screen is still there');
            const button = at('toggle');
            const mark = button.querySelector('.mark');
            const place = () => { const r = mark.getBoundingClientRect(); return [r.left, r.top, r.width, r.height].join(','); };
            const open = (yes) => seen('panel') && at('panel').classList.contains('shut') !== yes
                && button.getAttribute('aria-expanded') === String(yes) && at('panel-body').inert !== yes && at('links').inert !== yes;
            expect(open(true), 'the panel did not come with its button');
            expect(!seen('about') && !seen('trouble'), 'the page shows trouble: ' + at('why').textContent + at('trouble').textContent);
            const links = [...at('links').querySelectorAll('a')].filter((a) => a.getClientRects().length > 0).map((a) => a.href);
            expect(links.includes('https://github.com/3merillon/mote') && links.includes('https://x.com/3merillon'),
                'the panel does not show the links to the source and the author: ' + links.join(', '));
            expect(seen('rate') && /^[0-9]+ fps$/.test(at('rate').textContent), 'no frame rate in the corner: ' + at('rate').textContent);
            const before = place();
            button.click();
            expect(open(false), 'the title bar did not shut the panel');
            expect(place() === before, 'the mark moved when the panel shut: ' + before + ' to ' + place());
            button.click();
            expect(open(true), 'the circle did not open the panel again');
            expect(place() === before, 'the mark moved when the panel opened: ' + before + ' to ' + place());
            const key = (code) => window.dispatchEvent(new KeyboardEvent('keydown', { code }));
            key('KeyH');
            expect(open(false), 'H did not shut the panel');
            key('KeyH');
            expect(open(true), 'H did not open the panel again');
            // The eye walks down to the ground and takes off once the ground has held it still for a second, about half a
            // second after the start; the panel's rows and switches follow every quarter of a second.
            const walk = [...at('controls').querySelectorAll('button')].find((b) => b.textContent.startsWith('Walk'));
            let above = NaN;
            for (let i = 0; i < 60; i++) {
                above = Number(at('rows').textContent.match(/Above the ground([0-9.]+) m/)?.[1]);
                if (!window.mote.camera.walking && above > 0 && walk?.getAttribute('aria-pressed') === 'false') break;
                await new Promise((done) => setTimeout(done, 50));
            }
            expect(!window.mote.camera.walking && walk && walk.getAttribute('aria-pressed') === 'false', 'the eye does not fly at the start');
            expect(above > 1 && above < 3, 'the eye did not start near the ground: ' + above + ' m above it');
            const rate = [...at('controls').querySelectorAll('button')].find((b) => b.textContent.startsWith('Frame rate'));
            rate?.click();
            expect(rate && !seen('rate') && rate.getAttribute('aria-pressed') === 'false', 'the switch did not hide the frame rate');
            rate?.click();
            expect(rate && seen('rate') && rate.getAttribute('aria-pressed') === 'true', 'the switch did not show the frame rate again');
            return { wrong, above };
        })()`);
        const trouble = page.trouble.map((text) => `the browser said: ${text}`);
        const all = [...wrong, ...trouble];
        return { name: PAGE, pass: all.length === 0, detail: all.length ? all.join('; ') : `ready in ${seconds.toFixed(1)} s, flying ${above} m above the ground` };
    } catch (error) {
        return { name: PAGE, pass: false, detail: error instanceof Error ? error.message : String(error) };
    } finally {
        await page.close();
    }
}

const server = await serve();
let failed = 0;
try {
    const page = await openPage(`${server.url}check.html${only ? `?only=${encodeURIComponent(only)}` : ''}`);
    try {
        await ready(page, 2400);     // an M1 Max takes some 20 minutes, an RTX 3080 less than ten
        const outcomes = await page.evaluate<Outcome[]>('window.outcomes');
        for (const o of outcomes) {
            console.log(`${o.pass ? 'pass' : 'FAIL'}  ${o.name}: ${o.detail}`);
            if (!o.pass) failed++;
        }
        for (const { name, url } of await page.evaluate<{ name: string; url: string }[]>('window.pictures')) {
            mkdirSync('scratch', { recursive: true });
            const file = `scratch/fail-${name.replace(/\W+/g, '-')}.png`;
            writeFileSync(file, Buffer.from(url.split(',')[1]!, 'base64'));
            console.log(`      ${file}: the splats, the exact picture, and where they differ`);
        }
        if (outcomes.length === 0 && !named(PAGE)) { console.log('FAIL  no check ran'); failed++; }
        for (const text of page.trouble) { console.log(`FAIL  the browser said: ${text}`); failed++; }
    } finally {
        await page.close();
    }
    if (named(PAGE)) {
        const o = await checkPage(server.url);
        console.log(`${o.pass ? 'pass' : 'FAIL'}  ${o.name}: ${o.detail}`);
        if (!o.pass) failed++;
    }
} finally {
    await server.close();
}
console.log(failed === 0 ? '\nAll checks passed.' : `\n${failed} failed.`);
process.exit(failed === 0 ? 0 : 1);
