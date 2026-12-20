// WHY: one fixed port, so every note, test and script can name the same address, plus a lightweight
// dev fallback serving Tornus's `.tornus-cache/assets/` when running standalone Vite or GPU checks.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { defineConfig, type Plugin } from 'vite';

const MIME: Record<string, string> = {
    '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp',
    '.gltf': 'model/gltf+json', '.glb': 'model/gltf-binary', '.bin': 'application/octet-stream', '.json': 'application/json',
};

function tornusAssetsFallback(): Plugin {
    const cacheRoot = path.resolve(process.cwd(), '.tornus-cache/assets');
    return {
        name: 'tornus-assets-fallback',
        configureServer(server) {
            server.middlewares.use('/api/tornus/assets/files/', (req, res, next) => {
                const raw = decodeURIComponent((req.url ?? '').split('?')[0] ?? '').replace(/^\/+/, '');
                if (!raw || raw.includes('..')) { next(); return; }
                const full = path.resolve(cacheRoot, raw);
                if (!full.startsWith(cacheRoot + path.sep) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
                    next();
                    return;
                }
                res.statusCode = 200;
                res.setHeader('Content-Type', MIME[path.extname(full).toLowerCase()] ?? 'application/octet-stream');
                fs.createReadStream(full).pipe(res);
            });
        },
    };
}

export default defineConfig({
    plugins: [tornusAssetsFallback()],
    server: { port: 5200, strictPort: true },
    build: { target: 'esnext' },
});
