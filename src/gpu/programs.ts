/**
 * WHY: builds shaders from the .wgsl files. Each is its own file plus common.wgsl, and a mistake is
 * reported with the file's own line number instead of a line in the glued text.
 */
import type { Gpu } from './device.ts';

const FILES = import.meta.glob<string>('../shaders/*.wgsl', { query: '?raw', import: 'default', eager: true });

export function shaderText(file: string): string {
    const text = FILES[`../shaders/${file}.wgsl`];
    if (text === undefined) throw new Error(`no shader file ${file}.wgsl`);
    return text;
}

export const COMMON = shaderText('common');

/** Shader modules and programs asked for and made, for the loading screen's bar. Nothing else reads it. */
export const compiling = { asked: 0, made: 0 };
function counted<T>(making: Promise<T>): Promise<T> {
    compiling.asked++;
    return making.finally(() => { compiling.made++; });
}

/**
 * A file may start with `//! uses a b`: those files go in front of it, after common.wgsl. `nearest` is the one of nearest64.wgsl
 * and nearest32.wgsl that the card can run. `read` fails with its mistakes.
 */
function compileModule(gpu: Gpu, file: string, enable: readonly string[] = [], change = (text: string): string => text): { module: GPUShaderModule; read: Promise<void> } {
    const own = change(shaderText(file));
    const uses = (/^\/\/! uses (.+)$/m.exec(own)?.[1]?.trim().split(/\s+/) ?? []).map((name) => (name === 'nearest' ? `nearest${gpu.atomics64 ? 64 : 32}` : name));
    const needs = uses.includes('nearest64') ? [...enable, 'atomic_vec2u_min_max'] : enable;
    const parts = [
        { name: 'enable', text: needs.map((name) => `enable ${name};\n`).join('') },
        ...['common', ...uses, file].map((name) => ({ name: `${name}.wgsl`, text: name === file ? own : shaderText(name) })),
    ];
    const module = gpu.device.createShaderModule({ label: file, code: parts.map((p) => p.text).join('') });
    const read = counted(module.getCompilationInfo()).then(({ messages }) => {
        const bad = messages.filter((m) => m.type === 'error');
        if (bad.length === 0) return;
        throw new Error(bad.map((m) => {
            let line = m.lineNum;
            for (const part of parts) {
                const lines = part.text.split('\n').length - 1;
                if (line <= lines) return `${part.name}:${line}:${m.linePos} ${m.message}`;
                line -= lines;
            }
            return m.message;
        }).join('\n'));
    });
    return { module, read };
}

export async function shaderModule(gpu: Gpu, file: string, enable: readonly string[] = []): Promise<GPUShaderModule> {
    const { module, read } = compileModule(gpu, file, enable);
    await read;
    return module;
}

/**
 * A program is asked for in the same breath as its module. When it waited for word that the module was sound, it waited for
 * all modules of a start: the browser reads those one after the other before it answers, a quarter of a second. Should
 * both fail, the module says why.
 */
async function sound<P>(read: Promise<void>, making: Promise<P>): Promise<P> {
    const made = counted(making);
    made.catch(() => undefined);
    await read;
    return made;
}

export interface ComputeOptions {
    readonly entry?: string;
    readonly enable?: readonly string[];
    readonly constants?: Readonly<Record<string, number>>;
    /** For several programs that share one group. Without it each gets the layout its own code needs. */
    readonly layout?: GPUPipelineLayout;
    /** The checks run a pass with another place to write to. */
    readonly change?: (text: string) => string;
}

export async function computeProgram(gpu: Gpu, file: string, options: ComputeOptions = {}): Promise<GPUComputePipeline> {
    const { module, read } = compileModule(gpu, file, options.enable, options.change);
    const entryPoint = options.entry ?? 'main';
    return sound(read, gpu.device.createComputePipelineAsync({
        label: `${file}.${entryPoint}`,
        layout: options.layout ?? 'auto',
        compute: { module, entryPoint, constants: { ...options.constants } },
    }));
}

/** What the triangle hardware draws, from the entry `corner` of a file: `rest` says how. */
export async function drawProgram(gpu: Gpu, file: string, enable: readonly string[], rest: (module: GPUShaderModule) => Partial<GPURenderPipelineDescriptor>): Promise<GPURenderPipeline> {
    const { module, read } = compileModule(gpu, file, enable);
    return sound(read, gpu.device.createRenderPipelineAsync({
        label: file, layout: 'auto', vertex: { module, entryPoint: 'corner' }, ...rest(module),
    }));
}

/** Binds buffers and views in the order of their binding numbers; null skips a number the shader does not use. */
export function bind(gpu: Gpu, pipeline: GPUPipelineBase, ...resources: (GPUBuffer | GPUBufferBinding | GPUTextureView | GPUSampler | null)[]): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [];
    resources.forEach((resource, binding) => {
        if (resource === null) return;
        entries.push({ binding, resource: resource instanceof GPUBuffer ? { buffer: resource } : resource });
    });
    return gpu.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
}
