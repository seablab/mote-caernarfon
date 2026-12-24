/** WHY: what the renderer needs to know of anything made of splats, and nothing more. */

/** The renderer's own buffers, for scenes that decide themselves what to draw. */
export interface Desk {
    readonly uniform: GPUBuffer;
    /** The Work of the frame, then the pages drawn, then the batches of chunks: `Drawing`, common.wgsl. */
    readonly drawing: GPUBuffer;
    readonly blocks: GPUBuffer;
    /** The pages in the picture, before those behind the hull are left out: `InPicture`, common.wgsl. */
    readonly inPicture: GPUBuffer;
    /** When each page was last on screen. */
    readonly sight: GPUBuffer;
}

export interface Scene {
    readonly pageCount: number;
    /** Places are whole numbers of this many metres. */
    readonly unit: number;
    /** Splats held, or room for them. */
    readonly splatCount: number;
    readonly chunkCount: number;
    readonly pages: GPUBuffer;
    /** Where each splat lies; behind all of them, from `chunkCount` x 64, how each looked as part of its parent
     * (a scene whose pages never slide leaves that out). */
    readonly place: GPUBuffer;
    readonly look: GPUBuffer;
    /** The page of each chunk, then the chunks of each page. A scene that makes its own pages keeps more behind it: `table`, common.wgsl. */
    readonly table: GPUBuffer;
    /** Called when the renderer has (new) buffers. A scene with its own cut returns it. */
    attach?(desk: Desk): { program: GPUComputePipeline; group: GPUBindGroup };
    /** Scenes that change record their work here, before anything is drawn. */
    prepare?(encoder: GPUCommandEncoder, pass: (name: string) => GPUComputePassDescriptor): void;
    /** Numbers on the card that the scene wants to know. The renderer reads them back with its own, in one go. */
    readonly counts?: { readonly buffer: GPUBuffer; readonly bytes: number };
    /** They have come, a few frames late: `bytes` of them, from `at` on. Gone when the call ends. */
    hear?(counts: ArrayBuffer, at: number): void;
    /** What the scene heard, as far as others ask for it: bricks made since the start. */
    readonly stats?: { readonly made: number };
    /** What a ray marches through to find the ground under the eye, and what the charts are drawn from. */
    readonly ground?: { readonly nodes: GPUBuffer; readonly field: GPUBuffer; readonly stock: GPUBuffer; readonly lists: GPUBuffer; readonly plans: GPUBuffer };
    destroy(): void;
}
