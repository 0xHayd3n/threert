import assert from 'node:assert/strict';
import * as T from 'three-rattle';

// Keep the real renderer, shaders, resource caches and composer. Substitute only the device.
export async function webgpu(t, options = {}, Renderer = T.WebGPURenderer) {
  const passes = [], textures = [], buffers = [], pipelines = [], submits = [];
  class Buffer {
    constructor(desc) { Object.assign(this, desc); this.bytes = new Uint8Array(desc.size); buffers.push(this); }
    destroy() { assert.ok(!this.destroyed); this.destroyed = true; }
    getMappedRange() { return this.bytes.buffer; }
    unmap() {}
  }
  const device = {
    features: new Set(), limits: { minUniformBufferOffsetAlignment: 256, maxDynamicUniformBuffersPerPipelineLayout: 8 },
    lost: new Promise(() => {}), addEventListener() {}, removeEventListener() {}, destroy() {},
    createShaderModule: desc => ({ ...desc, async getCompilationInfo() { return { messages: [] }; } }),
    createSampler: d => ({ ...d }), createBindGroupLayout: d => d, createPipelineLayout: d => d,
    createBindGroup: d => ({ ...d, entries: d.entries.map(({binding, resource}) => ({binding, resource:resource?.buffer ? {...resource} : resource})) }),
    createBuffer: d => new Buffer(d), createComputePipeline: d => d,
    createRenderPipeline(d) {
      d.getBindGroupLayout = i => d.layout.bindGroupLayouts?.[i] ?? {index:i};
      pipelines.push(d); return d;
    },
    async createRenderPipelineAsync(d) { return this.createRenderPipeline(d); },
    createTexture(desc) {
      const texture = { ...desc, createView: () => ({ texture }), destroy() { assert.ok(!this.destroyed); this.destroyed = true; } };
      textures.push(texture); return texture;
    },
    createCommandEncoder() {
      let open = false;
      function begin(desc) {
        assert.equal(open, false, 'passes cannot overlap'); open = true;
        const pass = { desc, encoder, pipes: [], groups: [], draws: [],
          viewports: [], setViewport(...rect) { pass.viewports.push(rect); }, setScissorRect() {}, setVertexBuffer() {}, setIndexBuffer() {},
          setPipeline(pipe) {
            pass.pipes.push(pipe);
            if (!desc.colorAttachments) return;
            assert.deepEqual(pipe.fragment.targets.map(t => t.format), desc.colorAttachments.map(a => a.view.texture.format));
            for (const a of desc.colorAttachments) assert.equal(pipe.multisample?.count ?? 1, a.view.texture.sampleCount ?? 1);
            assert.equal(pipe.depthStencil?.format, desc.depthStencilAttachment?.view.texture.format);
          },
          setBindGroup(i, group, offsets) { pass.groups.push({ i, group, offsets:offsets?.slice(), pipeline:pass.pipes.at(-1) }); },
          draw(...args) { pass.draws.push(args); }, drawIndexed(...args) { pass.draws.push(args); },
          drawIndexedIndirect(...args) { pass.draws.push(args); }, dispatchWorkgroups(...args) { pass.draws.push(args); },
          end() { assert.ok(open); open = false; },
        };
        passes.push(pass); return pass;
      }
      const encoder = { beginRenderPass: begin, beginComputePass: begin, copyBufferToBuffer() {}, copyTextureToTexture() {},
        finish() { assert.equal(open, false); return encoder; } };
      return encoder;
    },
    queue: { submit(list) { submits.push(...list); }, writeTexture() {},
      writeBuffer(buf, at, src, offset = 0, count = src.length - offset) {
        const size = src.BYTES_PER_ELEMENT;
        buf.bytes.set(new Uint8Array(src.buffer, src.byteOffset + offset * size, count * size), at);
      } },
  };
  const swap = { format: 'bgra8unorm', createView: () => ({ texture: swap }) };
  const ctx = { configure() {}, unconfigure() {}, getCurrentTexture: () => swap };
  const canvas = { width: 320, height: 200, getContext: () => ctx };
  const gpu = { getPreferredCanvasFormat: () => swap.format,
    requestAdapter: async () => ({ features: device.features, requestDevice: async () => device }) };
  for (const [key, value] of Object.entries({ navigator: { gpu }, GPUBuffer: Buffer,
    GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 },
    GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 }, GPUMapMode: { READ: 1 } })) {
    const prev = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => { if (prev) Object.defineProperty(globalThis, key, prev); else delete globalThis[key]; });
  }
  const renderer = await new Renderer({ canvas, shadows: false, ...options }).init();
  t.after(() => renderer.dispose());
  return { renderer, device, passes, textures, buffers, pipelines, submits };
}
