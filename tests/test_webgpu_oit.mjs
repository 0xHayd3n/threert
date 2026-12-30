import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as oit from '../src/webgpu_oit.mjs';

const { WebGpuOitSystem, OIT_BLEND_STATES, OIT_WEIGHT_WGSL, OIT_COMPOSITE_WGSL } = oit;
globalThis.GPUTextureUsage ??= { TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };

test('OIT declaration and runtime exports agree exactly', () => {
  const types = readFileSync(new URL('../types/webgpu_oit.d.ts', import.meta.url), 'utf8');
  assert.match(types, /^export \{\};/m, 'ambient helper declarations must stay private');
  const names = [...types.matchAll(/^export (?:declare )?(?:const|function|class|type|interface) (\w+)/gm)].map(m => m[1]);
  assert.deepEqual(names.sort(), Object.keys(oit).sort());
});

test('OIT fragment helper supports forward and reversed normalized depth and outputs weighted MRT values', () => {
  assert.match(OIT_WEIGHT_WGSL, /struct OitOutput\s*\{\s*@location\(0\) accum: vec4f,\s*@location\(1\) reveal: f32,/);
  assert.match(OIT_WEIGHT_WGSL, /fn oitWeight\(depthZ: f32, alpha: f32, reversedDepth: bool\) -> f32/);
  assert.match(OIT_WEIGHT_WGSL, /select\(depthZ, 1\.0 - depthZ, reversedDepth\)/);
  assert.ok(OIT_WEIGHT_WGSL.includes('clamp(alpha * max(1e-2, 3e3 * pow(1.0 - linearZ, 3.0)), 1e-2, 3e3)'));
  assert.ok(OIT_WEIGHT_WGSL.includes('OitOutput(vec4f(color.rgb * alpha, alpha) * w, alpha)'));
});

test('OIT MRT states add weighted color and multiply revealage by one minus the scalar source', () => {
  const additive = { operation: 'add', srcFactor: 'one', dstFactor: 'one' };
  const reveal = { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src' };
  assert.deepEqual(OIT_BLEND_STATES, [
    { format: 'rgba16float', blend: { color: additive, alpha: additive } },
    { format: 'r8unorm', blend: { color: reveal, alpha: reveal } }
  ]);
});

function mockGpu() {
  const textures = [], pipelines = [], groups = [], passes = [];
  const layout = { label: 'composite layout' };
  const device = {
    createTexture(desc) {
      const texture = {
        ...desc, destroyed: 0,
        createView() { return { texture: this }; },
        destroy() { this.destroyed++; }
      };
      textures.push(texture);
      return texture;
    },
    createShaderModule: desc => desc,
    createRenderPipeline(desc) {
      const pipeline = { ...desc, getBindGroupLayout(index) { assert.equal(index, 0); return layout; } };
      pipelines.push(pipeline);
      return pipeline;
    },
    createBindGroup(desc) {
      assert.equal(desc.layout, layout);
      groups.push(desc);
      return desc;
    }
  };
  const encoder = {
    beginRenderPass(desc) {
      const commands = [];
      const pass = {
        desc, commands,
        setPipeline(pipeline) { commands.push(['pipeline', pipeline]); },
        setBindGroup(slot, group) { commands.push(['group', slot, group]); },
        draw(count) { commands.push(['draw', count]); },
        end() { commands.push(['end']); }
      };
      passes.push(pass);
      return pass;
    }
  };
  return { device, encoder, textures, pipelines, groups, passes };
}

test('OIT caches matching targets, rebinds both textures on resize and releases each allocation once', () => {
  const gpu = mockGpu();
  const system = new WebGpuOitSystem(gpu.device, { format: 'bgra8unorm' });
  assert.throws(() => system.ensureTargets(0, 100), RangeError);
  system.ensureTargets(800, 600);
  system.ensureTargets(800, 600);
  assert.equal(gpu.textures.length, 2);
  assert.equal(gpu.groups.length, 1);
  assert.equal(gpu.pipelines[0].fragment.targets[0].format, 'bgra8unorm');
  assert.deepEqual(gpu.textures.map(t => t.format), ['rgba16float', 'r8unorm']);
  for (const texture of gpu.textures) {
    assert.deepEqual(texture.size, [800, 600]);
    assert.equal(texture.usage, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT);
  }
  system.ensureTargets(800, 601);
  assert.equal(gpu.pipelines.length, 1);
  assert.equal(gpu.groups.length, 2);
  assert.deepEqual(gpu.textures.map(t => t.destroyed), [1, 1, 0, 0]);
  assert.equal(system.accumTex, gpu.textures[2]);
  assert.equal(system.revealTex, gpu.textures[3]);
  assert.deepEqual(system.accumTex.size, [800, 601]);
  assert.deepEqual(system.revealTex.size, [800, 601]);
  assert.equal(system.compositeBindGroup, gpu.groups[1]);
  assert.deepEqual(system.compositeBindGroup.entries, [
    { binding: 0, resource: system.accumView }, { binding: 1, resource: system.revealView }
  ]);
  assert.equal(system.accumView.texture, system.accumTex);
  assert.equal(system.revealView.texture, system.revealTex);
  system.dispose();
  system.dispose();
  assert.deepEqual(gpu.textures.map(t => t.destroyed), [1, 1, 1, 1]);
  for (const key of ['accumTex', 'revealTex', 'accumView', 'revealView', 'compositePipeline', 'compositeBindGroup']) {
    assert.equal(system[key], null);
  }
});

test('OIT failed resize frees replacement textures and leaves the entire previous set usable', () => {
  const gpu = mockGpu();
  const system = new WebGpuOitSystem(gpu.device);
  system.ensureTargets(320, 200);
  gpu.device.createBindGroup = () => { throw new Error('bind failed'); };
  assert.throws(() => system.ensureTargets(640, 400), /bind failed/);
  assert.deepEqual(gpu.textures.map(t => t.destroyed), [0, 0, 1, 1]);
  assert.equal(system.width, 320);
  assert.equal(system.height, 200);
  assert.equal(system.accumTex, gpu.textures[0]);
  assert.equal(system.revealTex, gpu.textures[1]);
  assert.equal(system.compositeBindGroup, gpu.groups[0]);
  system.composite(gpu.encoder, {});
  system.dispose();
  assert.ok(gpu.textures.every(t => t.destroyed === 1));
});

test('OIT transparent pass clears to zero accumulation and full revealage with read-only opaque depth', () => {
  const gpu = mockGpu();
  const system = new WebGpuOitSystem(gpu.device);
  const depthView = { label: 'opaque-depth' };
  assert.throws(() => system.beginTransparentPass(gpu.encoder, depthView), /ensureTargets/);
  system.ensureTargets(400, 300);
  for (const reversed of [false, true]) {
    const pass = system.beginTransparentPass(gpu.encoder, depthView, reversed);
    assert.equal(pass, gpu.passes.at(-1));
    assert.equal(system.depthCompare, reversed ? 'greater-equal' : 'less-equal');
    assert.deepEqual(pass.desc.colorAttachments, [
      { view: system.accumView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
      { view: system.revealView, loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }
    ]);
    assert.deepEqual(pass.desc.depthStencilAttachment, { view: depthView, depthReadOnly: true });
    assert.deepEqual(pass.commands, [], 'caller owns the transparent draw pass');
    pass.end();
  }
  system.dispose();
});

test('OIT composite loads opaque HDR and draws one fullscreen triangle with source alpha applied once', () => {
  const gpu = mockGpu();
  const system = new WebGpuOitSystem(gpu.device);
  const hdr = { label: 'opaque-hdr' };
  system.ensureTargets(1920, 1080);
  system.composite(gpu.encoder, hdr);
  const [pipeline] = gpu.pipelines;
  assert.equal(pipeline.fragment.module.code, OIT_COMPOSITE_WGSL);
  assert.equal(pipeline.vertex.module, pipeline.fragment.module);
  assert.ok(OIT_COMPOSITE_WGSL.includes(`@vertex fn ${pipeline.vertex.entryPoint}(`));
  assert.ok(OIT_COMPOSITE_WGSL.includes(`@fragment fn ${pipeline.fragment.entryPoint}(`));
  assert.ok(OIT_COMPOSITE_WGSL.includes('textureLoad(accumTex, pixel, 0)'));
  assert.ok(OIT_COMPOSITE_WGSL.includes('textureLoad(revealTex, pixel, 0).r'));
  assert.ok(OIT_COMPOSITE_WGSL.includes('vec4f(accum.rgb / max(accum.a, 1e-4), 1.0 - reveal)'));
  assert.deepEqual(pipeline.fragment.targets, [{
    format: 'rgba16float', blend: {
      color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
      alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }
    }
  }]);
  assert.equal(gpu.passes.length, 1);
  assert.deepEqual(gpu.passes[0].desc.colorAttachments, [{ view: hdr, loadOp: 'load', storeOp: 'store' }]);
  assert.deepEqual(gpu.passes[0].commands, [
    ['pipeline', pipeline], ['group', 0, gpu.groups[0]], ['draw', 3], ['end']
  ]);
  system.dispose();
  assert.throws(() => system.composite(gpu.encoder, hdr), /ensureTargets/);
});
