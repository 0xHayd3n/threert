import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three-rattle';
import { WebGPURenderer as CoreRenderer } from 'three-rattle/core';
import { CascadedShadowSystem } from 'three-rattle/csm';
import { WebGpuOitSystem, OIT_BLEND_STATES } from 'three-rattle/oit';
import { WebGpuTaaSystem } from 'three-rattle/taa';
import { GpuDrivenScene } from 'three-rattle/gpu-driven';
import { ClusteredForwardSystem, makeProjectedDecal } from 'three-rattle/clustered-lighting';
import { WebGpuLightingCompute } from 'three-rattle/lighting';
import { HiZOcclusionSystem } from 'three-rattle/hiz';
import { webgpu } from './helpers/webgpu.mjs';

const pass = (passes,name) => {
  const match = passes.find(p => p.desc.label===name);
  assert.ok(match, `missing ${name}`);
  return match;
};
const resources = (p,i) => p.groups.find(g=>g.i===i).group.entries.map(e=>e.resource.buffer ?? e.resource);
const floats = buf => new Float32Array(buf.bytes.buffer);
function checkLimits(pipe) {
  const groups = pipe.layout.bindGroupLayouts;
  assert.equal(groups.length,4);
  for (const stage of [GPUShaderStage.VERTEX,GPUShaderStage.FRAGMENT]) {
    const entries = groups.flatMap(g=>g.entries).filter(e=>e.visibility & stage);
    const textures = entries.filter(e=>e.texture).length;
    assert.ok(textures<=16);
    if (stage===GPUShaderStage.FRAGMENT) assert.equal(textures,16);
    assert.ok(entries.filter(e=>e.sampler).length<=16);
    assert.ok(entries.filter(e=>e.buffer?.type?.includes('storage')).length<=8);
  }
}
function fixture() {
  const camera = new T.PerspectiveCamera(55,1.6,.1,150), scene = new T.Scene();
  camera.position.z = 6;
  const box = new T.Mesh(new T.BoxGeometry(),new T.MeshStandardMaterial());
  box.castShadow = box.receiveShadow = true;
  const sun = new T.DirectionalLight(0xffffff,2);
  sun.position.set(4,5,3);
  scene.add(box,new T.PointLight(),sun);
  return {camera,scene,box,sun};
}
function dispose(mock,...systems) {
  for (const s of systems) s.dispose();
  mock.renderer.dispose();
  for (const obj of [...mock.buffers,...mock.textures]) assert.ok(obj.destroyed,`leaked ${obj.label ?? obj.format ?? obj.size}`);
}

test('CSM replaces the sun atlas with four PCSS tiles and releases group 3 on detach',async t=>{
  const mock = await webgpu(t,{shadows:true,ssao:false,bloom:false});
  const {renderer:r,passes} = mock, {scene,camera} = fixture();
  r.render(scene,camera);
  const plain = pass(passes,'Opaque | HDR').pipes[0];
  assert.equal(plain.layout.bindGroupLayouts.length,3);
  assert.doesNotMatch(plain.fragment.module.code,/@group\(3\)/);
  const csm = CascadedShadowSystem.enable(r,{tileSize:128,pcss:true});
  passes.length = 0;
  assert.equal(r.render(scene,camera).shadowDraws,4);
  const atlas = pass(passes,'Shadow atlas'), opaque = pass(passes,'Opaque | HDR');
  assert.equal(atlas.desc.depthStencilAttachment.view,csm.atlasView);
  assert.deepEqual(atlas.viewports,[[0,0],[128,0],[0,128],[128,128]].map(([x,y])=>[x,y,128,128,0,1]));
  assert.equal(atlas.draws.length,4);
  assert.equal(resources(opaque,2)[10],csm.atlasView);
  const [uniform,sampler,...dummy] = resources(opaque,3);
  assert.equal(uniform,csm.uniformBuffer); assert.equal(sampler,csm.sampler);
  assert.equal(floats(uniform)[76],1);
  assert.deepEqual(dummy.map(b=>b.size),[160,32,112,16,4]);
  assert.ok(dummy.every(b=>!b.bytes.some(Boolean)));
  checkLimits(opaque.pipes[0]);
  assert.match(opaque.pipes[0].fragment.module.code,/lit = sampleCsmShadow\(i.world/);
  r.csm = null; passes.length = 0; r.render(scene,camera);
  assert.equal(pass(passes,'Opaque | HDR').pipes[0],plain);
  dispose(mock,csm);
});

test('cluster-local GGX and projected decals bind 512 lights + 128 OBBs with no additional textures',async t=>{
  const mock = await webgpu(t), {renderer:r,device,passes} = mock, {scene,camera} = fixture();
  const cluster = r.clusteredLighting = new ClusteredForwardSystem(device);
  assert.equal(cluster.setLights(Array.from({length:512},(_,x)=>({x,y:1,z:2,radius:6,r:1,g:.2,b:.3,spot:-1}))),512);
  assert.equal(cluster.setDecals(Array.from({length:128},(_,x)=>makeProjectedDecal({x,y:0,z:0,heat:1,kind:x%3}))),128);
  r.render(scene,camera);
  const opaque = pass(passes,'Opaque | HDR');
  assert.ok(passes.indexOf(pass(passes,'clustered-fwd-assign'))<passes.indexOf(opaque));
  checkLimits(opaque.pipes[0]);
  const [csm,sampler,...buffers] = resources(opaque,3);
  assert.equal(csm.size,320); assert.equal(floats(csm)[72],0); assert.equal(sampler.compare,'less-equal');
  assert.deepEqual(buffers,[cluster.uniformBuf,cluster.lightBuf,cluster.decalBuf,cluster.gridBuf,cluster.indexBuf]);
  const source = opaque.pipes[0].fragment.module.code;
  for (const term of ['clusterGrid[cid]','D.invMat*','rough+D.params.y','forwardLight(j,cell,i.world)','ggx(nl,nv,nh,rough)']) assert.ok(source.includes(term),term);
  // Empty dispatch must not shade last frame's grid.
  cluster.setLights([]); cluster.setDecals([]); passes.length = 0; r.render(scene,camera);
  assert.notEqual(resources(pass(passes,'Opaque | HDR'),3)[2],cluster.uniformBuf);
  dispose(mock,cluster);
});

test('OIT uses reverse-Z read-only depth, exact blend states and cached pipelines across resize',async t=>{
  const mock = await webgpu(t,{reversedDepthBuffer:true}), {renderer:r,passes} = mock, {scene,camera,box} = fixture();
  const oit = WebGpuOitSystem.enable(r);
  scene.add(new T.Mesh(box.geometry,new T.MeshStandardMaterial({transparent:true,opacity:.4})));
  r.render(scene,camera);
  const opaque = pass(passes,'Opaque | HDR'), alpha = pass(passes,'oit-transparent'), composite = pass(passes,'oit-composite');
  const pipe = alpha.pipes[0];
  assert.equal(pipe.fragment.entryPoint,'fsOit'); assert.deepEqual(pipe.fragment.targets,OIT_BLEND_STATES);
  assert.equal(pipe.depthStencil.depthCompare,'greater-equal'); assert.equal(pipe.depthStencil.depthWriteEnabled,false);
  assert.ok(alpha.desc.depthStencilAttachment.depthReadOnly);
  assert.equal(alpha.desc.depthStencilAttachment.view,opaque.desc.depthStencilAttachment.view);
  assert.equal(composite.desc.colorAttachments[0].view,opaque.desc.colorAttachments[0].view);
  assert.ok(passes.indexOf(alpha)<passes.indexOf(composite));
  const old = [oit.accumTex,oit.revealTex];
  passes.length = 0; r.setSize(481,301,false); r.render(scene,camera);
  assert.equal(pass(passes,'oit-transparent').pipes[0],pipe);
  assert.deepEqual(oit.accumTex.size,[481,301]); assert.ok(old.every(texture=>texture.destroyed));
  r.dispose(); assert.ok(!oit.accumTex.destroyed,'caller retains its OIT targets');
  dispose(mock,oit);
});

test('TAAU renders jittered velocity MRT with previous transforms, resolves after indirect and OIT, before full-size bloom and AgX',async t=>{
  const mock = await webgpu(t,{ssao:false,toneMapping:'agx'}), {renderer:r,device,passes} = mock, {scene,camera,box} = fixture();
  const taa = WebGpuTaaSystem.enable(r,{renderScale:.67}), lighting = r.lightingCompute = new WebGpuLightingCompute(device);
  const oit = WebGpuOitSystem.enable(r), projection = camera.projectionMatrix.clone();
  scene.add(new T.Mesh(box.geometry,new T.MeshStandardMaterial({transparent:true,opacity:.4})));
  r.setComposerOptions({indirectGiStrength:.25,ssrStrength:.5});
  r.render(scene,camera);
  const opaque = pass(passes,'Opaque | HDR'), resolve = pass(passes,'taa-resolve');
  const [color,velocity] = opaque.desc.colorAttachments;
  assert.deepEqual(color.view.texture.size,[214,134]); assert.equal(color.view.texture.sampleCount,1);
  assert.equal(velocity.view,taa.velocityView); assert.equal(velocity.view.texture.format,'rg16float');
  assert.equal(opaque.pipes[0].fragment.entryPoint,'fsMotion');
  assert.equal(resources(resolve,0)[1],color.view); assert.equal(resources(resolve,0)[3],velocity.view);
  assert.deepEqual(oit.accumTex.size,[214,134]);
  const [frame,motion] = resources(opaque,0);
  assert.notEqual(floats(frame)[9],floats(motion)[9]); assert.deepEqual(camera.projectionMatrix.elements,projection.elements);
  const order = ['rt-gtao-denoise','indirect-composite','oit-composite','taa-resolve','bright','composite'].map(n=>passes.indexOf(pass(passes,n)));
  assert.deepEqual(order,[...order].sort((a,b)=>a-b));
  const indirect = resources(pass(passes,'indirect-composite'),0);
  assert.equal(indirect[0],lighting.aoGiView); assert.equal(indirect[1],lighting.ssrView);
  assert.deepEqual([...floats(indirect[3]).slice(0,2)],[.25,.5]);
  const history = resources(resolve,0)[6];
  assert.deepEqual(history.texture.size,[320,200]);
  assert.equal(resources(pass(passes,'bright'),0)[0],history);
  assert.deepEqual(pass(passes,'bright').desc.colorAttachments[0].view.texture.size,[160,100]);
  const final = resources(pass(passes,'composite'),0);
  assert.equal(final[0],history); assert.equal(floats(final[3])[3],2);
  box.position.x = 1; camera.position.x = .5; passes.length = 0; r.applyIndirectGi = false; r.computeBloom = true;
  r.render(scene,camera);
  assert.ok(!passes.some(p=>p.desc.label==='indirect-composite'));
  const object = pass(passes,'Opaque | HDR').groups.find(g=>g.i===1), at = object.offsets[0]/4;
  const data = floats(object.group.entries[0].resource.buffer);
  assert.equal(data[at+12],1); assert.equal(data[at+132+12],0);
  assert.notEqual(floats(motion)[12],floats(motion)[28]);
  const second = resources(pass(passes,'taa-resolve'),0)[6];
  assert.notEqual(second,history); assert.ok(resources(pass(passes,'rt-bloom-bright'),0).includes(second));
  assert.equal(resources(pass(passes,'composite'),0)[0],second);
  r.taa = r.oit = null; passes.length = 0; r.render(scene,camera);
  assert.equal(pass(passes,'Opaque | HDR').desc.colorAttachments[0].view.texture.sampleCount,4);
  dispose(mock,taa,oit,lighting);
});

test('core resident bridge shares both passes and Hi-Z on one encoder without CPU re-upload or misaligned archetype slices',async t=>{
  const mock = await webgpu(t,{ssao:false,bloom:false,reversedDepthBuffer:true},CoreRenderer);
  const {renderer:r,device,passes,submits} = mock, {camera} = fixture(), scene = new T.Scene();
  const gpu = new GpuDrivenScene(device,{capacity:10,maxArchetypes:4}), hiz = new HiZOcclusionSystem(device);
  const box = new T.BoxGeometry(), mat = new T.MeshStandardMaterial();
  gpu.registerArchetype(3,{indexCount:36,maxInstances:3});gpu.registerArchetype(1,{indexCount:36,maxInstances:7});
  gpu.setInstance(0,new T.Matrix4(),[0,0,0,1],undefined,3);
  gpu.setInstance(1,new T.Matrix4(),[0,0,0,1],undefined,1);
  const template = new T.InstancedMesh(box,mat,1);
  scene.add(template);
  const detach = r.attachGpuDrivenScene(gpu,new Map([[3,{geometry:box,material:mat}],[1,template]]),{hiz});
  assert.equal(r.render(scene,camera).drawCalls,2); assert.equal(gpu.lastUploadedBytes,224); assert.ok(hiz.valid);
  passes.length = 0; assert.equal(r.render(scene,camera).indirectDraws,4);
  assert.equal(gpu.lastUploadedBytes,0); assert.ok(passes.every(p=>p.encoder===submits[1]));
  const order = ['gpu-driven-pass1','Opaque | HDR','hiz-build','gpu-driven-pass2','Opaque | Hi-Z retry'].map(n=>passes.indexOf(pass(passes,n)));
  assert.deepEqual(order,[...order].sort((a,b)=>a-b));
  const second = pass(passes,'Opaque | Hi-Z retry');
  assert.equal(second.desc.colorAttachments[0].loadOp,'load'); assert.equal(second.desc.depthStencilAttachment.depthLoadOp,'load');
  for (const [p,handle] of [[pass(passes,'Opaque | HDR'),gpu.getPass1Draw(3)],[second,gpu.getPass2Draw(3)]]) {
    assert.deepEqual(p.draws,[[handle.indirectBuffer,60],[handle.indirectBuffer,20]]);
    const offsets = p.groups.filter(g=>g.i===1).map(({group,offsets})=>{
      const entries = group.entries;
      assert.equal(entries[1].resource.buffer,gpu.getInstanceBuffer()); assert.equal(entries[8].resource.buffer,handle.indicesBuffer);
      const data = floats(entries[0].resource.buffer), slot = offsets[0]/4;
      assert.equal(data[slot+51],5);
      return data[slot+50]-1;
    });
    assert.deepEqual(offsets,[0,3]);
  }
  detach(); detach(); passes.length = 0; assert.equal(r.render(scene,camera).indirectDraws,0);
  assert.ok(!gpu.getInstanceBuffer().destroyed); assert.ok(!passes.some(p=>p.desc.label==='gpu-driven-pass1'));
  dispose(mock,gpu,hiz);
});
