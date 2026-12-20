import test from 'node:test';
import assert from 'node:assert/strict';
import { BufferGeometry, Group, Matrix4, Mesh, MeshBasicMaterial, Object3D, OrthographicCamera,
  PerspectiveCamera, Raycaster, Vector3 } from '../src/scene.mjs';
import { previewGeometry } from '../src/fallback_geometry.mjs';
import { OrbitControls } from '../src/controls.mjs';
import { MOUSE, TOUCH } from '../src/three_constants.mjs';
import { EventDispatcher } from '../src/three_core_utils.mjs';
import { ArrayCamera } from '../src/three_helpers.mjs';
import { AudioContext, AudioListener, Audio, PositionalAudio, AudioAnalyser } from '../src/three_audio.mjs';
import { Controls, MapControls, PointerLockControls, TransformControls, DragControls } from '../src/three_controls_ext.mjs';
import { WebXRManager } from '../src/three_xr.mjs';

function close(actual,expected,eps = 1e-5) {
  assert.ok(Math.abs(actual-expected) <= eps,`${actual} != ${expected} ± ${eps}`);
}
function near(actual,expected) {
  const values = actual.toArray?.() ?? actual;
  assert.equal(values.length,expected.length);
  values.forEach((v,i) => close(v,expected[i]));
}
function override(t,key,value) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis,key);
  Object.defineProperty(globalThis,key,{configurable:true,value});
  t.after(() => { if (descriptor) Object.defineProperty(globalThis,key,descriptor); else delete globalThis[key]; });
}
function events(target,...types) {
  const log = [];
  for (const type of types) target.addEventListener(type,e => {
    assert.equal(e.target,target); log.push(e.value === undefined ? type : `${type}:${e.value}`);
  });
  return log;
}
function emit(target,type,data = {}) { target.dispatchEvent(Object.assign(new Event(type,{cancelable:true}),data)); }

class Param {
  calls = [];
  constructor(value = 0) { this.value = value; }
  linearRampToValueAtTime(v,t) { this.value = v; this.calls.push(['ramp',v,t]); }
  setTargetAtTime(v,t,c) { this.value = v; this.calls.push(['target',v,t,c]); }
}
class AudioNodeMock {
  outputs = new Set();
  connect(node) { assert.ok(node instanceof AudioNodeMock); this.outputs.add(node); return node; }
  disconnect(node) { assert.ok(this.outputs.delete(node),'disconnect only a connected edge'); }
}
class BufferSource extends AudioNodeMock {
  playbackRate = new Param(1); detune = new Param(); onended = null;
  start(...args) { assert.equal(this.started,undefined); this.started = args; }
  stop(when) { this.stopped = when ?? 0; }
  finish() { this.onended?.(); }
}
function spatial(node,legacy,...names) {
  if (legacy) return Object.assign(node,{
    setPosition(...xyz) { this.position = xyz; }, setOrientation(...xyz) { this.orientation = xyz; }
  });
  for (const name of ['position',...names]) for (const k of 'XYZ') node[name+k] = new Param();
  return node;
}
const xyz = (node,name) => [...'XYZ'].map(k => node[name+k].value);
class ContextMock {
  currentTime = 10; destination = new AudioNodeMock();
  constructor(legacy = false) { this.legacy = legacy; this.listener = spatial({},legacy,'forward','up'); }
  createGain() { return Object.assign(new AudioNodeMock(),{gain:new Param(1)}); }
  createBufferSource() { return new BufferSource(); }
  createMediaElementSource(element) { return Object.assign(new AudioNodeMock(),{element}); }
  createMediaStreamSource(stream) { return Object.assign(new AudioNodeMock(),{stream}); }
  createPanner() {
    return spatial(Object.assign(new AudioNodeMock(),{refDistance:1,rolloffFactor:1,distanceModel:'inverse',maxDistance:10000}),this.legacy,'orientation');
  }
  createAnalyser() {
    return new class extends AudioNodeMock {
      get frequencyBinCount() { return this.fftSize/2; }
      getByteFrequencyData(out) { for (let i=0;i<out.length;i++) out[i] = i*2; }
    }();
  }
}
function audioRig(t,legacy = false) {
  const context = new ContextMock(legacy);
  AudioContext.setContext(context); t.after(() => AudioContext.setContext(undefined));
  assert.equal(AudioContext.getContext(),context);
  const listener = new AudioListener();
  return {context,listener};
}

test('AudioContext constructs the native context lazily and accepts replacements',t => {
  let created = 0;
  class Native extends ContextMock { constructor() { super(); created++; } }
  override(t,'AudioContext',undefined); override(t,'webkitAudioContext',Native);
  AudioContext.setContext(undefined); t.after(() => AudioContext.setContext(undefined));
  assert.equal(created,0);
  const webkit = AudioContext.getContext();
  assert.equal(AudioContext.getContext(),webkit); assert.equal(created,1);
  const mock = new ContextMock(); AudioContext.setContext(mock);
  assert.equal(AudioContext.getContext(),mock);
});

test('AudioListener routes master effects and ramps the normalized world pose, including roll',t => {
  const {context,listener} = audioRig(t), dest = context.destination, gain = listener.getInput();
  assert.ok(listener instanceof Object3D); assert.equal(listener.type,'AudioListener'); assert.ok(gain.outputs.has(dest));
  assert.equal(listener.getMasterVolume(),1); listener.setMasterVolume(.35);
  assert.equal(listener.getMasterVolume(),.35); assert.deepEqual(gain.gain.calls,[['target',.35,10,.01]]);
  const a = new AudioNodeMock(), b = new AudioNodeMock();
  listener.setFilter(a).setFilter(b);
  assert.equal(listener.getFilter(),b); assert.equal(a.outputs.size,0);
  assert.ok(gain.outputs.has(b) && b.outputs.has(dest) && !gain.outputs.has(dest));
  listener.removeFilter().removeFilter(); assert.equal(listener.getFilter(),null); assert.ok(gain.outputs.has(dest));
  const parent = new Group(); parent.position.set(3,2,1); parent.rotation.y = Math.PI/2;
  parent.scale.setScalar(2); listener.position.z = 2; listener.rotation.z = Math.PI/2; parent.add(listener);
  parent.updateMatrixWorld();
  near(xyz(context.listener,'position'),[7,2,1]); near(xyz(context.listener,'forward'),[-1,0,0]); near(xyz(context.listener,'up'),[0,0,1]);
  assert.deepEqual(context.listener.positionX.calls[0],['ramp',7,10]);
  parent.updateMatrixWorld(); close(context.listener.upZ.calls[1][2],10+listener.timeDelta);
});

test('Audio buffer transport: scheduled start, live rate, pause/resume, loop, stop and natural completion',t => {
  const {context,listener} = audioRig(t), sound = new Audio(listener);
  assert.equal(sound.type,'Audio'); assert.equal(sound.sourceType,'empty'); assert.equal(sound.source,null);
  assert.equal(sound.getOutput(),sound.gain); assert.ok(sound.gain.outputs.has(listener.getInput()));
  sound.offset = .25; sound.duration = 4;
  sound.setBuffer({duration:8}).setLoop(true).setLoopStart(.1).setLoopEnd(3).setVolume(.6).setPlaybackRate(2).setDetune(-50).play(1);
  const first = sound.source;
  assert.ok(sound.isPlaying && sound.getLoop()); assert.equal(first.buffer,sound.buffer);
  assert.deepEqual(first.started,[11,.25,4]); assert.equal(first.loop,true); assert.equal(first.loopStart,.1); assert.equal(first.loopEnd,3);
  assert.equal(first.detune.value,-50); assert.equal(sound.getVolume(),.6); assert.equal(first.playbackRate.value,2);
  sound.play(); assert.equal(sound.source,first);
  context.currentTime = 12; sound.setPlaybackRate(1).setDetune(42);
  assert.equal(sound.getPlaybackRate(),1); assert.equal(sound.getDetune(),42);
  assert.deepEqual(first.detune.calls.at(-1),['target',42,12,.01]);
  context.currentTime = 15; sound.pause();
  assert.equal(sound.isPlaying,false); assert.equal(first.onended,null); assert.equal(first.stopped,0);
  sound.play(); assert.notEqual(sound.source,first); assert.deepEqual(sound.source.started,[15,1.25,4]);
  sound.setLoop(false); assert.equal(sound.source.loop,false);
  sound.stop(.5); assert.equal(sound.source.stopped,15.5); assert.equal(sound.isPlaying,false);
  sound.play(3).pause().play(); assert.deepEqual(sound.source.started,[15,.25,4]);
  sound.source.finish(); assert.equal(sound.isPlaying,false);
  sound.autoplay = true; sound.setBuffer({duration:1}); assert.ok(sound.isPlaying); sound.stop();
});

test('Audio filter chain rewiring, media sources, node playback guards and FFT analyser bins',t => {
  const {listener} = audioRig(t), sound = new Audio(listener), node = new AudioNodeMock();
  const a = new AudioNodeMock(), b = new AudioNodeMock(), filters = [a,b];
  sound.setFilters(filters).setNodeSource(node); filters.pop();
  assert.equal(sound.sourceType,'audioNode'); assert.equal(sound.hasPlaybackControl,false);
  assert.deepEqual(sound.getFilters(),[a,b]); assert.equal(sound.getFilter(),a);
  assert.ok(node.outputs.has(a) && a.outputs.has(b) && b.outputs.has(sound.gain));
  sound.play(); sound.pause(); sound.stop(); sound.setPlaybackRate(2); sound.setLoop(true);
  assert.equal(sound.isPlaying,false); assert.equal(sound.getPlaybackRate(),1); assert.equal(sound.getLoop(),false);
  sound.setFilter(b); assert.equal(a.outputs.size,0); assert.ok(node.outputs.has(b));
  sound.setFilter(null).disconnect().disconnect().connect();
  assert.ok(node.outputs.has(sound.gain)); assert.equal(b.outputs.size,0);
  const element = {}, stream = {};
  sound.setMediaElementSource(element); assert.equal(sound.source.element,element); assert.equal(sound.sourceType,'mediaNode');
  assert.equal(node.outputs.size,0);
  sound.setMediaStreamSource(stream); assert.equal(sound.source.stream,stream); assert.equal(sound.sourceType,'mediaStreamNode');
  sound.setBuffer({duration:2}).play(); assert.ok(sound.hasPlaybackControl && sound.isPlaying);
  const analyser = new AudioAnalyser(sound,32);
  assert.ok(sound.gain.outputs.has(analyser.analyser)); assert.equal(analyser.analyser.fftSize,32);
  assert.ok(analyser.data instanceof Uint8Array); assert.equal(analyser.getFrequencyData(),analyser.data);
  assert.deepEqual([...analyser.data],Array.from({length:16},(_,i) => i*2)); assert.equal(analyser.getAverageFrequency(),15);
  assert.equal(new AudioAnalyser(sound).data.length,1024);
});

for (const legacy of [false,true]) test(`PositionalAudio HRTF routing, cone and world orientation (${legacy ? 'legacy' : 'AudioParam'})`,t => {
  const {listener,context} = audioRig(t,legacy), sound = new PositionalAudio(listener);
  sound.setRefDistance(4).setRolloffFactor(2).setDistanceModel('linear').setMaxDistance(50).setDirectionalCone(30,60,.25);
  const p = sound.getOutput(); assert.equal(p,sound.panner); assert.equal(p.panningModel,'HRTF');
  assert.deepEqual([sound.getRefDistance(),sound.getRolloffFactor(),sound.getDistanceModel(),sound.getMaxDistance()],[4,2,'linear',50]);
  assert.deepEqual([p.coneInnerAngle,p.coneOuterAngle,p.coneOuterGain],[30,60,.25]);
  sound.setBuffer({duration:4}).play(); assert.ok(sound.source.outputs.has(p) && p.outputs.has(sound.gain));
  sound.disconnect(); assert.ok(!p.outputs.has(sound.gain)); sound.connect();
  const root = new Group().add(listener,sound); root.rotation.y = Math.PI/2; root.position.set(1,2,3); sound.position.z = 4;
  root.updateMatrixWorld();
  near(legacy ? p.position : xyz(p,'position'),[5,2,3]); near(legacy ? p.orientation : xyz(p,'orientation'),[1,0,0]);
  if (legacy) { near(context.listener.position,[1,2,3]); near(context.listener.orientation,[-1,0,0,0,1,0]); }
  else close(p.positionZ.calls[0][2],context.currentTime+listener.timeDelta);
});

class ElementMock extends EventTarget {
  style = {touchAction:'auto',cursor:'default'}; ownerDocument = new EventTarget(); captures = new Set();
  constructor() {
    super();
    this.ownerDocument.exitPointerLock = () => { this.ownerDocument.pointerLockElement = null; emit(this.ownerDocument,'pointerlockchange'); };
  }
  requestPointerLock(options) {
    this.options = options; this.ownerDocument.pointerLockElement = this; emit(this.ownerDocument,'pointerlockchange');
  }
  getBoundingClientRect() { return {left:10,top:20,width:200,height:200}; }
  setPointerCapture(id) { this.captures.add(id); }
  hasPointerCapture(id) { return this.captures.has(id); }
  releasePointerCapture(id) { this.captures.delete(id); }
  send(type,x,y,button = 0,fields = {}) {
    emit(this,'pointer'+type,{clientX:110+x*100,clientY:120-y*100,pointerId:1,pointerType:'mouse',button,
      buttons:type === 'up' ? 0 : [1,4,2][button],...fields});
  }
}
function perspective() {
  const camera = new PerspectiveCamera(90,1,.1,100); camera.position.z = 5; camera.updateMatrixWorld(); return camera;
}

test('Controls has a headless lifecycle and Three event semantics',() => {
  const target = new Object3D(), c = new Controls(target);
  assert.ok(c instanceof EventDispatcher); assert.equal(c.object,target); assert.equal(c.domElement,null);
  assert.equal(c.enabled,true); assert.equal(c.state,-1); assert.equal(c.mouseButtons.LEFT,null);
  const log = events(c,'change'); c.connect(new ElementMock()); c.update(.016); c.dispatchEvent({type:'change'});
  c.disconnect(); c.connect(); c.dispose(); assert.deepEqual(log,['change']);
});

test('MapControls swaps orbit buttons, pans on the ground and retains damping after pointerup',() => {
  const camera = perspective(), element = new ElementMock(); camera.position.y = 3; camera.lookAt(0,0,0);
  const c = new MapControls(camera,element);
  assert.ok(c instanceof OrbitControls); assert.equal(c.screenSpacePanning,false);
  assert.equal(c.mouseButtons.LEFT,MOUSE.PAN); assert.equal(c.mouseButtons.RIGHT,MOUSE.ROTATE); assert.equal(c.touches.ONE,TOUCH.PAN);
  const log = events(c,'start','change','end'); c.saveState();
  element.send('down',0,0); element.send('move',.4,.2); element.send('up',.4,.2);
  assert.deepEqual(log,['start','change','end']); assert.ok(c.target.x<0 && c.target.z>0); close(c.target.y,0);
  near(camera.position.clone().sub(c.target),[0,3,5]); const target = c.target.clone();
  element.send('down',0,0,2); element.send('move',.4,0,2); element.send('up',.4,0,2);
  near(c.target,target.toArray()); assert.ok(camera.position.x<target.x); close(camera.position.distanceTo(target),Math.sqrt(34));
  c.reset(); near(camera.position,[0,3,5]); near(c.target,[0,0,0]);
  c.enableDamping = true; c.dampingFactor = .5;
  element.send('down',0,0); element.send('move',.3,0); element.send('up',.3,0);
  const first = c.target.x; assert.ok(first<0); c.update(); close(c.target.x,first*1.5);
  c.dispose(); assert.equal(element.style.touchAction,'auto'); assert.equal(element.captures.size,0);
  const count = log.length; element.send('down',0,0); assert.equal(log.length,count);
});

test('MapControls combines pinch and orbit as a single captured gesture and restores the element on disconnect',() => {
  const camera = perspective(), element = new ElementMock(), c = new MapControls(camera,element);
  const log = events(c,'start','end');
  const first = {pointerType:'touch',pointerId:1}, second = {pointerType:'touch',pointerId:2};
  element.send('down',-.1,0,0,first); element.send('down',.1,0,0,second);
  element.send('move',.3,.2,0,second);
  assert.ok(camera.position.length()<5 && camera.position.x<0); near(c.target,[0,0,0]);
  element.send('up',.3,.2,0,second); assert.deepEqual(log,['start']);
  element.send('move',-.2,0,0,first); assert.ok(c.target.length()>0);
  element.send('cancel',-.2,0,0,first); assert.deepEqual(log,['start','end']);
  c.disconnect(); assert.equal(element.style.touchAction,'auto');
});

test('PointerLockControls tracks actual lock state, YXZ yaw, pitch bounds and level movement',() => {
  const camera = perspective(), element = new ElementMock(), doc = element.ownerDocument;
  const c = new PointerLockControls(camera,element), log = events(c,'lock','change','unlock');
  near(c.getDirection(new Vector3()),[0,0,-1]); emit(doc,'mousemove',{movementX:20}); assert.deepEqual(log,[]);
  c.lock(true); assert.ok(c.isLocked); assert.equal(element.options.unadjustedMovement,true);
  c.minPolarAngle = Math.PI/3; c.maxPolarAngle = Math.PI*2/3; c.pointerSpeed = 2;
  emit(doc,'mousemove',{movementX:-Math.PI/.008,movementY:-500});
  near(c.getDirection(new Vector3()),[-Math.sqrt(3)/2,.5,0]);
  c.moveForward(2); c.moveRight(1); near(camera.position,[-2,0,4]);
  emit(doc,'mousemove',{movementY:500}); near(c.getDirection(new Vector3()),[-Math.sqrt(3)/2,-.5,0]);
  c.enabled = false; c.moveRight(3); emit(doc,'mousemove',{movementX:10}); near(camera.position,[-2,0,4]);
  c.unlock(); assert.equal(c.isLocked,false); c.dispose(); element.requestPointerLock();
  assert.deepEqual(log,['lock','change','change','unlock']);
});

function manipulate(c,axis,from,to) {
  c.axis = axis; c.pointerDown({x:from[0],y:from[1],button:0}); assert.ok(c.dragging);
  c.pointerMove({x:to[0],y:to[1],button:-1}); c.pointerUp({button:0}); assert.equal(c.dragging,false);
}
for (const space of ['world','local']) {
  test(`TransformControls ${space} translation constrains the drag plane, snaps and emits lifecycle events`,() => {
    const target = new Group(), c = new TransformControls(perspective()).attach(target).setSpace(space);
    target.rotation.z = Math.PI/2;
    c.setTranslationSnap(.5);
    const log = events(c,'change','objectChange','dragging-changed','mouseDown','mouseUp');
    manipulate(c,'X',[0,0],[.32,.44]);
    near(target.position,space === 'local' ? [0,2,0] : [1.5,0,0]);
    assert.deepEqual(log,['dragging-changed:true','mouseDown','change','objectChange','mouseUp','dragging-changed:false','change']);
    target.position.setScalar(0); c.setTranslationSnap(null);
    manipulate(c,'XY',[0,0],[.32,.44]); near(target.position,[1.6,2.2,0]); c.dispose();
  });
  test(`TransformControls ${space} rotation uses a signed angle around the selected axis`,() => {
    const target = new Group(), c = new TransformControls(perspective()).attach(target).setMode('rotate').setSpace(space);
    target.rotation.x = Math.PI/3; c.setRotationSnap(Math.PI/2);
    // A sixty-degree arc in the chosen ring's plane, projected to the camera.
    const s = Math.sqrt(3)/2, z = space === 'local' ? s*s : 0, y = space === 'local' ? s/2 : s;
    manipulate(c,'Z',[.2,0],[.5/(5-z),y/(5-z)]);
    near(new Vector3().fromArray(target.matrixWorld.elements,0),space === 'local' ? [0,.5,s] : [0,1,0]);
    target.rotation.set(0,0,0); c.setRotationSnap(null);
    manipulate(c,'E',[.2,0],[0,-.2]); close(target.rotation.z,-Math.PI/2); c.dispose();
  });
  test(`TransformControls ${space} scaling stretches the correct basis and applies scale snapping`,() => {
    const target = new Group(), c = new TransformControls(perspective()).attach(target).setMode('scale').setSpace(space);
    target.rotation.z = Math.PI/2; c.setScaleSnap(.5);
    manipulate(c,'X',[.2,.2],[.34,.54]);
    near(target.scale,space === 'local' ? [2.5,1,1] : [1,1.5,1]);
    target.scale.setScalar(1); c.setScaleSnap(null);
    manipulate(c,'XYZ',[.2,0],[.24,0]); near(target.scale,[1.2,1.2,1.2]); c.dispose();
  });
}

test('TransformControls helper scales with distance, picks real geometry, handles parents and disposes assets',() => {
  const camera = perspective(), element = new ElementMock(), c = new TransformControls(camera,element);
  const root = new Group(), target = new Group(), helper = c.getHelper();
  assert.ok(helper instanceof Object3D); assert.equal(helper.visible,false);
  root.rotation.z = Math.PI/2; root.scale.setScalar(2); root.add(target); c.attach(target);
  const scale = helper.scale.x; camera.position.z = 10; helper.updateMatrixWorld(); close(helper.scale.x,scale*2);
  c.setSize(.5); close(helper.scale.x,scale);
  camera.position.z = 5; c.setSize(1);
  const handles = helper.children.filter(n => n.geometry);
  assert.ok(handles.some(n => n.isLine && n.material.isLineBasicMaterial));
  assert.ok(handles.some(n => n.isMesh && n.material.isMeshBasicMaterial));
  assert.ok(handles.every(n => n.geometry instanceof BufferGeometry && n.geometry.attributes.position.count > 0));
  element.send('move',.2,0); assert.equal(c.axis,'X');
  element.send('down',.2,0); element.send('move',.4,.2); element.send('up',.4,.2);
  near(target.position,[0,-.5,0]); near(helper.position,[1,0,0]);
  c.showX = false; helper.updateMatrixWorld(); assert.ok(!handles.some(h => h.visible && h.name.includes('X')));
  c.detach(); assert.equal(helper.visible,false); c.dispose();
  assert.ok(handles.every(n => n.geometry.isDisposed && n.material.isDisposed)); assert.equal(element.style.touchAction,'auto');
});

test('DragControls raycasts, preserves grab offset, respects scaled parents, group mode and event cleanup',() => {
  const camera = new OrthographicCamera(-5,5,5,-5); camera.position.z = 5;
  const element = new ElementMock(), child = new Mesh(previewGeometry(new BufferGeometry(),0,1,1,1),new MeshBasicMaterial());
  const root = new Group().add(child); root.scale.setScalar(2);
  const c = new DragControls([],camera,element); c.setObjects([root]);
  assert.equal(c.getObjects()[0],root); assert.ok(c.raycaster instanceof Raycaster); assert.equal(c.recursive,true);
  const log = events(c,'hoveron','hoveroff','dragstart','drag','dragend'), picked = [];
  c.addEventListener('dragstart',e => picked.push(e.object));
  element.send('move',.1,0); element.send('down',.1,0); element.send('move',.5,.2); element.send('up',.5,.2);
  element.send('move',-.9,0);
  assert.deepEqual(log,['hoveron','dragstart','drag','dragend','hoveroff']); near(child.position,[1,.5,0]);
  c.transformGroup = true; c.deactivate(); element.send('down',.4,.2); assert.equal(picked.length,1);
  c.activate(); element.send('down',.4,.2); element.send('move',.6,.6); element.send('cancel',.6,.6);
  assert.equal(picked[0],child); assert.equal(picked[1],root); near(root.position,[1,2,0]); near(child.position,[1,.5,0]);
  c.dispose(); assert.equal(element.captures.size,0); assert.equal(element.style.cursor,'default');
});

class Scheduler extends EventTarget {
  pending = new Map(); nextID = 0;
  requestAnimationFrame(callback) { const id = this.nextID++; this.pending.set(id,callback); return id; }
  cancelAnimationFrame(id) { assert.ok(this.pending.delete(id)); }
  tick(time,frame) {
    assert.equal(this.pending.size,1);
    const [[id,fn]] = this.pending; this.pending.delete(id); fn(time,frame);
  }
}
class SessionMock extends Scheduler {
  listeners = new Map(); reference = {}; inputSources = []; updates = [];
  renderState = {depthNear:.1,depthFar:100};
  addEventListener(type,fn) { this.listeners.set(type,fn); super.addEventListener(type,fn); }
  removeEventListener(type,fn) { assert.equal(this.listeners.get(type),fn); this.listeners.delete(type); super.removeEventListener(type,fn); }
  async requestReferenceSpace(type) { this.referenceType = type; return this.reference; }
  updateRenderState(config) { this.updates.push(config); Object.assign(this.renderState,config); }
  end() { emit(this,'end'); }
}
const transform = (x,y,z) => ({matrix:new Matrix4().makeTranslation(x,y,z).elements});
function view(i) {
  const cam = new PerspectiveCamera(90,1,.1,100);
  cam.depthClip = 'negative-one-to-one'; cam.updateProjectionMatrix();
  const projectionMatrix = cam.projectionMatrix.elements;
  projectionMatrix[8] = i ? -.08 : .08;
  return {eye:i ? 'right' : 'left',transform:transform(i ? .032 : -.032,1.6,-1),projectionMatrix,
    viewport:{x:i*512,y:4,width:512,height:504}};
}
class FrameMock {
  viewer = {transform:transform(0,1.6,-1),views:[view(0),view(1)]};
  getViewerPose(space) { this.space = space; return this.viewer; }
  getPose(space,reference) { this.inputReference = reference; return space.pose; }
  getJointPose(space,reference) { return this.getPose(space,reference); }
}
function inputSource() {
  const joint = (jointName,x) => [jointName,{jointName,pose:{transform:transform(x,1.2,0),radius:.008}}];
  return {handedness:'left',targetRaySpace:{pose:{transform:transform(1,2,3)}},gripSpace:{pose:{transform:transform(2,3,4)}},
    hand:new Map([joint('thumb-tip',.1),joint('index-finger-tip',.15)])};
}
function browserClock(t) {
  const clock = new Scheduler();
  for (const name of ['requestAnimationFrame','cancelAnimationFrame']) override(t,name,clock[name].bind(clock));
  return clock;
}

test('WebXRManager transfers RAF to the XRSession, synchronizes both eyes and fits a stereo culling frustum',async t => {
  const clock = browserClock(t), session = new SessionMock(), frame = new FrameMock();
  const gl = {FRAMEBUFFER:1,FRAMEBUFFER_BINDING:2,current:null,
    getContextAttributes:() => ({antialias:false,depth:true}),async makeXRCompatible() { this.compatible = true; },
    bindFramebuffer(target,value) { this.current = value; }, getParameter() { return this.current; }};
  override(t,'XRWebGLLayer',class {
    fixedFoveation = 0; framebuffer = {};
    constructor(current,ctx,options) { assert.equal(current,session); assert.equal(ctx,gl); this.options = options; }
    getViewport(view) { return view.viewport; }
  });
  const xr = new WebXRManager({backend:'webgl2',getContext:() => gl});
  assert.ok(xr instanceof EventDispatcher); assert.equal(xr.enabled,false); assert.equal(xr.isPresenting,false); assert.equal(xr.cameraAutoUpdate,true);
  const camera = perspective(), rig = new Group().add(camera); rig.position.x = 10;
  const combined = xr.getCamera(); assert.ok(combined instanceof ArrayCamera);
  assert.ok(combined.cameras.every(c => c instanceof PerspectiveCamera));
  const log = events(xr,'sessionstart','sessionend');
  xr.setFramebufferScaleFactor(.8); xr.setFoveation(.4); xr.setReferenceSpaceType('local');
  assert.equal(xr.getReferenceSpaceType(),'local'); assert.equal(xr.getFramebufferScaleFactor(),.8);
  xr.setAnimationLoop((time,current) => {
    log.push(time);
    if (!current) return;
    assert.equal(current,frame); assert.equal(xr.getFrame(),frame); assert.equal(gl.current,xr.getBaseLayer().framebuffer);
    xr.updateCamera(camera);
  });
  clock.tick(1); await xr.setSession(session);
  assert.equal(clock.pending.size,0); assert.equal(xr.getSession(),session); assert.ok(xr.isPresenting);
  assert.equal(session.listeners.size,8); assert.equal(session.referenceType,'local'); assert.equal(xr.getReferenceSpace(),session.reference);
  assert.equal(gl.compatible,true); assert.equal(xr.getBaseLayer().options.framebufferScaleFactor,.8);
  assert.equal(xr.getFoveation(),.4); assert.equal(xr.getBaseLayer().fixedFoveation,.4);
  const custom = {}; xr.setReferenceSpace(custom); session.tick(2,frame); assert.equal(frame.space,custom);
  assert.equal(gl.current,null); assert.equal(xr.getFrame(),null); assert.equal(xr.getCamera(),combined);
  near(camera.position,[0,1.6,-1]); near(new Vector3().setFromMatrixPosition(camera.matrixWorld),[10,1.6,-1]);
  near(combined.position,[10,1.6,-1]); near(camera.projectionMatrix,combined.projectionMatrix.toArray());
  const [left,right] = combined.cameras;
  near(left.viewport,[0,4,512,504]); near(right.viewport,[512,4,512,504]);
  near(left.position,[9.968,1.6,-1]); near(right.position,[10.032,1.6,-1]);
  for (const [i,eye] of combined.cameras.entries()) {
    near(eye.projectionMatrix,frame.viewer.views[i].projectionMatrix);
    near(eye.matrixWorld.clone().multiply(eye.matrixWorldInverse),new Matrix4().toArray());
    for (const x of [-1,1]) for (const z of [-1,1]) {
      const ndc = new Vector3(x,1,z).applyMatrix4(eye.projectionMatrixInverse).applyMatrix4(eye.matrixWorld)
        .applyMatrix4(combined.matrixWorldInverse).applyMatrix4(combined.projectionMatrix);
      assert.ok(Math.abs(ndc.x)<=1.0001 && Math.abs(ndc.y)<=1.0001 && Math.abs(ndc.z)<=1.0001);
    }
  }
  assert.ok(combined.projectionMatrix.elements[0]<left.projectionMatrix.elements[0]);
  xr.setReferenceSpace(null); frame.viewer.views.pop(); frame.viewer.transform = frame.viewer.views[0].transform;
  session.tick(3,frame); assert.equal(frame.space,session.reference); assert.equal(combined.cameras.length,1);
  near(combined.projectionMatrix,left.projectionMatrix.toArray()); near(camera.position,[-.032,1.6,-1]);
  session.end(); assert.equal(session.listeners.size,0); assert.equal(session.pending.size,0); assert.equal(xr.isPresenting,false);
  assert.equal(xr.getSession(),null); assert.equal(xr.getReferenceSpace(),null); assert.equal(xr.getBaseLayer(),null);
  clock.tick(4); xr.dispose(); assert.equal(clock.pending.size,0);
  assert.deepEqual(log,[1,'sessionstart',2,3,'sessionend',4]);
});

test('WebXRManager keeps controller indices stable and forwards poses, hand joints, select and squeeze events',async () => {
  const xr = new WebXRManager(), session = new SessionMock(), frame = new FrameMock();
  const source = inputSource(), other = inputSource(); session.inputSources.push(source,other);
  const ray = xr.getController(0), grip = xr.getControllerGrip(0), hand = xr.getHand(0);
  assert.ok([ray,grip,hand].every(g => g instanceof Group && !g.visible));
  const log = events(ray,'connected','disconnected','selectstart','selectend','select','squeezestart','squeezeend','squeeze');
  const selections = []; grip.addEventListener('select',e => selections.push(e.data));
  await xr.setSession(session); assert.equal(session.referenceType,'local-floor'); xr.updateInputSources(frame);
  assert.equal(frame.inputReference,session.reference); assert.ok(ray.visible && grip.visible && hand.visible);
  near(ray.position,[1,2,3]); near(grip.position,[2,3,4]); near(new Vector3().setFromMatrixPosition(grip.matrixWorld),[2,3,4]);
  const thumb = hand.joints['thumb-tip']; near(thumb.position,[.1,1.2,0]); close(thumb.jointRadius,.008);
  const pinches = events(hand,'pinchstart','pinchend');
  source.hand.get('thumb-tip').pose.transform = transform(.14,1.2,0); xr.updateInputSources(frame);
  source.hand.get('thumb-tip').pose.transform = transform(.1,1.2,0); xr.updateInputSources(frame);
  assert.deepEqual(pinches,['pinchstart','pinchend']);
  const actions = ['selectstart','selectend','select','squeezestart','squeezeend','squeeze'];
  for (const type of actions) emit(session,type,{inputSource:source,frame});
  assert.deepEqual(selections,[source]); assert.deepEqual(log,['connected',...actions]);
  emit(session,'inputsourceschange',{added:[],removed:[source]}); assert.equal(ray.visible,false); assert.equal(thumb.visible,false);
  assert.equal(xr.getController(1).visible,true);
  const replacement = inputSource(); replacement.gripSpace.pose = null;
  emit(session,'inputsourceschange',{added:[replacement],removed:[]}); xr.updateInputSources(frame);
  assert.equal(xr.getController(0),ray); assert.equal(xr.getControllerGrip(0),grip); assert.equal(xr.getHand(0),hand);
  assert.ok(ray.visible && !grip.visible); xr.dispose();
  assert.equal(ray.visible,false); assert.equal(session.listeners.size,0);
  assert.deepEqual(log.slice(-3),['disconnected','connected','disconnected']);
});

test('WebGPU projection hook supplies subimages and viewports, and manual camera updates honor cameraAutoUpdate',async () => {
  const session = new SessionMock(), frame = new FrameMock(), layer = {fixedFoveation:0};
  const binding = {getViewSubImage(current,view) {
    assert.equal(current,layer); return {colorTexture:{},viewport:{x:view.eye === 'left' ? 0 : 256,y:0,width:256,height:256}};
  }};
  const xr = new WebXRManager({backend:'webgpu',async createXRProjectionLayer(current,options) {
    assert.equal(current,session); assert.equal(options.scaleFactor,1); return {binding,layer};
  }});
  await xr.setSession(session); assert.deepEqual(session.renderState.layers,[layer]); assert.equal(xr.getBinding(),binding);
  const camera = perspective(); xr.cameraAutoUpdate = false; xr.updateCamera(camera);
  xr.setAnimationLoop(() => {}); session.tick(10,frame); near(camera.position,[0,0,5]);
  const eye = xr.getCamera().cameras[1]; near(eye.viewport,[256,0,256,256]); assert.ok(eye.xrSubImage.colorTexture);
  xr.updateCamera(camera); near(camera.position,[0,1.6,-1]); xr.setAnimationLoop(null); assert.equal(session.pending.size,0);
  await xr.setSession(null); assert.equal(eye.xrSubImage,null); assert.equal(xr.getBinding(),null); xr.dispose();
});

test('Native XRGPUBinding tracks frames before the app loop and destroys only owned projection layers',async t => {
  const device = {}, session = new SessionMock(), frame = new FrameMock();
  let destroyed = 0;
  override(t,'XRGPUBinding',class {
    constructor(current,gpuDevice) { assert.equal(current,session); assert.equal(gpuDevice,device); }
    getPreferredColorFormat() { return 'rgba8unorm'; }
    createProjectionLayer(options) {
      assert.equal(options.colorFormat,'rgba8unorm'); assert.equal(options.scaleFactor,.75);
      return {destroy() { destroyed++; }};
    }
    getViewSubImage(layer,view) { return {viewport:view.viewport}; }
  });
  const xr = new WebXRManager({backend:'webgpu',device}); xr.setFramebufferScaleFactor(.75);
  await xr.setSession(session); session.tick(1,frame);
  near(xr.getCamera().cameras[0].position,[-.032,1.6,-1]);
  session.end(); xr.dispose(); assert.equal(destroyed,1); assert.equal(session.pending.size,0);
  const external = new SessionMock(); external.renderState.layers = [{destroy() { destroyed++; }}];
  const manager = new WebXRManager(); await manager.setSession(external); manager.dispose(); assert.equal(destroyed,1);
});

test('XR reference-space failure and end during setup cannot leave listeners or revive a terminated session',async () => {
  const xr = new WebXRManager(), session = new SessionMock(), log = events(xr,'sessionstart','sessionend');
  session.requestReferenceSpace = async () => { throw new Error('space unavailable'); };
  await assert.rejects(xr.setSession(session),/space unavailable/);
  assert.equal(xr.getSession(),null); assert.equal(session.listeners.size,0);
  let resolve; session.requestReferenceSpace = () => new Promise(done => { resolve = done; });
  const pending = xr.setSession(session); await Promise.resolve(); session.end(); resolve({}); await pending;
  assert.equal(xr.getSession(),null); assert.equal(xr.isPresenting,false); assert.deepEqual(log,[]); xr.dispose();
});
