import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AnimationClip, Bone, Group, Mesh, MeshBasicMaterial, Object3D, Quaternion, Skeleton, SkinnedMesh, Vector3,
  InterpolateDiscrete, InterpolateLinear, InterpolateSmooth, ZeroCurvatureEnding, ZeroSlopeEnding, WrapAroundEnding,
  LoopOnce, LoopRepeat, LoopPingPong, NormalAnimationBlendMode, AdditiveAnimationBlendMode
} from '../src/scene.mjs';
import { EventDispatcher } from '../src/three_core_utils.mjs';
import {
  Interpolant, DiscreteInterpolant, LinearInterpolant, CubicInterpolant, QuaternionLinearInterpolant,
  KeyframeTrack, BooleanKeyframeTrack, ColorKeyframeTrack, NumberKeyframeTrack, QuaternionKeyframeTrack,
  StringKeyframeTrack, VectorKeyframeTrack, AnimationUtils, PropertyBinding, PropertyMixer,
  AnimationObjectGroup, AnimationAction, AnimationMixer, attachAnimationClipHelpers
} from '../src/three_animation.mjs';

attachAnimationClipHelpers(AnimationClip);
const identity = [0,0,0,1], half = Math.SQRT1_2;
const x90 = [half,0,0,half], y90 = [0,half,0,half], z180 = [0,0,1,0];
const components = q => [q.x,q.y,q.z,q.w];
const move = (name = 'move', to = 10, duration = 1) => new AnimationClip(name,-1,[
  new VectorKeyframeTrack('.position',[0,duration],[0,0,0,to,0,0])
]);
function pose(name, position, rotation, duration = 1) {
  return new AnimationClip(name,duration,[new VectorKeyframeTrack('.position',[0],position),
    new QuaternionKeyframeTrack('.quaternion',[0],rotation)]);
}
function near(actual, expected, tolerance = 1e-6) {
  assert.ok(Math.abs(actual-expected) <= tolerance,`${actual} should be within ${tolerance} of ${expected}`);
}
function close(actual, expected) {
  assert.equal(actual.length,expected.length);
  expected.forEach((v,i) => near(actual[i],v));
}

test('Interpolant reuses buffers, caches intervals, handles backward seeks and calls boundary hooks', () => {
  class Probe extends LinearInterpolant {
    changes = [];
    intervalChanged_(i,a,b) { this.changes.push([i,a,b]); }
    beforeStart_(i) { this.before = i; return super.beforeStart_(i); }
    afterEnd_(i) { this.after = i; return super.afterEnd_(i); }
  }
  const times = [0,1,2,3,4,5], values = times.flatMap(t => [t,2*t]), buffer = new Float32Array(2);
  const p = new Probe(times,values,2,buffer);
  assert.equal(p.evaluate(-2),buffer);
  assert.equal(p.before,0);
  close(p.evaluate(.5),[.5,1]);
  close(p.evaluate(.75),[.75,1.5]);
  close(p.evaluate(4.5),[4.5,9]);
  close(p.evaluate(1.5),[1.5,3]);
  assert.deepEqual(p.changes,[[1,0,1],[5,4,5],[2,1,2]]);
  close(p.evaluate(5),[5,10]);
  assert.equal(p.after,5);
  assert.equal(p._cachedIndex,6);
  close(p.evaluate(0),[0,0]);
  assert.throws(() => new Interpolant([0,1],[1,2],1).evaluate(.5),/abstract/);
});

test('Discrete and linear interpolants select the last key at a duplicate timestamp', () => {
  const step = new DiscreteInterpolant([0,1,1,2],['a','b','c','d'],1);
  assert.deepEqual([-.1,.99,1,1.9,2,3,.2].map(t => step.evaluate(t)[0]),['a','a','c','c','d','d','a']);
  const linear = new LinearInterpolant([0,1,1,2],[0,2,10,20],1);
  assert.deepEqual([.5,1,1.5].map(t => linear.evaluate(t)[0]),[1,10,15]);
  const single = new LinearInterpolant([2],new Float64Array([3,4]),2);
  assert.ok(single.resultBuffer instanceof Float64Array);
  for (const t of [-1,2,5]) close(single.evaluate(t),[3,4]);
});

test('CubicInterpolant obeys all endpoint modes and nonuniform interior tangents', () => {
  // For 0 -> 2 -> 1 -> 0 the interior tangents are 1/2 and -1.
  for (const [mode,first,last] of [[ZeroCurvatureEnding,1.1875,.5],[ZeroSlopeEnding,.9375,.4375],[WrapAroundEnding,1,.3125]]) {
    const p = new CubicInterpolant([0,1,2,3],[0,2,1,0],1);
    p.settings = {endingStart:mode,endingEnd:mode};
    near(p.evaluate(.5)[0],first);
    near(p.evaluate(2.5)[0],last);
    near(p.evaluate(1.5)[0],1.6875);
    near(p.evaluate(1)[0],2);
  }
  const line = new CubicInterpolant([0,1,4,8],[0,2,2,4,8,10,16,18],2);
  for (const t of [1.2,6,0,4,.75]) close(line.evaluate(t),[2*t,2*t+2]);
});

test('QuaternionLinearInterpolant evaluates a unit shortest arc, antipodes and packed rotations', () => {
  const p = new QuaternionLinearInterpolant([0,1],[...identity,...z180],4);
  close(p.evaluate(.25),[0,0,Math.sin(Math.PI/8),Math.cos(Math.PI/8)]);
  near(Math.hypot(...p.evaluate(.71)),1);
  const negated = new QuaternionLinearInterpolant([0,1],[...identity,...y90.map(x => -x)],4);
  close(negated.evaluate(.5),[0,Math.sin(Math.PI/8),0,Math.cos(Math.PI/8)]);
  const pair = new QuaternionLinearInterpolant([0,1],[...identity,...identity,0,0,0,-1,...z180],8);
  close(pair.evaluate(.5),[...identity,0,0,half,half]);
});

for (const [Type,type,a,b] of [
  [BooleanKeyframeTrack,'bool',[false],[true]], [StringKeyframeTrack,'string',['one'],['two']],
  [ColorKeyframeTrack,'color',[1,0,0],[0,1,1]], [NumberKeyframeTrack,'number',[1],[4]],
  [VectorKeyframeTrack,'vector',[0,1,2],[3,4,5]], [QuaternionKeyframeTrack,'quaternion',identity,y90]
]) {
  test(`${Type.name}: defaults, editing, independent clone, validation and JSON`, () => {
    const track = new Type('.value',[0,1,2,3,4],[...a,...a,...a,...b,...b]);
    const discrete = type === 'bool' || type === 'string';
    assert.ok(track instanceof KeyframeTrack);
    assert.equal(track.ValueTypeName,type);
    assert.equal(track.getValueSize(),a.length);
    assert.equal(track.getInterpolation(),discrete ? InterpolateDiscrete : InterpolateLinear);
    assert.ok(track.times instanceof Float32Array);
    assert.equal(track.values.constructor,discrete ? Array : Float32Array);
    assert.equal(track.validate(),true);
    const cloned = track.clone().optimize().shift(1).scale(2);
    assert.notEqual(cloned.times,track.times);
    assert.notEqual(cloned.values,track.values);
    close(cloned.times,[2,6,8,10]);
    close(track.times,[0,1,2,3,4]);
    cloned.trim(6,8);
    close(cloned.times,[6,8]);
    const json = KeyframeTrack.toJSON(cloned);
    assert.equal(json.type,type);
    assert.equal(json.name,'.value');
    assert.equal(json.interpolation,undefined);
    assert.deepEqual(json.times,[6,8]);
    assert.deepEqual(json.values,Array.from(cloned.values));
    cloned.trim(20,21);
    close(cloned.times,[8]);
    cloned.trim(-3,-2);
    assert.equal(cloned.times.length,1);
    if (discrete) {
      assert.ok(track.setInterpolation(InterpolateLinear).createInterpolant() instanceof DiscreteInterpolant);
      assert.deepEqual(track.sample(2.9),a);
    } else if (type === 'quaternion') {
      assert.ok(track.setInterpolation(InterpolateSmooth).createInterpolant() instanceof QuaternionLinearInterpolant);
    } else {
      assert.ok(track.setInterpolation(InterpolateSmooth).createInterpolant() instanceof CubicInterpolant);
      assert.equal(track.optimize().times.length,5);
      assert.equal(KeyframeTrack.toJSON(track.clone()).interpolation,InterpolateSmooth);
      assert.ok(track.setInterpolation(InterpolateDiscrete).createInterpolant() instanceof DiscreteInterpolant);
    }
  });
}

test('KeyframeTrack rejects missing keys and catches invalid times, strides and NaN values', () => {
  assert.throws(() => new KeyframeTrack(undefined,[0],[0]),/name/);
  assert.throws(() => new KeyframeTrack('empty',[],[]),/no keyframes/);
  for (const [times,values] of [[[1,0],[1,2]], [[0,NaN],[1,2]], [[0,1],[0,NaN]], [[0,1],[1,2,3]]]) {
    assert.equal(new KeyframeTrack('bad',times,values).validate(),false);
  }
  const track = new NumberKeyframeTrack('n',[0,0,1,1,2],[0,4,3,5,8]);
  close(track.optimize().values,[0,5,8]);
  close(track.trim(1.2,1.3).times,[1]);
});

test('AnimationUtils converts, orders and flattens typed, vector and sparse JSON keys', () => {
  const v = new Float32Array([3,4,1,2,5,6]);
  assert.equal(AnimationUtils.convertArray(v,Float32Array),v);
  assert.notEqual(AnimationUtils.convertArray(v,Float32Array,true),v);
  assert.deepEqual(AnimationUtils.convertArray(v,Array),[3,4,1,2,5,6]);
  assert.equal(AnimationUtils.convertArray(null,Array),null);
  assert.ok(AnimationUtils.isTypedArray(v));
  assert.ok(!AnimationUtils.isTypedArray(new DataView(v.buffer)));
  const order = AnimationUtils.getKeyframeOrder([2,1,2]);
  assert.deepEqual(order,[1,0,2]);
  assert.deepEqual(AnimationUtils.sortedArray(v,2,order),new Float32Array([1,2,3,4,5,6]));
  const times = [], values = [];
  AnimationUtils.flattenJSON([{time:0},{time:1,v:new Vector3(1,2,3)},{time:2,v:[4,5,6]}],times,values,'v');
  assert.deepEqual(times,[1,2]);
  assert.deepEqual(values,[1,2,3,4,5,6]);
});

test('AnimationClip helpers preserve loader identity, UUIDs, blend modes and typed JSON round trips', () => {
  assert.equal(attachAnimationClipHelpers(AnimationClip),AnimationClip);
  const clip = AnimationClip.parse({name:'walk',fps:10,uuid:'walk-id',blendMode:AdditiveAnimationBlendMode,tracks:[
    {type:'vector3',name:'.position',times:[0,10],values:[0,0,0,2,4,6],interpolation:InterpolateSmooth},
    {type:'boolean',name:'.visible',keys:[{time:0,value:true},{time:15,value:false}]},
    {type:'scalar',name:'.intensity',times:[0,5,10],values:[3,3,3]}
  ]});
  assert.equal(clip.uuid,'walk-id');
  assert.equal(clip.duration,1.5);
  assert.equal(clip.blendMode,AdditiveAnimationBlendMode);
  assert.equal(clip.tracks[0].getInterpolation(),InterpolateSmooth);
  assert.equal(clip.validate(),true);
  assert.equal(AnimationClip.findByName([clip],'walk'),clip);
  assert.equal(AnimationClip.findByName({geometry:{animations:[clip]}},'walk'),clip);
  assert.equal(AnimationClip.findByName({},'missing'),null);
  const json = JSON.parse(JSON.stringify(clip));
  assert.deepEqual(AnimationClip.toJSON(AnimationClip.parse(json)),json);
  const clone = clip.clone();
  assert.notEqual(clone.uuid,clip.uuid);
  assert.equal(clone.blendMode,clip.blendMode);
  clone.duration = 1;
  assert.equal(clone.trim().optimize().resetDuration().duration,1);
  close(clone.tracks[2].times,[0,1]);
  assert.equal(clip.tracks[1].times.length,2);
  assert.equal(clip.sample(.5),clip);
  assert.throws(() => AnimationClip.parse({tracks:[{type:'unknown'}]}),/unsupported/);
});

test('AnimationClip legacy hierarchy and looping/nonlooping morph sequences produce bindable tracks', () => {
  const clip = AnimationClip.parseAnimation({hierarchy:[{keys:[
    {time:0,pos:[1,2,3],rot:new Quaternion()},{time:2,pos:[4,5,6],scl:[2,2,2]}
  ]}]},[{name:'arm'}]);
  assert.equal(clip.duration,2);
  assert.deepEqual(clip.tracks.map(t => t.name),['.bones[arm].position','.bones[arm].quaternion','.bones[arm].scale']);
  close(clip.tracks[1].values,identity);
  assert.equal(AnimationClip.parseAnimation({hierarchy:[]}),null);
  const morph = AnimationClip.parseAnimation({hierarchy:[{keys:[{time:0,morphTargets:['a']},{time:1,morphTargets:['b']}]}]});
  close(morph.tracks[1].values,[0,1]);
  const targets = ['walk01','walk02','walk03','run1','run2','rest'].map(name => ({name}));
  const clips = AnimationClip.CreateClipsFromMorphTargetSequences(targets,2);
  assert.deepEqual(clips.map(c => c.name),['walk','run']);
  assert.equal(clips[0].duration,1.5);
  assert.equal(clips[0].tracks[0].name,'.morphTargetInfluences[walk01]');
  close(clips[0].tracks[0].values,[1,0,0,1]);
  assert.equal(AnimationClip.CreateFromMorphTargetSequence('walk',targets.slice(0,3),2,true).duration,1);
});

test('subclip selects a half-open frame range and retimes all tracks relative to one start', () => {
  const source = new AnimationClip('all',-1,[new NumberKeyframeTrack('.x',[0,1,2,3,4],[0,1,2,3,4]),
    new StringKeyframeTrack('.name',[0,2,3],['a','b','c']),new BooleanKeyframeTrack('.visible',[0],[true])]);
  const cut = AnimationUtils.subclip(source,'part',30,120);
  assert.equal(cut.name,'part');
  assert.equal(cut.duration,2);
  assert.equal(cut.tracks.length,2);
  close(cut.tracks[0].times,[0,1,2]);
  close(cut.tracks[1].times,[1,2]);
  assert.deepEqual(cut.tracks[1].values,['b','c']);
  assert.equal(source.tracks[0].times.length,5);
  assert.equal(AnimationUtils.subclip(source,'empty',200,300).duration,0);
});

test('makeClipAdditive interpolates references, subtracts vectors and premultiplies by the inverse rotation', () => {
  const ref = new AnimationClip('ref',-1,[new VectorKeyframeTrack('.position',[0,2],[0,0,0,4,6,8]),
    new QuaternionKeyframeTrack('.quaternion',[0,2],[...identity,1,0,0,0])]);
  const target = pose('pose',[3,5,8],y90);
  target.tracks.push(new BooleanKeyframeTrack('.visible',[0],[true]));
  assert.equal(AnimationUtils.makeClipAdditive(target,30,ref),target);
  assert.equal(target.blendMode,AdditiveAnimationBlendMode);
  close(target.tracks[0].values,[1,2,4]);
  close(target.tracks[1].values,[-.5,.5,-.5,.5]);
  assert.deepEqual(target.tracks[2].values,[true]);
  close(ref.tracks[0].values,[0,0,0,4,6,8]);
  const scalar = new AnimationClip('scalar',-1,[new NumberKeyframeTrack('.intensity',[0,1],[4,7])]);
  AnimationUtils.makeClipAdditive(scalar,90,scalar,0);
  close(scalar.tracks[0].values,[-3,0]);
});

test('PropertyBinding parses dotted names, directories, accessors and Unicode; invalid paths throw', () => {
  assert.deepEqual(PropertyBinding.parseTrackName('rig:group/部.1.materials[2].color[r]'),{
    nodeName:'部.1',objectName:'materials',objectIndex:'2',propertyName:'color',propertyIndex:'r'
  });
  assert.deepEqual(PropertyBinding.parseTrackName('.bones[arm.L].quaternion'),{
    nodeName:undefined,objectName:'bones',objectIndex:'arm.L',propertyName:'quaternion',propertyIndex:undefined
  });
  assert.equal(PropertyBinding.parseTrackName('Mesh.009.material.opacity').nodeName,'Mesh.009');
  assert.equal(PropertyBinding.sanitizeNodeName('A b.c:[d]/e'),'A_bcde');
  for (const invalid of ['bad','node.','.a[','node.x[]']) assert.throws(() => PropertyBinding.parseTrackName(invalid),/Cannot parse/);
});

test('PropertyBinding supports lazy rebind, nested properties, material arrays, map, versioning and typed arrays', () => {
  const root = new Group(), mesh = new Mesh();
  mesh.name = 'box'; mesh.uuid = 'box-id'; root.add(new Group().add(mesh));
  assert.equal(PropertyBinding.findNode(root,'box-id'),mesh);
  assert.equal(PropertyBinding.findNode(root,'unknown'),null);
  mesh.material.needsUpdate = false;
  const opacity = new PropertyBinding(root,'box.material.opacity');
  opacity.setValue([0,.4],1);
  assert.equal(mesh.material.opacity,.4);
  assert.equal(mesh.material.needsUpdate,true);
  const result = [1]; opacity.getValue(result,1);
  assert.deepEqual(result,[1,.4]);
  opacity.unbind();
  mesh.material = new MeshBasicMaterial();
  opacity.setValue([.7]);
  assert.equal(mesh.material.opacity,.7);
  new PropertyBinding(mesh,'.material.color').setValue([.2,.4,.7]);
  close(mesh.material.color.toArray(),[.2,.4,.7]);
  mesh.material.map = {offset:new Vector3()};
  new PropertyBinding(mesh,'.map.offset').setValue([1,2,3]);
  close(mesh.material.map.offset.toArray(),[1,2,3]);
  mesh.material = [mesh.material,new MeshBasicMaterial()];
  new PropertyBinding(mesh,'.materials[1].opacity').setValue([.8]);
  assert.equal(mesh.material[1].opacity,.8);
  mesh.userData.nested = {weights:new Float32Array([1,2])};
  new PropertyBinding(mesh,'.userData.nested.weights').setValue([4,5]);
  close(mesh.userData.nested.weights,[4,5]);
  new PropertyBinding(mesh,'.visible').setValue([false]);
  assert.equal(mesh.visible,false);
  mesh.matrixWorldNeedsUpdate = false;
  new PropertyBinding(mesh,'.scale[x]').setValue([4]);
  assert.equal(mesh.scale.x,4);
  assert.equal(mesh.matrixWorldNeedsUpdate,true);
  const missing = new PropertyBinding(root,'absent.position');
  missing.setValue([9,9,9]);
  missing.getValue(result,0);
  assert.deepEqual(result,[1,.4]);
});

test('PropertyBinding finds skeleton-only bones by name, index and UUID and preserves rotation callbacks', () => {
  const root = new SkinnedMesh(), arm = new Bone();
  arm.name = 'arm.L'; arm.uuid = 'arm-id'; root.bind(new Skeleton([arm]));
  assert.equal(PropertyBinding.findNode(root,'arm.L'),arm);
  assert.equal(PropertyBinding.findNode(root,'arm-id'),arm);
  new PropertyBinding(root,'.bones[arm.L].quaternion').setValue(x90);
  near(arm.rotation.x,Math.PI/2);
  const values = [];
  new PropertyBinding(root,'arm.L.quaternion').getValue(values);
  close(values,x90);
  new PropertyBinding(root,'.bones[0].position').setValue([3,4,5]);
  close(arm.position.toArray(),[3,4,5]);
  new PropertyBinding(root,'.bones[arm.L].rotation').setValue([0,0,0]);
  close(components(arm.quaternion),identity);
});

test('PropertyBinding resolves both named and numbered morph influences', () => {
  const mesh = new Mesh(); mesh.morphTargetDictionary = {smile:1}; mesh.morphTargetInfluences = [0,0];
  const named = PropertyBinding.create(mesh,'.morphTargetInfluences[smile]');
  named.setValue([.75]);
  new PropertyBinding(mesh,'.morphTargetInfluences[0]').setValue([.25]);
  assert.deepEqual(mesh.morphTargetInfluences,[.25,.75]);
  const out = []; named.getValue(out);
  assert.deepEqual(out,[.75]);
});

test('PropertyMixer weights original state, skips unchanged frames, accumulates offsets and restores', () => {
  const target = {value:4};
  const binding = new PropertyBinding(target,'.value');
  const mixer = new PropertyMixer(binding,'number',1);
  mixer.saveOriginalState();
  mixer.buffer[0] = 8; mixer.accumulate(0,.25);
  mixer.buffer[0] = 2; mixer.accumulateAdditive(.5);
  mixer.buffer[0] = 4; mixer.accumulateAdditive(.5);
  assert.equal(mixer.cumulativeWeight,.25);
  assert.equal(mixer.cumulativeWeightAdditive,1);
  mixer.apply(0);
  assert.equal(target.value,8);
  assert.equal(mixer.cumulativeWeight,0);
  assert.equal(mixer.cumulativeWeightAdditive,0);
  target.value = 99;
  mixer.buffer[0] = 8; mixer.accumulate(1,1); mixer.apply(1);
  assert.equal(target.value,99);
  mixer.restoreOriginalState();
  assert.equal(target.value,4);
});

test('PropertyMixer chooses discrete values instead of interpolating booleans and strings', () => {
  for (const [type,a,b] of [['bool',true,false],['string','a','b']]) {
    const target = {value:a};
    const mixer = new PropertyMixer(new PropertyBinding(target,'.value'),type,1);
    mixer.saveOriginalState();
    mixer.buffer[0] = a; mixer.accumulate(0,.25);
    mixer.buffer[0] = b; mixer.accumulate(0,.75); mixer.apply(0);
    assert.equal(target.value,b);
    mixer.buffer[0] = b; mixer.accumulate(1,.25); mixer.apply(1);
    assert.equal(target.value,a);
  }
});

test('AnimationMixer resolves name and optional root, controls time and restores the pose on stop', () => {
  const root = new Mesh(), clip = move(), mixer = new AnimationMixer(root);
  root.animations = [clip]; root.position.x = 3;
  assert.ok(mixer instanceof EventDispatcher);
  assert.equal(mixer.clipAction('unknown'),null);
  const action = mixer.clipAction('move');
  assert.ok(action instanceof AnimationAction);
  assert.equal(action.getClip(),clip);
  assert.equal(action.getRoot(),root);
  assert.equal(action.getMixer(),mixer);
  assert.equal(action.blendMode,NormalAnimationBlendMode);
  assert.equal(mixer.getRoot(),root);
  assert.equal(mixer.existingAction('move'),action);
  assert.equal(mixer.clipAction(clip),action);
  assert.equal(mixer.clipAction(clip.uuid),action);
  assert.ok(!action.isScheduled());
  assert.equal(action.play().play(),action);
  assert.ok(action.isRunning());
  assert.equal(mixer.update(.25),mixer);
  near(root.position.x,2.5);
  mixer.timeScale = .5;
  mixer.update(.5);
  near(root.position.x,5);
  mixer.timeScale = 1;
  mixer.setTime(.8);
  near(root.position.x,8);
  action.enabled = false; mixer.update(.1);
  near(root.position.x,3);
  assert.equal(action.getEffectiveWeight(),0);
  action.stop();
  assert.equal(action.time,0);
  assert.equal(action.enabled,true);
  assert.ok(!action.isRunning());
});

test('Single-key poses hold without dividing by zero and mix boolean, string and color tracks', () => {
  const mesh = new Mesh(); mesh.label = 'before';
  const mixer = new AnimationMixer(mesh);
  const clip = new AnimationClip('still',-1,[new BooleanKeyframeTrack('.visible',[0],[false]),
    new StringKeyframeTrack('.label',[0],['after']),new ColorKeyframeTrack('.material.color',[0],[1,.5,0])]);
  const action = mixer.clipAction(clip).play();
  mixer.update(1).update(2);
  assert.equal(action.time,0);
  assert.ok(action.isRunning());
  assert.equal(mesh.visible,false);
  assert.equal(mesh.label,'after');
  close(mesh.material.color.toArray(),[1,.5,0]);
  action.stop();
  assert.equal(mesh.label,'before');
  assert.equal(mesh.visible,true);
  close(mesh.material.color.toArray(),[1,1,1]);
});

test('LoopOnce dispatches finished once, clamps the last pose, and reverse playback can release it', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root), events = [];
  const action = mixer.clipAction(move()).setLoop(LoopOnce,1).play();
  mixer.addEventListener('finished',e => { assert.equal(e.target,mixer); assert.equal(e.action,action); events.push(e.direction); });
  action.clampWhenFinished = true;
  mixer.update(1.5).update(1);
  assert.deepEqual(events,[1]);
  near(root.position.x,10);
  assert.ok(action.paused && action.enabled && action.isScheduled() && !action.isRunning());
  action.reset().setEffectiveTimeScale(-1);
  action.time = 1; action.clampWhenFinished = false;
  mixer.update(.6);
  near(root.position.x,4);
  mixer.update(.5);
  assert.deepEqual(events,[1,-1]);
  assert.equal(action.enabled,false);
  near(root.position.x,0);
});

test('LoopRepeat dispatches signed multi-loop deltas and stops at the repetition limit', () => {
  const root = new Object3D(), mixer = new AnimationMixer(root), events = [];
  const action = mixer.clipAction(move()).setLoop(LoopRepeat,4).play();
  action.clampWhenFinished = true;
  mixer.addEventListener('loop',e => { assert.equal(e.action,action); events.push(e.loopDelta); });
  mixer.addEventListener('finished',e => events.push(`finished:${e.direction}`));
  mixer.update(2.25); near(root.position.x,2.5);
  mixer.update(-.5); near(root.position.x,7.5);
  mixer.update(.5); near(root.position.x,10);
  assert.deepEqual(events,[2,-1,'finished:1']);
});

test('LoopPingPong alternates direction, holds the current pose at zero delta and supports seeking', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root);
  const action = mixer.clipAction(move()).setLoop(LoopPingPong,Infinity).play();
  for (const [dt,x] of [[.75,7.5],[.25,10],[.3,7],[0,7],[.6,1],[.3,2],[-.6,4]]) {
    mixer.update(dt); near(root.position.x,x);
  }
  mixer.setTime(.25); near(root.position.x,2.5);
  action.reset().setLoop(LoopPingPong,2); action.clampWhenFinished = true;
  mixer.update(2.1).update(0); near(root.position.x,0);
  assert.equal(action.paused,true);
});

test('Two simultaneous actions mix vectors and rotations at 50/50 and normalize overweight contributions', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root);
  const a = mixer.clipAction(pose('a',[2,0,4],identity)).setEffectiveWeight(.5).play();
  const b = mixer.clipAction(pose('b',[6,10,8],z180)).setEffectiveWeight(.5).play();
  assert.equal(mixer.stats.bindings.inUse,2);
  mixer.update(.1);
  close(root.position.toArray(),[4,5,6]);
  close(components(root.quaternion),[0,0,half,half]);
  a.setEffectiveWeight(3); b.setEffectiveWeight(1); mixer.update(.1);
  close(root.position.toArray(),[3,2.5,5]);
  close(components(root.quaternion),[0,0,Math.sin(Math.PI/8),Math.cos(Math.PI/8)]);
  mixer.stopAllAction();
  close(root.position.toArray(),[0,0,0]);
  close(components(root.quaternion),identity);
  assert.equal(mixer.stats.actions.inUse,0);
});

test('AdditiveAnimationBlendMode layers weighted vector and quaternion offsets after the base pose', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root);
  const offset = pose('offset',[2,4,-2],z180);
  const layer = mixer.clipAction(offset,root,AdditiveAnimationBlendMode).setEffectiveWeight(.5).play();
  mixer.clipAction(pose('base',[3,2,1],x90)).play();
  mixer.update(.2);
  close(root.position.toArray(),[4,4,0]);
  close(components(root.quaternion),[.5,-.5,.5,.5]);
  layer.stop(); mixer.update(.2);
  close(root.position.toArray(),[3,2,1]);
  close(components(root.quaternion),x90);
});

for (const warp of [false,true]) {
  test(`crossFadeTo blends progressively with warp=${warp} and releases control interpolants`, () => {
    const root = new Mesh(), mixer = new AnimationMixer(root);
    const a = mixer.clipAction(pose('a',[2,0,0],identity,2)).play();
    const b = mixer.clipAction(pose('b',[10,0,0],identity,4)).play();
    assert.equal(a.crossFadeTo(b,1,warp),b);
    assert.equal(mixer.stats.controlInterpolants.inUse,warp ? 4 : 2);
    mixer.update(0); near(root.position.x,2);
    mixer.update(.25); near(root.position.x,4);
    mixer.update(.25); near(root.position.x,6);
    near(a.getEffectiveWeight(),.5); near(b.getEffectiveWeight(),.5);
    near(a.getEffectiveTimeScale(),warp ? .75 : 1); near(b.getEffectiveTimeScale(),warp ? 1.5 : 1);
    mixer.update(.5); near(root.position.x,10);
    mixer.update(.1);
    assert.equal(a.enabled,false);
    assert.equal(mixer.stats.controlInterpolants.inUse,0);
    b.fadeOut(1).stopFading().warp(1,2,1).stopWarping();
    assert.equal(mixer.stats.controlInterpolants.inUse,0);
  });
}

test('startAt, pause, syncWith, duration, halt and reset control action clocks independently', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root);
  const action = mixer.clipAction(move()).setDuration(2).startAt(1).play();
  assert.equal(action.isRunning(),false);
  mixer.update(.5); near(action.time,0);
  mixer.update(.75); near(action.time,.125);
  assert.ok(action.isRunning());
  const other = mixer.clipAction(move('second')).syncWith(action);
  near(other.time,.125); near(other.timeScale,.5);
  action.halt(1); mixer.update(.5);
  near(action.getEffectiveTimeScale(),.25);
  mixer.update(.6);
  assert.ok(action.paused);
  near(action.getEffectiveTimeScale(),0);
  action.reset().setEffectiveTimeScale(2).setEffectiveWeight(.5).fadeIn(1);
  mixer.update(.25);
  near(action.getEffectiveWeight(),.125);
  near(action.time,.5);
  action.setEffectiveWeight(1); action.paused = true; mixer.update(.25);
  near(action.time,.5); near(root.position.x,5);
});

test('AnimationObjectGroup and Composite share a pose across meshes, remove, re-add, and uncache', () => {
  const a = new Mesh(), b = new Mesh(), c = new Mesh(), d = new Mesh();
  const group = new AnimationObjectGroup(a,b,c);
  assert.ok(group.isAnimationObjectGroup && group.uuid);
  const composite = PropertyBinding.create(group,'.visible');
  assert.ok(composite instanceof PropertyBinding.Composite);
  const stored = []; composite.getValue(stored);
  assert.deepEqual(stored,[true]);
  composite.setValue([false]);
  assert.deepEqual([a.visible,b.visible,c.visible],[false,false,false]);
  composite.unbind();
  const mixer = new AnimationMixer(group);
  mixer.clipAction(move()).play(); mixer.update(.2);
  const x = () => [a,b,c,d].map(mesh => mesh.position.x);
  close(x(),[2,2,2,0]);
  group.remove(b); mixer.update(.3);
  close(x(),[5,2,5,0]);
  assert.equal(group.stats.objects.inUse,2);
  assert.equal(group.stats.objects.total,3);
  assert.equal(group.stats.bindingsPerObject,2);
  group.add(b,d); mixer.update(0);
  close(x(),[5,5,5,5]);
  group.remove(b); group.uncache(b,c); mixer.update(.25);
  close(x(),[7.5,5,5,7.5]);
  assert.equal(group.stats.objects.total,2);
  assert.equal(group.stats.objects.inUse,2);
  mixer.uncacheRoot(group);
  close(x(),[0,5,5,0]);
  assert.equal(group.stats.bindingsPerObject,1);
});

test('uncacheAction/Clip/Root release only their references, restore the last user and permit replay', () => {
  const root = new Mesh(), other = new Mesh(), mixer = new AnimationMixer(root);
  root.position.x = 2; other.position.x = -1;
  const clip = move(), second = move('second',20);
  const a = mixer.clipAction(clip).play();
  const b = mixer.clipAction(second).play();
  const c = mixer.clipAction(clip,other).play();
  assert.equal(c.getRoot(),other);
  assert.equal(a._propertyBindings[0].referenceCount,2);
  assert.equal(a._propertyBindings[0].useCount,2);
  mixer.update(.5); near(root.position.x,7.5); near(other.position.x,5);
  mixer.uncacheAction(clip);
  assert.equal(mixer.existingAction(clip),null);
  assert.equal(b._propertyBindings[0].referenceCount,1);
  mixer.update(0); near(root.position.x,10);
  assert.equal(mixer.stats.bindings.total,2);
  a.reset().play(); mixer.update(.1);
  assert.equal(mixer.existingAction(clip),a);
  mixer.uncacheClip(clip);
  assert.equal(mixer.existingAction(clip,other),null);
  assert.equal(mixer.stats.bindings.total,1);
  near(other.position.x,-1);
  b.fadeOut(2).warp(1,2,3);
  mixer.uncacheRoot(root);
  near(root.position.x,2);
  assert.equal(mixer.stats.actions.total,0);
  assert.equal(mixer.stats.bindings.total,0);
  assert.equal(mixer.stats.controlInterpolants.inUse,0);
});

test('Invalid tracks leave no cached properties and event listeners can exchange scheduled actions', () => {
  const root = new Mesh(), mixer = new AnimationMixer(root), broken = move('broken');
  broken.tracks.push(new NumberKeyframeTrack('bad',[0],[1]));
  assert.throws(() => mixer.clipAction(broken),/Cannot parse/);
  assert.equal(mixer.stats.actions.total,0);
  assert.equal(mixer.stats.bindings.total,0);
  const clip = move(), first = mixer.clipAction(clip).setLoop(LoopOnce,1).play();
  const next = mixer.clipAction(move('next',20));
  mixer.addEventListener('finished',() => { mixer.uncacheClip(clip); next.play(); });
  mixer.update(1);
  assert.equal(first.isScheduled(),false);
  assert.equal(next.isScheduled(),true);
  assert.equal(next.time,0);
  mixer.update(.25); near(root.position.x,5);
});

test('Legacy loader-style channels mix without calling their direct sampler, including packed cubic tangents', () => {
  const root = new Object3D(); root.name = 'joint';
  let calls = 0;
  const channel = {name:'joint.position',property:'position',target:root,interpolation:'CUBICSPLINE',
    times:new Float32Array([0,1]),values:new Float32Array([0,0,0, 0,0,0, 4,0,0, 0,0,0, 2,4,0, 0,0,0]),sample() { calls++; }};
  const clip = new AnimationClip('loaded',-1,[channel]);
  const mixer = new AnimationMixer(root);
  mixer.clipAction(clip).play(); mixer.update(.5);
  close(root.position.toArray(),[1.5,2,0]);
  assert.equal(calls,0);
  clip.sample(.5); assert.equal(calls,1);
  mixer.stopAllAction();
  const cloned = clip.clone();
  cloned.sample(.5);
  close(root.position.toArray(),[1.5,2,0]);
  clip.duration = .5;
  clip.trim().optimize().sample(1);
  close(clip.tracks[0].times,[0]);
  close(root.position.toArray(),[0,0,0]);
  close(cloned.tracks[0].times,[0,1]);
});
