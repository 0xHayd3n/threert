import { EventDispatcher, MathUtils } from './three_core_utils.mjs';
import {
  InterpolateDiscrete, InterpolateLinear, InterpolateSmooth,
  ZeroCurvatureEnding, ZeroSlopeEnding, WrapAroundEnding,
  NormalAnimationBlendMode, AdditiveAnimationBlendMode, LoopOnce, LoopRepeat, LoopPingPong
} from './three_constants.mjs';

function copy(dst, d, src, s, count) {
  for (let i = 0; i < count; i++) dst[d+i] = src[s+i];
  return dst;
}

// Flat operations also work in-place on the incoming/accumulator regions of a mixer.
function multiplyQuaternion(dst, d, a, i, b, j) {
  const x = a[i], y = a[i+1], z = a[i+2], w = a[i+3];
  const X = b[j], Y = b[j+1], Z = b[j+2], W = b[j+3];
  dst[d] = w*X + x*W + y*Z - z*Y;
  dst[d+1] = w*Y + y*W + z*X - x*Z;
  dst[d+2] = w*Z + z*W + x*Y - y*X;
  dst[d+3] = w*W - x*X - y*Y - z*Z;
}
function normalizeQuaternion(q, i) {
  const length = Math.hypot(q[i],q[i+1],q[i+2],q[i+3]);
  if (!length) { q[i] = q[i+1] = q[i+2] = 0; q[i+3] = 1; }
  else for (let k = 0; k < 4; k++) q[i+k] /= length;
}
function slerp(dst, d, values, i, j, t) {
  if (t === 0 || t === 1) return copy(dst,d,values,t === 0 ? i : j,4);
  let dot = 0;
  for (let k = 0; k < 4; k++) dot += values[i+k]*values[j+k];
  const sign = dot < 0 ? -1 : 1;
  const angle = Math.acos(Math.min(1,Math.abs(dot)));
  const sin = Math.sin(angle);
  const left = sin > 1e-8 ? Math.sin((1-t)*angle)/sin : 1-t;
  const right = sign * (sin > 1e-8 ? Math.sin(t*angle)/sin : t);
  for (let k = 0; k < 4; k++) dst[d+k] = left*values[i+k] + right*values[j+k];
  normalizeQuaternion(dst,d);
}

export class Interpolant {
  constructor(parameterPositions, sampleValues, sampleSize, resultBuffer = new sampleValues.constructor(sampleSize)) {
    this.parameterPositions = parameterPositions;
    this.sampleValues = sampleValues;
    this.valueSize = sampleSize;
    this.resultBuffer = resultBuffer;
    this._cachedIndex = 0;
    this.settings = null;
    this.DefaultSettings_ = {};
  }
  evaluate(t) {
    const times = this.parameterPositions, n = times.length;
    if (t < times[0]) { this._cachedIndex = 0; return this.beforeStart_(0,t,times[0]); }
    if (!(t < times[n-1])) { this._cachedIndex = n; return this.afterEnd_(n-1,t,times[n-1]); }
    // Cache the upper bound. Adjacent frames are common; seeks use binary search.
    let i = this._cachedIndex;
    if (t >= times[i]) i++;
    else if (t < times[i-1]) i--;
    if (!(times[i-1] <= t && t < times[i])) {
      let lo = 1, hi = n-1;
      while (lo < hi) {
        const mid = (lo+hi) >>> 1;
        if (times[mid] <= t) lo = mid+1;
        else hi = mid;
      }
      i = lo;
    }
    if (i !== this._cachedIndex) {
      this._cachedIndex = i;
      this.intervalChanged_(i,times[i-1],times[i]);
    }
    return this.interpolate_(i,times[i-1],t,times[i]);
  }
  getSettings_() { return this.settings ?? this.DefaultSettings_; }
  copySampleValue_(index) { return copy(this.resultBuffer,0,this.sampleValues,index*this.valueSize,this.valueSize); }
  beforeStart_(index) { return this.copySampleValue_(index); }
  afterEnd_(index) { return this.copySampleValue_(index); }
  intervalChanged_() {}
  interpolate_() { throw new Error('Interpolant.interpolate_ is abstract'); }
}
export class DiscreteInterpolant extends Interpolant {
  interpolate_(i) { return this.copySampleValue_(i-1); }
}
export class LinearInterpolant extends Interpolant {
  interpolate_(i, start, t, end) {
    const n = this.valueSize, a = (i-1)*n, f = (t-start)/(end-start);
    for (let k = 0; k < n; k++) this.resultBuffer[k] = (1-f)*this.sampleValues[a+k] + f*this.sampleValues[a+n+k];
    return this.resultBuffer;
  }
}
export class QuaternionLinearInterpolant extends Interpolant {
  interpolate_(i, start, t, end) {
    const n = this.valueSize, f = (t-start)/(end-start);
    for (let k = 0; k < n; k += 4) slerp(this.resultBuffer,k,this.sampleValues,(i-1)*n+k,i*n+k,f);
    return this.resultBuffer;
  }
}
export class CubicInterpolant extends Interpolant {
  DefaultSettings_ = {endingStart:ZeroCurvatureEnding, endingEnd:ZeroCurvatureEnding};
  intervalChanged_(i, start, end) {
    const times = this.parameterPositions, settings = this.getSettings_(), dt = end-start;
    let prev = i-2, next = i+1, left = times[prev], right = times[next];
    if (prev < 0) {
      if (settings.endingStart === WrapAroundEnding) {
        prev = times.length-2;
        left = start - (times[prev+1]-times[prev]);
      } else {
        prev = i;
        left = settings.endingStart === ZeroSlopeEnding ? start-dt : end;
      }
    }
    if (next === times.length) {
      if (settings.endingEnd === WrapAroundEnding) {
        next = 1;
        right = end + (times[1]-times[0]);
      } else if (settings.endingEnd === ZeroSlopeEnding) {
        next = i;
        right = end+dt;
      } else {
        next = i-1;
        right = start;
      }
    }
    this._offsetPrev = prev*this.valueSize;
    this._offsetNext = next*this.valueSize;
    this._weightPrev = start === left ? 0 : dt/(2*(start-left));
    this._weightNext = end === right ? 0 : dt/(2*(right-end));
  }
  interpolate_(i, start, t, end) {
    const v = this.sampleValues, n = this.valueSize, p = (t-start)/(end-start);
    const smooth = p*p*(3-2*p), h10 = p*(1-p)*(1-p), h11 = p*p*(p-1);
    for (let k = 0; k < n; k++) {
      const a = v[(i-1)*n+k], b = v[i*n+k], half = (b-a)/2;
      const m0 = half + this._weightPrev*(a-v[this._offsetPrev+k]);
      const m1 = half + this._weightNext*(v[this._offsetNext+k]-b);
      this.resultBuffer[k] = a + (b-a)*smooth + m0*h10 + m1*h11;
    }
    return this.resultBuffer;
  }
}

function convertArray(array, type, forceClone = false) {
  if (array == null || (!forceClone && array.constructor === type)) return array;
  return type.BYTES_PER_ELEMENT ? new type(array) : Array.from(array);
}
function isTypedArray(value) { return ArrayBuffer.isView(value) && !(value instanceof DataView); }
function getKeyframeOrder(times) {
  return Array.from(times,(_,i) => i).sort((a,b) => times[a]-times[b]);
}
function sortedArray(values, stride, order) {
  const sorted = new values.constructor(order.length*stride);
  for (let i = 0; i < order.length; i++) copy(sorted,i*stride,values,order[i]*stride,stride);
  return sorted;
}
function flattenJSON(keys, times, values, property) {
  for (const key of keys) {
    const value = key[property];
    if (value === undefined) continue;
    times.push(key.time);
    if (Array.isArray(value) || isTypedArray(value)) values.push(...value);
    else if (value?.toArray) value.toArray(values,values.length);
    else if (value?.x !== undefined && value.w !== undefined) values.push(value.x,value.y,value.z,value.w);
    else values.push(value);
  }
}

export class KeyframeTrack {
  constructor(name, times, values, interpolation) {
    if (name === undefined) throw new Error('KeyframeTrack: track name is undefined');
    if (!times?.length) throw new Error(`KeyframeTrack: no keyframes in track named ${name}`);
    this.name = name;
    this.times = convertArray(times,this.TimeBufferType);
    this.values = convertArray(values,this.ValueBufferType);
    this.setInterpolation(interpolation ?? this.DefaultInterpolation);
  }
  static toJSON(track) {
    if (track.constructor.toJSON !== KeyframeTrack.toJSON) {
      return {...track.constructor.toJSON(track),type:track.ValueTypeName};
    }
    const json = {name:track.name, type:track.ValueTypeName, times:Array.from(track.times), values:Array.from(track.values)};
    const interpolation = track.getInterpolation();
    if (interpolation !== track.DefaultInterpolation) json.interpolation = interpolation;
    return json;
  }
  InterpolantFactoryMethodDiscrete(result) { return new DiscreteInterpolant(this.times,this.values,this.getValueSize(),result); }
  InterpolantFactoryMethodLinear(result) { return new LinearInterpolant(this.times,this.values,this.getValueSize(),result); }
  InterpolantFactoryMethodSmooth(result) { return new CubicInterpolant(this.times,this.values,this.getValueSize(),result); }
  setInterpolation(mode) {
    let factory;
    if (mode === InterpolateDiscrete) factory = this.InterpolantFactoryMethodDiscrete;
    if (mode === InterpolateLinear) factory = this.InterpolantFactoryMethodLinear;
    if (mode === InterpolateSmooth) factory = this.InterpolantFactoryMethodSmooth;
    if (factory) this.createInterpolant = factory;
    else if (!this.createInterpolant) {
      if (mode === this.DefaultInterpolation) throw new Error(`Unsupported interpolation for ${this.name}`);
      this.setInterpolation(this.DefaultInterpolation);
    }
    return this;
  }
  getInterpolation() {
    if (this.createInterpolant === this.InterpolantFactoryMethodDiscrete) return InterpolateDiscrete;
    if (this.createInterpolant === this.InterpolantFactoryMethodLinear) return InterpolateLinear;
    if (this.createInterpolant === this.InterpolantFactoryMethodSmooth) return InterpolateSmooth;
  }
  getValueSize() { return this.values.length/this.times.length; }
  sample(time) {
    const value = this.createInterpolant().evaluate(time);
    if (this.target && this.property) {
      if (this.property === 'morphTargetInfluences') this.target[this.property] = value;
      else (this._sampleBinding ??= new PropertyBinding(this.target,`.${this.property}`)).setValue(value);
    }
    return value;
  }
  shift(offset) {
    if (offset !== 0) for (let i = 0; i < this.times.length; i++) this.times[i] += offset;
    return this;
  }
  scale(factor) {
    if (factor !== 1) for (let i = 0; i < this.times.length; i++) this.times[i] *= factor;
    return this;
  }
  trim(start, end) {
    const n = this.getValueSize();
    let from = 0, to = this.times.length;
    while (this.times[from] < start) from++;
    while (this.times[to-1] > end) to--;
    if (from >= to) { to = Math.max(1,to); from = to-1; }
    if (from || to < this.times.length) {
      this.times = this.times.slice(from,to);
      this.values = this.values.slice(from*n,to*n);
    }
    return this;
  }
  validate() {
    if (!this.times.length || !this.values?.length || !Number.isInteger(this.getValueSize())) return false;
    for (let i = 0; i < this.times.length; i++) {
      if (Number.isNaN(this.times[i]) || this.times[i] < this.times[i-1]) return false;
    }
    return !isTypedArray(this.values) || !this.values.some(Number.isNaN);
  }
  optimize() {
    const {times,values} = this, stride = this.getValueSize(), last = times.length-1;
    const smooth = this.getInterpolation() === InterpolateSmooth || this.createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline;
    const keep = [0];
    for (let i = 1; i < last; i++) {
      if (times[i] === times[i+1] || (i === 1 && times[0] === times[1])) continue;
      if (smooth) { keep.push(i); continue; }
      for (let k = i*stride; k < (i+1)*stride; k++) {
        if (values[k] !== values[k-stride] || values[k] !== values[k+stride]) { keep.push(i); break; }
      }
    }
    if (last > 0) keep.push(last);
    this.times = sortedArray(times,1,keep);
    this.values = sortedArray(values,stride,keep);
    return this;
  }
  clone() {
    const track = new this.constructor(this.name,this.times.slice(),this.values.slice());
    track.createInterpolant = this.createInterpolant;
    if (this.target) { track.target = this.target; track.property = this.property; }
    return track;
  }
}
Object.assign(KeyframeTrack.prototype,{TimeBufferType:Float32Array, ValueBufferType:Float32Array, DefaultInterpolation:InterpolateLinear});
export class BooleanKeyframeTrack extends KeyframeTrack {}
export class StringKeyframeTrack extends KeyframeTrack {}
export class NumberKeyframeTrack extends KeyframeTrack {}
export class VectorKeyframeTrack extends KeyframeTrack {}
export class ColorKeyframeTrack extends KeyframeTrack {}
export class QuaternionKeyframeTrack extends KeyframeTrack {
  InterpolantFactoryMethodLinear(result) { return new QuaternionLinearInterpolant(this.times,this.values,this.getValueSize(),result); }
}
for (const type of [BooleanKeyframeTrack,StringKeyframeTrack]) {
  Object.assign(type.prototype,{ValueBufferType:Array, DefaultInterpolation:InterpolateDiscrete,
    InterpolantFactoryMethodLinear:undefined, InterpolantFactoryMethodSmooth:undefined});
}
BooleanKeyframeTrack.prototype.ValueTypeName = 'bool';
StringKeyframeTrack.prototype.ValueTypeName = 'string';
NumberKeyframeTrack.prototype.ValueTypeName = 'number';
VectorKeyframeTrack.prototype.ValueTypeName = 'vector';
ColorKeyframeTrack.prototype.ValueTypeName = 'color';
QuaternionKeyframeTrack.prototype.ValueTypeName = 'quaternion';
QuaternionKeyframeTrack.prototype.InterpolantFactoryMethodSmooth = undefined;

// The scene loader also supplies lightweight channels. Adapt their packed glTF
// data without replacing their target-aware sample() or mutating the source rig.
class SplineChannel extends Interpolant {
  copySampleValue_(i) { return copy(this.resultBuffer,0,this.sampleValues,(3*i+1)*this.valueSize,this.valueSize); }
  interpolate_(i,start,t,end) {
    const dt = end-start, f = (t-start)/dt, n = this.valueSize, v = this.sampleValues;
    const a = (3*i-2)*n, b = a+3*n;
    for (let k = 0; k < n; k++) {
      this.resultBuffer[k] = v[a+k] + (v[b+k]-v[a+k])*f*f*(3-2*f)
        + dt*f*(1-f)*((1-f)*v[a+n+k]-f*v[b-n+k]);
    }
    if (this.rotation) normalizeQuaternion(this.resultBuffer,0);
    return this.resultBuffer;
  }
}
function splineFactory(result) {
  const interpolant = new SplineChannel(this.times,this.values,this.getValueSize()/3,result);
  interpolant.rotation = this.ValueTypeName === 'quaternion';
  return interpolant;
}
splineFactory.isInterpolantFactoryMethodGLTFCubicSpline = true;
function asTrack(channel) {
  if (channel.createInterpolant) return channel;
  const Type = channel.property === 'quaternion' ? QuaternionKeyframeTrack : VectorKeyframeTrack;
  const track = new Type(channel.name,channel.times,channel.values,channel.interpolation === 'STEP' ? InterpolateDiscrete : InterpolateLinear);
  if (channel.interpolation === 'CUBICSPLINE') track.createInterpolant = splineFactory;
  track.target = channel.target;
  track.property = channel.property;
  return track;
}
function subclip(source, name, startFrame, endFrame, fps = 30) {
  const clip = source.clone ? source.clone() : clipMethods.clone.call(source);
  clip.name = name;
  let first = Infinity;
  clip.tracks = clip.tracks.filter(track => {
    const keep = [];
    for (let i = 0; i < track.times.length; i++) {
      const frame = track.times[i]*fps;
      if (frame >= startFrame && frame < endFrame) keep.push(i);
    }
    if (!keep.length) return false;
    track.values = sortedArray(track.values,track.getValueSize(),keep);
    track.times = sortedArray(track.times,1,keep);
    first = Math.min(first,track.times[0]);
    return true;
  });
  for (const track of clip.tracks) track.shift(-first);
  return clipMethods.resetDuration.call(clip);
}
function makeClipAdditive(targetClip, referenceFrame = 0, referenceClip = targetClip, fps = 30) {
  const time = referenceFrame/(fps > 0 ? fps : 30);
  const targets = targetClip.tracks.map(asTrack);
  for (const channel of referenceClip.tracks) {
    const ref = asTrack(channel), type = ref.ValueTypeName;
    if (type === 'bool' || type === 'string') continue;
    const track = targets.find(t => t.name === ref.name && t.ValueTypeName === type);
    if (!track) continue;
    const stride = track.getValueSize();
    const offset = track.createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline ? stride/3 : 0;
    const size = stride-2*offset;
    const base = ref.createInterpolant().evaluate(time).slice();
    if (type === 'quaternion') {
      for (let k = 0; k < size; k += 4) {
        normalizeQuaternion(base,k);
        for (let j = 0; j < 3; j++) base[k+j] *= -1;
      }
    }
    for (let i = offset; i < track.values.length; i += stride) {
      if (type === 'quaternion') {
        for (let k = 0; k < size; k += 4) multiplyQuaternion(track.values,i+k,base,k,track.values,i+k);
      } else {
        for (let k = 0; k < size; k++) track.values[i+k] -= base[k];
      }
    }
  }
  targetClip.blendMode = AdditiveAnimationBlendMode;
  return targetClip;
}
export const AnimationUtils = {convertArray,isTypedArray,getKeyframeOrder,sortedArray,flattenJSON,subclip,makeClipAdditive};

function parseTrack(json) {
  let Type;
  switch (json.type?.toLowerCase()) {
    case 'scalar': case 'double': case 'float': case 'integer': case 'number': Type = NumberKeyframeTrack; break;
    case 'vector': case 'vector2': case 'vector3': case 'vector4': Type = VectorKeyframeTrack; break;
    case 'bool': case 'boolean': Type = BooleanKeyframeTrack; break;
    case 'quaternion': Type = QuaternionKeyframeTrack; break;
    case 'color': Type = ColorKeyframeTrack; break;
    case 'string': Type = StringKeyframeTrack; break;
    default: throw new Error(`KeyframeTrack: unsupported type ${json.type}`);
  }
  let {times,values} = json;
  if (!times) { times = []; values = []; flattenJSON(json.keys ?? [],times,values,'value'); }
  return new Type(json.name,times,values,json.interpolation);
}
function findByName(source, name) {
  const clips = Array.isArray(source) ? source : source?.geometry?.animations ?? source?.animations;
  return clips?.find(clip => clip.name === name) ?? null;
}
function newClip(Type, name, duration, tracks, blendMode = NormalAnimationBlendMode) {
  const clip = new Type(name,duration,tracks,blendMode);
  clip.blendMode = blendMode;
  return clip;
}
const clipStatics = {
  findByName,
  parse(json) {
    const tracks = json.tracks.map(track => parseTrack(track).scale(1/(json.fps || 1)));
    const clip = newClip(this,json.name,json.duration,tracks,json.blendMode);
    if (json.uuid !== undefined) clip.uuid = json.uuid;
    return clip;
  },
  toJSON(clip) {
    const {name,duration,uuid,blendMode} = clip;
    return {name,duration,uuid,blendMode,tracks:clip.tracks.map(t => KeyframeTrack.toJSON(asTrack(t)))};
  },
  CreateFromMorphTargetSequence(name, sequence, fps = 30, noLoop = false) {
    const n = sequence.length;
    const tracks = sequence.map((target,i) => {
      const frames = [(i+n-1)%n,i,(i+1)%n], order = getKeyframeOrder(frames);
      const times = sortedArray(frames,1,order), values = sortedArray([0,1,0],1,order);
      if (!noLoop && times[0] === 0) { times.push(n); values.push(values[0]); }
      return new NumberKeyframeTrack(`.morphTargetInfluences[${target.name}]`,times,values).scale(1/fps);
    });
    return new this(name,-1,tracks);
  },
  CreateClipsFromMorphTargetSequences(targets, fps, noLoop) {
    const groups = new Map();
    for (const target of targets) {
      const match = /^([\w-]*?)\d+$/.exec(target.name);
      if (!match) continue;
      if (!groups.has(match[1])) groups.set(match[1],[]);
      groups.get(match[1]).push(target);
    }
    return Array.from(groups,([name,sequence]) => this.CreateFromMorphTargetSequence(name,sequence,fps,noLoop));
  },
  parseAnimation(animation,bones = []) {
    if (!animation) return null;
    const tracks = [];
    for (const [i,entry] of (animation.hierarchy ?? []).entries()) {
      const keys = entry.keys;
      if (!keys?.length) continue;
      if (keys[0].morphTargets) {
        const names = new Set(keys.flatMap(key => key.morphTargets ?? []));
        for (const name of names) {
          const values = keys.map(key => Number(key.morphTarget === name || !!key.morphTargets?.includes(name)));
          tracks.push(new NumberKeyframeTrack(`.morphTargetInfluences[${name}]`,keys.map(key => key.time),values));
        }
      } else {
        const prefix = `.bones[${bones[i]?.name ?? i}]`;
        for (const [field,property,Type] of [['pos','position',VectorKeyframeTrack],['rot','quaternion',QuaternionKeyframeTrack],['scl','scale',VectorKeyframeTrack]]) {
          const times = [], values = [];
          flattenJSON(keys,times,values,field);
          if (times.length) tracks.push(new Type(`${prefix}.${property}`,times,values));
        }
      }
    }
    return tracks.length ? newClip(this,animation.name || 'default',animation.length || -1,tracks,animation.blendMode) : null;
  }
};
const clipMethods = {
  resetDuration() {
    this.duration = this.tracks.reduce((max,t) => Math.max(max,t.times.at(-1) ?? 0),0);
    return this;
  },
  trim() {
    for (const [i,t] of this.tracks.entries()) this.tracks[i] = asTrack(t).trim(0,this.duration);
    return this;
  },
  validate() { return this.tracks.every(t => asTrack(t).validate()); },
  optimize() {
    for (const [i,t] of this.tracks.entries()) this.tracks[i] = asTrack(t).optimize();
    return this;
  },
  clone() { return newClip(this.constructor,this.name,this.duration,this.tracks.map(t => asTrack(t).clone()),this.blendMode); },
  toJSON() { return this.constructor.toJSON(this); }
};
// Keep the scene's constructor identity (including existing loader instances).
export function attachAnimationClipHelpers(AnimationClip) {
  for (const [target,methods] of [[AnimationClip,clipStatics],[AnimationClip.prototype,clipMethods]]) {
    for (const [key,value] of Object.entries(methods)) {
      Object.defineProperty(target,key,{value,writable:true,configurable:true});
    }
  }
  const proto = AnimationClip.prototype;
  if (!('blendMode' in proto)) Object.defineProperty(proto,'blendMode',{value:NormalAnimationBlendMode,writable:true,configurable:true});
  if (!('uuid' in proto)) Object.defineProperty(proto,'uuid',{
    configurable:true,
    get() {
      if (this === proto) return undefined;
      this.uuid = MathUtils.generateUUID();
      return this.uuid;
    },
    set(value) { Object.defineProperty(this,'uuid',{value,writable:true,configurable:true,enumerable:true}); }
  });
  return AnimationClip;
}

// Dots are legal in node names. Only the final component and known object
// suffixes are unambiguous without an explicit bracket accessor.
const trackPattern = /^(?:[^\[\]./:]+[/:])*([^\[\]/:]+)?(?:\.([^\[\]./:]+)(?:\[([^\]]+)\])?)?\.([^\[\]./:]+)(?:\[([^\]]+)\])?$/;
const objectNames = new Set(['material','materials','bones','map']);
const unsafeKey = key => key === '__proto__' || key === 'prototype' || key === 'constructor';
function resolveObject(node, name, index) {
  if (name === undefined) return node;
  let object;
  if (name === 'bones') {
    object = node.skeleton?.bones;
    const bone = object?.find(b => b.name === index || (index !== undefined && b.uuid === index));
    if (bone) return bone;
  } else if (name === 'materials') object = node.material?.materials ?? node.materials ?? node.material;
  else if (name === 'map') object = node.map ?? node.material?.map;
  else object = node[name];
  return index === undefined ? object : object?.[index];
}
export class PropertyBinding {
  constructor(root, path, parsedPath) {
    this.rootNode = root;
    this.path = path;
    this.parsedPath = parsedPath ?? PropertyBinding.parseTrackName(path);
    this.node = PropertyBinding.findNode(root,this.parsedPath.nodeName);
    this._bound = false;
  }
  static create(root, path, parsedPath) {
    return root?.isAnimationObjectGroup ? new PropertyBinding.Composite(root,path,parsedPath) : new PropertyBinding(root,path,parsedPath);
  }
  static sanitizeNodeName(name) { return name.replace(/\s/g,'_').replace(/[\[\]./:]/g,''); }
  static parseTrackName(path) {
    const match = trackPattern.exec(path);
    if (!match) throw new Error(`PropertyBinding: Cannot parse trackName: ${path}`);
    let [,nodeName,objectName,objectIndex,propertyName,propertyIndex] = match;
    const dot = nodeName?.lastIndexOf('.');
    if (!objectName && dot >= 0 && objectNames.has(nodeName.slice(dot+1))) {
      objectName = nodeName.slice(dot+1);
      nodeName = nodeName.slice(0,dot);
    }
    return {nodeName,objectName,objectIndex,propertyName,propertyIndex};
  }
  static findNode(root, name) {
    if (!root) return null;
    if (name === undefined || name === '' || name === '.' || name === -1 || name === root.name || name === root.uuid) return root;
    const skeleton = root.skeleton;
    const bone = skeleton?.getBoneByName?.(name) ?? skeleton?.bones?.find(b => b.name === name || b.uuid === name);
    if (bone) return bone;
    for (const child of root.children ?? []) {
      const found = PropertyBinding.findNode(child,name);
      if (found) return found;
    }
    return null;
  }
  bind() {
    this._bound = true;
    this.targetObject = null;
    const {nodeName,objectName,objectIndex,propertyName,propertyIndex} = this.parsedPath;
    if ([objectName,objectIndex,propertyName,propertyIndex].some(unsafeKey)) return;
    this.node ??= PropertyBinding.findNode(this.rootNode,nodeName);
    let node = this.node;
    // A non-node dotted prefix can also address a nested property of the root.
    if (!node && nodeName?.includes('.')) {
      const parts = nodeName.split('.');
      node = PropertyBinding.findNode(this.rootNode,parts.shift());
      for (const key of parts) {
        if (unsafeKey(key)) return;
        node = node?.[key];
      }
    }
    if (!node) return;
    const target = resolveObject(node,objectName,objectIndex);
    if (!target || typeof target !== 'object') return;
    const value = target[propertyName];
    if (value === undefined || typeof value === 'function') return;
    this.targetObject = target;
    this.propertyName = propertyName;
    this.propertyIndex = propertyName === 'morphTargetInfluences' && propertyIndex !== undefined
      ? target.morphTargetDictionary?.[propertyIndex] ?? propertyIndex : propertyIndex;
    this.resolvedProperty = value;
    this._version = 'needsUpdate' in target ? 'needsUpdate' : 'matrixWorldNeedsUpdate' in target ? 'matrixWorldNeedsUpdate' : null;
  }
  unbind() {
    this.node = this.targetObject = this.resolvedProperty = null;
    this._bound = false;
  }
  getValue(array, offset = 0) {
    if (!this._bound) this.bind();
    if (!this.targetObject) return;
    const v = this.resolvedProperty;
    if (this.propertyIndex !== undefined) array[offset] = v[this.propertyIndex];
    else if (v?.toArray) v.toArray(array,offset);
    else if (Array.isArray(v) || isTypedArray(v)) copy(array,offset,v,0,v.length);
    else if (v?.set && v.x !== undefined) {
      array[offset] = v.x; array[offset+1] = v.y;
      if (v.z !== undefined) array[offset+2] = v.z;
      if (v.w !== undefined) array[offset+3] = v.w;
    } else array[offset] = this.targetObject[this.propertyName];
  }
  setValue(array, offset = 0) {
    if (!this._bound) this.bind();
    if (!this.targetObject) return;
    const v = this.resolvedProperty;
    if (this.propertyIndex !== undefined) v[this.propertyIndex] = array[offset];
    else if (v?.fromArray) v.fromArray(array,offset);
    else if (Array.isArray(v) || isTypedArray(v)) copy(v,0,array,offset,v.length);
    else if (v?.setRGB) v.setRGB(array[offset],array[offset+1],array[offset+2]);
    else if (v?.set && v.x !== undefined) {
      if (v.w !== undefined) v.set(array[offset],array[offset+1],array[offset+2],array[offset+3]);
      else if (v.z !== undefined) v.set(array[offset],array[offset+1],array[offset+2]);
      else v.set(array[offset],array[offset+1]);
    } else this.targetObject[this.propertyName] = array[offset];
    if (this._version) this.targetObject[this._version] = true;
  }
}
PropertyBinding.Composite = class Composite {
  constructor(group, path, parsedPath) {
    this._targetGroup = group;
    this.path = path;
    this.parsedPath = parsedPath ?? PropertyBinding.parseTrackName(path);
    this._bindings = group.subscribe_(path,this.parsedPath);
  }
  bind() { for (const object of this._targetGroup._active) this._bindings.get(object).bind(); }
  unbind() { for (const binding of this._bindings.values()) binding.unbind(); }
  getValue(array, offset = 0) {
    this.bind();
    const first = this._targetGroup._active.values().next().value;
    this._bindings.get(first)?.getValue(array,offset);
  }
  setValue(array, offset = 0) {
    for (const object of this._targetGroup._active) this._bindings.get(object).setValue(array,offset);
  }
};

export class AnimationObjectGroup {
  isAnimationObjectGroup = true;
  uuid = MathUtils.generateUUID();
  _objects = new Set();
  _active = new Set();
  _subscriptions = new Map();
  constructor(...objects) {
    const group = this;
    this.stats = {
      objects:{get total() { return group._objects.size; }, get inUse() { return group._active.size; }},
      get bindingsPerObject() { return group._subscriptions.size; }
    };
    this.add(...objects);
  }
  get nCachedObjects_() { return this._objects.size-this._active.size; }
  add(...objects) {
    for (const object of objects) {
      if (!this._objects.has(object)) {
        this._objects.add(object);
        for (const [path,sub] of this._subscriptions) sub.bindings.set(object,new PropertyBinding(object,path,sub.parsedPath));
      }
      this._active.add(object);
    }
  }
  remove(...objects) { for (const object of objects) this._active.delete(object); }
  uncache(...objects) {
    for (const object of objects) {
      this._objects.delete(object);
      this._active.delete(object);
      for (const sub of this._subscriptions.values()) sub.bindings.delete(object);
    }
  }
  subscribe_(path, parsedPath) {
    let sub = this._subscriptions.get(path);
    if (!sub) {
      sub = {bindings:new Map(),parsedPath,refs:0};
      for (const object of this._objects) sub.bindings.set(object,new PropertyBinding(object,path,parsedPath));
      this._subscriptions.set(path,sub);
    }
    sub.refs++;
    return sub.bindings;
  }
  unsubscribe_(path) {
    const sub = this._subscriptions.get(path);
    if (sub && --sub.refs === 0) this._subscriptions.delete(path);
  }
}

export class PropertyMixer {
  cumulativeWeight = 0;
  cumulativeWeightAdditive = 0;
  useCount = 0;
  referenceCount = 0;
  constructor(binding, typeName, valueSize) {
    this.binding = binding;
    this.valueSize = valueSize;
    this._quaternion = typeName === 'quaternion';
    this._discrete = typeName === 'bool' || typeName === 'string';
    // Sample, alternating frame accumulators, original pose, additive pose,
    // then temporary storage for quaternion products. Offsets are in elements.
    this.buffer = this._discrete ? new Array(5*valueSize) : new Float64Array((this._quaternion ? 6 : 5)*valueSize);
  }
  _mix(dst, src, weight, additive) {
    const n = this.valueSize, b = this.buffer;
    if (this._discrete) {
      if (weight >= .5) copy(b,dst,b,src,n);
    } else if (this._quaternion) {
      for (let k = 0; k < n; k += 4) {
        if (additive) multiplyQuaternion(b,5*n+k,b,dst+k,b,src+k);
        slerp(b,dst+k,b,dst+k,(additive ? 5*n : src)+k,weight);
      }
    } else {
      const left = additive ? 1 : 1-weight;
      for (let i = 0; i < n; i++) b[dst+i] = left*b[dst+i] + weight*b[src+i];
    }
  }
  _identity() {
    const n = this.valueSize, b = this.buffer;
    if (this._discrete) copy(b,4*n,b,3*n,n);
    else {
      b.fill(0,4*n,5*n);
      if (this._quaternion) for (let i = 4*n+3; i < 5*n; i += 4) b[i] = 1;
    }
  }
  accumulate(index, weight) {
    const n = this.valueSize, dst = (index+1)*n;
    if (!this.cumulativeWeight) copy(this.buffer,dst,this.buffer,0,n);
    else this._mix(dst,0,weight/(this.cumulativeWeight+weight),false);
    this.cumulativeWeight += weight;
  }
  accumulateAdditive(weight) {
    if (!this.cumulativeWeightAdditive) this._identity();
    this._mix(4*this.valueSize,0,weight,true);
    this.cumulativeWeightAdditive += weight;
  }
  apply(index) {
    const n = this.valueSize, dst = (index+1)*n, b = this.buffer;
    if (this.cumulativeWeight < 1) this._mix(dst,3*n,1-this.cumulativeWeight,false);
    if (this.cumulativeWeightAdditive > 0) this._mix(dst,4*n,1,true);
    this.cumulativeWeight = this.cumulativeWeightAdditive = 0;
    // A newly added group member may need even an unchanged pose.
    let changed = this.binding instanceof PropertyBinding.Composite;
    for (let i = n; !changed && i < 2*n; i++) changed = b[i] !== b[i+n];
    if (changed) this.binding.setValue(b,dst);
  }
  saveOriginalState() {
    const n = this.valueSize, b = this.buffer;
    this.binding.getValue(b,3*n);
    copy(b,n,b,3*n,n);
    copy(b,2*n,b,3*n,n);
    this._identity();
    this.cumulativeWeight = this.cumulativeWeightAdditive = 0;
  }
  restoreOriginalState() { this.binding.setValue(this.buffer,3*this.valueSize); }
}

export class AnimationAction {
  loop = LoopRepeat;
  repetitions = Infinity;
  time = 0;
  timeScale = 1;
  weight = 1;
  paused = false;
  enabled = true;
  clampWhenFinished = false;
  zeroSlopeAtStart = true;
  zeroSlopeAtEnd = true;
  _effectiveTimeScale = 1;
  _effectiveWeight = 1;
  _loopCount = -1;
  _startTime = null;
  _weightInterpolant = null;
  _timeScaleInterpolant = null;
  _interpolantSettings = {endingStart:ZeroCurvatureEnding,endingEnd:ZeroCurvatureEnding};
  _propertyBindings = [];
  constructor(mixer, clip, localRoot = null, blendMode = clip.blendMode ?? NormalAnimationBlendMode) {
    this._mixer = mixer;
    this._clip = clip;
    this._localRoot = localRoot;
    this.blendMode = blendMode;
    this._tracks = clip.tracks.map(asTrack);
    this._interpolants = this._tracks.map(track => {
      const interpolant = track.createInterpolant(null);
      interpolant.settings = this._interpolantSettings;
      return interpolant;
    });
  }
  getMixer() { return this._mixer; }
  getClip() { return this._clip; }
  getRoot() { return this._localRoot ?? this._mixer.getRoot(); }
  play() { this._mixer._activateAction(this); return this; }
  stop() { this._mixer._deactivateAction(this); return this.reset(); }
  reset() {
    this.time = 0;
    this.paused = false;
    this.enabled = true;
    this._loopCount = -1;
    this._startTime = null;
    return this.stopFading().stopWarping();
  }
  isRunning() { return this.enabled && !this.paused && this.timeScale !== 0 && this._startTime === null && this.isScheduled(); }
  isScheduled() { return this._mixer._activeActions.has(this); }
  startAt(time) { this._startTime = time; return this; }
  setLoop(mode, repetitions) { this.loop = mode; this.repetitions = repetitions; return this; }
  setEffectiveWeight(weight) {
    this.weight = weight;
    this._effectiveWeight = this.enabled ? weight : 0;
    return this.stopFading();
  }
  getEffectiveWeight() { return this._effectiveWeight; }
  fadeIn(duration) { return this._schedule('_weightInterpolant',duration,0,1); }
  fadeOut(duration) { return this._schedule('_weightInterpolant',duration,1,0); }
  crossFadeFrom(other, duration, warp) {
    other.fadeOut(duration);
    this.fadeIn(duration);
    if (warp && this._clip.duration && other._clip.duration) {
      const ratio = other._clip.duration/this._clip.duration;
      other.warp(1,ratio,duration);
      this.warp(1/ratio,1,duration);
    }
    return this;
  }
  crossFadeTo(other, duration, warp) { return other.crossFadeFrom(this,duration,warp); }
  stopFading() { return this._cancel('_weightInterpolant'); }
  setEffectiveTimeScale(scale) {
    this.timeScale = scale;
    this._effectiveTimeScale = this.paused ? 0 : scale;
    return this.stopWarping();
  }
  getEffectiveTimeScale() { return this._effectiveTimeScale; }
  setDuration(duration) { this.timeScale = this._clip.duration/duration; return this.stopWarping(); }
  syncWith(other) { this.time = other.time; this.timeScale = other.timeScale; return this.stopWarping(); }
  halt(duration) { return this.warp(this._effectiveTimeScale,0,duration); }
  warp(start, end, duration) {
    return this._schedule('_timeScaleInterpolant',duration,start/this.timeScale,end/this.timeScale);
  }
  stopWarping() { return this._cancel('_timeScaleInterpolant'); }
  _schedule(field, duration, start, end) {
    const ramp = this[field] ??= this._mixer._lendControlInterpolant();
    ramp.parameterPositions[0] = this._mixer.time;
    ramp.parameterPositions[1] = this._mixer.time + duration;
    ramp.sampleValues[0] = start;
    ramp.sampleValues[1] = end;
    return this;
  }
  _cancel(field) {
    if (this[field]) this._mixer._freeControls.push(this[field]);
    this[field] = null;
    return this;
  }
  _updateWeight(time) {
    let weight = this.enabled ? this.weight : 0;
    const ramp = this._weightInterpolant;
    if (this.enabled && ramp) {
      const factor = ramp.evaluate(time)[0];
      weight *= factor;
      if (time > ramp.parameterPositions[1]) {
        this.stopFading();
        if (!factor) this.enabled = false;
      }
    }
    this._effectiveWeight = weight;
    return weight;
  }
  _updateTimeScale(time) {
    let scale = this.paused ? 0 : this.timeScale;
    const ramp = this._timeScaleInterpolant;
    if (!this.paused && ramp) {
      scale *= ramp.evaluate(time)[0];
      if (time > ramp.parameterPositions[1]) {
        this.stopWarping();
        if (scale === 0) this.paused = true;
        else this.timeScale = scale;
      }
    }
    this._effectiveTimeScale = scale;
    return scale;
  }
  _setEndings(start, end) {
    const settings = this._interpolantSettings;
    if (this.loop === LoopPingPong) settings.endingStart = settings.endingEnd = ZeroSlopeEnding;
    else {
      settings.endingStart = !start ? WrapAroundEnding : this.zeroSlopeAtStart ? ZeroSlopeEnding : ZeroCurvatureEnding;
      settings.endingEnd = !end ? WrapAroundEnding : this.zeroSlopeAtEnd ? ZeroSlopeEnding : ZeroCurvatureEnding;
    }
    for (const interpolant of this._interpolants) if (interpolant instanceof CubicInterpolant) interpolant._cachedIndex = 0;
  }
  _updateTime(delta) {
    const duration = this._clip.duration, once = this.loop === LoopOnce, pingPong = this.loop === LoopPingPong;
    const forward = delta > 0;
    let time = this.time + delta, count = this._loopCount;
    // A looping single-key pose has no time interval to wrap or count.
    if (duration === 0 && !once && this.repetitions === Infinity) return this.time = 0;
    if (delta === 0) return pingPong && count >= 0 && (count & 1) ? duration-time : time;
    if (count === -1) {
      if (once || forward) count = 0;
      this._setEndings(once || forward || this.repetitions === 0,once || !forward || this.repetitions === 0);
    }
    if (time >= duration || time < 0) {
      const loopDelta = duration > 0 ? Math.floor(time/duration) : 0;
      const nextCount = count + Math.abs(loopDelta);
      if (once || nextCount >= this.repetitions || duration <= 0) {
        time = forward ? duration : 0;
        if (!once && duration > 0) count = Math.max(0,this.repetitions-1);
        if (this.clampWhenFinished) this.paused = true;
        else this.enabled = false;
        this._loopCount = count;
        this.time = time;
        this._mixer.dispatchEvent({type:'finished',action:this,direction:forward ? 1 : -1});
      } else {
        time -= loopDelta*duration;
        count = nextCount;
        const last = this.repetitions-count === 1;
        this._setEndings(last && !forward,last && forward);
        this._loopCount = count;
        this.time = time;
        this._mixer.dispatchEvent({type:'loop',action:this,loopDelta});
      }
    } else {
      this._loopCount = count;
      this.time = time;
    }
    return pingPong && count >= 0 && (count & 1) ? duration-time : time;
  }
  _update(time, delta, direction, index) {
    if (!this.enabled) { this._effectiveWeight = 0; return; }
    if (this._startTime !== null) {
      const elapsed = time-this._startTime;
      if (!direction || elapsed*direction < 0) delta = 0;
      else { this._startTime = null; delta = elapsed; }
    }
    const clipTime = this._updateTime(delta*this._updateTimeScale(time));
    const weight = this._updateWeight(time);
    if (weight <= 0 || !this.isScheduled()) return;
    for (let i = 0; i < this._interpolants.length; i++) {
      this._interpolants[i].evaluate(clipTime);
      const binding = this._propertyBindings[i];
      if (this.blendMode === AdditiveAnimationBlendMode) binding.accumulateAdditive(weight);
      else binding.accumulate(index,weight);
    }
  }
}

export class AnimationMixer extends EventDispatcher {
  time = 0;
  timeScale = 1;
  _accuIndex = 0;
  _actions = new Set();
  _activeActions = new Set();
  _frameActions = null;
  _bindingsByRoot = new Map();
  _activeBindings = new Set();
  _freeControls = [];
  _controlCount = 0;
  constructor(root) {
    super();
    this._root = root;
    const mixer = this;
    this.stats = {
      actions:{get total() { return mixer._actions.size; }, get inUse() { return mixer._activeActions.size; }},
      bindings:{
        get total() { let total = 0; for (const map of mixer._bindingsByRoot.values()) total += map.size; return total; },
        get inUse() { return mixer._activeBindings.size; }
      },
      controlInterpolants:{get total() { return mixer._controlCount; }, get inUse() { return mixer._controlCount-mixer._freeControls.length; }}
    };
  }
  getRoot() { return this._root; }
  _lendControlInterpolant() {
    if (this._freeControls.length) return this._freeControls.pop();
    this._controlCount++;
    return new LinearInterpolant(new Float32Array(2),new Float32Array(2),1);
  }
  _resolveClip(clip, root) {
    if (typeof clip !== 'string') return clip;
    const named = findByName(root,clip);
    if (named) return named;
    for (const action of this._actions) {
      const known = action.getClip();
      if (known.uuid === clip || (action.getRoot() === root && known.name === clip)) return known;
    }
    return null;
  }
  clipAction(clip, optionalRoot, blendMode) {
    const root = optionalRoot ?? this._root;
    clip = this._resolveClip(clip,root);
    if (!clip) return null;
    blendMode ??= clip.blendMode ?? NormalAnimationBlendMode;
    for (const action of this._actions) {
      if (action.getClip() === clip && action.getRoot() === root && action.blendMode === blendMode) return action;
    }
    const action = new AnimationAction(this,clip,optionalRoot,blendMode);
    this._cacheAction(action);
    return action;
  }
  existingAction(clip, optionalRoot) {
    const root = optionalRoot ?? this._root;
    clip = this._resolveClip(clip,root);
    let found = null;
    for (const action of this._actions) if (action.getClip() === clip && action.getRoot() === root) found = action;
    return found;
  }
  _cacheAction(action) {
    const root = action.getRoot();
    const paths = this._bindingsByRoot.get(root) ?? new Map();
    // Reject malformed paths before acquiring any references or group subscriptions.
    const parsed = action._tracks.map(t => paths.has(t.name) ? null : PropertyBinding.parseTrackName(t.name));
    this._bindingsByRoot.set(root,paths);
    action._propertyBindings = action._tracks.map((track,i) => {
      let property = paths.get(track.name);
      const interpolant = action._interpolants[i];
      if (!property) {
        const binding = PropertyBinding.create(root,track.name,parsed[i]);
        property = new PropertyMixer(binding,track.ValueTypeName,interpolant.valueSize);
        paths.set(track.name,property);
      }
      property.referenceCount++;
      interpolant.resultBuffer = property.buffer;
      return property;
    });
    this._actions.add(action);
  }
  _activateAction(action) {
    if (action.isScheduled()) return;
    if (!this._actions.has(action)) this._cacheAction(action);
    for (const property of action._propertyBindings) {
      if (property.useCount++ === 0) {
        property.saveOriginalState();
        this._activeBindings.add(property);
      }
    }
    this._activeActions.add(action);
    this._frameActions = null;
  }
  _deactivateAction(action) {
    if (!this._activeActions.delete(action)) return;
    this._frameActions = null;
    for (const property of action._propertyBindings) {
      if (--property.useCount === 0) {
        property.restoreOriginalState();
        this._activeBindings.delete(property);
      }
    }
  }
  stopAllAction() {
    for (const action of this._activeActions) action.stop();
    return this;
  }
  update(deltaTime) {
    const delta = deltaTime*this.timeScale, direction = Math.sign(delta);
    this.time += delta;
    this._accuIndex ^= 1;
    // Event listeners can change membership. Reuse this snapshot until that happens.
    const actions = this._frameActions ??= Array.from(this._activeActions);
    for (const action of actions) {
      if (action.isScheduled()) action._update(this.time,delta,direction,this._accuIndex);
    }
    for (const property of this._activeBindings) property.apply(this._accuIndex);
    return this;
  }
  setTime(seconds) {
    this.time = 0;
    for (const action of this._actions) { action.time = 0; action._loopCount = -1; }
    return this.update(seconds);
  }
  _uncache(action) {
    this._deactivateAction(action);
    action.stopFading().stopWarping();
    this._actions.delete(action);
    const root = action.getRoot(), paths = this._bindingsByRoot.get(root);
    for (const property of action._propertyBindings) {
      if (--property.referenceCount !== 0) continue;
      const binding = property.binding;
      paths.delete(binding.path);
      binding.unbind();
      if (root.isAnimationObjectGroup) root.unsubscribe_(binding.path);
    }
    if (!paths.size) this._bindingsByRoot.delete(root);
    action._propertyBindings = [];
    for (const interpolant of action._interpolants) interpolant.resultBuffer = null;
  }
  uncacheAction(clip, optionalRoot) {
    const action = this.existingAction(clip,optionalRoot);
    if (action) this._uncache(action);
  }
  uncacheClip(clip) {
    clip = this._resolveClip(clip,this._root);
    for (const action of this._actions) if (action.getClip() === clip) this._uncache(action);
  }
  uncacheRoot(root) {
    for (const action of this._actions) if (action.getRoot() === root) this._uncache(action);
  }
}
