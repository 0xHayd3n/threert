import { Object3D, Vector3 } from './scene.impl.mjs';
import { Clock } from './three_core_utils.mjs';

let context;
export class AudioContext {
  static getContext() {
    if (context === undefined) {
      const NativeContext = globalThis.AudioContext || globalThis.webkitAudioContext;
      context = new NativeContext();
    }
    return context;
  }
  static setContext(value) { context = value; }
}

function target(param,value,time) {
  if (param.setTargetAtTime) param.setTargetAtTime(value,time,.01);
  else param.value = value;
}
function ramp(node,name,v,time) {
  for (const axis of ['x','y','z']) {
    const param = node[name+axis.toUpperCase()];
    if (param.linearRampToValueAtTime) param.linearRampToValueAtTime(v[axis],time);
    else if (param.setValueAtTime) param.setValueAtTime(v[axis],time);
    else param.value = v[axis];
  }
}

// A listener looks down -Z, whereas a directional sound emits along +Z.
// Normalize the world basis to keep inherited scale out of both directions.
const position = new Vector3(), direction = new Vector3(), up = new Vector3(), basis = new Vector3();
function syncPose(node,matrix,time,localUp) {
  const e = matrix.elements;
  position.setFromMatrixPosition(matrix);
  direction.fromArray(e,8).normalize();
  if (localUp) {
    up.fromArray(e,4).normalize().multiplyScalar(localUp.y)
      .add(basis.fromArray(e,0).normalize().multiplyScalar(localUp.x))
      .add(basis.copy(direction).multiplyScalar(localUp.z)).normalize();
    direction.multiplyScalar(-1);
  }
  if (node.positionX) {
    ramp(node,'position',position,time);
    ramp(node,localUp ? 'forward' : 'orientation',direction,time);
    if (localUp) ramp(node,'up',up,time);
  } else {
    node.setPosition(position.x,position.y,position.z);
    if (localUp) node.setOrientation(direction.x,direction.y,direction.z,up.x,up.y,up.z);
    else node.setOrientation(direction.x,direction.y,direction.z);
  }
}

export class AudioListener extends Object3D {
  type = 'AudioListener'; filter = null; timeDelta = 0;
  _clock = new Clock();
  constructor() {
    super();
    this.context = AudioContext.getContext();
    this.gain = this.context.createGain();
    this.gain.connect(this.context.destination);
  }
  getInput() { return this.gain; }
  getFilter() { return this.filter; }
  removeFilter() { return this.setFilter(null); }
  setFilter(value) {
    if (value === this.filter) return this;
    const out = this.context.destination;
    this.gain.disconnect(this.filter ?? out);
    this.filter?.disconnect(out);
    this.filter = value;
    this.gain.connect(value ?? out);
    value?.connect(out);
    return this;
  }
  getMasterVolume() { return this.gain.gain.value; }
  setMasterVolume(value) { target(this.gain.gain,value,this.context.currentTime); return this; }
  updateMatrixWorld(force) {
    super.updateMatrixWorld(force);
    this.timeDelta = this._clock.getDelta();
    syncPose(this.context.listener,this.matrixWorld,this.context.currentTime+this.timeDelta,this.up);
  }
}

export class Audio extends Object3D {
  type = 'Audio'; autoplay = false; buffer = null; detune = 0;
  loop = false; loopStart = 0; loopEnd = 0; offset = 0; duration = undefined; playbackRate = 1;
  isPlaying = false; hasPlaybackControl = true; sourceType = 'empty'; source = null; filters = [];
  _startedAt = 0; _progress = 0; _connected = false;
  constructor(listener) {
    super();
    this.listener = listener;
    this.context = listener.context;
    this.gain = this.context.createGain();
    this.gain.connect(listener.getInput());
  }
  getOutput() { return this.gain; }
  _replaceSource(type,node) {
    if (this.isPlaying) this.stop();
    if (this._connected) this.disconnect();
    this.hasPlaybackControl = type === 'buffer';
    this._progress = 0;
    this.sourceType = type;
    this.source = node;
    return node ? this.connect() : this;
  }
  setNodeSource(node) { return this._replaceSource('audioNode',node); }
  setMediaElementSource(el) { return this._replaceSource('mediaNode',this.context.createMediaElementSource(el)); }
  setMediaStreamSource(stream) { return this._replaceSource('mediaStreamNode',this.context.createMediaStreamSource(stream)); }
  setBuffer(audioBuffer) {
    this._replaceSource('buffer',null);
    this.buffer = audioBuffer;
    if (this.autoplay) this.play();
    return this;
  }
  play(delay = 0) {
    if (!this.hasPlaybackControl || this.isPlaying) return;
    if (this._connected) this.disconnect();
    const source = this.context.createBufferSource();
    source.buffer = this.buffer;
    source.loop = this.loop; source.loopStart = this.loopStart; source.loopEnd = this.loopEnd;
    source.onended = () => { if (this.source === source) this.onEnded(); };
    this._startedAt = this.context.currentTime+delay;
    source.start(this._startedAt,this.offset+this._progress,this.duration);
    this.source = source; this.isPlaying = true;
    this.setDetune(this.detune);
    target(source.playbackRate,this.playbackRate,this.context.currentTime);
    return this.connect();
  }
  _advance() {
    const now = this.context.currentTime;
    if (now <= this._startedAt) return;
    this._progress += (now-this._startedAt)*this.playbackRate;
    this._startedAt = now;
    const duration = this.duration || this.buffer?.duration;
    if (this.loop && duration) this._progress %= duration;
  }
  pause() {
    if (!this.hasPlaybackControl) return;
    if (this.isPlaying) {
      this._advance();
      this.source.onended = null;
      this.source.stop();
      this.isPlaying = false;
    }
    return this;
  }
  stop(delay = 0) {
    if (!this.hasPlaybackControl) return;
    if (this.source) {
      this.source.onended = null;
      this.source.stop(this.context.currentTime+delay);
    }
    this.isPlaying = false; this._progress = 0;
    return this;
  }
  onEnded() { this.isPlaying = false; this._progress = 0; }
  _route(method) {
    let node = this.source;
    for (const filter of this.filters) { node[method](filter); node = filter; }
    node[method](this.getOutput());
  }
  connect() {
    if (this.source && !this._connected) { this._route('connect'); this._connected = true; }
    return this;
  }
  disconnect() {
    if (this._connected) { this._route('disconnect'); this._connected = false; }
    return this;
  }
  getFilters() { return this.filters; }
  setFilters(value) {
    const connected = this._connected;
    if (connected) this.disconnect();
    this.filters = value ? value.slice() : [];
    return connected ? this.connect() : this;
  }
  getFilter() { return this.filters[0]; }
  setFilter(filter) { return this.setFilters(filter ? [filter] : []); }
  setDetune(value) {
    this.detune = value;
    if (this.isPlaying && this.source.detune) target(this.source.detune,value,this.context.currentTime);
    return this;
  }
  getDetune() { return this.detune; }
  setPlaybackRate(value) {
    if (!this.hasPlaybackControl) return;
    if (this.isPlaying) {
      this._advance();
      target(this.source.playbackRate,value,this.context.currentTime);
    }
    this.playbackRate = value; return this;
  }
  getPlaybackRate() { return this.playbackRate; }
  getLoop() { return this.hasPlaybackControl && this.loop; }
  setLoop(value) {
    if (!this.hasPlaybackControl) return;
    this.loop = value;
    if (this.isPlaying) this.source.loop = value;
    return this;
  }
  setLoopStart(value) { this.loopStart = value; if (this.isPlaying) this.source.loopStart = value; return this; }
  setLoopEnd(value) { this.loopEnd = value; if (this.isPlaying) this.source.loopEnd = value; return this; }
  getVolume() { return this.gain.gain.value; }
  setVolume(value) { target(this.gain.gain,value,this.context.currentTime); return this; }
}

export class PositionalAudio extends Audio {
  constructor(listener) {
    super(listener);
    this.panner = this.context.createPanner();
    this.panner.panningModel = 'HRTF';
    this.panner.connect(this.gain);
    this._pannerConnected = true;
  }
  connect() {
    if (!this._pannerConnected) { this.panner.connect(this.gain); this._pannerConnected = true; }
    return super.connect();
  }
  disconnect() {
    super.disconnect();
    if (this._pannerConnected) { this.panner.disconnect(this.gain); this._pannerConnected = false; }
    return this;
  }
  getOutput() { return this.panner; }
  getRefDistance() { return this.panner.refDistance; }
  setRefDistance(value) { this.panner.refDistance = value; return this; }
  getRolloffFactor() { return this.panner.rolloffFactor; }
  setRolloffFactor(value) { this.panner.rolloffFactor = value; return this; }
  getDistanceModel() { return this.panner.distanceModel; }
  setDistanceModel(value) { this.panner.distanceModel = value; return this; }
  getMaxDistance() { return this.panner.maxDistance; }
  setMaxDistance(value) { this.panner.maxDistance = value; return this; }
  setDirectionalCone(inner,outer,outerGain) {
    this.panner.coneInnerAngle = inner;
    this.panner.coneOuterAngle = outer;
    this.panner.coneOuterGain = outerGain;
    return this;
  }
  updateMatrixWorld(force) {
    super.updateMatrixWorld(force);
    syncPose(this.panner,this.matrixWorld,this.context.currentTime+this.listener.timeDelta);
  }
}

export class AudioAnalyser {
  constructor(audio,fftSize = 2048) {
    this.analyser = audio.context.createAnalyser();
    this.analyser.fftSize = fftSize;
    this.data = new Uint8Array(this.analyser.frequencyBinCount);
    audio.getOutput().connect(this.analyser);
  }
  getFrequencyData() { this.analyser.getByteFrequencyData(this.data); return this.data; }
  getAverageFrequency() {
    const data = this.getFrequencyData();
    let total = 0;
    for (const value of data) total += value;
    return total/data.length;
  }
}
