import { Group, Matrix4, PerspectiveCamera, Vector3, Vector4 } from './scene.impl.mjs';
import { EventDispatcher } from './three_core_utils.mjs';
import { ArrayCamera } from './three_helpers.mjs';
import { WebGLCoordinateSystem, WebGPUCoordinateSystem } from './three_constants.mjs';

const actions = ['selectstart','selectend','select','squeezestart','squeezeend','squeeze'];
const unitScale = new Vector3(1,1,1);
function readTransform(out,transform) {
  if (transform.matrix) return out.fromArray(transform.matrix.elements ?? transform.matrix);
  return out.compose(transform.position,transform.orientation,unitScale);
}
function applyMatrix(node,matrix) {
  node.matrix.copy(matrix);
  node.position.setFromMatrixPosition(matrix);
  node.quaternion.setFromRotationMatrix(matrix).normalize();
  node.updateWorldMatrix(true,false);
}

// Scene groups are intentionally lightweight and do not inherit EventDispatcher.
class TrackedSpace extends Group {
  visible = false; matrixAutoUpdate = false;
  addEventListener(type,fn) { EventDispatcher.prototype.addEventListener.call(this,type,fn); }
  hasEventListener(type,fn) { return EventDispatcher.prototype.hasEventListener.call(this,type,fn); }
  removeEventListener(type,fn) { EventDispatcher.prototype.removeEventListener.call(this,type,fn); }
  dispatchEvent(e) { EventDispatcher.prototype.dispatchEvent.call(this,e); }
  updatePose(pose) {
    this.visible = !!pose;
    if (!pose) return;
    applyMatrix(this,readTransform(this.matrix,pose.transform));
    for (const key of ['linearVelocity','angularVelocity']) {
      this[key === 'linearVelocity' ? 'hasLinearVelocity' : 'hasAngularVelocity'] = !!pose[key];
      if (pose[key]) (this[key] ??= new Vector3()).copy(pose[key]);
    }
  }
}
class Controller {
  ray = new TrackedSpace(); grip = new TrackedSpace(); hand = new TrackedSpace(); source = null;
  constructor() {
    this.hand.joints = {};
    this.hand.inputState = {pinching:false};
  }
  emit(type) {
    for (const space of [this.ray,this.grip,this.hand]) space.dispatchEvent({type,data:this.source});
  }
  connect(source) {
    this.source = source;
    for (const joint of source.hand?.values() ?? []) this.joint(joint.jointName);
    this.emit('connected');
  }
  disconnect() {
    if (!this.source) return;
    this.ray.visible = this.grip.visible = this.hand.visible = false;
    for (const joint of this.hand.children) joint.visible = false;
    this.hand.inputState.pinching = false;
    this.emit('disconnected'); this.source = null;
  }
  joint(name) {
    if (!this.hand.joints[name]) {
      const joint = this.hand.joints[name] = new TrackedSpace();
      joint.name = name; this.hand.add(joint);
    }
    return this.hand.joints[name];
  }
  update(frame,reference) {
    const {source,ray,grip,hand} = this;
    const pose = space => space && frame.getPose(space,reference);
    const gripPose = pose(source.gripSpace);
    grip.updatePose(gripPose);
    ray.updatePose(pose(source.targetRaySpace) ?? gripPose);
    if (ray.visible) ray.dispatchEvent({type:'move',data:source});
    hand.visible = false;
    if (!source.hand) return;
    for (const space of source.hand.values()) {
      const joint = this.joint(space.jointName);
      const p = frame.getJointPose ? frame.getJointPose(space,reference) : pose(space);
      joint.updatePose(p);
      if (p) { joint.jointRadius = p.radius; hand.visible = true; }
    }
    const thumb = hand.joints['thumb-tip'], index = hand.joints['index-finger-tip'];
    if (thumb?.visible && index?.visible) {
      const pinching = thumb.position.distanceTo(index.position) < (hand.inputState.pinching ? .025 : .015);
      if (pinching !== hand.inputState.pinching) {
        hand.inputState.pinching = pinching;
        hand.dispatchEvent({type:pinching ? 'pinchstart' : 'pinchend',handedness:source.handedness});
      }
    }
  }
}

function eyeCamera(index) {
  const camera = new PerspectiveCamera();
  camera.matrixAutoUpdate = false; camera.viewport = new Vector4(); camera.layers.enable(index+1);
  camera._xrPose = new Matrix4();
  return camera;
}
function setProjection(camera,projection) {
  camera.projectionMatrix.fromArray(projection);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.fov = 360/Math.PI*Math.atan(1/projection[5]);
  camera.aspect = projection[5]/projection[0];
}
function setViewerPose(matrix,pose,eyes) {
  if (pose.transform) return readTransform(matrix,pose.transform);
  matrix.copy(eyes[0]._xrPose);
  const center = new Vector3(), point = new Vector3();
  for (const eye of eyes) center.add(point.setFromMatrixPosition(eye._xrPose));
  return matrix.setPosition(center.multiplyScalar(1/eyes.length));
}

// Fit the culling frustum to all eye frusta in viewer space. Using near AND
// far corners accounts for eye separation, off-axis projections and cant.
function fitFrustum(camera,viewer) {
  const eyes = camera.cameras, first = eyes[0];
  camera.depthClip = first.depthClip; camera.coordinateSystem = first.coordinateSystem;
  camera.near = first.near; camera.far = first.far;
  if (eyes.length === 1) return setProjection(camera,first.projectionMatrix.elements);
  const inverse = viewer.clone().invert(), relative = new Matrix4(), p = new Vector3();
  let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity, near = Infinity, far = 0;
  for (const eye of eyes) {
    relative.multiplyMatrices(inverse,eye._xrPose);
    const m = eye.projectionMatrix.elements;
    for (const depth of [eye.near,Number.isFinite(eye.far) ? eye.far : 1e7]) {
      for (const x of [-1,1]) for (const y of [-1,1]) {
        p.set(depth*(x+m[8])/m[0],depth*(y+m[9])/m[5],-depth).applyMatrix4(relative);
        const z = Math.max(1e-6,-p.z);
        left = Math.min(left,p.x/z); right = Math.max(right,p.x/z);
        bottom = Math.min(bottom,p.y/z); top = Math.max(top,p.y/z);
        near = Math.min(near,z); far = Math.max(far,z);
      }
    }
    if (eye.far === Infinity) far = Infinity;
  }
  const w = right-left, h = top-bottom;
  if (!(w > 0 && h > 0 && far > near)) return setProjection(camera,first.projectionMatrix.elements);
  camera.near = near; camera.far = far;
  const z = far === Infinity ? -1 : far/(near-far), gl = camera.depthClip !== 'zero-to-one';
  setProjection(camera,[2/w,0,0,0, 0,2/h,0,0, (right+left)/w,(top+bottom)/h,gl ? 2*z+1 : z,-1,
    0,0,gl ? 2*near*z : near*z,0]);
}

export class WebXRManager extends EventDispatcher {
  enabled = false; isPresenting = false; cameraAutoUpdate = true;
  _controllers = []; _session = null; _frame = null; _layer = null; _binding = null;
  _reference = null; _customReference = null; _referenceType = 'local-floor';
  _scale = 1; _foveation = 1; _loop = undefined; _request = null;
  _camera = new ArrayCamera([eyeCamera(0),eyeCamera(1)]); _viewer = new Matrix4();
  constructor(renderer,gl = null) {
    super(); this._renderer = renderer; this._context = gl;
    this._camera.matrixAutoUpdate = false; this._camera.layers.enable(1); this._camera.layers.enable(2);
  }
  _controller(index) { return this._controllers[index] ??= new Controller(); }
  getController(index) { return this._controller(index).ray; }
  getControllerGrip(index) { return this._controller(index).grip; }
  getHand(index) { return this._controller(index).hand; }
  getCamera() { return this._camera; }
  getSession() { return this._session; }
  getFrame() { return this._frame; }
  getBaseLayer() { return this._layer; }
  getBinding() { return this._binding; }
  getEnvironmentBlendMode() { return this._session?.environmentBlendMode; }
  getReferenceSpaceType() { return this._referenceType; }
  setReferenceSpaceType(type = 'local-floor') { this._referenceType = type; }
  getReferenceSpace() { return this._customReference ?? this._reference; }
  setReferenceSpace(space) { this._customReference = space; }
  getFramebufferScaleFactor() { return this._scale; }
  setFramebufferScaleFactor(factor) { this._scale = factor; }
  getFoveation() { return this._foveation; }
  setFoveation(value) {
    this._foveation = value;
    if (this._layer && 'fixedFoveation' in this._layer) this._layer.fixedFoveation = value;
  }
  _add(source) {
    if (this._controllers.some(c => c?.source === source)) return;
    const index = this._controllers.findIndex(c => !c?.source);
    this._controller(index < 0 ? this._controllers.length : index).connect(source);
  }
  _onSources = e => {
    for (const source of e.removed ?? []) this._controllers.find(c => c?.source === source)?.disconnect();
    for (const source of e.added ?? []) this._add(source);
  };
  _onAction = e => {
    const c = this._controllers.find(c => c?.source === e.inputSource);
    if (!c) return;
    if (e.frame && this.getReferenceSpace()) c.update(e.frame,this.getReferenceSpace());
    c.emit(e.type);
  };
  updateInputSources(frame) {
    const reference = this.getReferenceSpace();
    if (!frame || !reference) return;
    for (const controller of this._controllers) if (controller?.source) controller.update(frame,reference);
  }
  async _createLayer(session) {
    const renderer = this._renderer, impl = renderer?.impl ?? renderer;
    const gpu = impl?.backend === 'webgpu' || impl?.isWebGPURenderer || impl?.capabilities?.isWebGPU;
    const gl = this._context ?? (!gpu && (impl?.gl ?? impl?.getContext?.()));
    if (gl && globalThis.XRWebGLLayer) {
      const attrs = gl.getContextAttributes?.() ?? {};
      if (!attrs.xrCompatible) await gl.makeXRCompatible?.();
      if (this._session !== session) return;
      const layer = new globalThis.XRWebGLLayer(session,gl,{alpha:true,antialias:attrs.antialias ?? true,
        depth:attrs.depth ?? true,stencil:attrs.stencil ?? false,framebufferScaleFactor:this._scale});
      session.updateRenderState({baseLayer:layer});
      return {layer,gl};
    }
    // A custom GPU backend may own its binding and return {layer,binding}.
    // Native XRGPUBinding provides the same per-eye getViewSubImage interface.
    const backend = renderer?.createXRProjectionLayer ? renderer : impl;
    if (backend?.createXRProjectionLayer || (gpu && globalThis.XRGPUBinding)) {
      let layer, binding;
      if (backend?.createXRProjectionLayer) {
        const result = await backend.createXRProjectionLayer(session,{scaleFactor:this._scale});
        layer = result.layer ?? result; binding = result.binding;
      } else {
        binding = new globalThis.XRGPUBinding(session,impl.device);
        layer = binding.createProjectionLayer({scaleFactor:this._scale,colorFormat:binding.getPreferredColorFormat(),depthStencilFormat:'depth24plus'});
      }
      if (this._session !== session) { layer.destroy?.(); return; }
      this._projectionLayer = layer;
      session.updateRenderState({layers:[layer]});
      return {layer,binding,gpu:true};
    }
    return {layer:session.renderState?.baseLayer ?? session.renderState?.layers?.[0],gpu};
  }
  async setSession(session) {
    if (session === this._session) return;
    this._end();
    if (!session) return;
    this._session = session;
    session.addEventListener('end',this._end);
    session.addEventListener('inputsourceschange',this._onSources);
    for (const type of actions) session.addEventListener(type,this._onAction);
    try {
      const state = await this._createLayer(session);
      if (this._session !== session) return;
      const reference = await session.requestReferenceSpace(this._referenceType);
      if (this._session !== session) return;
      this._reference = reference;
      this._layer = state.layer ?? null; this._binding = state.binding ?? null;
      this._gl = state.gl; this._gpu = state.gpu;
      this.setFoveation(this._foveation);
      for (const source of session.inputSources ?? []) this._add(source);
      this.isPresenting = true;
      this._restartLoop(); this.dispatchEvent({type:'sessionstart'});
    } catch (error) {
      if (this._session === session) this._end();
      throw error;
    }
  }
  _end = () => {
    const session = this._session;
    if (!session) return;
    session.removeEventListener('end',this._end);
    session.removeEventListener('inputsourceschange',this._onSources);
    for (const type of actions) session.removeEventListener(type,this._onAction);
    const presenting = this.isPresenting;
    this.isPresenting = false; this._session = null;
    this._projectionLayer?.destroy?.(); this._projectionLayer = null;
    this._frame = this._reference = this._customReference = this._layer = this._binding = this._gl = null;
    this._cameraSource = null; this._hasPose = false; this._near = this._far = undefined;
    for (const camera of this._camera.cameras) camera.xrSubImage = null;
    for (const controller of this._controllers) controller?.disconnect();
    this._restartLoop();
    if (presenting) this.dispatchEvent({type:'sessionend'});
  };
  _updateViews(frame) {
    const pose = frame.getViewerPose(this.getReferenceSpace());
    this._hasPose = !!pose?.views.length;
    if (!this._hasPose) return;
    const eyes = this._camera.cameras, state = this._session.renderState;
    eyes.length = pose.views.length;
    for (let i=0;i<pose.views.length;i++) {
      const view = pose.views[i], eye = eyes[i] ??= eyeCamera(i);
      readTransform(eye._xrPose,view.transform);
      const m = view.projectionMatrix.elements ?? view.projectionMatrix;
      setProjection(eye,m);
      eye.coordinateSystem = this._gpu ? WebGPUCoordinateSystem : WebGLCoordinateSystem;
      eye.depthClip = view.depthClip ?? (this._gpu ? 'zero-to-one' : 'negative-one-to-one');
      const near = m[14]/(m[10]-(eye.depthClip === 'zero-to-one' ? 0 : 1));
      const far = m[10] === -1 ? Infinity : m[14]/(m[10]+1);
      eye.near = state?.depthNear ?? (near > 0 ? near : .1);
      eye.far = state?.depthFar ?? (far > eye.near ? far : 2000);
      eye.xrSubImage = this._binding?.getViewSubImage?.(this._layer,view) ?? null;
      const viewport = eye.xrSubImage?.viewport ?? this._layer?.getViewport?.(view) ?? view.viewport;
      if (viewport) eye.viewport.set(viewport.x,viewport.y,viewport.width,viewport.height);
    }
    setViewerPose(this._viewer,pose,eyes);
    fitFrustum(this._camera,this._viewer);
  }
  updateCamera(camera,frame) {
    if (!this.isPresenting) return;
    if (frame) this._updateViews(frame);
    if (camera) {
      this._cameraSource = camera;
      if (camera.near !== this._near || camera.far !== this._far) {
        this._near = camera.near; this._far = camera.far;
        this._session.updateRenderState?.({depthNear:camera.near,depthFar:camera.far});
      }
    }
    if (!this._hasPose) return;
    const parent = camera?.parent, combined = this._camera;
    parent?.updateWorldMatrix(true,false);
    const world = local => parent ? new Matrix4().multiplyMatrices(parent.matrixWorld,local) : local;
    applyMatrix(combined,world(this._viewer));
    for (const eye of combined.cameras) applyMatrix(eye,world(eye._xrPose));
    if (!camera) return;
    applyMatrix(camera,this._viewer);
    camera.projectionMatrix.copy(combined.projectionMatrix);
    camera.projectionMatrixInverse.copy(combined.projectionMatrixInverse);
    camera.depthClip = combined.depthClip;
    if (camera.isPerspectiveCamera) { camera.fov = combined.fov; camera.zoom = 1; }
    for (const child of camera.children) child.updateMatrixWorld();
  }
  setAnimationLoop(callback) { this._loop = callback; this._restartLoop(); }
  _restartLoop() {
    if (this._request) {
      const {host,id} = this._request; this._request = null;
      host.cancelAnimationFrame?.(id);
    }
    this._schedule();
  }
  _schedule() {
    const host = this.isPresenting ? this._session : globalThis;
    // Keep tracking poses before the application installs a loop. An explicit
    // setAnimationLoop(null) stops scheduling on either host.
    if (this._loop === null || (!this._loop && !this.isPresenting) || this._request || !host.requestAnimationFrame) return;
    const request = this._request = {host};
    request.id = host.requestAnimationFrame((time,frame) => {
      if (this._request !== request) return;
      this._request = null;
      const gl = this._gl, framebuffer = this._layer?.framebuffer;
      const previous = framebuffer && gl?.getParameter?.(gl.FRAMEBUFFER_BINDING);
      try {
        if (this.isPresenting && frame) {
          this._frame = frame; this._updateViews(frame);
          this.updateCamera(this.cameraAutoUpdate ? this._cameraSource : null);
          this.updateInputSources(frame);
          if (framebuffer) gl?.bindFramebuffer?.(gl.FRAMEBUFFER,framebuffer);
        }
        this._loop?.(time,frame);
      } finally {
        if (framebuffer) gl?.bindFramebuffer?.(gl.FRAMEBUFFER,previous ?? null);
        this._frame = null; this._schedule();
      }
    });
  }
  dispose() {
    this.setAnimationLoop(null); this._end(); this._controllers.length = 0;
  }
}
