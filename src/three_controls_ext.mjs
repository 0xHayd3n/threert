import { BufferAttribute, BufferGeometry, DoubleSide, Group, Line, LineBasicMaterial, Matrix4, Mesh,
  MeshBasicMaterial, Plane, Quaternion, Raycaster, Vector3 } from './scene.impl.mjs';
import { OrbitControls } from './controls.mjs';
import { EventDispatcher, MathUtils } from './three_core_utils.mjs';
import { MOUSE, TOUCH } from './three_constants.mjs';
import { previewGeometry } from './fallback_geometry.mjs';

const axes = ['X','Y','Z'];
const unit = {X:new Vector3(1,0,0), Y:new Vector3(0,1,0), Z:new Vector3(0,0,1)};
const column = (m,i) => new Vector3().fromArray(m.elements,4*i).normalize();
const position = m => new Vector3().setFromMatrixPosition(m);
const scaled = (v,s) => v.clone().multiplyScalar(s);
const rotation = (axis,angle) => new Quaternion().setFromAxisAngle(axis,angle);
const parentInverse = object => object.parent ? object.parent.matrixWorld.clone().invert() : new Matrix4();
function parentAxis(object,axis) {
  const m = object.parent?.matrixWorld;
  return m ? new Vector3(...axes.map((_,i) => column(m,i).dot(axis))).normalize() : axis;
}
function planeAt(normal,point) { return new Plane(normal,-normal.dot(point)); }
function intersect(ray,plane) {
  const d = plane.normal.dot(ray.direction);
  if (Math.abs(d) < 1e-8) return null;
  const t = -plane.distanceToPoint(ray.origin)/d;
  return t < 0 ? null : ray.at(t);
}
function pointer(event,element) {
  const r = element.getBoundingClientRect();
  return { x:2*(event.clientX-r.left)/(r.width || 1)-1, y:1-2*(event.clientY-r.top)/(r.height || 1), button:event.button };
}
function listen(target,handlers) {
  for (const [type,fn] of Object.entries(handlers)) target.addEventListener(type,fn,{passive:false});
  return () => { for (const [type,fn] of Object.entries(handlers)) target.removeEventListener(type,fn); };
}
function bindPointers(control,element,handlers) {
  const style = element.style, touch = style?.touchAction, cursor = style?.cursor;
  if (style) style.touchAction = 'none';
  const captured = new Set();
  function release(id) {
    if (captured.delete(id) && element.hasPointerCapture?.(id)) element.releasePointerCapture(id);
  }
  function end(e) {
    if (!captured.has(e.pointerId)) return;
    release(e.pointerId);
    handlers.up(e);
  }
  const off = listen(element,{
    contextmenu(e) { if (control.enabled) e.preventDefault(); },
    pointerdown(e) {
      if (!control.enabled || (!handlers.multi && captured.size)) return;
      if (handlers.down(e) === false) return;
      captured.add(e.pointerId); element.setPointerCapture?.(e.pointerId);
    },
    pointermove(e) {
      if (control.enabled && (!captured.size || captured.has(e.pointerId))) handlers.move(e);
    },
    pointerup:end, pointercancel:end, lostpointercapture:end,
    pointerleave(e) { if (!captured.size) handlers.leave?.(e); },
    ...(handlers.wheel && {wheel(e) { if (control.enabled) handlers.wheel(e); }})
  });
  return () => {
    off();
    for (const id of captured) release(id);
    if (style) { style.touchAction = touch; style.cursor = cursor; }
  };
}

export class Controls extends EventDispatcher {
  enabled = true; state = -1; keys = {};
  mouseButtons = { LEFT:null, MIDDLE:null, RIGHT:null }; touches = { ONE:null, TWO:null };
  constructor(object,domElement = null) { super(); this.object = object; this.domElement = domElement; }
  connect(element = this.domElement) { this.disconnect(); this.domElement = element; }
  disconnect() { this._unbind?.(); this._unbind = null; }
  dispose() { this.disconnect(); }
  update(delta) {}
}

// The existing orbit implementation is an EventTarget and emits native Events
// from reset(). Adapt it to the same plain event protocol as the other controls.
export class MapControls extends OrbitControls {
  screenSpacePanning = false; enableDamping = false; dampingFactor = .05;
  mouseButtons = { LEFT:MOUSE.PAN, MIDDLE:MOUSE.DOLLY, RIGHT:MOUSE.ROTATE };
  touches = { ONE:TOUCH.PAN, TWO:TOUCH.DOLLY_ROTATE };
  _points = new Map();
  constructor(camera,domElement = null) {
    super(camera,null);
    this.domElement = domElement;
    if (domElement) this.connect();
  }
  addEventListener(type,fn) { EventDispatcher.prototype.addEventListener.call(this,type,fn); }
  hasEventListener(type,fn) { return EventDispatcher.prototype.hasEventListener.call(this,type,fn); }
  removeEventListener(type,fn) { EventDispatcher.prototype.removeEventListener.call(this,type,fn); }
  dispatchEvent(e) { EventDispatcher.prototype.dispatchEvent.call(this,e instanceof Event ? {type:e.type} : e); }
  get enablePan() { return !this.noPan; } set enablePan(v) { this.noPan = !v; }
  get enableRotate() { return !this.noRotate; } set enableRotate(v) { this.noRotate = !v; }
  get enableZoom() { return !this.noZoom; } set enableZoom(v) { this.noZoom = !v; }
  connect(element = this.domElement) {
    if (!element || this.isDisposed) return;
    this.disconnect(); this.domElement = element;
    const points = this._points;
    this._unbind = bindPointers(this,element,{
      multi:true,
      down:e => {
        if (points.size && e.pointerType !== 'touch') return false;
        if (!points.size) this.dispatchEvent({type:'start'});
        points.set(e.pointerId,e);
      },
      move:e => {
        const prev = points.get(e.pointerId);
        if (!prev) return;
        const r = element.getBoundingClientRect();
        const dx = (e.clientX-prev.clientX)/(r.width || 1), dy = (e.clientY-prev.clientY)/(r.height || 1);
        const other = [...points.values()].find(p => p !== prev);
        if (other && this.enableZoom) {
          const dist = p => Math.hypot(other.clientX-p.clientX,other.clientY-p.clientY);
          if (dist(e) && dist(prev)) this.drag.z += Math.log(dist(prev)/dist(e));
        }
        this.pointer = prev;
        this.move(e,dx/points.size,dy/points.size);
        points.set(e.pointerId,e);
        this.update();
      },
      up:e => {
        points.delete(e.pointerId);
        if (!points.size) { this.pointer = null; this.dispatchEvent({type:'end'}); }
      },
      wheel:e => {
        if (!this.enableZoom) return;
        e.preventDefault(); this.dispatchEvent({type:'start'});
        this.wheel(e); this.update(); this.dispatchEvent({type:'end'});
      }
    });
  }
  disconnect() {
    this._unbind?.(); this._unbind = null;
    this._points.clear(); this.clearInput();
  }
  move(e,dx,dy) {
    const held = e.buttons ?? this.pointer?.buttons;
    const button = held&2 ? 'RIGHT' : held&4 ? 'MIDDLE' : held&1 ? 'LEFT' :
      ['LEFT','MIDDLE','RIGHT'][this.pointer?.button ?? e.button] ?? 'LEFT';
    let mode = this.mouseButtons[button];
    if (e.pointerType === 'touch') mode = this._points.size > 1 ?
      (this.touches.TWO === TOUCH.DOLLY_ROTATE ? MOUSE.ROTATE : MOUSE.PAN) :
      (this.touches.ONE === TOUCH.PAN ? MOUSE.PAN : MOUSE.ROTATE);
    if ((e.ctrlKey || e.metaKey || e.shiftKey) && mode !== MOUSE.DOLLY) mode = mode === MOUSE.PAN ? MOUSE.ROTATE : MOUSE.PAN;
    if (mode === MOUSE.PAN && this.enablePan) this.pan.add(new Vector3(-dx,dy,0));
    if (mode === MOUSE.ROTATE && this.enableRotate) this.drag.add(new Vector3(-dx,-dy,0));
    if (mode === MOUSE.DOLLY && this.enableZoom) this.drag.z += 2*dy;
  }
  update() {
    if (!this.enabled) return false;
    const camera = this.object, eye = camera.position.clone().sub(this.target);
    if (this.drag.length()+this.pan.length() < 1e-6) { camera.lookAt(this.target); return false; }
    const amount = this.enableDamping ? MathUtils.clamp(this.dampingFactor,0,1) : 1;
    const right = camera.up.clone().cross(eye).normalize();
    if (!right.length()) { camera.updateMatrix(); right.copy(column(camera.matrix,0)); }
    if (this.drag.x || this.drag.y) this.rotateEye(eye,right,amount*this.rotateSpeed*Math.PI);
    const zoom = Math.exp(this.drag.z*amount*this.zoomSpeed);
    if (camera.isOrthographicCamera) {
      camera.zoom = MathUtils.clamp(camera.zoom/zoom,this.minZoom,this.maxZoom); camera.updateProjectionMatrix();
    } else if (eye.length()) {
      const radius = MathUtils.clamp(eye.length()*zoom,this.minDistance,this.maxDistance);
      eye.normalize().multiplyScalar(radius);
    }
    const vertical = (this.screenSpacePanning ? eye : camera.up).clone().cross(right).normalize();
    const span = camera.isOrthographicCamera ? (camera.top-camera.bottom)/camera.zoom : 2*eye.length();
    const scale = this.panSpeed*amount*span;
    this.target.add(right.multiplyScalar(this.pan.x*scale)).add(vertical.multiplyScalar(this.pan.y*scale));
    camera.position.copy(this.target).add(eye); camera.lookAt(this.target);
    this.pan.multiplyScalar(1-amount); this.drag.multiplyScalar(1-amount);
    this.dispatchEvent({type:'change'}); return true;
  }
}

export class PointerLockControls extends Controls {
  isLocked = false; minPolarAngle = 0; maxPolarAngle = Math.PI; pointerSpeed = 1;
  constructor(camera,domElement = null) {
    super(camera,domElement);
    if (domElement) this.connect();
  }
  connect(element = this.domElement) {
    super.connect(element);
    if (!element) return;
    const doc = element.ownerDocument ?? globalThis.document;
    const change = () => {
      const locked = doc.pointerLockElement === element;
      if (locked === this.isLocked) return;
      this.isLocked = locked; this.dispatchEvent({type:locked ? 'lock' : 'unlock'});
    };
    this._unbind = listen(doc,{pointerlockchange:change,mousemove:e => this._move(e)});
    change();
  }
  disconnect() { super.disconnect(); this.isLocked = false; }
  lock(unadjustedMovement = false) { return this.domElement?.requestPointerLock({unadjustedMovement}); }
  unlock() { return (this.domElement?.ownerDocument ?? globalThis.document)?.exitPointerLock(); }
  getObject() { return this.object; }
  getDirection(v) { this.object.updateMatrix(); return v.copy(column(this.object.matrix,2)).multiplyScalar(-1); }
  moveForward(distance) {
    if (!this.enabled) return;
    const camera = this.object; camera.updateMatrix();
    camera.position.add(camera.up.clone().cross(column(camera.matrix,0)).normalize().multiplyScalar(distance));
  }
  moveRight(distance) {
    if (!this.enabled) return;
    this.object.updateMatrix(); this.object.position.add(column(this.object.matrix,0).multiplyScalar(distance));
  }
  _move(e) {
    if (!this.enabled || !this.isLocked) return;
    // Scene Euler uses XYZ. Extract and recompose YXZ explicitly for FPS yaw/pitch.
    const camera = this.object; camera.updateMatrix();
    const m = camera.matrix, x = column(m,0), y = column(m,1), z = column(m,2);
    const pole = Math.abs(z.y) >= .9999999;
    const speed = .002*this.pointerSpeed, half = Math.PI/2;
    const yaw = (pole ? Math.atan2(-x.z,x.x) : Math.atan2(z.x,z.z))-(e.movementX || 0)*speed;
    const pitch = MathUtils.clamp(Math.asin(-MathUtils.clamp(z.y,-1,1))-(e.movementY || 0)*speed,
      half-this.maxPolarAngle,half-this.minPolarAngle);
    const roll = pole ? 0 : Math.atan2(x.y,y.y);
    camera.quaternion.copy(rotation(unit.Y,yaw).multiply(rotation(unit.X,pitch)).multiply(rotation(unit.Z,roll))).normalize();
    this.dispatchEvent({type:'change'});
  }
}

const colors = { X:0xff3653, Y:0x8adb32, Z:0x2c8fff, XY:0xffdf44, XZ:0xff55ff, YZ:0x44ffff, XYZ:0xffffff, E:0xffdf44 };
function ring(radius) {
  const points = [];
  for (let i=0;i<=64;i++) {
    const a = i*Math.PI/32;
    points.push(radius*Math.cos(a),radius*Math.sin(a),0);
  }
  return new BufferGeometry().setAttribute('position',new BufferAttribute(new Float32Array(points),3));
}
function basisQuaternion(matrix) {
  const m = new Matrix4();
  for (let i=0;i<3;i++) column(matrix,i).toArray(m.elements,4*i);
  return new Quaternion().setFromRotationMatrix(m).normalize();
}
class TransformHelper extends Group {
  type = 'TransformControlsRoot'; visible = false;
  constructor(controls) {
    super(); this.controls = controls;
    const handle = (name,modes,geometry,line = false) => {
      const params = {color:colors[name],depthTest:false,depthWrite:false,toneMapped:false,side:DoubleSide};
      const node = line ? new Line(geometry,new LineBasicMaterial(params)) : new Mesh(geometry,new MeshBasicMaterial(params));
      node.name = name; node.userData.modes = modes; node.renderOrder = 10000;
      this.add(node); return node;
    };
    const both = ['translate','scale'];
    const box = (x,y,z) => previewGeometry(new BufferGeometry(),0,x,y,z);
    for (const name of axes) {
      const axis = unit[name];
      const shaft = new BufferGeometry().setAttribute('position',new BufferAttribute(new Float32Array([0,0,0,...axis.toArray()]),3));
      handle(name,both,shaft,true);
      const arrow = handle(name,['translate'],previewGeometry(new BufferGeometry(),4,.065,.2,12));
      arrow.position.copy(axis).multiplyScalar(.9);
      if (name === 'X') arrow.rotation.z = -Math.PI/2;
      if (name === 'Z') arrow.rotation.x = Math.PI/2;
      handle(name,['scale'],box(.12,.12,.12)).position.copy(axis);
      const circle = handle(name,['rotate'],ring(1),true);
      if (name === 'X') circle.rotation.y = Math.PI/2;
      if (name === 'Y') circle.rotation.x = Math.PI/2;
    }
    for (const name of ['XY','YZ','XZ']) {
      const panel = handle(name,both,box(...axes.map(k => name.includes(k) ? .2 : .01)));
      panel.position.copy(unit[name[0]]).add(unit[name[1]]).multiplyScalar(.28);
      panel.material.transparent = true; panel.material.opacity = .5;
    }
    handle('XYZ',both,box(.15,.15,.15));
    this.screenRing = handle('E',['rotate'],ring(1.2),true);
  }
  updateWorldMatrix(parents,children) {
    const c = this.controls, {camera,object} = c;
    this.visible = !!object;
    if (object) {
      camera.updateWorldMatrix(true,false); object.updateWorldMatrix(true,false);
      this.position.setFromMatrixPosition(object.matrixWorld);
      this.quaternion.copy(c.space === 'local' ? basisQuaternion(object.matrixWorld) : new Quaternion());
      const distance = camera.isOrthographicCamera ? 1 : this.position.distanceTo(position(camera.matrixWorld));
      this.scale.setScalar(c.size*.35*distance/Math.abs(camera.projectionMatrix.elements[5]));
      const inv = new Quaternion(-this.quaternion.x,-this.quaternion.y,-this.quaternion.z,this.quaternion.w);
      this.screenRing.quaternion.copy(inv.multiply(basisQuaternion(camera.matrixWorld)));
      const view = camera.getWorldDirection(new Vector3());
      this.updateMatrix();
      for (const node of this.children) {
        const name = node.name;
        node.visible = node.userData.modes.includes(c.mode) && [...name].every(k => k === 'E' || c['show'+k]);
        // End-on shafts and edge-on planes occlude other handles but have
        // no stable drag projection. Exclude them from drawing and picking.
        if (node.visible && c.mode !== 'rotate' && name.length < 3) {
          const i = name.length === 1 ? axes.indexOf(name) : axes.findIndex(k => !name.includes(k));
          const alignment = Math.abs(column(this.matrix,i).dot(view));
          node.visible = name.length === 1 ? alignment < .999 : alignment > .02;
        }
        node.material.color.set(c.axis === name ? 0xffff00 : colors[name]);
      }
    }
    super.updateWorldMatrix(parents,children);
  }
  dispose() { this.traverse(node => { node.geometry?.dispose(); node.material?.dispose(); }); }
}

function snap(value,step) { return step > 0 ? Math.round(value/step)*step : value; }
export class TransformControls extends Controls {
  axis = null; mode = 'translate'; space = 'world'; size = 1; dragging = false;
  showX = true; showY = true; showZ = true; translationSnap = null; rotationSnap = null; scaleSnap = null;
  _raycaster = new Raycaster();
  constructor(camera,domElement = null) {
    super(undefined,domElement); this.camera = camera;
    this._helper = new TransformHelper(this);
    if (domElement) this.connect();
  }
  connect(element = this.domElement) {
    super.connect(element);
    if (element) this._unbind = bindPointers(this,element,{
      down:e => {
        const p = pointer(e,element); this.pointerHover(p); this.pointerDown(p); return this.dragging;
      },
      move:e => this.dragging ? this.pointerMove(pointer(e,element)) : this.pointerHover(pointer(e,element)),
      leave:() => this._setAxis(null), up:() => this.pointerUp()
    });
  }
  disconnect() { super.disconnect(); this.pointerUp(); }
  dispose() { this.disconnect(); this.detach(); this._helper.dispose(); }
  getHelper() { return this._helper; }
  getRaycaster() { return this._raycaster; }
  getMode() { return this.mode; }
  attach(object) { this.pointerUp(); this.object = object; this.update(); return this; }
  detach() { this.pointerUp(); this.object = undefined; this._helper.visible = false; return this; }
  setMode(value) { this.mode = value; this.update(); return this; }
  setSpace(value) { this.space = value; this.update(); return this; }
  setSize(value) { this.size = value; this.update(); return this; }
  setTranslationSnap(value) { this.translationSnap = value; return this; }
  setRotationSnap(value) { this.rotationSnap = value; return this; }
  setScaleSnap(value) { this.scaleSnap = value; return this; }
  update() { this._helper.updateWorldMatrix(true,true); }
  _setAxis(value) {
    if (this.axis === value) return;
    this.axis = value; this.dispatchEvent({type:'change'});
  }
  pointerHover(p) {
    if (!this.enabled || !this.object || this.dragging) return;
    this.update();
    const caster = this._raycaster.setFromCamera(p,this.camera);
    caster.params.Line.threshold = this._helper.scale.x*.055;
    this._setAxis(caster.intersectObject(this._helper)[0]?.object.name ?? null);
  }
  pointerDown(p) {
    if (!this.enabled || this.dragging || !this.object || (p.button != null && p.button !== 0)) return;
    if (!this.axis) this.pointerHover(p);
    const {axis,object,mode,camera} = this;
    if (!axis || (axis === 'E' && mode !== 'rotate')) return;
    this.update();
    const center = position(object.matrixWorld), view = camera.getWorldDirection(new Vector3()).multiplyScalar(-1);
    const basis = Object.fromEntries(axes.map((k,i) => [k,column(this._helper.matrixWorld,i)]));
    const selected = axes.filter(k => axis.includes(k));
    let normal = view, turn, tangent;
    if (mode === 'rotate') {
      turn = basis[axis] ?? view;
      // An edge-on rotation ring has no stable ray intersection. Use the
      // tangent on the camera-facing plane instead of dividing by zero.
      if (Math.abs(turn.dot(view)) < .08) tangent = turn.clone().cross(view).normalize();
      else normal = turn;
    } else if (selected.length === 1) {
      const a = basis[axis];
      normal = view.clone().sub(scaled(a,view.dot(a))).normalize();
    } else if (selected.length === 2) normal = basis[axes.find(k => !axis.includes(k))];
    const plane = planeAt(normal,center);
    const hit = intersect(this._raycaster.setFromCamera(p,camera).ray,plane);
    if (!hit) return;
    this._drag = { center, plane, start:hit.sub(center), turn, tangent, basis, selected, mode,
      radius:this._helper.scale.x, inverse:parentInverse(object), rotation:object.quaternion.clone(),
      scale:object.scale.clone(), localAxes:axes.map((_,i) => column(object.matrixWorld,i)) };
    this.dragging = true;
    this.dispatchEvent({type:'dragging-changed',value:true}); this.dispatchEvent({type:'mouseDown',mode});
  }
  pointerMove(p) {
    if (!this.enabled || !this.dragging || !this.object) return;
    const d = this._drag, hit = intersect(this._raycaster.setFromCamera(p,this.camera).ray,d.plane);
    if (!hit) return;
    const end = hit.sub(d.center), delta = end.clone().sub(d.start);
    if (d.mode === 'translate') {
      const next = d.center.clone();
      for (const k of d.selected) {
        const axis = d.basis[k], base = d.center.dot(axis);
        next.add(scaled(axis,snap(base+delta.dot(axis),this.translationSnap)-base));
      }
      this.object.position.copy(next.applyMatrix4(d.inverse));
    } else if (d.mode === 'rotate') {
      const angle = d.tangent ? delta.dot(d.tangent)/d.radius :
        Math.atan2(d.turn.dot(d.start.clone().cross(end)),d.start.dot(end));
      const q = rotation(parentAxis(this.object,d.turn),snap(angle,this.rotationSnap));
      this.object.quaternion.copy(q.multiply(d.rotation)).normalize();
    } else this._scale(d,end,delta);
    this.update();
    this.dispatchEvent({type:'change'}); this.dispatchEvent({type:'objectChange'});
  }
  _scale(d,end,delta) {
    const uniform = d.selected.length === 3;
    const factors = d.selected.map(k => {
      const axis = d.basis[k], from = uniform ? d.start.length() : d.start.dot(axis);
      const to = uniform ? end.length()*(end.dot(d.start)<0 ? -1 : 1) : end.dot(axis);
      return Math.abs(from) > 1e-7 ? to/from : 1+(uniform ? delta.length() : delta.dot(axis))/d.radius;
    });
    // A rotated object's TRS cannot store shear. Measure each transformed
    // local basis vector to express the selected world stretch as local scale.
    d.localAxes.forEach((local,i) => {
      const key = axes[i].toLowerCase(), stretched = local.clone();
      let affected = false;
      d.selected.forEach((k,j) => {
        const direction = d.basis[k], projection = local.dot(direction);
        if (Math.abs(projection) > 1e-6) {
          affected = true; stretched.add(scaled(direction,projection*(factors[j]-1)));
        }
      });
      if (!affected) return;
      const value = d.scale[key]*stretched.length()*(local.dot(stretched)<0 ? -1 : 1);
      this.object.scale[key] = snap(value,this.scaleSnap) || this.scaleSnap || 1e-8;
    });
  }
  pointerUp(p) {
    if (p?.button != null && p.button !== 0) return;
    if (this.dragging) {
      this.dispatchEvent({type:'mouseUp',mode:this._drag.mode});
      this._drag = null; this.dragging = false;
      this.dispatchEvent({type:'dragging-changed',value:false});
    }
    this._setAxis(null);
  }
}

export class DragControls extends Controls {
  recursive = true; transformGroup = false; rotateSpeed = 1; raycaster = new Raycaster();
  _hovered = null;
  mouseButtons = {LEFT:MOUSE.PAN,MIDDLE:null,RIGHT:MOUSE.ROTATE};
  touches = {ONE:TOUCH.PAN,TWO:null};
  constructor(objects,camera,domElement = null) {
    super(camera,domElement); this.objects = objects;
    if (domElement) this.connect();
  }
  getObjects() { return this.objects; }
  setObjects(objects) { this.objects = objects; return this; }
  getRaycaster() { return this.raycaster; }
  activate() { this.connect(); }
  deactivate() { this.disconnect(); }
  connect(element = this.domElement) {
    super.connect(element);
    if (element) this._unbind = bindPointers(this,element,{
      down:e => this._down(pointer(e,element)), move:e => this._move(pointer(e,element)),
      up:() => this._up(), leave:() => this._hover(null)
    });
  }
  disconnect() { this._up(); this._hover(null); super.disconnect(); }
  _pick(p) {
    const hit = this.raycaster.setFromCamera(p,this.object).intersectObjects(this.objects,this.recursive)[0];
    if (!hit) return null;
    let picked = hit.object;
    if (this.transformGroup) while (picked.parent && !this.objects.includes(picked)) picked = picked.parent;
    return picked;
  }
  _hover(object) {
    if (object === this._hovered) return;
    if (this._hovered) this.dispatchEvent({type:'hoveroff',object:this._hovered});
    this._hovered = object;
    if (this.domElement?.style) this.domElement.style.cursor = object ? 'pointer' : 'auto';
    if (object) this.dispatchEvent({type:'hoveron',object});
  }
  _down(p) {
    const action = this.mouseButtons[['LEFT','MIDDLE','RIGHT'][p.button ?? 0]];
    if (action == null) return false;
    const object = this._pick(p);
    if (!object) return false;
    const center = position(object.matrixWorld), plane = planeAt(this.object.getWorldDirection(new Vector3()),center);
    const hit = intersect(this.raycaster.ray,plane);
    if (!hit) return false;
    this._drag = {object,action,plane,offset:hit.sub(center),inverse:parentInverse(object),prev:p};
    if (this.domElement.style) this.domElement.style.cursor = 'move';
    this.dispatchEvent({type:'dragstart',object});
  }
  _move(p) {
    if (!this._drag) return this._hover(this._pick(p));
    const {object,action,prev,plane,offset,inverse} = this._drag;
    if (action === MOUSE.ROTATE) {
      const m = this.object.matrixWorld;
      const dx = rotation(parentAxis(object,column(m,1)),(p.x-prev.x)*this.rotateSpeed);
      const dy = rotation(parentAxis(object,column(m,0)),(prev.y-p.y)*this.rotateSpeed);
      object.quaternion.copy(dx.multiply(dy).multiply(object.quaternion)).normalize();
      this._drag.prev = p;
    } else {
      const hit = intersect(this.raycaster.setFromCamera(p,this.object).ray,plane);
      if (!hit) return;
      object.position.copy(hit.sub(offset).applyMatrix4(inverse));
    }
    this.dispatchEvent({type:'drag',object});
  }
  _up() {
    if (!this._drag) return;
    const {object} = this._drag; this._drag = null;
    if (this.domElement.style) this.domElement.style.cursor = this._hovered ? 'pointer' : 'auto';
    this.dispatchEvent({type:'dragend',object});
  }
}
