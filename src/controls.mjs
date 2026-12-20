import { Vector3, Quaternion } from './scene.impl.mjs';

class PointerControls extends EventTarget {
  enabled = true;
  isDisposed = false;
  keysDown = new Set();
  constructor(camera,element) {
    super(); this.object = camera;
    if (element) this.connect(element);
  }
  connect(element) {
    if (this.isDisposed) return;
    this.disconnect(); this.domElement = element;
    const win = element.ownerDocument?.defaultView ?? globalThis;
    this.listeners = new AbortController();
    const on = (target,type,fn) => target.addEventListener(type,fn,{signal:this.listeners.signal,passive:false});
    on(win,'keydown',e => { if (this.enabled && !e.altKey && !e.ctrlKey && !e.metaKey) this.keysDown.add(e.code); });
    on(win,'keyup',e => this.keysDown.delete(e.code));
    on(win,'blur',() => this.clearInput());
    on(element,'contextmenu',e => { if (this.enabled) e.preventDefault(); });
    on(element,'pointerdown',e => {
      if (!this.enabled || this.pointer) return;
      this.pointer = e; element.setPointerCapture?.(e.pointerId); this.dispatchEvent(new Event('start'));
    });
    on(element,'pointermove',e => {
      if (!this.enabled || (this.pointer && this.pointer.pointerId !== e.pointerId)) return;
      const rect = element.getBoundingClientRect();
      const dx = this.pointer ? (e.clientX-this.pointer.clientX)/(rect.width || 1) : 0;
      const dy = this.pointer ? (e.clientY-this.pointer.clientY)/(rect.height || 1) : 0;
      this.move(e,dx,dy,rect);
      if (this.pointer) this.pointer = e;
    });
    const end = e => {
      if (e.pointerId !== this.pointer?.pointerId) return;
      this.pointer = null; this.dispatchEvent(new Event('end'));
    };
    on(element,'pointerup',end); on(element,'pointercancel',end); on(element,'lostpointercapture',end);
    on(element,'pointerleave',() => { if (!this.pointer) this.hover?.set(0,0,0); });
    if (this.wheel) on(element,'wheel',e => { if (this.enabled) { e.preventDefault(); this.wheel(e); } });
    this.touchAction = element.style.touchAction; element.style.touchAction = 'none';
  }
  clearInput() {
    this.keysDown.clear(); this.pointer = null; this.hover?.set(0,0,0); this.drag?.set(0,0,0); this.pan?.set(0,0,0);
  }
  disconnect() {
    this.listeners?.abort(); this.listeners = null;
    const id = this.pointer?.pointerId;
    if (id !== undefined && this.domElement?.hasPointerCapture?.(id)) this.domElement.releasePointerCapture(id);
    this.clearInput();
    if (this.domElement) this.domElement.style.touchAction = this.touchAction;
    this.domElement = null;
  }
  dispose() {
    if (this.isDisposed) return;
    this.enabled = false; this.isDisposed = true; this.disconnect();
  }
  key(a,b) { return Number(this.keysDown.has(a))-Number(this.keysDown.has(b)); }
}
const xAxis = new Vector3(1,0,0), yAxis = new Vector3(0,1,0), zAxis = new Vector3(0,0,1);
export class FlyControls extends PointerControls {
  movementSpeed = 1; rollSpeed = .005; dragToLook = false; autoForward = false;
  hover = new Vector3(); drag = new Vector3();
  move(e,dx,dy,rect) {
    if (this.dragToLook) {
      if (this.pointer) this.drag.add(new Vector3(-dy*Math.PI,-dx*Math.PI,0));
    } else this.hover.set(1-2*(e.clientY-rect.top)/(rect.height || 1),1-2*(e.clientX-rect.left)/(rect.width || 1),0);
  }
  update(delta = 1/60) {
    if (!this.enabled) return;
    const camera = this.object, q = camera.quaternion, speed = this.movementSpeed*delta*(this.keysDown.has('ShiftLeft') ? .1 : 1);
    const move = new Vector3(this.key('KeyD','KeyA'),this.key('KeyR','KeyF'),this.key('KeyS','KeyW'));
    if (!this.dragToLook && this.pointer) move.z += this.pointer.buttons & 1 ? -1 : 1;
    if (this.autoForward && !move.z) move.z = -1;
    const turn = new Vector3(this.key('ArrowUp','ArrowDown'),this.key('ArrowLeft','ArrowRight'),this.key('KeyQ','KeyE'));
    if (!this.dragToLook) turn.add(this.hover);
    turn.multiplyScalar(delta*this.rollSpeed).add(this.drag); this.drag.set(0,0,0);
    if (!turn.length() && !move.length()) return;
    camera.updateMatrix();
    const axis = new Vector3();
    move.toArray().forEach((distance,i) => {
      if (distance) camera.position.add(axis.fromArray(camera.matrix.elements,4*i).normalize().multiplyScalar(speed*distance));
    });
    for (const [axis,a] of [[xAxis,turn.x],[yAxis,turn.y],[zAxis,turn.z]]) if (a) q.multiply(new Quaternion().setFromAxisAngle(axis,a));
    q.normalize(); this.dispatchEvent(new Event('change'));
  }
}
function rotate(v,axis,angle) {
  const c = Math.cos(angle), along = axis.dot(v)*(1-c), cross = new Vector3().crossVectors(axis,v);
  return v.multiplyScalar(c).add(cross.multiplyScalar(Math.sin(angle))).add(axis.clone().multiplyScalar(along));
}
export class TrackballControls extends PointerControls {
  target = new Vector3(); rotateSpeed = 1; zoomSpeed = 1.2; panSpeed = .3;
  noRotate = false; noZoom = false; noPan = false; staticMoving = false; dynamicDampingFactor = .2;
  minDistance = 0; maxDistance = Infinity; minZoom = .01; maxZoom = Infinity;
  keys = ['KeyA','KeyS','KeyD']; drag = new Vector3(); pan = new Vector3();
  constructor(camera,element) {
    super(camera,element); this.saveState();
  }
  saveState() {
    this.target0 = this.target.clone(); this.position0 = this.object.position.clone();
    this.up0 = this.object.up.clone(); this.zoom0 = this.object.zoom;
  }
  reset() {
    this.drag.set(0,0,0); this.pan.set(0,0,0);
    this.target.copy(this.target0); this.object.position.copy(this.position0); this.object.up.copy(this.up0);
    this.object.zoom = this.zoom0; this.object.updateProjectionMatrix(); this.object.lookAt(this.target);
    this.dispatchEvent(new Event('change'));
  }
  handleResize() { /* Pointer events use the live client bounds. */ }
  move(e,dx,dy) {
    if (!this.pointer) return;
    const mode = this.keys.findIndex(k => this.keysDown.has(k));
    const button = mode === -1 ? (e.buttons&4 ? 1 : e.buttons&2 ? 2 : 0) : mode;
    if (button === 1 && !this.noZoom) this.drag.z += dy*2;
    if (button === 2 && !this.noPan) this.pan.add(new Vector3(-dx,dy,0));
    if (button === 0 && !this.noRotate) this.drag.add(new Vector3(-dx,-dy,0));
  }
  wheel(e) { if (!this.noZoom) this.drag.z += Math.sign(e.deltaY)*.08; }
  rotateEye(eye,right,turn) {
    const up = this.object.up;
    rotate(eye,up,this.drag.x*turn);
    rotate(right,up,this.drag.x*turn);
    rotate(eye,right,this.drag.y*turn); rotate(up,right,this.drag.y*turn).normalize();
  }
  update() {
    if (!this.enabled) return;
    const camera = this.object, eye = camera.position.clone().sub(this.target);
    const right = new Vector3().crossVectors(camera.up,eye).normalize();
    const amount = this.staticMoving ? 1 : this.dynamicDampingFactor;
    if (this.drag.length()+this.pan.length() < 1e-6) { camera.lookAt(this.target); return; }
    this.rotateEye(eye,right,amount*this.rotateSpeed*Math.PI);
    const zoom = Math.exp(this.drag.z*amount*this.zoomSpeed);
    if (camera.fov === undefined) {
      camera.zoom = Math.min(this.maxZoom,Math.max(this.minZoom,camera.zoom/zoom)); camera.updateProjectionMatrix();
    } else if (eye.length()) eye.multiplyScalar(Math.min(this.maxDistance,Math.max(this.minDistance,eye.length()*zoom))/eye.length());
    const scale = this.panSpeed*amount*eye.length()*2;
    this.target.add(right.multiplyScalar(this.pan.x*scale)).add(camera.up.clone().multiplyScalar(this.pan.y*scale));
    camera.position.copy(this.target).add(eye); camera.lookAt(this.target);
    this.drag.multiplyScalar(1-amount); this.pan.multiplyScalar(1-amount);
    this.dispatchEvent(new Event('change'));
  }
}

// World-up orbit uses the same input, damping, zoom and pan as the trackball.
export class OrbitControls extends TrackballControls {
  minPolarAngle = 0; maxPolarAngle = Math.PI;
  rotateEye(eye,right,turn) {
    const up = this.object.up;
    rotate(eye,up,this.drag.x*turn);
    rotate(right,up,this.drag.x*turn);
    const polar = Math.acos(Math.max(-1,Math.min(1,eye.dot(up)/(eye.length() || 1))));
    const angle = Math.max(this.minPolarAngle+1e-5,Math.min(this.maxPolarAngle-1e-5,polar-this.drag.y*turn));
    rotate(eye,right,polar-angle);
  }
}
