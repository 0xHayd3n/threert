export type Vec2Like = readonly [number, number] | Float32Array | { readonly x: number; readonly y: number };
export type Vec3Like = readonly [number, number, number] | Float32Array | { readonly x: number; readonly y: number; readonly z: number };
export type QuatLike = readonly [number, number, number, number] | Float32Array | { readonly x: number; readonly y: number; readonly z: number; readonly w: number };

export type BodyKindName = 'dynamic' | 'static' | 'kinematic';
export type BodyKindInput = 0 | 1 | 2 | BodyKindName;
export type ClothPinModeName = 'none' | 'top' | 'topRow' | 'corners' | 'left' | 'leftEdge';
export type ClothPinModeInput = 0 | 1 | 2 | 3 | ClothPinModeName;

export interface PhysicsWasmExports {
  readonly memory: WebAssembly.Memory;
  __wasm_call_ctors?: () => void;
  __blood_last_trap_ptr?: () => number;
  blood_alloc(bytes: number, alignment: number): number;
  blood_free(ptr: number, bytes: number): void;
  phys3d_create(gx: number, gy: number, gz: number, maxBodies: number, maxContacts: number): bigint;
  phys3d_destroy(h: bigint): number;
  phys3d_step(h: bigint, dt: number, iterations: number, outPtr: number, outLen: number): number;
  phys2d_create(gx: number, gy: number, maxBodies: number, maxContacts: number, maxJoints: number): bigint;
  phys2d_destroy(h: bigint): number;
  phys2d_step(h: bigint, dt: number, outPtr: number, outLen: number): number;
  [symbol: string]: WebAssembly.ExportValue | undefined;
}

export interface InitPhysicsOptions {
  required?: boolean;
}

export type PhysicsWasmSource =
  | string
  | URL
  | ArrayBuffer
  | ArrayBufferView
  | WebAssembly.Module
  | PhysicsWasmExports;

export declare let physicsEngine: PhysicsWasmExports | null;

export declare const BodyKind: Readonly<{ DYNAMIC: 0; STATIC: 1; KINEMATIC: 2 }>;
export declare const DofLock: Readonly<{ NONE: 0; X: 1; Y: 2; Z: 4; ALL: 7 }>;
export declare const SweepShapeKind: Readonly<{ SPHERE: 0; CIRCLE: 0; BOX: 1; CAPSULE: 2 }>;
export declare const ClothPinMode: Readonly<{ NONE: 0; TOP_ROW: 1; CORNERS: 2; LEFT_EDGE: 3 }>;
export declare const HitKind: Readonly<{ NONE: 0; BODY: 1; COLLIDER: 2 }>;

export declare function isPhysicsReady(): boolean;
export declare function getCompiledPhysicsModule(): WebAssembly.Module | null;
export declare function ensureCompiledPhysicsModule(wasmInput?: PhysicsWasmSource): Promise<WebAssembly.Module | null>;
export declare function initPhysicsEngine(wasmInput?: PhysicsWasmSource, options?: InitPhysicsOptions): Promise<PhysicsWasmExports | null>;

export interface Object3DTransformLike {
  position?: { set(x: number, y: number, z: number): unknown };
  quaternion?: { set(x: number, y: number, z: number, w: number): unknown };
}

export interface Physics3DStepStats {
  bodies: number;
  active: number;
  bodyContacts: number;
  worldContacts: number;
}

export interface BodyState3D {
  position: [number, number, number];
  rotation: [number, number, number, number];
  velocity: [number, number, number];
  angularVelocity: [number, number, number];
  sleeping: boolean;
}

export interface RaycastHit3D {
  id: bigint;
  kind: number;
  distance: number;
  point: [number, number, number];
  normal: [number, number, number];
}

export interface Body3DOptions {
  position?: Vec3Like;
  rotation?: QuatLike;
  velocity?: Vec3Like;
  angularVelocity?: Vec3Like;
  mass?: number;
  kind?: BodyKindInput;
  bullet?: boolean;
  friction?: number;
  restitution?: number;
  gravityScale?: number;
  linearDofLock?: number;
  angularDofLock?: number;
}

export interface Sphere3DOptions extends Body3DOptions {
  radius?: number;
}

export interface Box3DOptions extends Body3DOptions {
  halfExtents?: Vec3Like;
}

export interface Capsule3DOptions extends Body3DOptions {
  radius?: number;
  halfHeight?: number;
}

export interface Cylinder3DOptions extends Body3DOptions {
  radius?: number;
  halfHeight?: number;
}

export interface TriMesh3DOptions {
  position?: Vec3Like;
  rotation?: QuatLike;
}

export interface Character3DOptions {
  position?: Vec3Like;
  radius?: number;
  height?: number;
  maxSlopeDeg?: number;
  stepHeight?: number;
  jumpSpeed?: number;
  moveSpeed?: number;
  gravity?: number;
}

export interface CharacterInput3D {
  moveX?: number;
  moveZ?: number;
  jump?: boolean;
  crouch?: boolean;
}

export interface CharacterOutput3D {
  position: [number, number, number];
  velocity: [number, number, number];
  grounded: boolean;
  onSlope: boolean;
  crouching: boolean;
}

export interface Ragdoll3DOptions {
  position?: Vec3Like;
  scale?: number;
}

export interface ClothGrid3DOptions {
  origin?: Vec3Like;
  cols?: number;
  rows?: number;
  spacing?: number;
  totalMass?: number;
  pinMode?: ClothPinModeInput;
}

export interface ClothRope3DOptions {
  start?: Vec3Like;
  end?: Vec3Like;
  segments?: number;
  totalMass?: number;
  pinStart?: boolean;
}

export interface ClothStep3DOptions {
  gravity?: Vec3Like;
  wind?: Vec3Like;
  substeps?: number;
  collideWorld?: boolean;
}

export interface PhysicsWorld3DOptions {
  gravity?: Vec3Like;
  maxBodies?: number;
  maxContacts?: number;
  sleepEnabled?: boolean;
  tgsEnabled?: boolean;
  speculativeMargin?: number;
  engine?: PhysicsWasmExports;
}

export declare class CharacterState3D {
  readonly slot: number;
  readonly isDisposed: boolean;
  step(input?: CharacterInput3D, dt?: number): CharacterOutput3D | null;
  getState(): CharacterOutput3D | null;
  setPosition(pos: Vec3Like): boolean;
  dispose(): void;
}

export declare class Ragdoll3D {
  readonly slot: number;
  readonly isDisposed: boolean;
  readonly limbCount: number;
  readonly jointCount: number;
  isAlive(): boolean;
  activateDynamic(inheritVelocity?: boolean): boolean;
  deactivateKinematic(): boolean;
  applyLimbImpulse(limbIndex: number, impulse: Vec3Like): boolean;
  readLimbTransforms(out?: Float32Array): Float32Array;
  dispose(): void;
}

export declare class Cloth3D {
  readonly slot: number;
  readonly isDisposed: boolean;
  readonly particleCount: number;
  pin(index: number): boolean;
  unpin(index: number, mass?: number): boolean;
  setPinnedPosition(index: number, pos: Vec3Like): boolean;
  attachPinToBody(index: number, bodyId: bigint, localOffset?: Vec3Like): boolean;
  step(dt?: number, options?: ClothStep3DOptions): boolean;
  readPositions(out?: Float32Array): Float32Array;
  dispose(): void;
}

export declare class PhysicsWorld3D {
  constructor(options?: PhysicsWorld3DOptions);
  readonly handle: bigint;
  readonly isDisposed: boolean;
  readonly bodyCount: number;
  readonly contactCount: number;
  readonly islandCount: number;
  readonly jointCount: number;
  setGravity(gravity: Vec3Like): boolean;
  setSleepEnabled(enabled: boolean): boolean;
  setTgsEnabled(enabled: boolean): boolean;
  setSpeculativeMargin(margin: number): boolean;
  step(dt?: number, iterations?: number): Physics3DStepStats;
  clear(): boolean;
  registerConvexHull(pointsXyz: ArrayLike<number>): number;
  addTriMesh(vertsXyz: ArrayLike<number>, indices: ArrayLike<number>, options?: TriMesh3DOptions): bigint;
  addHeightfield(cols: number, rows: number, cellSize: number, heights: ArrayLike<number>, origin?: Vec3Like): bigint;
  addSphere(opts?: Sphere3DOptions): bigint;
  addBox(opts?: Box3DOptions): bigint;
  addCapsule(opts?: Capsule3DOptions): bigint;
  addCylinder(opts?: Cylinder3DOptions): bigint;
  addConvexHull(hullSlot: number, opts?: Body3DOptions): bigint;
  removeBody(id: bigint): boolean;
  isAlive(id: bigint): boolean;
  isSleeping(id: bigint): boolean;
  setBullet(id: bigint, enabled: boolean): boolean;
  wakeBody(id: bigint): boolean;
  wakeAll(): boolean;
  setPosition(id: bigint, pos: Vec3Like): boolean;
  setRotation(id: bigint, quat: QuatLike): boolean;
  setVelocity(id: bigint, vel: Vec3Like): boolean;
  setAngularVelocity(id: bigint, angVel: Vec3Like): boolean;
  setGravityScale(id: bigint, scale: number): boolean;
  setDofLocks(id: bigint, linearMask?: number, angularMask?: number): boolean;
  applyForce(id: bigint, force: Vec3Like): boolean;
  applyImpulse(id: bigint, impulse: Vec3Like): boolean;
  applyTorque(id: bigint, torque: Vec3Like): boolean;
  applyTorqueImpulse(id: bigint, impulse: Vec3Like): boolean;
  applyImpulseAtPoint(id: bigint, impulse: Vec3Like, worldPoint: Vec3Like): boolean;
  getBodyState(id: bigint): BodyState3D | null;
  readTransforms(bodyIds: BigUint64Array | readonly bigint[], out?: Float32Array): Float32Array;
  syncObject3Ds(bodyIds: BigUint64Array | readonly bigint[], objects: readonly (Object3DTransformLike | null | undefined)[], scratch?: Float32Array): number;
  addDistanceJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like, restLength: number): bigint;
  addSpringJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like, restLength: number, stiffness: number, damping: number): bigint;
  addBallSocketJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like): bigint;
  addHingeJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like, axisA?: Vec3Like, axisB?: Vec3Like): bigint;
  addFixedJoint(bodyA: bigint, bodyB: bigint, anchorA?: Vec3Like, anchorB?: Vec3Like): bigint;
  addSliderJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like, axis?: Vec3Like, lower?: number, upper?: number): bigint;
  addSwingTwistJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec3Like, anchorB: Vec3Like, axis?: Vec3Like, swingY?: number, swingZ?: number, twistLower?: number, twistUpper?: number): bigint;
  removeJoint(id: bigint): boolean;
  raycast(origin: Vec3Like, direction: Vec3Like, maxDist?: number): RaycastHit3D | null;
  sphereCast(origin: Vec3Like, radius: number, direction: Vec3Like, maxDist?: number): RaycastHit3D | null;
  queryAabb(min: Vec3Like, max: Vec3Like, maxResults?: number): BigUint64Array;
  createCharacter(opts?: Character3DOptions): CharacterState3D;
  spawnHumanoidRagdoll(opts?: Ragdoll3DOptions): Ragdoll3D;
  createClothGrid(opts?: ClothGrid3DOptions): Cloth3D;
  createClothRope(opts?: ClothRope3DOptions): Cloth3D;
  stateChecksum(): bigint;
  captureSnapshot(): Uint8Array;
  restoreSnapshot(bytes: Uint8Array): boolean;
  dispose(): void;
}

export interface CollisionWorld3DOptions {
  maxColliders?: number;
  engine?: PhysicsWasmExports;
}

export type SweepShape3D =
  | { kind?: 'sphere' | 0; radius: number }
  | { kind?: 'box' | 1; halfExtents: Vec3Like }
  | { kind?: 'capsule' | 2; radius: number; halfHeight: number };

export declare class CollisionWorld3D {
  constructor(options?: CollisionWorld3DOptions);
  readonly handle: bigint;
  readonly isDisposed: boolean;
  readonly colliderCount: number;
  registerHull(pointsXyz: ArrayLike<number>): bigint;
  registerTriMesh(vertsXyz: ArrayLike<number>, indices: ArrayLike<number>): bigint;
  registerHeightfield(cols: number, rows: number, cellSize: number, heights: ArrayLike<number>, origin?: Vec3Like): bigint;
  addBox(opts?: { position?: Vec3Like; rotation?: QuatLike; halfExtents?: Vec3Like }): bigint;
  addSphere(opts?: { position?: Vec3Like; radius?: number }): bigint;
  addCapsule(opts?: { position?: Vec3Like; rotation?: QuatLike; radius?: number; halfHeight?: number }): bigint;
  addHull(assetId: bigint, opts?: { position?: Vec3Like; rotation?: QuatLike }): bigint;
  addTriMesh(assetId: bigint, opts?: { position?: Vec3Like; rotation?: QuatLike }): bigint;
  addHeightfield(assetId: bigint, position?: Vec3Like): bigint;
  removeCollider(id: bigint): boolean;
  setTransform(id: bigint, position: Vec3Like, rotation?: QuatLike): boolean;
  sync(): boolean;
  clear(): boolean;
  traceRay(origin: Vec3Like, direction: Vec3Like, maxDist?: number): RaycastHit3D | null;
  traceHull(shape: SweepShape3D, start: Vec3Like, delta: Vec3Like, rotation?: QuatLike): RaycastHit3D | null;
  pointProject(point: Vec3Like): RaycastHit3D | null;
  overlapAabb(min: Vec3Like, max: Vec3Like, maxResults?: number): BigUint64Array;
  dispose(): void;
}

export interface Physics2DStepStats {
  bodies: number;
  active: number;
  totalContacts: number;
  sensors: number;
}

export interface BodyState2D {
  position: [number, number];
  angle: number;
  velocity: [number, number];
  angularVelocity: number;
  sleeping: boolean;
}

export interface RaycastHit2D {
  id: bigint;
  kind: number;
  distance: number;
  point: [number, number];
  normal: [number, number];
}

export interface Body2DOptions {
  position?: Vec2Like;
  angle?: number;
  velocity?: Vec2Like;
  angularVelocity?: number;
  mass?: number;
  kind?: BodyKindInput;
  fixedRotation?: boolean;
  bullet?: boolean;
  friction?: number;
  restitution?: number;
}

export interface Circle2DOptions extends Body2DOptions {
  radius?: number;
}

export interface Box2DOptions extends Body2DOptions {
  halfExtents?: Vec2Like;
}

export interface Capsule2DOptions extends Body2DOptions {
  radius?: number;
  halfHeight?: number;
}

export interface Chain2DOptions {
  closed?: boolean;
  oneSided?: boolean;
}

export interface Character2DOptions {
  position?: Vec2Like;
  radius?: number;
  height?: number;
  maxSlopeDeg?: number;
  snapDistance?: number;
  jumpSpeed?: number;
  moveSpeed?: number;
  gravity?: number;
}

export interface CharacterInput2D {
  moveX?: number;
  jump?: boolean;
  crouch?: boolean;
}

export interface CharacterOutput2D {
  position: [number, number];
  velocity: [number, number];
  grounded: boolean;
  onSlope: boolean;
  crouching: boolean;
}

export interface PhysicsWorld2DOptions {
  gravity?: Vec2Like;
  maxBodies?: number;
  maxContacts?: number;
  maxJoints?: number;
  engine?: PhysicsWasmExports;
}

export declare class CharacterState2D {
  readonly slot: number;
  readonly isDisposed: boolean;
  step(input?: CharacterInput2D, dt?: number): CharacterOutput2D | null;
  getState(): CharacterOutput2D | null;
  setPosition(pos: Vec2Like): boolean;
  dispose(): void;
}

export declare class PhysicsWorld2D {
  constructor(options?: PhysicsWorld2DOptions);
  readonly handle: bigint;
  readonly isDisposed: boolean;
  readonly bodyCount: number;
  readonly awakeCount: number;
  readonly jointCount: number;
  setGravity(gravity: Vec2Like): boolean;
  step(dt?: number): Physics2DStepStats;
  clear(): boolean;
  registerPoly(pointsXy: ArrayLike<number>, radius?: number): number;
  addChain(pointsXy: ArrayLike<number>, options?: Chain2DOptions): bigint;
  addCircle(opts?: Circle2DOptions): bigint;
  addBox(opts?: Box2DOptions): bigint;
  addCapsule(opts?: Capsule2DOptions): bigint;
  addPoly(polySlot: number, opts?: Body2DOptions): bigint;
  removeBody(id: bigint): boolean;
  isAlive(id: bigint): boolean;
  isSleeping(id: bigint): boolean;
  setBullet(id: bigint, enabled: boolean): boolean;
  wakeBody(id: bigint): boolean;
  sleepBody(id: bigint): boolean;
  setPosition(id: bigint, pos: Vec2Like): boolean;
  setAngle(id: bigint, angle: number): boolean;
  setVelocity(id: bigint, vel: Vec2Like): boolean;
  setAngularVelocity(id: bigint, w: number): boolean;
  applyForce(id: bigint, force: Vec2Like): boolean;
  applyImpulse(id: bigint, impulse: Vec2Like): boolean;
  applyTorque(id: bigint, torque: number): boolean;
  getBodyState(id: bigint): BodyState2D | null;
  readTransforms(bodyIds: BigUint64Array | readonly bigint[], out?: Float32Array): Float32Array;
  addDistanceJoint(bodyA: bigint, bodyB: bigint, restLength: number): bigint;
  addSpringJoint(bodyA: bigint, bodyB: bigint, restLength: number, stiffness: number, damping: number): bigint;
  addRevoluteJoint(bodyA: bigint, bodyB: bigint, anchorA?: Vec2Like, anchorB?: Vec2Like): bigint;
  addPrismaticJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec2Like, anchorB: Vec2Like, axis?: Vec2Like): bigint;
  addWeldJoint(bodyA: bigint, bodyB: bigint, anchorA?: Vec2Like, anchorB?: Vec2Like): bigint;
  addRopeJoint(bodyA: bigint, bodyB: bigint, anchorA: Vec2Like, anchorB: Vec2Like, maxLength: number): bigint;
  removeJoint(id: bigint): boolean;
  raycast(origin: Vec2Like, direction: Vec2Like, maxDist?: number): RaycastHit2D | null;
  circleCast(origin: Vec2Like, radius: number, direction: Vec2Like, maxDist?: number): RaycastHit2D | null;
  queryPoint(point: Vec2Like): bigint | null;
  queryAabb(min: Vec2Like, max: Vec2Like, maxResults?: number): BigUint64Array;
  createCharacter(opts?: Character2DOptions): CharacterState2D;
  stateChecksum(): bigint;
  captureSnapshot(): Uint8Array;
  restoreSnapshot(bytes: Uint8Array): boolean;
  dispose(): void;
}

export interface CollisionWorld2DOptions {
  maxColliders?: number;
  engine?: PhysicsWasmExports;
}

export type SweepShape2D =
  | { kind?: 'circle' | 'sphere' | 0; radius: number }
  | { kind?: 'box' | 1; halfExtents: Vec2Like }
  | { kind?: 'capsule' | 2; radius: number; halfHeight: number };

export declare class CollisionWorld2D {
  constructor(options?: CollisionWorld2DOptions);
  readonly handle: bigint;
  readonly isDisposed: boolean;
  readonly colliderCount: number;
  registerPoly(pointsXy: ArrayLike<number>, radius?: number): bigint;
  registerChain(pointsXy: ArrayLike<number>, options?: Chain2DOptions): bigint;
  addBox(opts?: { position?: Vec2Like; angle?: number; halfExtents?: Vec2Like }): bigint;
  addCircle(opts?: { position?: Vec2Like; radius?: number }): bigint;
  addCapsule(opts?: { position?: Vec2Like; angle?: number; radius?: number; halfHeight?: number }): bigint;
  addPoly(assetId: bigint, opts?: { position?: Vec2Like; angle?: number }): bigint;
  addChain(assetId: bigint): bigint;
  removeCollider(id: bigint): boolean;
  setTransform(id: bigint, position: Vec2Like, angle?: number): boolean;
  sync(): boolean;
  clear(): boolean;
  traceRay(origin: Vec2Like, direction: Vec2Like, maxDist?: number): RaycastHit2D | null;
  traceHull(shape: SweepShape2D, start: Vec2Like, delta: Vec2Like, angle?: number): RaycastHit2D | null;
  pointProject(point: Vec2Like): RaycastHit2D | null;
  overlapAabb(min: Vec2Like, max: Vec2Like, maxResults?: number): BigUint64Array;
  dispose(): void;
}
