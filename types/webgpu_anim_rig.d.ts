import type { StorageBuffer, WebGPUDevice } from './index.js';

interface XYZ { x: number; y: number; z: number }

export class SecondOrderDynamics {
  constructor(f?: number, z?: number, r?: number, initial?: number);
  xp: number; y: number; yd: number;
  w2: number; c: number; cr: number;
  tune(f?: number, z?: number, r?: number): this;
  reset(value?: number, vel?: number): this;
  impulse(deltaVel: number): this;
  step(dt: number, x: number, xd?: number | null): number;
}

export class SecondOrderVec3 {
  constructor(f?: number, z?: number, r?: number, x?: number, y?: number, z0?: number);
  x: SecondOrderDynamics;
  y: SecondOrderDynamics;
  z: SecondOrderDynamics;
  tune(f: number, z: number, r: number): this;
  reset(x?: number, y?: number, z?: number): this;
  impulse(vx: number, vy: number, vz: number): this;
  step(dt: number, tx: number, ty: number, tz: number, out?: null): this;
  step<T extends object>(dt: number, tx: number, ty: number, tz: number, out: T): T & XYZ;
}

export interface PoseBone {
  position: XYZ;
  quaternion: XYZ & { w: number; set(x: number, y: number, z: number, w: number): void };
}
/** Pose snapshots store xyz + quaternion per bone; velocities store linear + angular xyz. */
export class PoseInertializer {
  constructor(boneCount?: number);
  boneCount: number;
  active: boolean;
  elapsed: number;
  duration: number;
  data: Float32Array;
  resize(boneCount: number): this;
  transition(prevPose7: ArrayLike<number>, prevVel6: ArrayLike<number> | null, nextPose7: ArrayLike<number>,
    duration?: number, nextVel6?: ArrayLike<number> | null): boolean;
  advance(dt: number): boolean;
  applyToBones(bones: readonly (PoseBone | null)[]): boolean;
  applyToPoseArray(pose7: Float32Array): boolean;
  reset(): this;
}
export function computePoseVelocity(prevPose7: ArrayLike<number>, currPose7: ArrayLike<number>, dt: number,
  outVel6?: Float32Array | null): Float32Array;

export interface TwoBoneIKResult {
  kneeX: number; kneeY: number; kneeZ: number;
  ankleX: number; ankleY: number; ankleZ: number;
  reached: boolean;
}
/** Returns false for a degenerate leg, leaving out untouched. */
export function solveTwoBoneIKAnalytic(
  hipX: number, hipY: number, hipZ: number,
  kneeX: number, kneeY: number, kneeZ: number,
  ankleX: number, ankleY: number, ankleZ: number,
  targetX: number, targetY: number, targetZ: number,
  poleX: number, poleY: number, poleZ: number,
  out: Partial<TwoBoneIKResult>,
): out is TwoBoneIKResult;

interface ChassisTargets { targetHeave?: number; targetPitch?: number; targetRoll?: number }
interface ChassisPose { heave: number; pitch: number; roll: number }
export interface WalkerFoot extends XYZ { height: number; side: number }
export interface FootStrike extends XYZ { index: number; impact: number }
export interface WalkerPose extends ChassisPose {
  headPitch: number;
  barrel0: number;
  barrel1: number;
  barrelMax: number;
  /** Reused on the next step. */
  events: FootStrike[];
}
export class WalkerDynamicsRig {
  constructor(options?: { heavy?: boolean; legCount?: number });
  heavy: boolean;
  legCount: number;
  heaveSpring: SecondOrderDynamics;
  pitchSpring: SecondOrderDynamics;
  rollSpring: SecondOrderDynamics;
  headPitchSpring: SecondOrderDynamics;
  turretSpring: SecondOrderDynamics;
  barrelSprings: [SecondOrderDynamics, SecondOrderDynamics];
  barrelToggle: number;
  prevFootH: Float32Array;
  footGrounded: Uint8Array;
  footStrikeCooldown: Float32Array;
  initialized: boolean;
  events: FootStrike[];
  reset(): this;
  onShot(power?: number): 0 | 1;
  onHit(relAngle?: number, power?: number): void;
  step(dt: number, feet: readonly WalkerFoot[] | null,
    targets?: ChassisTargets & { speedFrac?: number; calm?: number }): WalkerPose;
}

export type SuspensionProfileName = 'heavyTracked' | 'tracked' | 'wheeled' | 'heavyHover' | 'hover' | 'lightHover' | 'air';
export type SuspensionProfile = Readonly<{
  pf: number; pz: number; pr: number; rf: number; rz: number; rr: number;
  hf: number; hz: number; hr: number; tf: number; tz: number;
}>;
export const SUSPENSION_PROFILES: Readonly<Record<SuspensionProfileName, SuspensionProfile>>;
export class VehicleSuspensionRig {
  constructor(profileName?: SuspensionProfileName);
  profileName: SuspensionProfileName;
  profile: SuspensionProfile;
  pitchSpring: SecondOrderDynamics;
  rollSpring: SecondOrderDynamics;
  heaveSpring: SecondOrderDynamics;
  turretSpring: SecondOrderDynamics;
  barrelSpring: SecondOrderDynamics;
  reset(turretYaw?: number): this;
  onShot(power?: number, heavy?: boolean): void;
  onHit(relAngle?: number, power?: number, heavy?: boolean): void;
  step(dt: number, targets?: ChassisTargets & { turretTarget?: number | null }):
    ChassisPose & { barrel: number; turretYaw: number };
}

export type ShipSizeClass = 'FIGHTER' | 'BOMBER' | 'TRANSPORT' | 'CORVETTE' | 'FRIGATE' | 'CAPITAL' | 'DREADNOUGHT';
export type SpaceProfile = Readonly<{
  bank: number; trim: number; turn: number; bf: number; bz: number; br: number;
  tf: number; tz: number; sf: number; sz: number; mass: number; light: boolean; turb: number;
}>;
export const SPACE_PROFILES: Readonly<Record<ShipSizeClass, SpaceProfile>>;
export interface ShipMotionOptions {
  turnRate?: number;
  accelLoad?: number;
  speedFrac?: number;
  fade?: number;
  hpFrac?: number;
  time?: number;
  sFoilTarget?: number | null;
  reducedMotion?: boolean;
  ambientMotion?: boolean;
}
export class SpaceShipKinematics {
  constructor(sizeClass?: ShipSizeClass, seed?: number);
  profile: SpaceProfile;
  sizeClass: ShipSizeClass;
  seed: number;
  bankSpring: SecondOrderDynamics;
  trimSpring: SecondOrderDynamics;
  shudderRoll: SecondOrderDynamics;
  shudderPitch: SecondOrderDynamics;
  surgeSpring: SecondOrderDynamics;
  jinkSpring: SecondOrderDynamics;
  listAngle: number;
  listSide: -1 | 1;
  sFoilSpring: SecondOrderDynamics;
  reset(): this;
  onHyperExit(shipLength?: number): void;
  onShot(sideSign?: number, power?: number): void;
  onHit(relAngle?: number, power?: number): void;
  step(dt: number, options?: ShipMotionOptions): { bank: number; trim: number; surge: number; sFoil: number };
}

export const WEBGPU_ANIM_MAX_BONES: 64;
export const WEBGPU_ANIM_COMPUTE_WGSL: string;
export interface AnimComputeOptions { maxInstances?: number; maxBones?: number }
export interface AnimDispatchOptions {
  instanceCount: number;
  boneCount: number;
  /** Eight floats per bone per instance. */
  poseAF32: Float32Array;
  poseBF32: Float32Array;
  /** Twelve floats per instance. */
  layersF32: Float32Array;
  timestampWrites?: ((label: string) => unknown) | null;
}
export class WebGpuAnimCompute {
  constructor(device: WebGPUDevice | null, options?: AnimComputeOptions);
  device: WebGPUDevice | null;
  maxInstances: number;
  maxBones: number;
  enabled: boolean;
  disposed: boolean;
  u32: Uint32Array;
  uniformBuf?: StorageBuffer | null;
  poseABuf?: StorageBuffer | null;
  poseBBuf?: StorageBuffer | null;
  parentBuf?: StorageBuffer | null;
  zoneBuf?: StorageBuffer | null;
  bindInvBuf?: StorageBuffer | null;
  layerBuf?: StorageBuffer | null;
  worldBuf?: StorageBuffer | null;
  paletteBuf?: StorageBuffer | null;
  bgl: unknown; pipe: unknown; bg: unknown;
  init(): void;
  uploadSkeleton(parentsI32: Int32Array, bindInversesF32: Float32Array, zonesU32?: Uint32Array | null): boolean;
  dispatch(encoder: unknown, options: AnimDispatchOptions): boolean;
  dispose(): void;
}
