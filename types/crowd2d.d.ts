export interface CrowdAgent2D {
  id?: number;
  x: number;
  y: number;
  vx?: number;
  vy?: number;
  prefVx?: number;
  prefVy?: number;
  heading?: number;
  radius?: number;
  maxSpeed?: number;
  cls?: number;
  moving?: boolean;
  wantSteer?: boolean;
  team?: number;
}

export interface CrowdHazard2D {
  x: number;
  y: number;
  radius?: number;
}

export interface PibtAgent2D {
  cx: number;
  cy: number;
  gx: number;
  gy: number;
  movable?: boolean;
}

export interface Crowd2DOptions {
  horizon?: number;
  horizonInf?: number;
  horizonVeh?: number;
  lambda?: number;
  socialStrength?: number;
  socialRange?: number;
  maxForce?: number;
}

export declare function stepOrcaBatch(
  agents: readonly CrowdAgent2D[],
  opts?: Crowd2DOptions | null,
  out?: Float32Array | null,
): Float32Array;

export declare function stepSocialForceBatch(
  agents: readonly CrowdAgent2D[],
  hazards?: readonly CrowdHazard2D[] | null,
  opts?: Crowd2DOptions | null,
  out?: Float32Array | null,
): Float32Array;

export declare function stepFusedCrowdBatch(
  agents: readonly CrowdAgent2D[],
  hazards?: readonly CrowdHazard2D[] | null,
  opts?: Crowd2DOptions | null,
  out?: Float32Array | null,
): Float32Array;

export declare function stepPibtBatch(
  passable: Uint8Array | ArrayLike<number>,
  gridSize: number,
  agents: readonly PibtAgent2D[],
  out?: Int32Array | null,
): Int32Array;

export declare class Crowd2D {
  opts: Crowd2DOptions;
  constructor(opts?: Crowd2DOptions);
  stepOrca(agents: readonly CrowdAgent2D[], opts?: Crowd2DOptions): Float32Array;
  stepSocialForce(agents: readonly CrowdAgent2D[], hazards?: readonly CrowdHazard2D[] | null, opts?: Crowd2DOptions): Float32Array;
  stepFused(agents: readonly CrowdAgent2D[], hazards?: readonly CrowdHazard2D[] | null, opts?: Crowd2DOptions): Float32Array;
  stepPibt(passable: Uint8Array | ArrayLike<number>, gridSize: number, agents: readonly PibtAgent2D[]): Int32Array;
}
