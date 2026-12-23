export interface GridPoint2D {
  x: number;
  y: number;
}

export interface GridPathOptions {
  maxExpansions?: number;
}

export interface GridNavMapOptions {
  cellSize?: number;
  passable?: ArrayLike<number> | Uint8Array | null;
}

export declare function hasGridLineOfSight(
  passable: Uint8Array | ArrayLike<number>,
  size: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): boolean;

export declare function findPathJPS(
  passable: Uint8Array | ArrayLike<number>,
  size: number,
  sx: number,
  sy: number,
  gx: number,
  gy: number,
  opts?: GridPathOptions | null,
): GridPoint2D[] | null;

export declare function findPathLazyTheta(
  passable: Uint8Array | ArrayLike<number>,
  size: number,
  sx: number,
  sy: number,
  gx: number,
  gy: number,
  opts?: GridPathOptions | null,
): GridPoint2D[] | null;

export declare function computeDistanceField2D(
  blocked: Uint8Array | ArrayLike<number>,
  size: number,
  cellSize?: number,
  out?: Float32Array | null,
): Float32Array;

export declare class GridNavMap {
  size: number;
  cellSize: number;
  passable: Uint8Array;
  blocked: Uint8Array;
  clearance: Float32Array;
  constructor(size: number, options?: GridNavMapOptions);
  setBlocked(x: number, y: number, isBlocked?: boolean): this;
  updateClearance(): Float32Array;
  clearanceAt(x: number, y: number): number;
  hasLineOfSight(x0: number, y0: number, x1: number, y1: number): boolean;
  findPath(
    sx: number,
    sy: number,
    gx: number,
    gy: number,
    options?: { mode?: 'jps' | 'theta'; maxExpansions?: number },
  ): GridPoint2D[] | null;
}
