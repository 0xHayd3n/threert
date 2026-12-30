/** three.rt 1.0 — browser ES modules. Angles are radians unless otherwise noted. */
// Literal values are the shim's constants, including its string-valued GPU formats.
export const REVISION: '169';
export const MOUSE: Readonly<{ LEFT: 0; MIDDLE: 1; RIGHT: 2; ROTATE: 0; DOLLY: 1; PAN: 2 }>;
export const TOUCH: Readonly<{ ROTATE: 0; PAN: 1; DOLLY_PAN: 2; DOLLY_ROTATE: 3 }>;
export const AddEquation: 100;
export const SubtractEquation: 101;
export const ReverseSubtractEquation: 102;
export const MinEquation: 103;
export const MaxEquation: 104;
export const ZeroFactor: 200;
export const OneFactor: 201;
export const SrcColorFactor: 202;
export const OneMinusSrcColorFactor: 203;
export const SrcAlphaFactor: 204;
export const OneMinusSrcAlphaFactor: 205;
export const DstAlphaFactor: 206;
export const OneMinusDstAlphaFactor: 207;
export const DstColorFactor: 208;
export const OneMinusDstColorFactor: 209;
export const SrcAlphaSaturateFactor: 210;
export const ConstantColorFactor: 211;
export const OneMinusConstantColorFactor: 212;
export const ConstantAlphaFactor: 213;
export const OneMinusConstantAlphaFactor: 214;
export const MultiplyOperation: 0;
export const MixOperation: 1;
export const AddOperation: 2;
export const BasicShadowMap: 0;
export const PCFShadowMap: 1;
export const PCFSoftShadowMap: 2;
export const VSMShadowMap: 3;
export const BasicDepthPacking: 3200;
export const RGBADepthPacking: 3201;
export const RGBDepthPacking: 3202;
export const RGDepthPacking: 3203;
export const TangentSpaceNormalMap: 0;
export const ObjectSpaceNormalMap: 1;
export const AttachedBindMode: 'attached';
export const DetachedBindMode: 'detached';
export const CullFaceNone: 0;
export const CullFaceBack: 1;
export const CullFaceFront: 2;
export const CullFaceFrontBack: 3;
export const TrianglesDrawMode: 0;
export const TriangleStripDrawMode: 1;
export const TriangleFanDrawMode: 2;
export const CustomToneMapping: 5;
export const NeutralToneMapping: 7;
export const WebGLCoordinateSystem: 2000;
export const WebGPUCoordinateSystem: 2001;
export const GLSL1: '100';
export const GLSL3: '300 es';
export const EqualDepth: 4;
export const GreaterDepth: 6;
export const NotEqualDepth: 7;
export const NeverCompare: 512;
export const LessCompare: 513;
export const EqualCompare: 514;
export const LessEqualCompare: 515;
export const GreaterCompare: 516;
export const NotEqualCompare: 517;
export const GreaterEqualCompare: 518;
export const AlwaysCompare: 519;
export const NeverStencilFunc: 512;
export const LessStencilFunc: 513;
export const EqualStencilFunc: 514;
export const LessEqualStencilFunc: 515;
export const GreaterStencilFunc: 516;
export const NotEqualStencilFunc: 517;
export const GreaterEqualStencilFunc: 518;
export const InvertStencilOp: 5386;
export const IncrementStencilOp: 7682;
export const DecrementStencilOp: 7683;
export const IncrementWrapStencilOp: 34055;
export const DecrementWrapStencilOp: 34056;
export const StaticDrawUsage: 35044;
export const StaticReadUsage: 35045;
export const StaticCopyUsage: 35046;
export const DynamicDrawUsage: 35048;
export const DynamicReadUsage: 35049;
export const DynamicCopyUsage: 35050;
export const StreamDrawUsage: 35040;
export const StreamReadUsage: 35041;
export const StreamCopyUsage: 35042;
export const LoopOnce: 2200;
export const LoopRepeat: 2201;
export const LoopPingPong: 2202;
export const InterpolateDiscrete: 2300;
export const InterpolateLinear: 2301;
export const InterpolateSmooth: 2302;
export const ZeroCurvatureEnding: 2400;
export const ZeroSlopeEnding: 2401;
export const WrapAroundEnding: 2402;
export const NormalAnimationBlendMode: 2500;
export const AdditiveAnimationBlendMode: 2501;
export const NoColorSpace: '';
export const SRGBColorSpace: 'srgb';
export const LinearSRGBColorSpace: 'srgb-linear';
export const DisplayP3ColorSpace: 'display-p3';
export const LinearDisplayP3ColorSpace: 'display-p3-linear';
export const Rec709Primaries: 'rec709';
export const P3Primaries: 'p3';
export const SRGBTransfer: 'srgb';
export const LinearTransfer: 'linear';
export const UVMapping: 300;
export const CubeReflectionMapping: 301;
export const CubeRefractionMapping: 302;
export const EquirectangularReflectionMapping: 303;
export const EquirectangularRefractionMapping: 304;
export const CubeUVReflectionMapping: 306;
export const NearestMipMapNearestFilter: 1004;
export const NearestMipmapNearestFilter: 1004;
export const NearestMipMapLinearFilter: 1005;
export const NearestMipmapLinearFilter: 1005;
export const LinearMipMapNearestFilter: 1007;
export const LinearMipmapNearestFilter: 1007;
export const LinearMipMapLinearFilter: 1008;
export const ByteType: 1010;
export const ShortType: 1011;
export const UnsignedShortType: 1012;
export const IntType: 1013;
export const UnsignedIntType: 1014;
export const UnsignedShort4444Type: 1017;
export const UnsignedShort5551Type: 1018;
export const UnsignedInt248Type: 1020;
export const UnsignedInt5999Type: 35902;
export const AlphaFormat: 1021;
export const RGBFormat: 1022;
export const LuminanceFormat: 1024;
export const LuminanceAlphaFormat: 1025;
export const RedIntegerFormat: 1029;
export const RGFormat: 1030;
export const RGIntegerFormat: 1031;
export const RGBIntegerFormat: 1032;
export const RGBAIntegerFormat: 1033;
export const RED_RGTC1_Format: 36283;
export const RED_GREEN_RGTC2_Format: 36285;
export const SIGNED_RED_RGTC1_Format: 36284;
export const SIGNED_RED_GREEN_RGTC2_Format: 36286;
export const RGB_S3TC_DXT1_Format: 33776;
export const RGBA_S3TC_DXT1_Format: 33777;
export const RGBA_S3TC_DXT3_Format: 33778;
export const RGBA_S3TC_DXT5_Format: 33779;
export const RGB_PVRTC_4BPPV1_Format: 35840;
export const RGB_PVRTC_2BPPV1_Format: 35841;
export const RGBA_PVRTC_4BPPV1_Format: 35842;
export const RGBA_PVRTC_2BPPV1_Format: 35843;
export const RGB_ETC1_Format: 36196;
export const RGB_ETC2_Format: 37492;
export const RGBA_ETC2_EAC_Format: 37496;
export const RGBA_BPTC_Format: 36492;
export const RGB_BPTC_SIGNED_Format: 36494;
export const RGB_BPTC_UNSIGNED_Format: 36495;
export const RGBA_ASTC_4x4_Format: 37808;
export const RGBA_ASTC_5x4_Format: 37809;
export const RGBA_ASTC_5x5_Format: 37810;
export const RGBA_ASTC_6x5_Format: 37811;
export const RGBA_ASTC_6x6_Format: 37812;
export const RGBA_ASTC_8x5_Format: 37813;
export const RGBA_ASTC_8x6_Format: 37814;
export const RGBA_ASTC_8x8_Format: 37815;
export const RGBA_ASTC_10x5_Format: 37816;
export const RGBA_ASTC_10x6_Format: 37817;
export const RGBA_ASTC_10x8_Format: 37818;
export const RGBA_ASTC_10x10_Format: 37819;
export const RGBA_ASTC_12x10_Format: 37820;
export const RGBA_ASTC_12x12_Format: 37821;

export type NumericArray = Int8Array | Uint8Array | Uint8ClampedArray | Int16Array | Uint16Array
  | Int32Array | Uint32Array | Float32Array | Float64Array;
export interface Vector2Like { x: number; y: number }
export interface Vector3Like extends Vector2Like { z: number }
export interface QuaternionLike extends Vector3Like { w: number }
type OutputArray = number[] | NumericArray;

type EventPayload<Events, K extends string> = K extends keyof Events ? Events[K] : Record<string, unknown>;
type Listener<Events, K extends string, Target> = (event: EventPayload<Events, K> & { type: K; target: Target }) => void;
export class EventDispatcher<Events = Record<string, Record<string, unknown>>> {
  addEventListener<K extends string>(type: K, listener: Listener<Events, K, this>): void;
  hasEventListener<K extends string>(type: K, listener: Listener<Events, K, this>): boolean;
  removeEventListener<K extends string>(type: K, listener: Listener<Events, K, this>): void;
  dispatchEvent<K extends string>(event: EventPayload<Events, K> & { type: K }): void;
}
export class Clock {
  constructor(autoStart?: boolean);
  autoStart: boolean; startTime: number; oldTime: number; elapsedTime: number; running: boolean;
  start(): void; stop(): void; getElapsedTime(): number; getDelta(): number;
}
export const MathUtils: {
  DEG2RAD: number; RAD2DEG: number;
  generateUUID(): string;
  clamp(value: number, min: number, max: number): number;
  euclideanModulo(n: number, m: number): number;
  lerp(x: number, y: number, t: number): number;
  mapLinear(x: number, a: number, b: number, c: number, d: number): number;
  inverseLerp(x: number, y: number, value: number): number;
  damp(x: number, y: number, lambda: number, dt: number): number;
  pingpong(x: number, length?: number): number;
  smoothstep(x: number, min: number, max: number): number;
  smootherstep(x: number, min: number, max: number): number;
  randInt(low: number, high: number): number; randFloat(low: number, high: number): number;
  randFloatSpread(range: number): number; seededRandom(seed?: number): number;
  degToRad(degrees: number): number; radToDeg(radians: number): number;
  isPowerOfTwo(n: number): boolean; ceilPowerOfTwo(n: number): number; floorPowerOfTwo(n: number): number;
  setQuaternionFromProperEuler(q: Quaternion, a: number, b: number, c: number, order: 'XYX' | 'XZX' | 'YXY' | 'YZY' | 'ZXZ' | 'ZYZ'): void;
  normalize(value: number, array: NumericArray): number; denormalize(value: number, array: NumericArray): number;
};
export const DataUtils: { toHalfFloat(n: number): number; fromHalfFloat(bits: number): number };
export interface ColorSpaceDefinition {
  primaries: string; transfer: string; luminanceCoefficients: ArrayLike<number>;
  toReference(color: Color): Color; fromReference(color: Color): Color;
}
export const ColorManagement: {
  enabled: boolean; workingColorSpace: string; spaces: Record<string, ColorSpaceDefinition>;
  define(spaces: Record<string, ColorSpaceDefinition>): void;
  convert(color: Color, source: string, target: string): Color;
  fromWorkingColorSpace(color: Color, target: string): Color;
  toWorkingColorSpace(color: Color, source: string): Color;
  getPrimaries(space?: string): string; getTransfer(space?: string): string;
  getLuminanceCoefficients(target: Vector3, space?: string): Vector3;
};
export class Box2 {
  constructor(min?: Vector2, max?: Vector2);
  readonly isBox2: true; min: Vector2; max: Vector2;
  set(min: Vector2Like, max: Vector2Like): this; copy(box: Box2): this; clone(): Box2;
  setFromPoints(points: Iterable<Vector2Like>): this; setFromCenterAndSize(center: Vector2Like, size: Vector2Like): this;
  makeEmpty(): this; isEmpty(): boolean; getCenter(out?: Vector2): Vector2; getSize(out?: Vector2): Vector2;
  expandByPoint(point: Vector2Like): this; expandByVector(v: Vector2Like): this; expandByScalar(s: number): this;
  containsPoint(point: Vector2Like): boolean; containsBox(box: Box2): boolean; intersectsBox(box: Box2): boolean;
  getParameter(point: Vector2Like, out?: Vector2): Vector2; clampPoint(point: Vector2Like, out?: Vector2): Vector2;
  distanceToPoint(point: Vector2Like): number; intersect(box: Box2): this; union(box: Box2): this;
  translate(offset: Vector2Like): this; equals(other: Box2): boolean;
}
export class Matrix2 {
  constructor(); constructor(a: number, b: number, c: number, d: number);
  readonly isMatrix2: true; elements: number[];
  identity(): this; set(a: number, b: number, c: number, d: number): this;
  fromArray(a: ArrayLike<number>, offset?: number): this;
  toArray<T extends OutputArray = number[]>(out?: T, offset?: number): T;
  determinant(): number; invert(): this; transpose(): this; copy(m: Matrix2): this; clone(): Matrix2;
  multiply(m: Matrix2): this; premultiply(m: Matrix2): this;
  multiplyMatrices(left: Matrix2, right: Matrix2): this; multiplyScalar(s: number): this;
}
export class Line3 {
  constructor(start?: Vector3, end?: Vector3);
  readonly isLine3: true; start: Vector3; end: Vector3;
  set(start: Vector3Like, end: Vector3Like): this; copy(line: Line3): this; clone(): Line3;
  getCenter(out?: Vector3): Vector3; delta(out?: Vector3): Vector3; distanceSq(): number; distance(): number;
  at(t: number, out?: Vector3): Vector3;
  closestPointToPointParameter(p: Vector3Like, clampToLine?: boolean): number;
  closestPointToPoint(p: Vector3Like, clampToLine?: boolean, out?: Vector3): Vector3;
  applyMatrix4(m: Matrix4): this; equals(line: Line3): boolean;
}
type InterpolatedVector = Vector2 | Vector3 | Vector4;
export class Triangle {
  constructor(a?: Vector3, b?: Vector3, c?: Vector3);
  readonly isTriangle: true; a: Vector3; b: Vector3; c: Vector3;
  static getNormal(a: Vector3Like, b: Vector3Like, c: Vector3Like, out?: Vector3): Vector3;
  static getBarycoord(p: Vector3Like, a: Vector3Like, b: Vector3Like, c: Vector3Like, out?: Vector3): Vector3 | null;
  static containsPoint(p: Vector3Like, a: Vector3Like, b: Vector3Like, c: Vector3Like): boolean;
  static getInterpolation<V extends InterpolatedVector>(p: Vector3Like, a: Vector3Like, b: Vector3Like, c: Vector3Like, v1: V, v2: V, v3: V, out?: V): V | null;
  static isFrontFacing(a: Vector3Like, b: Vector3Like, c: Vector3Like, direction: Vector3Like): boolean;
  set(a: Vector3Like, b: Vector3Like, c: Vector3Like): this;
  setFromPointsAndIndices(points: ArrayLike<Vector3Like>, i: number, j: number, k: number): this;
  setFromAttributeAndIndices(attr: GeometryAttribute, i: number, j: number, k: number): this;
  clone(): Triangle; copy(tri: Triangle): this; getArea(): number; getMidpoint(out?: Vector3): Vector3;
  getNormal(out?: Vector3): Vector3; getPlane(out?: Plane): Plane;
  getBarycoord(p: Vector3Like, out?: Vector3): Vector3 | null;
  getInterpolation<V extends InterpolatedVector>(p: Vector3Like, v1: V, v2: V, v3: V, out?: V): V | null;
  containsPoint(p: Vector3Like): boolean; isFrontFacing(direction: Vector3Like): boolean;
  intersectsBox(box: Box3): boolean; closestPointToPoint(point: Vector3Like, out?: Vector3): Vector3; equals(t: Triangle): boolean;
}
export class Spherical {
  constructor(radius?: number, phi?: number, theta?: number);
  radius: number; phi: number; theta: number;
  set(radius: number, phi: number, theta: number): this; copy(s: Spherical): this; clone(): Spherical; makeSafe(): this;
  setFromVector3(v: Vector3Like): this; setFromCartesianCoords(x: number, y: number, z: number): this;
}
export class Cylindrical {
  constructor(radius?: number, theta?: number, y?: number);
  radius: number; theta: number; y: number;
  set(radius: number, theta: number, y: number): this; copy(c: Cylindrical): this; clone(): Cylindrical;
  setFromVector3(v: Vector3Like): this; setFromCartesianCoords(x: number, y: number, z: number): this;
}
export class SphericalHarmonics3 {
  readonly isSphericalHarmonics3: true; coefficients: Vector3[];
  static getBasisAt<T extends OutputArray = number[]>(normal: Vector3Like, out?: T): T;
  set(values: readonly Vector3Like[]): this; zero(): this;
  getAt(normal: Vector3Like, out?: Vector3): Vector3; getIrradianceAt(normal: Vector3Like, out?: Vector3): Vector3;
  add(sh: SphericalHarmonics3): this; addScaledSH(sh: SphericalHarmonics3, scale: number): this;
  scale(s: number): this; lerp(sh: SphericalHarmonics3, t: number): this; equals(sh: SphericalHarmonics3): boolean;
  copy(sh: SphericalHarmonics3): this; clone(): SphericalHarmonics3;
  fromArray(a: ArrayLike<number>, offset?: number): this;
  toArray<T extends OutputArray = number[]>(out?: T, offset?: number): T;
}
export class Fog {
  constructor(color: ColorRepresentation, near?: number, far?: number);
  readonly isFog: true; name: string; color: Color; near: number; far: number;
  clone(): Fog; toJSON(): { type: 'Fog'; name: string; color: number; near: number; far: number };
}
export class FogExp2 {
  constructor(color: ColorRepresentation, density?: number);
  readonly isFogExp2: true; name: string; color: Color; density: number;
  clone(): FogExp2; toJSON(): { type: 'FogExp2'; name: string; color: number; density: number };
}

interface VectorArithmetic<V> {
  setX(x: number): this; setY(y: number): this; setScalar(s: number): this;
  equals(v: V): boolean; fromArray(a: ArrayLike<number>, offset?: number): this;
  fromBufferAttribute(attribute: GeometryAttribute, index: number): this;
  add(v: V): this; sub(v: V): this; addScaledVector(v: V, scale: number): this;
  lerp(v: V, t: number): this; lerpVectors(a: V, b: V, t: number): this;
  min(v: V): this; max(v: V): this; negate(): this; multiply(v: V): this; divide(v: V): this;
  multiplyScalar(s: number): this; divideScalar(s: number): this;
  distanceTo(v: V): number; distanceToSquared(v: V): number; dot(v: V): number;
  length(): number; lengthSq(): number; normalize(): this;
}
export interface Vector2 extends VectorArithmetic<Vector2Like> {}
export class Vector2 {
  constructor(x?: number, y?: number);
  readonly isVector2: true; x: number; y: number; width: number; height: number;
  cross(v: Vector2Like): number;
  set(x: number, y: number): this;
  copy(v: Vector2Like): this;
  clone(): Vector2;
  toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
}
export interface Vector3 extends VectorArithmetic<Vector3Like> {}
export class Vector3 {
  constructor(x?: number, y?: number, z?: number);
  readonly isVector3: true; x: number; y: number; z: number;
  set(x: number, y: number, z?: number): this; setZ(z: number): this;
  getComponent(index: number): number; setComponent(index: number, value: number): this;
  copy(v: Vector3Like): this; clone(): Vector3;
  toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
  subVectors(a: Vector3Like, b: Vector3Like): this;
  cross(v: Vector3Like): this; crossVectors(a: Vector3Like, b: Vector3Like): this;
  setLength(length: number): this; clampLength(min: number, max: number): this;
  angleTo(v: Vector3): number; reflect(normal: Vector3Like): this;
  setFromMatrixPosition(m: Matrix4Like): this; setFromMatrixScale(m: Matrix4Like): this;
  setFromMatrixColumn(m: Matrix4Like, index: number): this;
  applyMatrix4(m: Matrix4Like): this; transformDirection(m: Matrix4Like): this;
  applyMatrix3(m: Matrix3): this; applyNormalMatrix(m: Matrix3): this;
  applyEuler(rotation: EulerLike): this; applyAxisAngle(axis: Vector3Like, angle: number): this;
  applyQuaternion(q: QuaternionLike): this; project(camera: Camera): this; unproject(camera: Camera): this;
}
export type Vector4Like = QuaternionLike;
/** Read-only matrix inputs also accept higher-precision element arrays. */
export interface Matrix4Like { readonly elements: ArrayLike<number> }
export class Vector4 {
  constructor(x?: number, y?: number, z?: number, w?: number);
  readonly isVector4: true; width: number; height: number;
  fromArray(a: ArrayLike<number>, offset?: number): this; setFromMatrixPosition(m: Matrix4Like): this;
  equals(v: Vector4Like): boolean; multiplyScalar(s: number): this; divideScalar(s: number): this;
  lengthSq(): number; lerp(v: Vector4Like, t: number): this;
  x: number; y: number; z: number; w: number;
  set(x: number, y: number, z: number, w: number): this;
  copy(v: Vector4Like): this;
  clone(): Vector4;
  dot(v: Vector4Like): number;
  length(): number;
  normalize(): this;
  applyMatrix4(m: Matrix4Like): this;
  toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
}
type Matrix3Values = [number, number, number, number, number, number, number, number, number];
export class Matrix3 {
  constructor(); constructor(...values: Matrix3Values);
  readonly isMatrix3: true; elements: Float32Array;
  set(...values: Matrix3Values): this; copy(m: Matrix3): this; determinant(): number;
  multiplyScalar(s: number): this; multiply(m: Matrix3): this; premultiply(m: Matrix3): this;
  multiplyMatrices(a: Matrix3, b: Matrix3): this;
  fromArray(a: ArrayLike<number>, offset?: number): this; toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
  setUvTransform(tx: number, ty: number, sx: number, sy: number, angle: number, cx: number, cy: number): this;
  identity(): this;
  setFromMatrix4(m: Matrix4Like): this;
  getNormalMatrix(m: Matrix4Like): this;
  invert(): this;
  transpose(): this;
  clone(): Matrix3;
}
export type EulerOrder = 'XYZ' | 'XZY' | 'YXZ' | 'YZX' | 'ZXY' | 'ZYX';
export interface EulerLike extends Vector3Like { order?: EulerOrder }
export class Euler {
  static DEFAULT_ORDER: EulerOrder;
  constructor(x?: number, y?: number, z?: number, order?: EulerOrder);
  readonly isEuler: true; x: number; y: number; z: number; order: EulerOrder;
  changed?: () => void; _onChange(fn: () => void): this;
  set(x: number, y: number, z: number, order?: EulerOrder): this;
  copy(v: EulerLike): this; clone(): Euler;
  fromArray(a: readonly [number, number, number, EulerOrder?]): this;
  toArray(): [number, number, number, EulerOrder];
  toArray<T extends (number | string)[]>(out: T, offset?: number): T;
  setFromRotationMatrix(m: Matrix4Like, order?: EulerOrder, update?: boolean): this;
  setFromQuaternion(q: QuaternionLike, order?: EulerOrder, update?: boolean): this;
}
export class Quaternion {
  constructor(x?: number, y?: number, z?: number, w?: number);
  x: number; y: number; z: number; w: number;
  changed?: () => void; _onChange(fn: () => void): this;
  set(x: number, y: number, z: number, w: number, notify?: boolean): this;
  copy(q: QuaternionLike): this;
  clone(): Quaternion;
  normalize(): this;
  multiply(q: QuaternionLike): this;
  setFromAxisAngle(axis: Vector3Like, angle: number): this;
  readonly isQuaternion: true;
  setFromEuler(euler: EulerLike, notify?: boolean): this;
  setFromRotationMatrix(m: Matrix4Like): this; setFromUnitVectors(from: Vector3Like, to: Vector3Like): this;
  fromArray(a: ArrayLike<number>, offset?: number): this; toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
  identity(): this; invert(): this; conjugate(): this; equals(q: QuaternionLike): boolean;
  length(): number; lengthSq(): number; dot(q: QuaternionLike): number; angleTo(q: QuaternionLike): number;
  premultiply(q: QuaternionLike): this; multiplyQuaternions(a: QuaternionLike, b: QuaternionLike): this;
  slerp(q: QuaternionLike, t: number): this; slerpQuaternions(a: QuaternionLike, b: QuaternionLike, t: number): this;
}
type Matrix4Values = [number, number, number, number, number, number, number, number,
  number, number, number, number, number, number, number, number];
/** Column-major storage, row-major set arguments. Camera projections default to [0,1]. */
export class Matrix4 {
  constructor(); constructor(...values: Matrix4Values);
  readonly isMatrix4: true; elements: Float32Array;
  set(...values: Matrix4Values): this; copyPosition(m: Matrix4Like): this; equals(m: Matrix4Like): boolean;
  determinant(): number; transpose(): this; multiplyScalar(s: number): this; scale(v: Vector3Like): this;
  makeScale(x: number, y: number, z: number): this;
  makeRotationX(angle: number): this; makeRotationY(angle: number): this; makeRotationZ(angle: number): this;
  makeRotationAxis(axis: Vector3Like, angle: number): this;
  makeRotationFromEuler(euler: EulerLike): this; makeRotationFromQuaternion(q: QuaternionLike): this;
  makeBasis(x: Vector3Like, y: Vector3Like, z: Vector3Like): this; extractBasis(x: Vector3, y: Vector3, z: Vector3): this;
  extractRotation(m: Matrix4Like): this; getMaxScaleOnAxis(): number;
  decompose(position: Vector3, rotation: Quaternion, scale: Vector3): this;
  identity(): this;
  copy(m: Matrix4): this;
  clone(): Matrix4;
  fromArray(a: ArrayLike<number>, offset?: number): this;
  toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
  multiply(m: Matrix4): this;
  premultiply(m: Matrix4): this;
  multiplyMatrices(a: Matrix4, b: Matrix4): this;
  makeTranslation(position: Vector3): this;
  makeTranslation(x: number, y: number, z: number): this;
  setPosition(position: Vector3): this;
  setPosition(x: number, y: number, z: number): this;
  compose(position: Vector3Like, rotation: QuaternionLike, scale: Vector3Like): this;
  invert(): this;
  lookAt(eye: Vector3Like, target: Vector3Like, up: Vector3Like): this;
}
export class Layers {
  mask: number;
  set(channel: number): this;
  enable(channel: number): this;
  disable(channel: number): this;
  toggle(channel: number): this;
  enableAll(): this;
  disableAll(): this;
  test(other: Layers): boolean;
}
export class Box3 {
  constructor(min?: Vector3, max?: Vector3);
  readonly isBox3: true; min: Vector3; max: Vector3;
  set(min: Vector3Like, max: Vector3Like): this; copy(box: Box3): this; equals(box: Box3): boolean;
  setFromBufferAttribute(attribute: GeometryAttribute): this; expandByScalar(s: number): this;
  containsBox(box: Box3): boolean; clampPoint(point: Vector3Like, out?: Vector3): Vector3;
  distanceToPoint(point: Vector3Like): number; getBoundingSphere(out?: Sphere): Sphere;
  makeEmpty(): this;
  isEmpty(): boolean;
  setFromPoints(points: Iterable<Vector3Like>): this;
  setFromCenterAndSize(center: Vector3Like, size: Vector3): this;
  setFromObject(object: Object3D): this;
  expandByPoint(point: Vector3Like): this;
  expandByVector(vector: Vector3Like): this;
  union(box: Box3): this;
  intersectsBox(box: Box3): boolean;
  containsPoint(point: Vector3Like): boolean;
  getCenter(out?: Vector3): Vector3;
  getSize(out?: Vector3): Vector3;
  applyMatrix4(matrix: Matrix4Like): this;
  clone(): Box3;
}
export class Sphere {
  constructor(center?: Vector3, radius?: number);
  readonly isSphere: true; center: Vector3; radius: number;
  makeEmpty(): this; isEmpty(): boolean; union(sphere: Sphere): this;
  set(center: Vector3Like, radius: number): this;
  copy(sphere: Sphere): this;
  clone(): Sphere;
  applyMatrix4(matrix: Matrix4Like): this;
  intersectsSphere(sphere: Sphere): boolean;
  containsPoint(point: Vector3Like): boolean;
}
export class Plane {
  constructor(normal?: Vector3, constant?: number);
  readonly isPlane: true; normal: Vector3; constant: number;
  setFromNormalAndCoplanarPoint(normal: Vector3Like, point: Vector3): this;
  applyMatrix4(matrix: Matrix4Like, normalMatrix?: Matrix3): this;
  equals(plane: Plane): boolean; negate(): this; translate(offset: Vector3Like): this;
  coplanarPoint(out?: Vector3): Vector3; projectPoint(point: Vector3Like, out?: Vector3): Vector3;
  intersectLine(line: Line3, out?: Vector3): Vector3 | null;
  intersectsBox(box: Box3): boolean; intersectsSphere(sphere: Sphere): boolean;
  setComponents(x: number, y: number, z: number, w: number): this;
  normalize(): this;
  distanceToPoint(point: Vector3Like): number;
  clone(): Plane;
}
export type DepthClip = 'zero-to-one' | 'negative-one-to-one';
export class Frustum {
  planes: Plane[];
  setFromProjectionMatrix(matrix: Matrix4Like, depthClip?: DepthClip | 'minus-one-to-one' | 2000 | 2001): this;
  containsPoint(point: Vector3Like): boolean; intersectsSprite(sprite: Sprite): boolean;
  intersectsSphere(sphere: Sphere): boolean;
  intersectsBox(box: Box3): boolean;
  intersectsObject(object: Object3D): boolean;
}
export class Ray {
  constructor(origin?: Vector3, direction?: Vector3);
  readonly isRay: true; origin: Vector3; direction: Vector3;
  set(origin: Vector3Like, direction: Vector3Like): this; copy(ray: Ray): this; clone(): Ray; equals(ray: Ray): boolean;
  applyMatrix4(m: Matrix4Like): this; lookAt(point: Vector3Like): this; recast(t: number): this;
  distanceToPoint(point: Vector3Like): number; distanceSqToPoint(point: Vector3Like): number;
  intersectPlane(plane: Plane, out?: Vector3): Vector3 | null;
  at(t: number, target?: Vector3): Vector3;
  intersectBox(box: Box3, target?: Vector3): Vector3 | null;
  intersectSphere(sphere: Sphere, target?: Vector3): Vector3 | null;
  intersectTriangle(a: Vector3Like, b: Vector3Like, c: Vector3Like, backfaceCulling?: boolean, target?: Vector3): Vector3 | null;
}
export interface Intersection {
  object: Object3D;
  distance: number;
  point: Vector3;
  faceIndex?: number;
  face?: { a: number; b: number; c: number; normal: Vector3; materialIndex: number };
  instanceId?: number;
  index?: number;
  distanceToRay?: number;
  uv?: Vector2;
}
export class Raycaster {
  constructor(origin?: Vector3Like, direction?: Vector3Like, near?: number, far?: number);
  ray: Ray; near: number; far: number;
  layers: Layers;
  camera: Camera | null;
  params: { Mesh: Record<string, never>; Line: { threshold: number }; Points: { threshold: number }; Sprite: Record<string, never> };
  set(origin: Vector3Like, direction: Vector3Like): this;
  setFromCamera(coords: Vector2Like, camera: Camera): this;
  intersectObject(object: Object3D, recursive?: boolean, out?: Intersection[]): Intersection[];
  intersectObjects(objects: Iterable<Object3D>, recursive?: boolean, out?: Intersection[]): Intersection[];
}
/** A linear Color, an sRGB integer, or a hexadecimal string such as '#ff8800'. */
export type ColorRepresentation = Color | number | string;
export class Color {
  constructor(color?: ColorRepresentation);
  constructor(r: number, g: number, b: number);
  readonly isColor: true; r: number; g: number; b: number;
  setRGB(r: number, g: number, b: number, space?: string): this;
  set(value: ColorRepresentation): this; set(r: number, g: number, b: number): this;
  setScalar(value: number): this; setHex(hex: number, space?: string): this;
  getHex(space?: string): number; getHexString(space?: string): string;
  setHSL(h: number, s: number, l: number, space?: string): this;
  getHSL(out?: { h?: number; s?: number; l?: number }, space?: string): { h: number; s: number; l: number };
  offsetHSL(h: number, s: number, l: number): this; equals(color: Color): boolean;
  convertLinearToSRGB(): this; convertSRGBToLinear(): this;
  add(color: Color): this; addScalar(s: number): this; sub(color: Color): this; multiply(color: Color): this;
  lerp(color: Color, t: number): this; lerpColors(a: Color, b: Color, t: number): this;
  fromArray(a: ArrayLike<number>, offset?: number): this;
  copy(color: Color): this;
  clone(): Color;
  multiplyScalar(s: number): this;
  toArray(): number[];
  toArray<T extends OutputArray>(out: T, offset?: number): T;
}
export const Easing: Readonly<{
  evaluate(kind: number, t: number): number;
  eval(kind: number, t: number): number;
  linear(t: number): number;
  quadInOut(t: number): number;
  cubicInOut(t: number): number;
  sineInOut(t: number): number;
  expoOut(t: number): number;
  backOut(t: number): number;
  smoothstep(t: number): number;
}>;
export class ColorRamp {
  constructor(colors?: readonly (ColorRepresentation | readonly [offset: number, color: ColorRepresentation])[]);
  stops: { offset: number; color: Color }[];
  addColorStop(offset: number, color: ColorRepresentation): this;
  static lerp(a: ColorRepresentation, b: ColorRepresentation, t: number, out?: Color): Color;
  sample(t: number, out?: Color): Color;
}

export type RenderHook = (renderer: Renderer, scene: Scene, camera: Camera, geometry: BufferGeometry,
  material: SurfaceMaterial, group: GeometryGroup | null) => void;
declare class EventSource extends EventDispatcher { readonly id: number; uuid: string }
export class Object3D extends EventSource {
  static DEFAULT_MATRIX_AUTO_UPDATE: boolean; static DEFAULT_MATRIX_WORLD_AUTO_UPDATE: boolean;
  readonly isObject3D: true; name: string; type: string; animations: AnimationClip[];
  modelViewMatrix: Matrix4; normalMatrix: Matrix3; matrixWorldNeedsUpdate: boolean; matrixWorldAutoUpdate: boolean;
  applyMatrix4(m: Matrix4): this; rotateOnAxis(axis: Vector3Like, angle: number): this;
  rotateOnWorldAxis(axis: Vector3Like, angle: number): this;
  rotateX(angle: number): this; rotateY(angle: number): this; rotateZ(angle: number): this;
  translateOnAxis(axis: Vector3, distance: number): this;
  translateX(distance: number): this; translateY(distance: number): this; translateZ(distance: number): this;
  localToWorld(v: Vector3): Vector3; worldToLocal(v: Vector3): Vector3;
  removeFromParent(): this; clear(): this; copy(source: Object3D, recursive?: boolean): this;
  getObjectById(id: number): Object3D | undefined; getObjectByName(name: string): Object3D | undefined;
  getObjectByProperty(key: PropertyKey, value: unknown): Object3D | undefined;
  getWorldPosition(out?: Vector3): Vector3; getWorldQuaternion(out?: Quaternion): Quaternion;
  getWorldScale(out?: Vector3): Vector3; getWorldDirection(out?: Vector3): Vector3;
  parent: Object3D | null;
  children: Object3D[];
  visible: boolean;
  userData: Record<string, unknown>;
  position: Vector3;
  rotation: Euler;
  quaternion: Quaternion;
  scale: Vector3;
  up: Vector3;
  matrix: Matrix4;
  matrixWorld: Matrix4;
  matrixAutoUpdate: boolean;
  castShadow: boolean;
  receiveShadow: boolean;
  renderOrder: number;
  layers: Layers;
  frustumCulled: boolean;
  boundingSphere?: Sphere | null;
  get onBeforeRender(): RenderHook & (() => void); set onBeforeRender(hook: RenderHook);
  get onAfterRender(): RenderHook & (() => void); set onAfterRender(hook: RenderHook);
  raycast?(caster: Raycaster, hits: Intersection[]): void | boolean;
  morphTargetInfluences?: Float32Array;
  clone(recursive?: boolean): this;
  add(...nodes: Object3D[]): this;
  remove(...nodes: Object3D[]): this;
  traverse(visitor: (object: Object3D) => void): void;
  traverseVisible(visitor: (object: Object3D) => void): void;
  updateMatrix(): void;
  updateWorldMatrix(updateParents: boolean, updateChildren: boolean): void;
  updateMatrixWorld(force?: boolean): void;
  lookAt(target: Vector3Like): this;
  lookAt(x: number, y: number, z: number): this;
}
export class Group extends Object3D { readonly isGroup: true }
export class Scene extends Object3D {
  readonly isScene: true;
  readonly isDisposed: boolean;
  background: Color | Texture | null;
  fog?: Fog | FogExp2 | null; overrideMaterial?: Material | ShaderMaterial | null;
  environment?: Texture | null;
  /** Owns assets by default. Explicit recursive takes precedence over shared. */
  dispose(options?: { shared?: boolean; recursive?: boolean }): void;
}
export type SharedResources = Object3D | Disposable | readonly SharedResources[] | ReadonlySet<SharedResources>;
/** Drop one renderer's cached allocations without disposing the shared CPU assets. */
export function releaseSharedResources(renderer: Renderer, assets: SharedResources): void;
export interface CameraView {
  enabled: boolean; fullWidth: number; fullHeight: number;
  offsetX: number; offsetY: number; width: number; height: number;
}
export class Camera extends Object3D {
  readonly isCamera: true;
  coordinateSystem: 2000 | 2001; viewport?: Vector4;
  getWorldDirection(out?: Vector3): Vector3;
  projectionMatrix: Matrix4;
  projectionMatrixInverse: Matrix4;
  matrixWorldInverse: Matrix4;
  depthClip: DepthClip;
  view: CameraView | null;
  setViewOffset(fullWidth: number, fullHeight: number, offsetX: number, offsetY: number, width: number, height: number): this;
  clearViewOffset(): this;
  zoom: number;
}
export class PerspectiveCamera extends Camera {
  near: number; far: number; updateProjectionMatrix(): void;
  constructor(fov?: number, aspect?: number, near?: number, far?: number);
  readonly isPerspectiveCamera: true;
  fov: number; aspect: number;
}
export class OrthographicCamera extends Camera {
  near: number; far: number; updateProjectionMatrix(): void;
  constructor(left?: number, right?: number, top?: number, bottom?: number, near?: number, far?: number);
  readonly isOrthographicCamera: true;
  left: number; right: number; top: number; bottom: number;
}
export class ArrayCamera extends PerspectiveCamera {
  constructor(cameras?: PerspectiveCamera[]);
  readonly isArrayCamera: true; cameras: PerspectiveCamera[];
}
export class StereoCamera {
  aspect: number; eyeSep: number; cameraL: PerspectiveCamera; cameraR: PerspectiveCamera;
  update(camera: PerspectiveCamera): this;
}
export class CubeCamera extends Object3D {
  static register(types: { Object3D: typeof Object3D; PerspectiveCamera: typeof PerspectiveCamera; Scene: typeof Scene; CubeTexture: typeof CubeTexture }): void;
  constructor(near: number, far: number, renderTarget: WebGLCubeRenderTarget);
  readonly isCubeCamera: true; near: number; far: number; renderTarget: WebGLCubeRenderTarget;
  coordinateSystem: 2000 | 2001 | null; activeMipmapLevel: number;
  updateCoordinateSystem(): void; update(renderer: Renderer, scene: Scene): void;
}
export class Light extends Object3D {
  constructor(color?: ColorRepresentation, intensity?: number);
  readonly isLight: true;
  color: Color;
  intensity: number;
}
export class LightProbe extends Light {
  constructor(sh?: SphericalHarmonics3, intensity?: number);
  readonly isLightProbe: true; sh: SphericalHarmonics3; copy(source: LightProbe, recursive?: boolean): this;
}
export class AmbientLight extends Light { readonly isAmbientLight: true }
export class HemisphereLight extends Light {
  constructor(sky?: ColorRepresentation, ground?: ColorRepresentation, intensity?: number);
  readonly isHemisphereLight: true;
  groundColor: Color;
}
export class DirectionalLight extends Light {
  readonly isDirectionalLight: true;
  target: Object3D;
  shadow: { camera: OrthographicCamera };
}
export class PointLight extends Light {
  constructor(color?: ColorRepresentation, intensity?: number, distance?: number, decay?: number);
  readonly isPointLight: true;
  distance: number; decay: number;
}
export class SpotLight extends PointLight {
  constructor(color?: ColorRepresentation, intensity?: number, distance?: number, angle?: number, penumbra?: number, decay?: number);
  readonly isSpotLight: true;
  target: Object3D;
  angle: number; penumbra: number;
}
export class RectAreaLight extends Light {
  constructor(color?: ColorRepresentation, intensity?: number, width?: number, height?: number);
  readonly isRectAreaLight: true;
  width: number; height: number;
}

export class LOD extends Object3D {
  readonly isLOD: true; autoUpdate: boolean;
  levels: { object: Object3D; distance: number; hysteresis: number }[];
  addLevel(object: Object3D, distance?: number, hysteresis?: number): this;
  removeLevel(distance: number): boolean; getCurrentLevel(): number;
  getObjectForDistance(distance: number): Object3D | null;
  raycast(raycaster: Raycaster, hits: Intersection[]): void; update(camera: Camera): this; copy(source: LOD): this;
}

export class Disposable extends EventSource {
  static EventSource: typeof EventSource;
  readonly isDisposed: boolean;
  onDispose(renderer: Renderer, release: () => void): this;
  dispose(): void;
}
export interface BufferAttribute<T extends NumericArray = NumericArray> extends AttributeComponents {}
export class BufferAttribute<T extends NumericArray = NumericArray> {
  constructor(array: T, itemSize: number, normalized?: boolean);
  readonly isBufferAttribute: true; name: string; gpuType: number; updateRanges: DrawRange[];
  addUpdateRange(start: number, count: number): void; clearUpdateRanges(): void;
  set(values: ArrayLike<number>, offset?: number): this; copy(src: BufferAttribute): this; clone(): this;
  array: T;
  itemSize: number;
  normalized: boolean;
  count: number;
  version: number;
  usage: number;
  set needsUpdate(value: boolean);
  setUsage(usage: number): this;
}
export class InstancedBufferAttribute<T extends NumericArray = NumericArray> extends BufferAttribute<T> {
  constructor(array: T, itemSize: number, normalized?: boolean, meshPerAttribute?: number);
  readonly isInstancedBufferAttribute: true;
  meshPerAttribute: number;
}
type Point = Vector2 | Vector3;
export class Curve<V extends Point = Point> {
  type: string; arcLengthDivisions: number; needsUpdate: boolean; cacheArcLengths?: number[];
  getPoint(t: number, target?: V): V; getPointAt(u: number, target?: V): V;
  getPoints(divisions?: number): V[]; getSpacedPoints(divisions?: number): V[];
  getLength(): number; getLengths(divisions?: number): number[]; updateArcLengths(): void;
  getUtoTmapping(u: number, distance?: number): number;
  getTangent(t: number, target?: V): V; getTangentAt(u: number, target?: V): V;
  computeFrenetFrames(segments: number, closed?: boolean): { tangents: Vector3[]; normals: Vector3[]; binormals: Vector3[] };
  clone(): this; copy(source: Curve<V>): this; toJSON(): Record<string, unknown>; fromJSON(json: object): this;
}
export class CurvePath<V extends Point = Point> extends Curve<V> {
  curves: Curve<V>[]; autoClose: boolean; cacheLengths?: number[];
  add(curve: Curve<V>): this; closePath(): this; getCurveLengths(): number[];
}
export class LineCurve extends Curve<Vector2> {
  constructor(v1?: Vector2, v2?: Vector2); readonly isLineCurve: true; v1: Vector2; v2: Vector2;
}
export class LineCurve3 extends Curve<Vector3> {
  constructor(v1?: Vector3, v2?: Vector3); readonly isLineCurve3: true; v1: Vector3; v2: Vector3;
}
export class QuadraticBezierCurve extends Curve<Vector2> {
  constructor(v0?: Vector2, v1?: Vector2, v2?: Vector2);
  readonly isQuadraticBezierCurve: true; v0: Vector2; v1: Vector2; v2: Vector2;
}
export class QuadraticBezierCurve3 extends Curve<Vector3> {
  constructor(v0?: Vector3, v1?: Vector3, v2?: Vector3);
  readonly isQuadraticBezierCurve3: true; v0: Vector3; v1: Vector3; v2: Vector3;
}
export class CubicBezierCurve extends Curve<Vector2> {
  constructor(v0?: Vector2, v1?: Vector2, v2?: Vector2, v3?: Vector2);
  readonly isCubicBezierCurve: true; v0: Vector2; v1: Vector2; v2: Vector2; v3: Vector2;
}
export class CubicBezierCurve3 extends Curve<Vector3> {
  constructor(v0?: Vector3, v1?: Vector3, v2?: Vector3, v3?: Vector3);
  readonly isCubicBezierCurve3: true; v0: Vector3; v1: Vector3; v2: Vector3; v3: Vector3;
}
export class SplineCurve extends Curve<Vector2> {
  constructor(points?: Vector2[]); readonly isSplineCurve: true; points: Vector2[];
}
export type CatmullRomType = 'centripetal' | 'chordal' | 'catmullrom';
export class CatmullRomCurve3 extends Curve<Vector3> {
  constructor(points?: Vector3[], closed?: boolean, curveType?: CatmullRomType, tension?: number);
  readonly isCatmullRomCurve3: true; points: Vector3[]; closed: boolean; curveType: CatmullRomType; tension: number;
}
export class EllipseCurve extends Curve<Vector2> {
  constructor(x?: number, y?: number, xRadius?: number, yRadius?: number, start?: number, end?: number, clockwise?: boolean, rotation?: number);
  readonly isEllipseCurve: true; aX: number; aY: number; xRadius: number; yRadius: number;
  aStartAngle: number; aEndAngle: number; aClockwise: boolean; aRotation: number;
}
export class ArcCurve extends EllipseCurve {
  constructor(x?: number, y?: number, radius?: number, start?: number, end?: number, clockwise?: boolean);
  readonly isArcCurve: true;
}
interface PathCommands {
  moveTo(x: number, y: number): this; lineTo(x: number, y: number): this;
  quadraticCurveTo(cx: number, cy: number, x: number, y: number): this;
  bezierCurveTo(x1: number, y1: number, x2: number, y2: number, x: number, y: number): this;
  splineThru(points: Vector2[]): this;
}
export interface Path extends PathCommands {}
export class Path extends CurvePath<Vector2> {
  constructor(points?: readonly Vector2Like[]); currentPoint: Vector2; setFromPoints(points: readonly Vector2Like[]): this;
  arc(x: number, y: number, radius: number, start: number, end: number, clockwise?: boolean): this;
  absarc(x: number, y: number, radius: number, start: number, end: number, clockwise?: boolean): this;
  ellipse(x: number, y: number, rx: number, ry: number, start: number, end: number, clockwise?: boolean, rotation?: number): this;
  absellipse(x: number, y: number, rx: number, ry: number, start: number, end: number, clockwise?: boolean, rotation?: number): this;
}
export class Shape extends Path {
  uuid: string; holes: Path[]; getPointsHoles(divisions?: number): Vector2[][];
  extractPoints(divisions?: number): { shape: Vector2[]; holes: Vector2[][] };
}
export interface ShapePath extends PathCommands {}
export class ShapePath {
  color: Color; subPaths: Path[]; currentPath: Path | null;
  toShapes(isCCW?: boolean, noHoles?: boolean): Shape[];
}
export const ShapeUtils: {
  area(points: readonly Vector2Like[]): number; isClockWise(points: readonly Vector2Like[]): boolean;
  triangulateShape(contour: Vector2Like[], holes?: Vector2Like[][]): [number, number, number][];
};

export interface DrawRange { start: number; count: number }
interface AttributeComponents {
  getComponent(i: number, component: number): number; setComponent(i: number, component: number, value: number): this;
  getX(i: number): number; getY(i: number): number; getZ(i: number): number; getW(i: number): number;
  setX(i: number, x: number): this; setY(i: number, y: number): this; setZ(i: number, z: number): this; setW(i: number, w: number): this;
  setXY(i: number, x: number, y: number): this; setXYZ(i: number, x: number, y: number, z: number): this;
  setXYZW(i: number, x: number, y: number, z: number, w: number): this;
  applyMatrix4(m: Matrix4): this; applyNormalMatrix(m: Matrix3): this; transformDirection(m: Matrix4): this;
  copyAt(i: number, source: GeometryAttribute, sourceIndex: number): this;
}
declare class TypedAttribute<A extends NumericArray> extends BufferAttribute<A> {
  constructor(array: number | ArrayLike<number> | ArrayBuffer, itemSize: number, normalized?: boolean);
  copyArray(values: ArrayLike<number>): this; onUpload(fn: () => void): this;
  toJSON(): { type: string; itemSize: number; array: number[]; normalized: boolean; name?: string; usage?: number };
}
export class Float32BufferAttribute extends TypedAttribute<Float32Array> { static ArrayType: Float32ArrayConstructor }
/** Constructor values are binary16 words; component accessors convert to/from numbers. */
export class Float16BufferAttribute extends TypedAttribute<Uint16Array> { static ArrayType: Uint16ArrayConstructor; readonly isFloat16BufferAttribute: true }
export class Int8BufferAttribute extends TypedAttribute<Int8Array> { static ArrayType: Int8ArrayConstructor }
export class Int16BufferAttribute extends TypedAttribute<Int16Array> { static ArrayType: Int16ArrayConstructor }
export class Int32BufferAttribute extends TypedAttribute<Int32Array> { static ArrayType: Int32ArrayConstructor }
export class Uint8BufferAttribute extends TypedAttribute<Uint8Array> { static ArrayType: Uint8ArrayConstructor }
export class Uint8ClampedBufferAttribute extends TypedAttribute<Uint8ClampedArray> { static ArrayType: Uint8ClampedArrayConstructor }
export class Uint16BufferAttribute extends TypedAttribute<Uint16Array> { static ArrayType: Uint16ArrayConstructor }
export class Uint32BufferAttribute extends TypedAttribute<Uint32Array> { static ArrayType: Uint32ArrayConstructor }
export class InterleavedBuffer<A extends NumericArray = NumericArray> {
  constructor(array: A, stride: number);
  readonly isInterleavedBuffer: true; uuid: string; array: A; stride: number; count: number; version: number; usage: number;
  updateRanges: DrawRange[]; set needsUpdate(value: boolean);
  setUsage(usage: number): this; set(values: ArrayLike<number>, offset?: number): this;
  copy(src: InterleavedBuffer<A>): this; copyAt(i: number, source: InterleavedBuffer, sourceIndex: number): this;
  addUpdateRange(start: number, count: number): void; clearUpdateRanges(): void;
  onUpload(fn: () => void): this; clone(data?: object): this;
}
export class InstancedInterleavedBuffer<A extends NumericArray = NumericArray> extends InterleavedBuffer<A> {
  constructor(array: A, stride: number, meshPerAttribute?: number);
  readonly isInstancedInterleavedBuffer: true; meshPerAttribute: number;
}
export interface InterleavedBufferAttribute<A extends NumericArray = NumericArray> extends AttributeComponents {}
export class InterleavedBufferAttribute<A extends NumericArray = NumericArray> {
  constructor(data: InterleavedBuffer<A>, itemSize: number, offset: number, normalized?: boolean);
  readonly isInterleavedBufferAttribute: true; data: InterleavedBuffer<A>; offset: number; name: string;
  itemSize: number; normalized: boolean; readonly array: A; readonly count: number; readonly version: number;
  set needsUpdate(value: boolean); clone(): BufferAttribute<A>; clone(data: object): InterleavedBufferAttribute<A>;
}
export class GLBufferAttribute {
  constructor(buffer: WebGLBuffer, type: number, itemSize: number, elementSize: number, count: number);
  readonly isGLBufferAttribute: true; buffer: WebGLBuffer; type: number; itemSize: number; elementSize: number;
  count: number; version: number; name: string; set needsUpdate(value: boolean);
  setBuffer(buffer: WebGLBuffer): this; setType(type: number, elementSize: number): this;
  setItemSize(size: number): this; setCount(count: number): this;
}
export type GeometryAttribute = BufferAttribute | InterleavedBufferAttribute;
export interface GeometryGroup extends DrawRange { materialIndex: number }
export interface GroupDraw extends GeometryGroup { material: SurfaceMaterial; group: GeometryGroup | null }
export class BufferGeometry extends Disposable {
  attributes: Record<string, GeometryAttribute>;
  morphAttributes: Record<string, GeometryAttribute[]>; morphTargetsRelative: boolean;
  readonly isBufferGeometry: true; name: string; type: string; userData: Record<string, unknown>;
  index: BufferAttribute | null; getIndex(): BufferAttribute | null;
  version: number; set needsUpdate(value: boolean);
  boundingBox: Box3 | null; boundingSphere: Sphere | null;
  clone(): this; copy(source: BufferGeometry): this; setFromPoints(points: readonly (Vector2Like | Vector3Like)[]): this;
  computeBoundingBox(): void; computeBoundingSphere(): void; computeTangents(): void;
  applyMatrix4(m: Matrix4): this; rotateX(angle: number): this; rotateY(angle: number): this; rotateZ(angle: number): this;
  scale(x: number, y: number, z: number): this; translate(x: number, y: number, z: number): this;
  center(): this; toNonIndexed(): BufferGeometry;
  groups: GeometryGroup[];
  drawRange: DrawRange;
  setAttribute(name: string, attribute: GeometryAttribute | GLBufferAttribute): this;
  getAttribute(name: string): GeometryAttribute | GLBufferAttribute | undefined;
  deleteAttribute(name: string): this;
  addGroup(start: number, count: number, materialIndex?: number): this;
  clearGroups(): this;
  setDrawRange(start: number, count: number): this;
  drawGroups(materials: MaterialInput): IterableIterator<GroupDraw>;
  setIndex(index: BufferAttribute | ArrayLike<number> | Iterable<number> | null): this;
  computeVertexNormals(): this;
}
export class InstancedBufferGeometry extends BufferGeometry {
  readonly isInstancedBufferGeometry: true;
  instanceCount: number;
}
export class BoxGeometry extends BufferGeometry {
  constructor(width?: number, height?: number, depth?: number, widthSegments?: number, heightSegments?: number, depthSegments?: number);
  parameters: { width: number; height: number; depth: number; widthSegments: number; heightSegments: number; depthSegments: number };
}
export class SphereGeometry extends BufferGeometry {
  constructor(radius?: number, widthSegments?: number, heightSegments?: number, phiStart?: number, phiLength?: number,
    thetaStart?: number, thetaLength?: number);
  parameters: { radius: number; widthSegments: number; heightSegments: number; phiStart: number; phiLength: number; thetaStart: number; thetaLength: number };
}
export class PlaneGeometry extends BufferGeometry {
  constructor(width?: number, height?: number, widthSegments?: number, heightSegments?: number);
}
interface CylinderParameters {
  height: number; radialSegments: number; heightSegments: number; openEnded: boolean; thetaStart: number; thetaLength: number;
}
export class CylinderGeometry extends BufferGeometry {
  constructor(radiusTop?: number, radiusBottom?: number, height?: number, radialSegments?: number,
    heightSegments?: number, openEnded?: boolean, thetaStart?: number, thetaLength?: number);
  parameters: CylinderParameters & { radiusTop: number; radiusBottom: number };
}
export class ConeGeometry extends BufferGeometry {
  constructor(radius?: number, height?: number, radialSegments?: number, heightSegments?: number,
    openEnded?: boolean, thetaStart?: number, thetaLength?: number);
  parameters: CylinderParameters & { radius: number };
}
export class TorusGeometry extends BufferGeometry {
  constructor(radius?: number, tube?: number, radialSegments?: number, tubularSegments?: number);
}
export class CapsuleGeometry extends BufferGeometry {
  constructor(radius?: number, length?: number, capSegments?: number, radialSegments?: number);
}
export class TorusKnotGeometry extends BufferGeometry {
  constructor(radius?: number, tube?: number, tubularSegments?: number, radialSegments?: number);
}
export class CircleGeometry extends BufferGeometry {
  constructor(radius?: number, segments?: number, thetaStart?: number, thetaLength?: number);
  parameters: { radius: number; segments: number; thetaStart: number; thetaLength: number };
}
export class RingGeometry extends BufferGeometry {
  constructor(innerRadius?: number, outerRadius?: number, thetaSegments?: number, phiSegments?: number,
    thetaStart?: number, thetaLength?: number);
}
export class PolyhedronGeometry extends BufferGeometry {
  constructor(vertices?: ArrayLike<number>, indices?: ArrayLike<number>, radius?: number, detail?: number);
  parameters: { radius: number; detail: number; vertices?: ArrayLike<number>; indices?: ArrayLike<number> };
}
export class DodecahedronGeometry extends PolyhedronGeometry { constructor(radius?: number, detail?: number) }
export class WireframeGeometry extends BufferGeometry {
  constructor(geometry: BufferGeometry); parameters: { geometry: BufferGeometry };
}
export class ShapeGeometry extends BufferGeometry {
  constructor(shapes?: Shape | Shape[], curveSegments?: number);
  parameters: { shapes: Shape | Shape[]; curveSegments: number };
}
export class TetrahedronGeometry extends PolyhedronGeometry {
  constructor(radius?: number, detail?: number);
}
export class OctahedronGeometry extends PolyhedronGeometry {
  constructor(radius?: number, detail?: number);
}
export class IcosahedronGeometry extends BufferGeometry {
  constructor(radius?: number, detail?: number);
}
export class LatheGeometry extends BufferGeometry {
  constructor(points: readonly Vector2Like[], segments?: number, phiStart?: number, phiLength?: number);
}
export interface ExtrudeOptions {
  depth?: number; steps?: number; curveSegments?: number; bevelEnabled?: boolean;
  bevelThickness?: number; bevelSize?: number; bevelOffset?: number; bevelSegments?: number;
}
export function buildExtrudeGeometry(shapes: Shape | Shape[], options?: ExtrudeOptions): BufferGeometry;
export class ExtrudeGeometry extends BufferGeometry {
  constructor(shape: Shape | Shape[] | Iterable<Vector2Like> | { getPoints(): Iterable<Vector2Like> }, options?: ExtrudeOptions);
}
export type TubePath = { getPoint(t: number): Vector3 } | { getPointAt(t: number): Vector3 };
export class TubeGeometry extends BufferGeometry {
  constructor(path: TubePath, tubularSegments?: number, radius?: number, radialSegments?: number, closed?: boolean);
}
/** Line endpoint pairs, not triangle vertices. The threshold is in degrees. */
export class EdgesGeometry extends BufferGeometry {
  constructor(geometry: BufferGeometry, thresholdAngle?: number);
  parameters: { geometry: BufferGeometry; thresholdAngle: number };
}

export const RGBAFormat: 'rgba8unorm';
export const RGBA16FFormat: 'rgba16float';
export const R16FFormat: 'r16float';
export const RGBA32FFormat: 'rgba32float';
export const UnsignedByteType: 1009;
export const HalfFloatType: 1016;
export const FloatType: 1015;
export type TextureType = 1009 | 1010 | 1011 | 1012 | 1013 | 1014 | 1015 | 1016 | 1017 | 1018 | 1020 | 35902;
/** IEEE binary16 bit patterns, ready for half-float uploads. */
export function float32ToFloat16Array(values: Float32Array): Uint16Array;
export const RG16FFormat: 'rg16float';
export const RedFormat: 'r8unorm';
export const DepthFormat: 'depth';
export const DepthStencilFormat: 'depth-stencil';
export const Depth24PlusFormat: 'depth24plus';
export const Depth24PlusStencil8Format: 'depth24plus-stencil8';
export const Depth32FloatFormat: 'depth32float';
export const BC1Format: 'bc1-rgba-unorm';
export const BC2Format: 'bc2-rgba-unorm';
export const BC3Format: 'bc3-rgba-unorm';
export const BC4Format: 'bc4-r-unorm';
export const BC5Format: 'bc5-rg-unorm';
export const BC7Format: 'bc7-rgba-unorm';
export const ETC2Format: 'etc2-rgba8unorm';
export const ASTC4x4Format: 'astc-4x4-unorm';
export const RepeatWrapping: 1000;
export const ClampToEdgeWrapping: 1001;
export const MirroredRepeatWrapping: 1002;
export const NearestFilter: 1003;
export const LinearFilter: 1006;
export const LinearMipmapLinearFilter: 1008;
export type Wrapping = typeof RepeatWrapping | typeof ClampToEdgeWrapping | typeof MirroredRepeatWrapping;
export type MagnificationFilter = typeof NearestFilter | typeof LinearFilter;
export type MinificationFilter = MagnificationFilter | 1004 | 1005 | 1007 | 1008;
export type ColorFormat = typeof RGBAFormat | typeof RGBA16FFormat | typeof RG16FFormat | typeof RedFormat
  | typeof R16FFormat | typeof RGBA32FFormat | 1021 | 1022 | 1024 | 1025 | 1029 | 1030 | 1031 | 1032 | 1033;
export type DepthTextureFormat = typeof DepthFormat | typeof DepthStencilFormat | typeof Depth24PlusFormat
  | typeof Depth24PlusStencil8Format | typeof Depth32FloatFormat;
export type DecodableBCFormat = typeof BC1Format | typeof BC3Format | typeof BC4Format | typeof BC5Format;
export type CompressedFormat = DecodableBCFormat | typeof BC2Format | typeof BC7Format | typeof ETC2Format | typeof ASTC4x4Format
  | 33776 | 33777 | 33778 | 33779 | 35840 | 35841 | 35842 | 35843 | 36196 | 36283 | 36284 | 36285 | 36286
  | 36492 | 36494 | 36495 | 37492 | 37496 | 37808 | 37809 | 37810 | 37811 | 37812 | 37813 | 37814 | 37815
  | 37816 | 37817 | 37818 | 37819 | 37820 | 37821;
export type TextureFormat = ColorFormat | DepthTextureFormat | CompressedFormat;
export type RendererCanvas = HTMLCanvasElement | OffscreenCanvas;
export interface ImageSize { width: number; height: number }
export interface PixelImage<T extends NumericArray | null = NumericArray> extends ImageSize { data: T }
export type TextureImage = TexImageSource | PixelImage<NumericArray | null> | ImageSize;
type TextureSource = TextureImage | TextureImage[] | null;
export class Source<D = TextureSource> {
  constructor(data?: D); readonly isSource: true; uuid: string; data: D; dataReady: boolean;
  version: number; set needsUpdate(value: boolean); toJSON(meta?: object | string): { uuid: string; url: unknown };
}
export class Texture<Image extends TextureSource = TextureSource> extends Disposable {
  constructor(image?: Image, format?: TextureFormat, type?: TextureType);
  readonly isTexture: true;
  static Source: typeof Source;
  name: string; colorSpace: string; mapping: number; flipY: boolean; anisotropy: number;
  rotation: number; offset: Vector2; center: Vector2; source: Source<Image>;
  channel: number; matrix: Matrix3; matrixAutoUpdate: boolean; userData: Record<string, unknown>;
  unpackAlignment: number; premultiplyAlpha: boolean; onUpdate: ((texture: Texture) => void) | null;
  mipmaps: readonly (TextureImage | CompressedMip | { image: TextureImage[] })[];
  updateMatrix(): void; copy(source: Texture<Image>): this; clone(): this;
  type: TextureType;
  image: Image;
  readonly width: Image extends ImageSize ? number : number | undefined;
  readonly height: Image extends ImageSize ? number : number | undefined;
  readonly depth: Image extends { depth: number } ? number : number | undefined;
  repeat: Vector2;
  version: number;
  generateMipmaps: boolean;
  format: TextureFormat;
  wrapS: Wrapping; wrapT: Wrapping;
  magFilter: MagnificationFilter; minFilter: MinificationFilter;
  needsUpdate: boolean;
  updateRanges: DrawRange[];
  addUpdateRange(start: number, count: number): this;
  clearUpdateRanges(): this;
}
export class DataTexture<T extends NumericArray = NumericArray> extends Texture<PixelImage<T>> {
  constructor(data: T, width: number, height: number, format?: ColorFormat, type?: TextureType);
  readonly isDataTexture: true;
  format: ColorFormat;
}
export class CanvasTexture<C extends RendererCanvas = RendererCanvas> extends Texture<C> {
  constructor(image: C);
  readonly isCanvasTexture: true;
}
export class DepthTexture extends Texture<ImageSize> {
  constructor(width?: number, height?: number, typeOrFormat?: 1012 | 1014 | 1015 | 1020 | 1026 | 1027 | DepthTextureFormat,
    mapping?: number, wrapS?: Wrapping, wrapT?: Wrapping, magFilter?: MagnificationFilter,
    minFilter?: MinificationFilter, anisotropy?: number, format?: DepthTextureFormat | 1026 | 1027);
  readonly isDepthTexture: true;
  format: DepthTextureFormat; compareFunction: DepthFunction | null;
}
/** Mip payloads are layer-major, with the largest mip first. */
export type CompressedMip = AssetBytes | { data: AssetBytes; width?: number; height?: number };
export class CompressedTexture<I extends ImageSize | TextureImage[] = ImageSize> extends Texture<I> {
  constructor(mipmaps?: readonly CompressedMip[], width?: number, height?: number, format?: CompressedFormat);
  readonly isCompressedTexture: true;
  mipmaps: readonly CompressedMip[];
  format: CompressedFormat;
}
interface ArrayLayers {
  layerUpdates: Set<number>;
  addLayerUpdate(layer: number): this;
  clearLayerUpdates(): this;
}
export interface CompressedArrayTexture extends ArrayLayers {}
export class CompressedArrayTexture extends CompressedTexture {
  constructor(mipmaps?: readonly CompressedMip[], width?: number, height?: number, depth?: number, format?: CompressedFormat);
  readonly isCompressedArrayTexture: true;
  image: ImageSize & { depth: number };
  readonly depth: number;
}
export interface DataArrayTexture<T extends NumericArray | null = NumericArray | null> extends ArrayLayers {}
export class DataArrayTexture<T extends NumericArray | null = NumericArray | null> extends Texture<PixelImage<T> & { depth: number }> {
  constructor(data?: T, width?: number, height?: number, depth?: number, format?: ColorFormat, type?: TextureType);
  readonly isDataArrayTexture: true;
  format: ColorFormat;
  data: T;
}
export class Data3DTexture<T extends NumericArray | null = NumericArray | null> extends Texture<PixelImage<T> & { depth: number }> {
  constructor(data?: T, width?: number, height?: number, depth?: number, format?: ColorFormat, type?: TextureType);
  readonly isData3DTexture: true;
  format: ColorFormat;
  data: T;
  wrapR: Wrapping;
  unpackAlignment: number;
}
export class CubeTexture extends Texture<TextureImage[]> {
  constructor(images?: TextureImage[]);
  readonly isCubeTexture: true;
  images: TextureImage[];
}
export interface RenderTargetOptions {
  width?: number; height?: number; depth?: number; count?: 0 | 1 | 2 | 3 | 4;
  type?: TextureType; generateMipmaps?: boolean;
  format?: ColorFormat; formats?: ColorFormat[];
  samples?: 0 | 1 | 4; colorSpace?: string;
  resolveDepthBuffer?: boolean; resolveStencilBuffer?: boolean;
  depthBuffer?: boolean; stencilBuffer?: boolean;
  depthTexture?: DepthTexture | null;
  ownsDepthTexture?: boolean;
  mipmaps?: boolean;
  minFilter?: MinificationFilter; magFilter?: MagnificationFilter;
}
type TargetTexture = Texture & { readonly isRenderTargetTexture: true; format: ColorFormat };
export type AnyRenderTarget = RenderTarget<TargetTexture | TargetTexture[]>;
export class RenderTarget<A extends TargetTexture | TargetTexture[] = TargetTexture> extends Disposable {
  constructor(options?: RenderTargetOptions);
  constructor(width?: number, height?: number, options?: RenderTargetOptions);
  readonly isRenderTarget: true;
  version: number; set needsUpdate(value: boolean);
  viewport: Vector4; scissor: Vector4; scissorTest: boolean;
  resolveDepthBuffer: boolean; resolveStencilBuffer: boolean;
  width: number; height: number;
  format: ColorFormat;
  get samples(): 1 | 4; set samples(value: 0 | 1 | 4);
  depthBuffer: boolean; stencilBuffer: boolean;
  depthTexture: DepthTexture | null;
  ownsDepthTexture: boolean;
  mipmaps: boolean;
  depth: number; count: number; texture: A; textures: TargetTexture[]; readonly isWebGLMultipleRenderTargets: boolean;
  setSize(width: number, height: number, depth?: number): this;
  clone(): this;
}
export class WebGLRenderTarget extends RenderTarget { readonly isWebGLRenderTarget: true; }
export class WebGLMultipleRenderTargets extends RenderTarget<TargetTexture[]> {
  constructor(width: number, height: number, count?: 1 | 2 | 3 | 4, options?: RenderTargetOptions);
  readonly isWebGLMultipleRenderTargets: true;
}
export class WebGL3DRenderTarget extends RenderTarget<TargetTexture & Data3DTexture> {
  constructor(width: number, height: number, depth: number, options?: RenderTargetOptions);
  readonly isWebGL3DRenderTarget: true;
}
export class WebGLArrayRenderTarget extends RenderTarget<TargetTexture & DataArrayTexture> {
  constructor(width: number, height: number, depth: number, options?: RenderTargetOptions);
  readonly isWebGLArrayRenderTarget: true;
}
export class WebGLCubeRenderTarget extends RenderTarget<TargetTexture & CubeTexture> {
  constructor(size?: number, options?: RenderTargetOptions); readonly isWebGLCubeRenderTarget: true;
  setSize(size: number): this; clear(renderer: Renderer, color?: boolean, depth?: boolean, stencil?: boolean): this;
  fromEquirectangularTexture(renderer: Renderer, texture: Texture): this;
}
export class PingPongTarget extends Disposable {
  constructor(target: RenderTarget | RenderTargetOptions);
  constructor(width?: number, height?: number, options?: RenderTargetOptions);
  read: RenderTarget; write: RenderTarget;
  swap(): this;
  setSize(width: number, height: number): this;
}
export type ClearColor = ColorRepresentation | readonly [number, number, number, number?] | NumericArray;
export interface FrameGraphTargetDescriptor extends Pick<RenderTargetOptions, 'width' | 'height' | 'format' | 'samples' | 'depthBuffer'> {
  /** Enables a depth attachment, not the layer count of RenderTargetOptions.depth. */
  depth?: boolean;
}
export interface FramePass<R extends PassRenderer = PassRenderer> {
  name?: string;
  target?: AnyRenderTarget | string | null;
  inputs?: string[];
  outputs?: string[];
  clearColor?: boolean | ClearColor;
  clearDepth?: boolean | number;
  clearStencil?: boolean | number;
  execute(renderer: R, pass: FramePass<R>): void;
}
export type FrameGraphPass<R extends PassRenderer = PassRenderer> = FramePass<R>;
/** Synchronous dependency-ordered passes. Use try/finally to endFrame even when a pass throws. */
export class FrameGraph<R extends PassRenderer = PassRenderer> {
  renderer: R | null;
  passes: FramePass<R>[];
  declareTarget(name: string, descriptor?: FrameGraphTargetDescriptor): this;
  getTarget(name: string): RenderTarget | null;
  dispose(): void;
  beginFrame(renderer: R): this;
  addPass(pass: FramePass<R>): this;
  run(): this;
  endFrame(): this;
}
export class CompactSkinPalette {
  constructor(maxBones: number);
  constructor(boneMap?: ArrayLike<number>, maxBones?: number);
  maxBones: number;
  boneMap: Uint32Array;
  data: Float32Array;
  update(worldMatrices: ArrayLike<number> | readonly (Matrix4Like | ArrayLike<number> | { matrixWorld: Matrix4Like })[],
    boneMap?: ArrayLike<number>): Float32Array;
}
export class InstancedSkinAtlas extends Texture<PixelImage<Float32Array>> {
  constructor(maxInstances: number);
  readonly isInstancedSkinAtlas: true;
  readonly width: 96;
  format: 'rgba32float';
  data: Float32Array;
  /** Exactly 24 column-major matrices (384 floats) per row. */
  updateRow(instanceIndex: number, paletteFloats: ArrayLike<number>): this;
  /** Ranges are in rows. Supply a version to recover updates for another renderer. */
  consumeDirtyRanges(since?: number): DrawRange[];
}
export interface EnvironmentData {
  size: number;
  levels: { size: number; faces: Uint8Array[] }[];
  maxMip: number;
  lut: Uint8Array;
}
export class PMREMGenerator {
  constructor(renderer?: Renderer | null); renderer: Renderer | null | undefined;
  compileEquirectangularShader(): void;
  fromEquirectangular(texture: Texture): WebGLCubeRenderTarget;
  fromScene(scene: Scene, sigma?: number, near?: number, far?: number): WebGLCubeRenderTarget;
  dispose(): void;
  /** Returns owned CPU data for the procedural environment, not a GPU texture. */
  generate(size?: number): EnvironmentData;
}
export const FrontSide: 0;
export const BackSide: 1;
export const DoubleSide: 2;
export type Side = typeof FrontSide | typeof BackSide | typeof DoubleSide;
export const NoBlending: 0;
export const NormalBlending: 1;
export const AdditiveBlending: 2;
export const SubtractiveBlending: 3;
export const MultiplyBlending: 4;
export const CustomBlending: 5;
export const NeverDepth: 0;
export const AlwaysDepth: 1;
export const LessDepth: 2;
export const LessEqualDepth: 3;
export const GreaterEqualDepth: 5;
export const KeepStencilOp: 7680;
export const ReplaceStencilOp: 7681;
export const ZeroStencilOp: 0;
export const EqualStencilOp: 514;
export const NotEqualStencilOp: 517;
export const AlwaysStencilFunc: 519;
export type Blending = 0 | 1 | 2 | 3 | 4 | 5;
export type DepthFunction = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
export type StencilFunction = 512 | 513 | 514 | 515 | 516 | 517 | 518 | 519;
export type StencilOperation = 0 | 7680 | 7681 | 7682 | 7683 | 5386 | 34055 | 34056;
export interface PipelineState {
  blending: Blending;
  blendSrc: number; blendDst: number; blendEquation: number;
  blendSrcAlpha?: number; blendDstAlpha?: number; blendEquationAlpha?: number;
  colorWrite?: boolean;
  depthTest: boolean; depthWrite: boolean; depthFunc: DepthFunction;
  stencilWrite: boolean; stencilFunc: StencilFunction; stencilRef: number; stencilMask: number;
  stencilFuncMask?: number; stencilWriteMask?: number;
  stencilZPass: StencilOperation; stencilFail: StencilOperation; stencilZFail: StencilOperation;
  polygonOffset: boolean; polygonOffsetFactor: number; polygonOffsetUnits: number;
  side: Side; visible: boolean; transparent: boolean; opacity: number; alphaTest: number;
}
export interface VertexAttributeLayout {
  name: string;
  location?: number; shaderLocation?: number;
  type?: string; format?: string;
  arrayStride?: number; offset?: number;
  stepMode?: 'vertex' | 'instance';
}
export type VertexLayout = readonly VertexAttributeLayout[]
  | ((material: ShaderMaterial, geometry: BufferGeometry) => readonly VertexAttributeLayout[]);
export type WGSLSource = string | { vertex: string; fragment: string };
export type WGSLShader = WGSLSource | ((material: ShaderMaterial, renderer: WebGPUBackend) => WGSLSource);
export type ShaderSource = { vertexShader: string; fragmentShader: string } | { wgsl: WGSLSource };
export type UniformValue = number | boolean | null | NumericArray | Vector2 | Vector3 | Vector4 | Color | Matrix3 | Matrix4
  | Texture | RenderTarget | StorageBuffer | readonly UniformValue[] | { [field: string]: UniformValue };
export class Uniform<T = UniformValue> {
  constructor(value: T); value: T; clone(): Uniform<T>;
}
export class UniformsGroup extends EventDispatcher {
  readonly isUniformsGroup: true; id: number; name: string; usage: number; uniforms: Uniform<unknown>[];
  add(uniform: Uniform<unknown>): this; remove(uniform: Uniform<unknown>): this;
  setName(name: string): this; setUsage(usage: number): this; dispose(): this;
  copy(source: UniformsGroup): this; clone(): UniformsGroup;
}
export type Uniforms = Record<string, UniformValue | { value: UniformValue }>;
type UniformBlock = Record<string, { value: UniformValue }>;
export function cloneUniforms<U extends object>(uniforms: U): U;
export function mergeUniforms<U extends object[]>(blocks: readonly [...U]): UnionToIntersection<U[number]>;
type UnionToIntersection<U> = (U extends unknown ? (arg: U) => void : never) extends ((arg: infer I) => void) ? I : never;
export function cloneUniformsGroups(groups: readonly UniformsGroup[]): UniformsGroup[];
export const UniformsUtils: {
  clone: typeof cloneUniforms; merge: typeof mergeUniforms; cloneUniforms: typeof cloneUniforms;
  mergeUniforms: typeof mergeUniforms; cloneUniformsGroups: typeof cloneUniformsGroups;
};
export const UniformsLib: Record<string, UniformBlock>;
export const ShaderChunk: Record<string, string>;
export interface ShaderDefinition { uniforms: UniformBlock; vertexShader: string; fragmentShader: string }
export const ShaderLib: Record<string, ShaderDefinition>;
export interface ShaderBindingEntry { group: number; binding: number; name: string; type: string; space?: string }
export interface ShaderDraw extends GroupDraw {
  object: Object3D; geometry: BufferGeometry; instanceCount: number;
  topology: 'point-list' | 'line-list' | 'line-strip' | 'triangle-list';
  camera: Camera; scene: Scene; renderer: Renderer; values: Uniforms; entry: ShaderBindingEntry;
}
export type PackUniforms = (uniforms: Uniforms, draw: ShaderDraw) => NumericArray | readonly number[] | undefined;
export interface ShaderFamily {
  name?: string;
  match?: (material: ShaderMaterial) => boolean;
  vert?: string; frag?: string;
  vertexShader?: string; fragmentShader?: string;
  glsl?: { vertex: string; fragment: string } | readonly [string, string];
  wgsl?: WGSLShader;
  vertexLayout?: VertexLayout;
  bindings?: ShaderBindings;
  packUniforms?: PackUniforms;
}
export type NamedShaderFamily = ShaderFamily & { name: string };
export function simple<S extends ShaderFamily>(spec: S): S & { match: (material: ShaderMaterial) => boolean };
export class ShaderFamilyRegistry {
  static simple: typeof simple;
  simple: typeof simple;
  register(name: string, spec: ShaderFamily): this;
  register(spec: NamedShaderFamily): this;
  unregister(name: string): boolean;
  list(): string[];
  match(material: ShaderMaterial): NamedShaderFamily | null;
}
export interface ShaderState extends PipelineState {
  vertexShader: string; fragmentShader: string;
  vertexEntryPoint?: string; fragmentEntryPoint?: string;
  /** WGSL module, stage pair, generator, or a registered family name. */
  wgsl: WGSLShader | null;
  defines: Record<string, boolean | string | number>;
  vertexLayout: VertexLayout | null;
  bindings?: ShaderBindings;
  packUniforms?: PackUniforms;
  extraPasses: ShaderMaterial[];
  onBeforeCompile: (shader: ShaderSource, renderer: WebGPUBackend | WebGL2Renderer) => void;
  userData: Record<string, unknown> & { shaderFamily?: string };
}
export type ShaderMaterialParameters<U extends Uniforms = Uniforms> = MaterialParameters & Partial<ShaderState> & {
  uniforms?: U; uniformsNeedUpdate?: boolean; glslVersion?: string | null; extensions?: Record<string, boolean>;
};
export interface ShaderMaterial<U extends Uniforms = Uniforms> extends Omit<ShaderState, keyof Material> {}
export class ShaderMaterial<U extends Uniforms = Uniforms> extends Material {
  constructor(params?: ShaderMaterialParameters<U>);
  readonly isMaterial: true;
  readonly isShaderMaterial: true;
  readonly isRawShaderMaterial: boolean;
  uniforms: U; uniformsNeedUpdate: boolean; extensions: Record<string, boolean>; glslVersion: string | null;
  blending: Blending; blendSrc: number; blendDst: number; blendEquation: number; depthFunc: DepthFunction;
  stencilWrite: boolean; stencilFunc: StencilFunction; stencilRef: number; stencilMask: number;
  stencilZPass: StencilOperation; stencilFail: StencilOperation; stencilZFail: StencilOperation;
  userData: ShaderState['userData'];
}
export class RawShaderMaterial<U extends Uniforms = Uniforms> extends ShaderMaterial<U> {
  readonly isRawShaderMaterial: true;
}
export interface MaterialParameters extends Partial<PipelineState> {
  name?: string; userData?: Record<string, unknown>; fog?: boolean; toneMapped?: boolean;
  premultipliedAlpha?: boolean; forceSinglePass?: boolean;
  onBeforeCompile?: ShaderState['onBeforeCompile']; onBeforeRender?: RenderHook;
  flatShading?: boolean; wireframe?: boolean; vertexColors?: boolean; alphaMap?: Texture | null;
  clippingPlanes?: Plane[] | null; clipIntersection?: boolean; clipShadows?: boolean;
  roughnessMap?: Texture | null; metalnessMap?: Texture | null;
  bumpMap?: Texture | null; bumpScale?: number; normalMapType?: 0 | 1;
  displacementMap?: Texture | null; displacementScale?: number; displacementBias?: number;
  lightMap?: Texture | null; lightMapIntensity?: number; aoMap?: Texture | null; aoMapIntensity?: number;
  envMap?: Texture | null; envMapIntensity?: number; reflectivity?: number; refractionRatio?: number;
  color?: ColorRepresentation;
  emissive?: ColorRepresentation;
  emissiveIntensity?: number;
  opacity?: number;
  transparent?: boolean;
  side?: Side;
  visible?: boolean;
  roughness?: number;
  metalness?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  sheen?: number;
  transmission?: number;
  rim?: number;
  normalScale?: Vector2;
  map?: Texture | null;
  normalMap?: Texture | null;
  ormMap?: Texture | null;
  emissiveMap?: Texture | null;
}
export interface Material extends MaterialParameters {}
export class Material extends Disposable {
  constructor(params?: MaterialParameters);
  readonly isMaterial: true; type: string; name: string; userData: Record<string, unknown>;
  version: number; needsUpdate: boolean; clone(): this; copy(source: Material): this;
  get onBeforeRender(): RenderHook & (() => void); set onBeforeRender(hook: RenderHook);
  get onBeforeCompile(): ShaderState['onBeforeCompile'] & (() => void); set onBeforeCompile(hook: ShaderState['onBeforeCompile']);
  customProgramCacheKey(): string;
  depthTest: boolean; depthWrite: boolean; colorWrite: boolean; alphaTest: number;
  polygonOffset: boolean; polygonOffsetFactor: number; polygonOffsetUnits: number;
  vertexColors: boolean; premultipliedAlpha: boolean; fog: boolean; toneMapped: boolean; forceSinglePass: boolean;
  envMapIntensity: number; lightMapIntensity: number; bumpScale: number; wireframe: boolean;
  color: Color; emissive: Color; emissiveIntensity: number;
  opacity: number; transparent: boolean; side: Side; visible: boolean;
  roughness: number; metalness: number; clearcoat: number; clearcoatRoughness: number;
  sheen: number; transmission: number; rim: number;
  normalScale: Vector2;
  map: Texture | null; normalMap: Texture | null; ormMap?: Texture | null; emissiveMap: Texture | null;
  roughnessMap: Texture | null; metalnessMap: Texture | null; aoMap: Texture | null; alphaMap: Texture | null;
  bumpMap: Texture | null; displacementMap: Texture | null; lightMap: Texture | null; envMap: Texture | null;
}
export class MeshBasicMaterial extends Material { readonly isMeshBasicMaterial: true }
export class MeshLambertMaterial extends Material { readonly isMeshLambertMaterial: true }
export class MeshStandardMaterial extends Material { readonly isMeshStandardMaterial: true }
/** Extended fields are present when supplied; shader defaults are not material properties. */
export interface PhysicalProperties {
  transmissionMap?: Texture | null; ior?: number; thickness?: number; thicknessMap?: Texture | null;
  attenuationDistance?: number; attenuationColor?: ColorRepresentation; dispersion?: number;
  iridescence?: number; iridescenceIOR?: number; iridescenceThicknessRange?: [number, number];
  iridescenceMap?: Texture | null; iridescenceThicknessMap?: Texture | null;
  sheenColor?: ColorRepresentation; sheenRoughness?: number; sheenColorMap?: Texture | null; sheenRoughnessMap?: Texture | null;
  clearcoatMap?: Texture | null; clearcoatNormalMap?: Texture | null; clearcoatNormalScale?: Vector2;
  clearcoatRoughnessMap?: Texture | null; anisotropy?: number; anisotropyRotation?: number; anisotropyMap?: Texture | null;
  specularIntensity?: number; specularColor?: ColorRepresentation; specularIntensityMap?: Texture | null; specularColorMap?: Texture | null;
}
export interface MeshPhysicalMaterialParameters extends MaterialParameters, PhysicalProperties {}
export interface MeshPhysicalMaterial extends PhysicalProperties {}
export class MeshPhysicalMaterial extends MeshStandardMaterial {
  constructor(params?: MeshPhysicalMaterialParameters); readonly isMeshPhysicalMaterial: true;
}
export interface MeshPhongMaterialParameters extends MaterialParameters {
  specular?: ColorRepresentation; shininess?: number; specularMap?: Texture | null;
}
export class MeshPhongMaterial extends Material {
  constructor(params?: MeshPhongMaterialParameters); readonly isMeshPhongMaterial: true;
  shininess: number; specular: Color; specularMap: Texture | null; reflectivity: number; clone(): this;
}
export class MeshToonMaterial extends Material {
  constructor(params?: MaterialParameters & { gradientMap?: Texture | null }); readonly isMeshToonMaterial: true;
  gradientMap: Texture | null; clone(): this;
}
export class MeshNormalMaterial extends Material { readonly isMeshNormalMaterial: true; clone(): this }
export class MeshDepthMaterial extends Material {
  constructor(params?: MaterialParameters & { depthPacking?: 3200 | 3201 | 3202 | 3203 });
  readonly isMeshDepthMaterial: true; depthPacking: 3200 | 3201 | 3202 | 3203; clone(): this;
}
export class MeshDistanceMaterial extends Material {
  constructor(params?: MaterialParameters & { referencePosition?: Vector3; nearDistance?: number; farDistance?: number });
  readonly isMeshDistanceMaterial: true; referencePosition: Vector3; nearDistance: number; farDistance: number; clone(): this;
}
export class MeshMatcapMaterial extends Material {
  constructor(params?: MaterialParameters & { matcap?: Texture | null }); readonly isMeshMatcapMaterial: true;
  matcap: Texture | null; clone(): this;
}
export class ShadowMaterial extends Material { readonly isShadowMaterial: true; clone(): this }
export interface PointsMaterialParameters extends MaterialParameters { size?: number; sizeAttenuation?: boolean }
export class PointsMaterial extends Material {
  constructor(params?: PointsMaterialParameters);
  readonly isPointsMaterial: true;
  size: number; sizeAttenuation: boolean;
}
export interface LineBasicMaterialParameters extends MaterialParameters { linewidth?: number }
export class LineBasicMaterial extends Material {
  constructor(params?: LineBasicMaterialParameters);
  readonly isLineBasicMaterial: true;
  linewidth: number;
}
export interface SpriteMaterialParameters extends MaterialParameters { rotation?: number; sizeAttenuation?: boolean }
export class SpriteMaterial extends Material {
  constructor(params?: SpriteMaterialParameters);
  readonly isSpriteMaterial: true;
  rotation: number; sizeAttenuation: boolean;
}
export type SurfaceMaterial = Material | ShaderMaterial;
export type MaterialInput = SurfaceMaterial | readonly (SurfaceMaterial | null)[];
export class LineDashedMaterial extends LineBasicMaterial {
  constructor(params?: LineBasicMaterialParameters & { scale?: number; dashSize?: number; gapSize?: number });
  readonly isLineDashedMaterial: true; scale: number; dashSize: number; gapSize: number;
}
export class Points<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = PointsMaterial> extends Object3D {
  constructor(geometry?: G, material?: M);
  readonly isPoints: true;
  geometry: G; material: M;
}
export class Line<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = LineBasicMaterial> extends Object3D {
  constructor(geometry?: G, material?: M);
  readonly isLine: true;
  geometry: G; material: M; computeLineDistances(): this;
}
export class LineLoop<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = LineBasicMaterial> extends Line<G, M> {
  readonly isLineLoop: true;
}
export class LineSegments<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = LineBasicMaterial> extends Line<G, M> {
  readonly isLineSegments: true;
}
export class Sprite<M extends Material = SpriteMaterial> extends Object3D {
  constructor(material?: M);
  readonly isSprite: true;
  center: Vector2; material: M;
}
export class Mesh<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = MaterialInput> extends Object3D {
  constructor(geometry?: G, material?: M);
  readonly isMesh: true;
  geometry: G;
  material: M;
}
export class InstancedMesh<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = MaterialInput> extends Mesh<G, M> {
  constructor(geometry: G, material: M, count?: number);
  readonly isInstancedMesh: true;
  boundingBox: Box3 | null; boundingSphere: Sphere | null;
  getColorAt(index: number, out: Color): Color; computeBoundingBox(): void; computeBoundingSphere(): void; dispose(): void;
  count: number;
  instanceMatrix: BufferAttribute<Float32Array>;
  instanceColor: BufferAttribute<Float32Array>;
  indirect?: { instances: ArrayBufferView; commands: ArrayBufferView; stride: 80 | 96 };
  setMatrixAt(index: number, matrix: Matrix4): void;
  setColorAt(index: number, color: Color): void;
  getMatrixAt(index: number, out: Matrix4): Matrix4;
  /** 80 (Blood) or 96 (default) bytes per instance, 20 bytes per command. Refresh views after WASM growth. */
  setIndirect(instances: ArrayBufferView, commands: ArrayBufferView, stride?: 80 | 96): this;
}
export interface BatchedGeometryRange extends DrawRange {
  vertexStart: number; vertexCount: number; indexStart: number; indexCount: number;
  reservedVertexCount: number; reservedIndexCount: number;
}
export class BatchedMesh<M extends MaterialInput = MaterialInput> extends Mesh<BufferGeometry, M> {
  constructor(maxInstanceCount: number, maxVertexCount: number, maxIndexCount?: number, material?: M);
  readonly isBatchedMesh: true; readonly instanceCount: number; maxInstanceCount: number;
  readonly unusedVertexCount: number; readonly unusedIndexCount: number; boundingBox: Box3 | null; boundingSphere: Sphere | null;
  addGeometry(geometry: BufferGeometry, reservedVertexCount?: number, reservedIndexCount?: number): number;
  setGeometryAt(id: number, geometry: BufferGeometry): number; getGeometryRangeAt(id: number, target?: Partial<BatchedGeometryRange>): BatchedGeometryRange;
  deleteGeometry(id: number): this; optimize(): this; addInstance(geometryId: number): number; deleteInstance(id: number): this;
  setMatrixAt(id: number, matrix: Matrix4): this; getMatrixAt(id: number, target: Matrix4): Matrix4;
  setColorAt(id: number, color: Color): this; getColorAt(id: number, target: Color): Color;
  setVisibleAt(id: number, visible: boolean): this; getVisibleAt(id: number): boolean;
  setGeometryIdAt(id: number, geometryId: number): this; getGeometryIdAt(id: number): number;
  getBoundingBoxAt(id: number, target?: Box3): Box3; getBoundingSphereAt(id: number, target?: Sphere): Sphere;
  computeBoundingBox(): void; computeBoundingSphere(): void; dispose(): void;
}
export class Reflector extends Mesh<BufferGeometry, ShaderMaterial> {
  static ReflectorShader: ShaderMaterialParameters;
  constructor(geometry: BufferGeometry, options?: { textureWidth?: number; textureHeight?: number; multisample?: 1 | 4;
    color?: ColorRepresentation; clipBias?: number; shader?: ShaderMaterialParameters });
  readonly isReflector: true; forceUpdate: boolean; renderTarget: RenderTarget; textureMatrix: Matrix4;
  clipBias: number; camera: PerspectiveCamera; virtualCamera: PerspectiveCamera; getRenderTarget(): RenderTarget; dispose(): void;
}
declare class HelperSegments extends LineSegments { update(): this; dispose(): void }
export class AxesHelper extends HelperSegments {
  readonly isAxesHelper: true; constructor(size?: number); setColors(x: ColorRepresentation, y: ColorRepresentation, z: ColorRepresentation): this;
}
export class GridHelper extends HelperSegments {
  readonly isGridHelper: true;
  constructor(size?: number, divisions?: number, colorCenterLine?: ColorRepresentation, colorGrid?: ColorRepresentation);
}
export class PolarGridHelper extends HelperSegments {
  readonly isPolarGridHelper: true;
  constructor(radius?: number, sectors?: number, rings?: number, divisions?: number, color1?: ColorRepresentation, color2?: ColorRepresentation);
}
export class ArrowHelper extends Object3D {
  readonly isArrowHelper: true;
  constructor(direction?: Vector3, origin?: Vector3, length?: number, color?: ColorRepresentation, headLength?: number, headWidth?: number);
  line: Line; cone: Mesh<BufferGeometry, MeshBasicMaterial>;
  setDirection(direction: Vector3): this; setLength(length: number, headLength?: number, headWidth?: number): this;
  setColor(color: ColorRepresentation): this; update(): this; dispose(): void;
}
export class BoxHelper extends HelperSegments {
  readonly isBoxHelper: true;
  constructor(object: Object3D, color?: ColorRepresentation); object: Object3D; setFromObject(object: Object3D): this;
}
export class Box3Helper extends HelperSegments {
  readonly isBox3Helper: true; constructor(box?: Box3, color?: ColorRepresentation); box: Box3;
}
export class PlaneHelper extends HelperSegments {
  readonly isPlaneHelper: true; constructor(plane: Plane, size?: number, color?: ColorRepresentation); plane: Plane; size: number;
}
export class CameraHelper extends HelperSegments {
  readonly isCameraHelper: true;
  constructor(camera: Camera); camera: Camera;
  setColors(frustum: ColorRepresentation, cone: ColorRepresentation, up: ColorRepresentation, target: ColorRepresentation, cross: ColorRepresentation): this;
}
export class DirectionalLightHelper extends Object3D {
  readonly isDirectionalLightHelper: true;
  constructor(light: DirectionalLight, size?: number, color?: ColorRepresentation);
  light: DirectionalLight; lightPlane: Line; targetLine: Line; update(): this; dispose(): void;
}
export class PointLightHelper extends Mesh<BufferGeometry, MeshBasicMaterial> {
  readonly isPointLightHelper: true;
  constructor(light: PointLight, sphereSize?: number, color?: ColorRepresentation); light: PointLight; update(): this; dispose(): void;
}
export class SpotLightHelper extends Object3D {
  readonly isSpotLightHelper: true;
  constructor(light: SpotLight, color?: ColorRepresentation); light: SpotLight; cone: LineSegments; update(): this; dispose(): void;
}
export class HemisphereLightHelper extends Object3D {
  readonly isHemisphereLightHelper: true;
  constructor(light: HemisphereLight, size?: number, color?: ColorRepresentation); light: HemisphereLight; update(): this; dispose(): void;
}
export class SkeletonHelper extends HelperSegments {
  readonly isSkeletonHelper: true;
  constructor(root: Object3D); root: Object3D; bones: Bone[]; setColors(first: ColorRepresentation, second: ColorRepresentation): this;
}
export class Bone extends Object3D { readonly isBone: true }
export class Skeleton {
  constructor(bones?: Bone[], inverses?: Matrix4[]);
  bones: Bone[];
  boneInverses: Matrix4[];
  boneMatrices: Float32Array;
  update(bind?: Matrix4, inverse?: Matrix4): void;
}
export class SkinnedMesh<G extends BufferGeometry = BufferGeometry, M extends MaterialInput = MaterialInput> extends Mesh<G, M> {
  readonly isSkinnedMesh: true;
  bindMatrix: Matrix4; bindMatrixInverse: Matrix4;
  skeleton?: Skeleton;
  bonePalette?: Float32Array;
  bind(skeleton: Skeleton, bindMatrix?: Matrix4): this;
  getPalette(): Float32Array;
}
export type InterpolationMode = 2300 | 2301 | 2302;
export type AnimationBlendMode = 2500 | 2501;
export type AnimationLoopMode = 2200 | 2201 | 2202;
type KeyframeValues = NumericArray | number[] | string[] | boolean[];
type TrackValues = Float32Array | boolean[] | string[];
export class Interpolant<A extends KeyframeValues = KeyframeValues, R extends KeyframeValues = A> {
  constructor(parameterPositions: ArrayLike<number>, sampleValues: A, sampleSize: number, resultBuffer?: R);
  parameterPositions: ArrayLike<number>; sampleValues: A; valueSize: number; resultBuffer: R;
  settings: { endingStart?: 2400 | 2401 | 2402; endingEnd?: 2400 | 2401 | 2402 } | null;
  DefaultSettings_: NonNullable<this['settings']>; getSettings_(): NonNullable<this['settings']>;
  beforeStart_(index: number, time?: number, first?: number): R; afterEnd_(index: number, time?: number, last?: number): R;
  evaluate(time: number): R;
  copySampleValue_(index: number): R; interpolate_(index: number, t0: number, t: number, t1: number): R;
  intervalChanged_(index: number, t0: number, t: number, t1: number): void;
}
export class DiscreteInterpolant<A extends KeyframeValues = KeyframeValues, R extends KeyframeValues = A> extends Interpolant<A, R> {}
export class LinearInterpolant<A extends OutputArray = OutputArray, R extends OutputArray = A> extends Interpolant<A, R> {}
export class CubicInterpolant<A extends OutputArray = OutputArray, R extends OutputArray = A> extends Interpolant<A, R> {}
export class QuaternionLinearInterpolant<A extends OutputArray = OutputArray, R extends OutputArray = A> extends Interpolant<A, R> {}
export interface KeyframeTrackJSON {
  type: string; name: string; times: number[]; values: (number | boolean | string)[]; interpolation?: InterpolationMode;
}
export class KeyframeTrack<A extends TrackValues = TrackValues> {
  constructor(name: string, times: ArrayLike<number>, values: ArrayLike<A[number]>, interpolation?: InterpolationMode);
  static toJSON(track: KeyframeTrack): KeyframeTrackJSON;
  name: string; times: Float32Array; values: A; ValueTypeName: string; DefaultInterpolation: InterpolationMode;
  TimeBufferType: Float32ArrayConstructor; ValueBufferType: Float32ArrayConstructor | ArrayConstructor;
  setInterpolation(mode: InterpolationMode): this; getInterpolation(): InterpolationMode | undefined;
  createInterpolant<R extends KeyframeValues = A>(result?: R): Interpolant<A, R>;
  InterpolantFactoryMethodDiscrete<R extends KeyframeValues = A>(result?: R): DiscreteInterpolant<A, R>;
  InterpolantFactoryMethodLinear?: <R extends OutputArray = Float32Array>(result?: R) => LinearInterpolant<Float32Array, R>;
  InterpolantFactoryMethodSmooth?: <R extends OutputArray = Float32Array>(result?: R) => CubicInterpolant<Float32Array, R>;
  getValueSize(): number; sample(time: number): A;
  shift(offset: number): this; scale(factor: number): this; trim(start: number, end: number): this;
  validate(): boolean; optimize(): this; clone(): this;
}
export class NumberKeyframeTrack extends KeyframeTrack<Float32Array> {}
export class ColorKeyframeTrack extends KeyframeTrack<Float32Array> {}
export class VectorKeyframeTrack extends KeyframeTrack<Float32Array> {}
export class QuaternionKeyframeTrack extends KeyframeTrack<Float32Array> {}
export class BooleanKeyframeTrack extends KeyframeTrack<boolean[]> {}
export class StringKeyframeTrack extends KeyframeTrack<string[]> {}
/** Bound channels returned by the binary loader, or direct clip.sample callbacks. */
export interface AnimationTrack {
  name?: string;
  target?: Object3D;
  property?: string;
  times: readonly number[] | Float32Array;
  values?: Float32Array;
  interpolation?: 'LINEAR' | 'STEP' | 'CUBICSPLINE';
  sample(time: number): void;
}
export interface AnimationClipJSON {
  name: string; duration: number; uuid: string; blendMode: AnimationBlendMode; tracks: KeyframeTrackJSON[];
}
export class AnimationClip {
  constructor(name?: string, duration?: number, tracks?: (AnimationTrack | KeyframeTrack)[]);
  name: string; duration: number; tracks: (AnimationTrack | KeyframeTrack)[]; uuid: string; blendMode: AnimationBlendMode;
  sample(time: number): this; resetDuration(): this; trim(): this; optimize(): this; validate(): boolean; clone(): AnimationClip;
  toJSON(): AnimationClipJSON;
  static parse(json: object): AnimationClip; static toJSON(clip: AnimationClip): AnimationClipJSON;
  static findByName(source: Object3D | readonly AnimationClip[], name: string): AnimationClip | null;
  static CreateFromMorphTargetSequence(name: string, sequence: { name: string }[], fps?: number, noLoop?: boolean): AnimationClip;
  static CreateClipsFromMorphTargetSequences(targets: { name: string }[], fps?: number, noLoop?: boolean): AnimationClip[];
  static parseAnimation(animation: object, bones?: { name: string }[]): AnimationClip | null;
}
export function attachAnimationClipHelpers<C extends typeof AnimationClip>(type: C): C;
export const AnimationUtils: {
  convertArray<A extends KeyframeValues>(array: ArrayLike<A[number]>, type: new (values: ArrayLike<A[number]>) => A, forceClone?: boolean): A;
  convertArray<T>(array: ArrayLike<T>, type: ArrayConstructor, forceClone?: boolean): T[];
  isTypedArray(value: unknown): value is NumericArray;
  getKeyframeOrder(times: ArrayLike<number>): number[];
  sortedArray<A extends KeyframeValues>(values: A, stride: number, order: readonly number[]): A;
  flattenJSON(keys: readonly object[], times: number[], values: (string | boolean | number)[], property: string): void;
  subclip(source: AnimationClip, name: string, startFrame: number, endFrame: number, fps?: number): AnimationClip;
  makeClipAdditive(target: AnimationClip, referenceFrame?: number, referenceClip?: AnimationClip, fps?: number): AnimationClip;
};
export interface ParsedTrackName {
  nodeName?: string; objectName?: string; objectIndex?: string; propertyName: string; propertyIndex?: string;
}
export interface AnimationBinding {
  bind(): void; unbind(): void;
  getValue(array: KeyframeValues, offset?: number): void; setValue(array: KeyframeValues, offset?: number): void;
}
export interface PropertyBinding extends AnimationBinding {}
export class PropertyBinding {
  constructor(root: Object3D, path: string, parsedPath?: ParsedTrackName);
  rootNode: Object3D; path: string; parsedPath: ParsedTrackName; node: Object3D | null;
  static Composite: new (group: AnimationObjectGroup, path: string, parsedPath?: ParsedTrackName) => AnimationBinding;
  static create(root: AnimationRoot, path: string, parsedPath?: ParsedTrackName): AnimationBinding;
  static sanitizeNodeName(name: string): string; static parseTrackName(path: string): ParsedTrackName;
  static findNode(root: Object3D, name?: string): Object3D | null;
}
interface UsageStats { readonly total: number; readonly inUse: number }
export class AnimationObjectGroup {
  constructor(...objects: Object3D[]); readonly isAnimationObjectGroup: true; uuid: string;
  stats: { objects: UsageStats; readonly bindingsPerObject: number }; readonly nCachedObjects_: number;
  subscribe_(path: string, parsedPath?: ParsedTrackName): Map<Object3D, PropertyBinding>; unsubscribe_(path: string): void;
  add(...objects: Object3D[]): void; remove(...objects: Object3D[]): void; uncache(...objects: Object3D[]): void;
}
export class PropertyMixer {
  constructor(binding: AnimationBinding, typeName: string, valueSize: number);
  binding: AnimationBinding; valueSize: number; buffer: Float64Array | string[] | boolean[];
  cumulativeWeight: number; cumulativeWeightAdditive: number; useCount: number; referenceCount: number;
  accumulate(index: 0 | 1, weight: number): void; accumulateAdditive(weight: number): void; apply(index: 0 | 1): void;
  saveOriginalState(): void; restoreOriginalState(): void;
}
export type AnimationRoot = Object3D | AnimationObjectGroup;
export class AnimationAction {
  constructor(mixer: AnimationMixer, clip: AnimationClip, localRoot?: AnimationRoot | null, blendMode?: AnimationBlendMode);
  time: number; timeScale: number; weight: number; enabled: boolean; paused: boolean;
  loop: AnimationLoopMode; repetitions: number; blendMode: AnimationBlendMode;
  clampWhenFinished: boolean; zeroSlopeAtStart: boolean; zeroSlopeAtEnd: boolean;
  getMixer(): AnimationMixer; getClip(): AnimationClip; getRoot(): AnimationRoot;
  play(): this; stop(): this; reset(): this; isRunning(): boolean; isScheduled(): boolean; startAt(time: number): this;
  setLoop(mode: AnimationLoopMode, repetitions: number): this;
  setEffectiveWeight(weight: number): this; getEffectiveWeight(): number;
  fadeIn(duration: number): this; fadeOut(duration: number): this; stopFading(): this;
  crossFadeFrom(other: AnimationAction, duration: number, warp?: boolean): this;
  crossFadeTo(other: AnimationAction, duration: number, warp?: boolean): AnimationAction;
  setEffectiveTimeScale(scale: number): this; getEffectiveTimeScale(): number;
  setDuration(duration: number): this; syncWith(action: AnimationAction): this; halt(duration: number): this;
  warp(start: number, end: number, duration: number): this; stopWarping(): this;
}
export class AnimationMixer<R extends AnimationRoot = AnimationRoot> extends EventDispatcher<{
  loop: { action: AnimationAction; loopDelta: number }; finished: { action: AnimationAction; direction: number };
}> {
  constructor(root: R); time: number; timeScale: number;
  stats: { actions: UsageStats; bindings: UsageStats; controlInterpolants: UsageStats };
  getRoot(): R;
  clipAction(clip: AnimationClip, optionalRoot?: AnimationRoot, blendMode?: AnimationBlendMode): AnimationAction;
  clipAction(clip: string, optionalRoot?: AnimationRoot, blendMode?: AnimationBlendMode): AnimationAction | null;
  existingAction(clip: AnimationClip | string, optionalRoot?: AnimationRoot): AnimationAction | null;
  uncacheAction(clip: AnimationClip | string, optionalRoot?: AnimationRoot): void;
  uncacheClip(clip: AnimationClip): void; uncacheRoot(root: AnimationRoot): void;
  stopAllAction(): this; update(deltaSeconds: number): this; setTime(seconds: number): this;
}

export type AssetBytes = ArrayBuffer | ArrayBufferView;
export const Cache: {
  enabled: boolean; files: Record<string, unknown>; add(key: string, file: unknown): void;
  get<T = unknown>(key: string): T | undefined; remove(key: string): void; clear(): void;
};
type ItemProgress = (url: string, loaded: number, total: number) => void;
type LoadProgress = (event: ProgressEvent) => void;
type LoadFailure = (reason: unknown) => void;
type AssetURL = string | URL;
export interface LoaderHandler { loadAsync(url: string): Promise<unknown> }
export class LoadingManager {
  constructor(onLoad?: () => void, onProgress?: ItemProgress, onError?: (url: string) => void);
  onStart?: ItemProgress; onLoad?: () => void; onProgress?: ItemProgress; onError?: (url: string) => void;
  itemStart(url: string): void; itemEnd(url: string): void; itemError(url: string): void;
  resolveURL(url: string): string; setURLModifier(modifier: (url: string) => string): this;
  addHandler(pattern: RegExp, loader: LoaderHandler): this; removeHandler(pattern: RegExp): this;
  getHandler(file: string): LoaderHandler | null;
}
export const DefaultLoadingManager: LoadingManager;
/** Result is the eventual asset; Immediate is what the callback-style load returns before completion. */
export class Loader<Result = unknown, Input = AssetURL, Immediate = unknown> {
  constructor(manager?: LoadingManager); static DEFAULT_MATERIAL_NAME: '__DEFAULT';
  manager: LoadingManager; path: string; resourcePath: string; crossOrigin: string;
  withCredentials: boolean; requestHeader: Record<string, string>;
  setCrossOrigin(value: string): this; setWithCredentials(value: boolean): this;
  setPath(path: string): this; setResourcePath(path: string): this; setRequestHeader(headers: Record<string, string>): this;
  load(url: Input, onLoad?: (asset: Result) => void, onProgress?: LoadProgress, onError?: LoadFailure): Immediate;
  loadAsync(url: Input, onProgress?: LoadProgress): Promise<Result>;
  parse(...args: never[]): unknown;
}
export class LoaderUtils {
  static decodeText(bytes: AssetBytes): string; static extractUrlBase(url: string): string;
  static resolveURL(url: string, path?: string): string;
}
interface FileResponses { text: string; arraybuffer: ArrayBuffer; blob: Blob; json: unknown; document: Document }
export class FileLoader<K extends keyof FileResponses = 'text'> extends Loader<FileResponses[K], AssetURL, FileResponses[K] | undefined> {
  responseType: K; mimeType?: string; setMimeType(type: string): this;
  setResponseType<T extends keyof FileResponses>(type: T): FileLoader<T>;
}
export class ImageLoader extends Loader<HTMLImageElement, AssetURL, HTMLImageElement> {}
export class ImageBitmapLoader extends Loader<ImageBitmap, AssetURL, ImageBitmap | undefined> {
  readonly isImageBitmapLoader: true; options: ImageBitmapOptions; setOptions(options: ImageBitmapOptions): this;
}
export class TextureLoader extends Loader<Texture, AssetURL, Texture> {}
export class CubeTextureLoader extends Loader<CubeTexture, readonly AssetURL[], CubeTexture> {}
export interface TextureData<A extends NumericArray = NumericArray> extends PixelImage<A> {
  image?: PixelImage<A>; type?: TextureType; format?: ColorFormat; colorSpace?: string;
  minFilter?: MinificationFilter; magFilter?: MagnificationFilter; flipY?: boolean; generateMipmaps?: boolean;
}
export class DataTextureLoader<D extends TextureData = TextureData> extends Loader<DataTexture<D['data']>, AssetURL, DataTexture<D['data']>> {
  load(url: AssetURL, onLoad?: (texture: DataTexture<D['data']>, data: D) => void, onProgress?: LoadProgress, onError?: LoadFailure): DataTexture<D['data']>;
  parse(bytes: AssetBytes): D | Promise<D>;
}
export interface CompressedTextureData extends ImageSize {
  mipmaps: CompressedMip[]; mipmapCount?: number; isCubemap?: boolean; format: CompressedFormat; type?: TextureType; colorSpace?: string;
}
type CompressedAsset = CompressedTexture | CompressedCubeTexture;
export class CompressedTextureLoader extends Loader<CompressedAsset, AssetURL | readonly AssetURL[], CompressedAsset> {
  parse(bytes: AssetBytes, loadMipmaps: boolean): CompressedTextureData | Promise<CompressedTextureData>;
}
export class AudioLoader extends Loader<AudioBuffer, AssetURL, void> {
  constructor(manager?: LoadingManager, context?: BaseAudioContext); context?: BaseAudioContext;
}
export class BufferGeometryLoader extends Loader<BufferGeometry, AssetURL, void> { parse(json: object): BufferGeometry }
export function geometryToJSON(geometry: BufferGeometry): { data: { attributes: Record<string, object>; index?: object }; [key: string]: unknown };
export type MaterialRegistry = Record<string, new () => SurfaceMaterial>;
export class MaterialLoader extends Loader<SurfaceMaterial, AssetURL, void> {
  constructor(manager?: LoadingManager, registry?: MaterialRegistry);
  static MaterialRegistry: MaterialRegistry; static createMaterialFromType(type: string, registry?: MaterialRegistry): SurfaceMaterial;
  registry: MaterialRegistry; textures: Record<string, Texture>;
  setTextures(textures: Record<string, Texture>): this; setMaterialRegistry(registry: MaterialRegistry): this;
  parse(json: { type: 'MeshPhysicalMaterial'; [field: string]: unknown }): MeshPhysicalMaterial;
  parse(json: { type: 'MeshPhongMaterial'; [field: string]: unknown }): MeshPhongMaterial;
  parse(json: { type: 'ShaderMaterial' | 'RawShaderMaterial'; [field: string]: unknown }): ShaderMaterial;
  parse(json: object): SurfaceMaterial;
}
export class ObjectLoader extends Loader<Object3D, AssetURL, void> {
  constructor(manager?: LoadingManager, registry?: MaterialRegistry);
  static applyTransform<T extends Object3D>(node: T, descriptor: object): T;
  parse(json: object, onLoad?: (root: Object3D) => void): Object3D; parseAsync(json: object): Promise<Object3D>;
}
export class AnimationLoader extends Loader<AnimationClip[], AssetURL, void> { parse(json: object): AnimationClip[] }
export function createCanvasElement(): HTMLCanvasElement;
export class ImageUtils {
  static getDataURL(image: TexImageSource): string | undefined;
  static sRGBToLinear<I extends PixelImage | ImageData>(image: I): I;
  static sRGBToLinear(image: TexImageSource): HTMLCanvasElement;
}
export const TextureUtils: {
  contain<T extends Texture>(texture: T, aspect: number): T; cover<T extends Texture>(texture: T, aspect: number): T;
  fill<T extends Texture>(texture: T): T; getByteLength(width: number, height: number, format: TextureFormat, type?: TextureType): number;
};
export class VideoTexture extends Texture<HTMLVideoElement> {
  constructor(video: HTMLVideoElement, mapping?: number, wrapS?: Wrapping, wrapT?: Wrapping, magFilter?: MagnificationFilter,
    minFilter?: MinificationFilter, format?: ColorFormat, type?: TextureType, anisotropy?: number);
  readonly isVideoTexture: true; update(): void;
}
export class CompressedCubeTexture extends CompressedTexture<CompressedTextureData[]> {
  constructor(images?: CompressedTextureData[], format?: CompressedFormat, type?: TextureType);
  readonly isCompressedCubeTexture: true; readonly isCubeTexture: true; images: CompressedTextureData[];
}
export class FramebufferTexture extends Texture<ImageSize> { constructor(width: number, height: number); readonly isFramebufferTexture: true }
export function WebGLUtils(gl: WebGLRenderingContext | WebGL2RenderingContext, extensions?: { get(name: string): unknown }): {
  convert(value: TextureFormat | number, colorSpace?: string): number | null;
};
type HDRType = typeof HalfFloatType | typeof FloatType;
export interface HDRData<T extends HDRType> extends TextureData<T extends typeof FloatType ? Float32Array : Uint16Array> {
  type: T; format: typeof RGBAFormat; colorSpace: typeof LinearSRGBColorSpace; flipY: true; generateMipmaps: false;
}
export interface RGBEData<T extends HDRType> extends HDRData<T> { header: string; gamma: number; exposure: number; mapping: typeof EquirectangularReflectionMapping }
export interface EXRData<T extends HDRType> extends HDRData<T> { header: { compression: number; channels: object[]; dataWindow: object; [key: string]: unknown } }
export class RGBELoader<T extends HDRType = typeof HalfFloatType> extends DataTextureLoader<RGBEData<T>> {
  type: T; setDataType<U extends HDRType>(type: U): RGBELoader<U>; parse(input: AssetBytes): RGBEData<T>;
}
export class EXRLoader<T extends HDRType = typeof HalfFloatType> extends DataTextureLoader<EXRData<T>> {
  type: T; setDataType<U extends HDRType>(type: U): EXRLoader<U>;
  /** ZIP/ZIPS scanlines decode asynchronously. */
  parse(input: AssetBytes): EXRData<T> | Promise<EXRData<T>>;
}
export function mergeGeometries(geometries: readonly BufferGeometry[], useGroups?: boolean): BufferGeometry | null;
export function mergeAttributes(attributes: readonly GeometryAttribute[]): BufferAttribute | null;
export function interleaveAttributes(attributes: readonly GeometryAttribute[]): InterleavedBufferAttribute[] | null;
export function mergeVertices(geometry: BufferGeometry, tolerance?: number): BufferGeometry;
export function toCreasedNormals(geometry: BufferGeometry, creaseAngle?: number): BufferGeometry;
export function toTrianglesDrawMode(geometry: BufferGeometry, drawMode: 0 | 1 | 2): BufferGeometry;
export function estimateBytesUsed(geometry: BufferGeometry): number;
export function computeMorphedAttributes(object: Mesh | Line | Points): {
  positionAttribute: GeometryAttribute; normalAttribute?: GeometryAttribute;
  morphedPositionAttribute: Float32BufferAttribute; morphedNormalAttribute?: Float32BufferAttribute;
};
export const BufferGeometryUtils: {
  mergeGeometries: typeof mergeGeometries; mergeAttributes: typeof mergeAttributes; mergeVertices: typeof mergeVertices;
  interleaveAttributes: typeof interleaveAttributes; toCreasedNormals: typeof toCreasedNormals; toTrianglesDrawMode: typeof toTrianglesDrawMode;
  estimateBytesUsed: typeof estimateBytesUsed; computeMorphedAttributes: typeof computeMorphedAttributes;
};
declare class BinaryAssetLoader<Result> extends Loader<Result> {
  /** The progress parameter is accepted for compatibility but is not called. */
  load<Success = Result, Failure = never>(url: AssetURL,
    onLoad?: (result: Result) => Success | PromiseLike<Success>,
    onProgress?: (event: ProgressEvent) => void,
    onError?: (reason: unknown) => Failure | PromiseLike<Failure>): Promise<Success | Failure>;
}
export interface ALOSubmesh {
  geometry: BufferGeometry;
  shaderName: string;
  /** Mesh attachment, or -1 if unattached. */
  boneIndex: number;
  skinIndices: Uint16Array;
  skinWeights: Float32Array;
  boneMap: Uint32Array;
}
export interface ALOModel {
  boneCount: number; meshCount: number; proxyCount: number;
  submeshes: ALOSubmesh[];
}
/** Requires the bundled WASM. All returned data is copied out of the parse slot. */
export class ALOLoader extends BinaryAssetLoader<ALOModel> { parse(bytes: AssetBytes): ALOModel }
export type BCDecoderFormat = DecodableBCFormat | 1 | 3 | 4 | 5 | `bc${1 | 3 | 4 | 5}` | `BC${1 | 3 | 4 | 5}`;
/** Owned RGBA8 (BC1/3), R8 (BC4) or RG8 (BC5) bytes for one layer of one mip. When `out` is provided, writes directly into `out`. */
export function decodeCompressedBlock(format: BCDecoderFormat, data: AssetBytes, width: number, height: number, out?: Uint8Array): Uint8Array;

export interface AtmosphereDimensions {
  transW: number; transH: number; irrW: number; irrH: number;
  rSlices: number; muH: number; muSW: number; nuSlices: number;
}
export interface AtmosphereOptions extends Partial<AtmosphereDimensions> {
  /** Set false to bypass both reads and writes to the four-entry LUT cache. */
  cache?: boolean;
  /** 0 Earth-like, 1 Urban Haze, 2 Temperate Forest, 3 Volcanic Ash, 4 Arid Desert, 5 Glacial Ice. */
  planetId?: number;
  /** Overrides planetId. Exactly 25 floats in Section 11 ABI order. */
  params?: readonly number[] | Float32Array;
}
export interface AtmosphereLuts {
  transmittance: DataTexture<Uint16Array>;
  irradiance: DataTexture<Uint16Array>;
  scattering: Data3DTexture<Uint16Array>;
  dims: AtmosphereDimensions;
  /** Owned binary16 words shared with the corresponding texture images. */
  raw: { transmittance: Uint16Array; irradiance: Uint16Array; scattering: Uint16Array };
}
export function generateAtmosphereLuts(options?: AtmosphereOptions): AtmosphereLuts;
export interface CloudVolumeOptions {
  shapeSize?: number; detailSize?: number; curlSize?: number; weatherSize?: number;
  seed?: number; coverageBias?: number; anvilBias?: number;
}
export interface CloudVolumes {
  shape: Data3DTexture<Uint8Array>; detail: Data3DTexture<Uint8Array>;
  curl: DataTexture<Uint8Array>; weather: DataTexture<Uint8Array>;
}
export function generateCloudVolumes(options?: CloudVolumeOptions): CloudVolumes;
/** Eight floats per synthetic star: unit XYZ, linear RGB, magnitude, phase. */
export function generateStarCatalog(count?: number, seed?: number): Float32Array;
export interface CurvedTerrainGrid {
  /** Eight floats per vertex: XYZ, inner UV, outer UV, radial fraction. */
  vertices: Float32Array; indices: Uint32Array; vertexCount: number; indexCount: number;
}
export function buildCurvedTerrainGrid(gridRes: number, outerRadius: number, planetRadius: number, altitude: number): CurvedTerrainGrid;
export class OBJLoader extends BinaryAssetLoader<Group> { parse(bytes: string | AssetBytes): Group }
export class STLLoader extends BinaryAssetLoader<BufferGeometry> { parse(bytes: string | AssetBytes): BufferGeometry }
export class PLYLoader extends BinaryAssetLoader<BufferGeometry> { parse(bytes: string | AssetBytes): BufferGeometry }
export interface GLTF {
  scene: Group; scenes: Group[]; animations: AnimationClip[];
  primitiveCount?: number; textures?: (DataTexture | null)[]; skeletons?: Skeleton[];
  cameras?: Camera[]; asset?: GLTFAsset; parser?: GLTFParser; userData?: Record<string, unknown>;
}
export interface GLTFAsset { version: string; generator?: string; copyright?: string; minVersion?: string }
export interface GLTFDocument { asset: GLTFAsset; [field: string]: unknown }
export type GLTFInput = AssetBytes | string | GLTFDocument;
export interface GLTFV2 extends GLTF {
  cameras: Camera[]; asset: GLTFAsset; parser: GLTFParser; userData: Record<string, unknown>;
}
interface GLTFDependencies {
  scene: Group; node: Object3D; mesh: Object3D; material: SurfaceMaterial; camera: Camera;
  animation: AnimationClip; texture: Texture; buffer: ArrayBuffer; bufferView: ArrayBuffer; accessor: GeometryAttribute;
}
export interface GLTFParser {
  json: GLTFDocument; associations: Map<object, Record<string, number>>;
  createUniqueName(name: string): string;
  getDependency<K extends keyof GLTFDependencies>(kind: K, index: number): Promise<GLTFDependencies[K]>;
  getDependencies<K extends keyof GLTFDependencies>(kind: K): Promise<GLTFDependencies[K][]>;
}
export type GLTFPlugin = (parser: GLTFParser) => {
  name: string; beforeRoot?(): void | Promise<void>; afterRoot?(result: GLTFV2): void | Promise<void>;
  [hook: string]: unknown;
};
export type DRACODecoder = {
  decodeDracoFile(data: ArrayBuffer, done: (geometry: BufferGeometry) => void, ids: Record<string, number>, types: Record<string, string>,
    colorSpace: string, fail: LoadFailure): void | Promise<BufferGeometry | void>;
} | { decodeGeometry(data: ArrayBuffer, options: { attributeIDs: Record<string, number>; attributeTypes: Record<string, string>; useUniqueIDs: true }): BufferGeometry | Promise<BufferGeometry> };
export type KTX2Decoder = { parse(data: ArrayBuffer, done: (texture: Texture) => void, fail: LoadFailure): Texture | Promise<Texture> | void } | Loader<Texture>;
export type MeshoptDecoder = { ready?: Promise<unknown>; supported?: boolean } & ({
  decodeGltfBuffer(out: Uint8Array, count: number, stride: number, source: Uint8Array, mode: string, filter?: string): void;
} | { decodeGltfBufferAsync(count: number, stride: number, source: Uint8Array, mode: string, filter?: string): Promise<Uint8Array> });
interface GLTFHooks {
  setDRACOLoader(loader: DRACODecoder): this; setKTX2Loader(loader: KTX2Decoder): this;
  setMeshoptDecoder(decoder: MeshoptDecoder): this;
  setMeshoptDecoder(decoder: unknown): this;
  register(callback: GLTFPlugin): this; unregister(callback: GLTFPlugin): this;
  parseAsync(input: GLTFInput, path?: string): Promise<GLTFV2>;
}
export interface GLTFLoaderV2 extends GLTFHooks {}
export class GLTFLoaderV2 extends Loader<GLTFV2, AssetURL, void> {
  parse<Success = GLTFV2, Failure = never>(input: GLTFInput, path?: string, onLoad?: (asset: GLTFV2) => Success,
    onError?: (reason: unknown) => Failure): Promise<Awaited<Success | Failure>>;
}
export interface GLTFLoader extends GLTFHooks {}
/** Binary GLB with an attached engine may return synchronously. JSON and decoder hooks use the async V2 path. */
export class GLTFLoader extends BinaryAssetLoader<GLTF> {
  parse<Success = GLTFV2, Failure = never>(input: string | GLTFDocument, path?: string, onLoad?: (asset: GLTFV2) => Success,
    onError?: (reason: unknown) => Failure): Promise<Awaited<Success | Failure>>;
  parse<Success = GLTF, Failure = never>(input: GLTFInput, path?: string, onLoad?: (asset: GLTF) => Success,
    onError?: (reason: unknown) => Failure): GLTF | Failure | Promise<Awaited<Success | Failure>>;
}
export function encodePNG(rgba: ArrayBufferView, width: number, height: number): Promise<Uint8Array>;
export function hullTextures(size?: number): { map: DataTexture; normalMap: DataTexture; ormMap: DataTexture };
export function createWalker<M extends Material = MeshBasicMaterial>(material?: M): SkinnedMesh<BufferGeometry, M> & {
  bonePalette: Float32Array;
  animate(time: number): void;
};

// Web Audio nodes are supplied by the host, not by the WASM engine.
export class AudioContext {
  static getContext(): globalThis.AudioContext;
  static setContext(context: globalThis.AudioContext | undefined): void;
}
export class AudioListener extends Object3D {
  context: globalThis.AudioContext; gain: GainNode; filter: AudioNode | null; timeDelta: number;
  getInput(): GainNode; getFilter(): AudioNode | null; removeFilter(): this; setFilter(filter: AudioNode | null): this;
  getMasterVolume(): number; setMasterVolume(volume: number): this;
}
export class Audio<Output extends AudioNode = GainNode> extends Object3D {
  constructor(listener: AudioListener);
  listener: AudioListener; context: globalThis.AudioContext; gain: GainNode; buffer: AudioBuffer | null;
  autoplay: boolean; detune: number; loop: boolean; loopStart: number; loopEnd: number;
  offset: number; duration?: number; playbackRate: number; isPlaying: boolean; hasPlaybackControl: boolean;
  sourceType: 'empty' | 'buffer' | 'audioNode' | 'mediaNode' | 'mediaStreamNode'; source: AudioNode | null; filters: AudioNode[];
  getOutput(): Output; setNodeSource(node: AudioNode): this; setMediaElementSource(element: HTMLMediaElement): this;
  setMediaStreamSource(stream: MediaStream): this; setBuffer(buffer: AudioBuffer): this;
  play(delay?: number): this | undefined; pause(): this | undefined; stop(delay?: number): this | undefined; onEnded(): void;
  connect(): this; disconnect(): this; getFilters(): AudioNode[]; setFilters(filters: AudioNode[]): this;
  getFilter(): AudioNode | undefined; setFilter(filter: AudioNode | null): this;
  setDetune(value: number): this; getDetune(): number; setPlaybackRate(rate: number): this | undefined; getPlaybackRate(): number;
  getLoop(): boolean; setLoop(value: boolean): this | undefined; setLoopStart(value: number): this; setLoopEnd(value: number): this;
  getVolume(): number; setVolume(value: number): this;
}
export class PositionalAudio extends Audio<PannerNode> {
  panner: PannerNode; getRefDistance(): number; setRefDistance(value: number): this;
  getRolloffFactor(): number; setRolloffFactor(value: number): this;
  getDistanceModel(): DistanceModelType; setDistanceModel(model: DistanceModelType): this;
  getMaxDistance(): number; setMaxDistance(value: number): this;
  setDirectionalCone(innerAngle: number, outerAngle: number, outerGain: number): this;
}
export class AudioAnalyser {
  constructor(audio: Audio<AudioNode>, fftSize?: number);
  analyser: AnalyserNode; data: Uint8Array; getFrequencyData(): Uint8Array; getAverageFrequency(): number;
}
interface MouseBindings { LEFT: number | null; MIDDLE: number | null; RIGHT: number | null }
interface TouchBindings { ONE: number | null; TWO: number | null }
export class Controls<O extends Object3D | undefined = Object3D, Events = Record<string, Record<string, unknown>>> extends EventDispatcher<Events> {
  constructor(object: O, domElement?: HTMLElement | null);
  object: O; domElement: HTMLElement | null; enabled: boolean; state: number; keys: Record<string, string>;
  mouseButtons: MouseBindings; touches: TouchBindings;
  connect(element?: HTMLElement): void; disconnect(): void; dispose(): void; update(delta?: number): void;
}
export class PointerLockControls extends Controls<Camera> {
  isLocked: boolean; minPolarAngle: number; maxPolarAngle: number; pointerSpeed: number;
  lock(unadjustedMovement?: boolean): void | Promise<void>; unlock(): void;
  getObject(): Camera; getDirection(out: Vector3): Vector3; moveForward(distance: number): void; moveRight(distance: number): void;
}
export type TransformMode = 'translate' | 'rotate' | 'scale';
type ControlPointer = Vector2Like & { button?: number };
export class TransformControls extends Controls<Object3D | undefined> {
  constructor(camera: Camera, domElement?: HTMLElement | null);
  camera: Camera; axis: string | null; mode: TransformMode; space: 'world' | 'local'; size: number; dragging: boolean;
  showX: boolean; showY: boolean; showZ: boolean; translationSnap: number | null; rotationSnap: number | null; scaleSnap: number | null;
  getHelper(): Group & { dispose(): void }; getRaycaster(): Raycaster; getMode(): TransformMode;
  attach(object: Object3D): this; detach(): this; setMode(mode: TransformMode): this; setSpace(space: 'world' | 'local'): this;
  setSize(value: number): this; setTranslationSnap(value: number | null): this; setRotationSnap(value: number | null): this;
  setScaleSnap(value: number | null): this;
  pointerHover(p: ControlPointer): void; pointerDown(p: ControlPointer): void; pointerMove(p: ControlPointer): void; pointerUp(p?: ControlPointer): void;
}
export class DragControls extends Controls<Camera, Record<'hoveron' | 'hoveroff' | 'dragstart' | 'drag' | 'dragend', { object: Object3D }>> {
  constructor(objects: Object3D[], camera: Camera, domElement?: HTMLElement | null);
  objects: Object3D[]; recursive: boolean; transformGroup: boolean; rotateSpeed: number; raycaster: Raycaster;
  getObjects(): Object3D[]; setObjects(objects: Object3D[]): this; getRaycaster(): Raycaster; activate(): void; deactivate(): void;
}

declare abstract class PointerControls extends EventTarget {
  constructor(camera: Camera, element?: HTMLElement | null);
  object: Camera;
  domElement?: HTMLElement | null;
  enabled: boolean;
  readonly isDisposed: boolean;
  keysDown: Set<string>;
  pointer?: PointerEvent | null;
  connect(element: HTMLElement): void;
  disconnect(): void;
  clearInput(): void;
  key(positive: string, negative: string): number;
  dispose(): void;
}
export class FlyControls extends PointerControls {
  movementSpeed: number; rollSpeed: number;
  dragToLook: boolean; autoForward: boolean;
  hover: Vector3; drag: Vector3;
  move(event: PointerEvent, dx: number, dy: number, rect: DOMRectReadOnly): void;
  update(deltaSeconds?: number): void;
}
export class TrackballControls extends PointerControls {
  target: Vector3;
  rotateSpeed: number; zoomSpeed: number; panSpeed: number;
  noRotate: boolean; noZoom: boolean; noPan: boolean;
  staticMoving: boolean; dynamicDampingFactor: number;
  minDistance: number; maxDistance: number; minZoom: number; maxZoom: number;
  keys: string[]; drag: Vector3; pan: Vector3;
  target0: Vector3; position0: Vector3; up0: Vector3; zoom0: number;
  saveState(): void;
  reset(): void;
  handleResize(): void;
  move(event: PointerEvent, dx: number, dy: number): void;
  wheel(event: WheelEvent): void;
  rotateEye(eye: Vector3, right: Vector3, turn: number): void;
  update(): void;
}
export class OrbitControls extends TrackballControls {
  minPolarAngle: number;
  maxPolarAngle: number;
}

export class MapControls extends OrbitControls {
  screenSpacePanning: boolean; enableDamping: boolean; dampingFactor: number;
  mouseButtons: MouseBindings; touches: TouchBindings; enablePan: boolean; enableRotate: boolean; enableZoom: boolean;
  connect(element?: HTMLElement): void; update(): boolean;
  hasEventListener(type: string, fn: EventListener): boolean;
}
// Prefer browser-native interfaces when present, with no required ambient XR or GPU library.
type HostObject<Name extends string, Fallback> =
  typeof globalThis extends Record<Name, { prototype: infer T }> ? T : Fallback;
export type XRSessionHandle = HostObject<'XRSession', EventTarget & {
  readonly environmentBlendMode?: string; readonly inputSources: ArrayLike<object>;
  requestReferenceSpace(type: string): Promise<object>; updateRenderState(state: object): void;
  requestAnimationFrame(callback: (time: number, frame: XRFrameHandle) => void): number;
  cancelAnimationFrame(id: number): void;
}>;
export type XRFrameHandle = HostObject<'XRFrame', {
  readonly session: XRSessionHandle; getViewerPose(referenceSpace: object): object | null;
  getPose(space: object, baseSpace: object): object | null;
}>;
export type XRTrackedSpace = Group & EventDispatcher & {
  linearVelocity?: Vector3; angularVelocity?: Vector3; hasLinearVelocity?: boolean; hasAngularVelocity?: boolean;
};
export type AnimationLoop = (time: number, frame?: XRFrameHandle | null) => void;
export class WebXRManager extends EventDispatcher {
  constructor(renderer: Renderer, context?: WebGL2RenderingContext | null);
  enabled: boolean; readonly isPresenting: boolean; cameraAutoUpdate: boolean;
  getController(index: number): XRTrackedSpace; getControllerGrip(index: number): XRTrackedSpace;
  getHand(index: number): XRTrackedSpace & { joints: Record<string, XRTrackedSpace>; inputState: { pinching: boolean } };
  getCamera(): ArrayCamera; getSession(): XRSessionHandle | null; getFrame(): XRFrameHandle | null;
  getBaseLayer(): object | null; getBinding(): object | null; getEnvironmentBlendMode(): string | undefined;
  getReferenceSpaceType(): string; setReferenceSpaceType(type?: string): void;
  getReferenceSpace(): object | null; setReferenceSpace(space: object | null): void;
  getFramebufferScaleFactor(): number; setFramebufferScaleFactor(value: number): void;
  getFoveation(): number; setFoveation(value: number): void; updateInputSources(frame: XRFrameHandle): void;
  setSession(session: XRSessionHandle | null): Promise<void>; updateCamera(camera?: Camera, frame?: XRFrameHandle): void;
  setAnimationLoop(callback: AnimationLoop | null): void; dispose(): void;
}
export const NoToneMapping: 'none';
export const LinearToneMapping: 'linear';
export const ReinhardToneMapping: 'reinhard';
export const CineonToneMapping: 'cineon';
export const ACESFilmicToneMapping: 'aces';
export const AgXToneMapping: 'agx';
export type ToneMapping = typeof NoToneMapping | typeof LinearToneMapping | typeof ReinhardToneMapping
  | typeof CineonToneMapping | typeof ACESFilmicToneMapping | typeof AgXToneMapping;
export interface ComposerOptions {
  shadows?: boolean;
  applyIndirectGi?: boolean;
  indirectGiStrength?: number;
  ssrStrength?: number;
  pmrem?: boolean;
  ssao?: boolean;
  bloom?: boolean;
  computeBloom?: boolean | { streak?: boolean; mode?: number; cutoff?: number };
  fxaa?: boolean;
  bloomStrength?: number;
  bloomThreshold?: number;
  toneMapping?: ToneMapping;
  exposure?: number;
  toneMappingExposure?: number;
}
export type Backend = 'webgpu' | 'webgl2';
export interface ShadowMapSettings { enabled: boolean; type: 0 | 1 | 2 | 3; autoUpdate: boolean; needsUpdate: boolean }
/** Caller-owned systems; detaching or disposing a renderer does not dispose them. */
export interface WebGPUSubsystems {
  csm?: import('./webgpu_csm.js').CascadedShadowSystem | null;
  taa?: import('./webgpu_taa.js').WebGpuTaaSystem | null;
  oit?: import('./webgpu_oit.js').WebGpuOitSystem | null;
  worldSdf?: import('./webgpu_world_sdf.js').WorldSdfLighting | null;
  clusteredLighting?: import('./webgpu_clustered_lighting.js').ClusteredForwardSystem | null;
  hiz?: import('./webgpu_hiz.js').HiZOcclusionSystem | null;
  lightingCompute?: import('./webgpu_lighting_compute.js').WebGpuLightingCompute | null;
  volumetricFog?: import('./webgpu_volumetrics.js').WebGpuVolumetricFog | null;
}
export interface RendererOptions<C extends RendererCanvas = RendererCanvas> extends Omit<ComposerOptions, 'toneMappingExposure'>, WebGPUSubsystems {
  reversedDepthBuffer?: boolean;
  width?: number; height?: number; outputColorSpace?: string; clippingPlanes?: Plane[]; localClippingEnabled?: boolean;
  shadowMapType?: ShadowMapSettings['type']; shadowMap?: Partial<ShadowMapSettings>;
  canvas?: C;
  backend?: Backend | 'auto';
  alpha?: boolean;
  premultipliedAlpha?: boolean;
  preserveDrawingBuffer?: boolean;
  stencil?: boolean;
  autoClear?: boolean;
  frustumCulling?: boolean;
  antialias?: boolean;
  dpr?: number;
  composer?: ComposerOptions;
  onError?: (error: unknown) => void;
}
export interface GpuTiming { gpuTimingSupported: boolean; gpuMs: number | null; gpuPasses?: Record<string, number> | null }
export interface RenderStats extends GpuTiming {
  drawCalls: number;
  points?: number; lines?: number;
  triangles: number;
  shadowDraws: number;
  indirectDraws: number;
  skinnedDraws: number;
  transparency: boolean;
  skinning: boolean;
  shadows: boolean;
  pmrem: boolean;
  ssao: boolean;
  bloom: boolean;
  fxaa: boolean;
}
export interface RendererCapabilities<B extends Backend = Backend> {
  backend: B; isWebGPU: boolean; isWebGL2: boolean; reversedDepthBuffer?: boolean;
  compressedTextures: CompressedFormat[];
  floatTextures: boolean;
  maxTextureSize: number; maxArrayLayers: number; maxAnisotropy: number;
  timestampQuery: boolean; offscreenCanvas: boolean;
  indirectFirstInstance?: boolean; shaderF16?: boolean;
  rg11b10ufloatRenderable?: boolean; depth32FloatStencil8?: boolean; subgroups?: boolean;
}
export interface RendererInfo {
  render: { frame: number; calls: number; triangles: number; points: number; lines: number };
  memory: { geometries: number; textures: number; buffers: number };
  programs: (WebGLProgram | WebGPUObject<'GPURenderPipeline'>)[];
  autoReset: boolean;
  /** Resets draw counters, not frame number, memory or programs. */
  reset(): void;
}
type WebGPUObject<Name extends string, Fallback = { readonly label: string }> = HostObject<Name, Fallback>;
export type StorageBuffer = WebGPUObject<'GPUBuffer', {
  readonly size: number; readonly usage: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}>;
export type WebGPUDevice = WebGPUObject<'GPUDevice', EventTarget & {
  readonly lost: Promise<unknown>;
  readonly features: ReadonlySet<string>;
  readonly limits: { maxTextureDimension2D: number; maxTextureArrayLayers: number };
  readonly queue: {
    onSubmittedWorkDone(): Promise<void>;
    writeBuffer(buffer: StorageBuffer, offset: number, data: AssetBytes, dataOffset?: number, size?: number): void;
  };
  createBuffer(descriptor: { size: number; usage: number; mappedAtCreation?: boolean; label?: string }): StorageBuffer;
  pushErrorScope(filter: 'out-of-memory' | 'validation' | 'internal'): void;
  popErrorScope(): Promise<{ message: string } | null>;
  destroy(): void;
}>;
export type BindingResource = UniformValue | Uniform | string | { buffer: StorageBuffer; offset?: number; size?: number }
  | WebGPUObject<'GPUTexture'> | WebGPUObject<'GPUTextureView'> | WebGPUObject<'GPUSampler'>
  | { addressModeU?: string; addressModeV?: string; minFilter?: string; magFilter?: string; compare?: string };
export interface ShaderBinding { group?: number; binding?: number; resource: BindingResource }
export type ShaderBindings = readonly (BindingResource | ShaderBinding)[] | Record<string, BindingResource | ShaderBinding>;
export interface ComputePass {
  wgsl: string;
  entryPoint?: string;
  bindings?: ShaderBindings;
  workgroups?: readonly [x: number, y?: number, z?: number];
}
export type ComputeHookStage = 'preOpaque' | 'postOpaque' | 'postComposite';
/** Valid only while recording the current frame. Do not submit or finish the shared encoder. */
export interface ComputeHookContext {
  readonly device: WebGPUDevice;
  readonly encoder: WebGPUObject<'GPUCommandEncoder'>;
  readonly colorView: WebGPUObject<'GPUTextureView'> | null | undefined;
  readonly depthView: WebGPUObject<'GPUTextureView'> | null | undefined;
  readonly width: number; readonly height: number; readonly samples: 1 | 4;
  readonly camera: Camera; readonly scene: Scene; readonly frame: number;
  readonly frameData: { readonly data: Float32Array; readonly all: readonly Object3D[] };
  readonly reversedDepthBuffer: boolean;
}
export type ComputeHook = (context: ComputeHookContext) => void;
export interface GpuCullerAttachOptions {
  slotCount?: number; instanceCount?: number;
  spheresBuffer?: StorageBuffer; outIndicesBuffer?: StorageBuffer; indirectBuffer?: StorageBuffer;
  projScaleY?: number; minPixelRadius?: number; forceDispatch?: boolean;
  timestampWrites?: unknown;
}
export type GpuArchetypeMesh = InstancedMesh | { geometry: BufferGeometry; material: Material };
export interface GpuArchetypeEntry { archetypeId: number; mesh: GpuArchetypeMesh }
export type GpuArchetypeMeshes = readonly GpuArchetypeEntry[] | ReadonlyMap<number, GpuArchetypeMesh | GpuArchetypeEntry> |
  Readonly<Record<number, GpuArchetypeMesh | GpuArchetypeEntry>>;
/** WebGPU only. Check the selected backend before using the auto renderer's compute methods. */
export interface ComputeRenderer extends WebGPUSubsystems {
  addComputeHook(stage: ComputeHookStage, fn: ComputeHook): this;
  removeComputeHook(fn: ComputeHook): this;
  /** The scene and Hi-Z remain caller-owned; the returned function detaches without disposing either. */
  attachGpuDrivenScene(scene: import('./webgpu_gpu_driven.js').GpuDrivenScene, meshes: GpuArchetypeMeshes,
    opts?: { hiz?: import('./webgpu_hiz.js').HiZOcclusionSystem | null }): () => void;
  attachGpuCuller(culler: import('./webgpu_cull.js').GPUCuller, mesh: InstancedMesh, opts?: GpuCullerAttachOptions): () => void;
  createStorageBuffer(byteLength: number, extraUsage?: number): StorageBuffer;
  writeBuffer(buffer: StorageBuffer, data: AssetBytes, offset?: number): void;
  dispatchCompute(pass: ComputePass): void;
}
export type PixelBuffer = Uint8Array | Uint8ClampedArray | Uint16Array | Float32Array;
type DefaultPixels = Uint8Array | Uint16Array;
type Readback<B extends Backend, T> = B extends 'webgpu' ? Promise<T> : T;
type ComposerSettings = Required<ComposerOptions>;
interface RendererSettings<B extends Backend = Backend> extends ComposerSettings {
  readonly alpha: boolean;
  readonly isOffscreen: boolean;
  autoClear: boolean;
  readonly info: RendererInfo;
  shaderFamilies: ShaderFamilyRegistry;
  registerShaderFamily(name: string, spec: ShaderFamily): this;
  registerShaderFamily(spec: NamedShaderFamily): this;
  beginFrame(): this;
  endFrame(): this;
  readonly reversedDepthBuffer: boolean;
  readonly coordinateSystem: 2000 | 2001;
  outputColorSpace: string; clippingPlanes: Plane[]; localClippingEnabled: boolean;
  setRenderTarget(target?: AnyRenderTarget | null, activeCubeFace?: number, activeMipmapLevel?: number): this;
  getRenderTarget(): AnyRenderTarget | null; getActiveCubeFace(): number; getActiveMipmapLevel(): number;
  getPixelRatio(): number; getSize(out?: Vector2): Vector2; getDrawingBufferSize(out?: Vector2): Vector2;
  setViewport(rect: Vector4Like): this; setViewport(x: number, y: number, width: number, height: number): this;
  getViewport(out?: Vector4): Vector4;
  setScissor(rect: Vector4Like): this; setScissor(x: number, y: number, width: number, height: number): this;
  getScissor(out?: Vector4): Vector4; setScissorTest(enable: boolean): this; getScissorTest(): boolean;
  setAnimationLoop(callback: AnimationLoop | null): this;
  compile(scene: Scene, camera: Camera): Set<SurfaceMaterial>;
  compileAsync(scene: Scene, camera: Camera): Promise<Set<SurfaceMaterial>>;
  pendingPipelines?(): string[];
  clear(color?: boolean, depth?: boolean, stencil?: boolean): this;
  clearColor(): this; clearDepth(): this; clearStencil(): this;
  getClearColor(out?: Color): Color; getClearAlpha(): number; setClearAlpha(alpha: number): this;
  setClearColor(color: ClearColor, alpha?: number): this;
  setClearDepth(value: number): this;
  setClearStencil(value: number): this;
  /** Lower-left origin. Synchronous only on WebGL2. End an explicit frame before awaiting WebGPU reads. */
  readRenderTargetPixels<T extends PixelBuffer = DefaultPixels>(target: AnyRenderTarget, x: number, y: number,
    width: number, height: number, out?: T, face?: number, attachment?: number): Readback<B, T>;
  readRenderTargetPixelsAsync<T extends PixelBuffer = DefaultPixels>(target: AnyRenderTarget, x: number, y: number,
    width: number, height: number, out?: T, face?: number, attachment?: number): Promise<T>;
  shadowMap: ShadowMapSettings; shadowMapType: ShadowMapSettings['type'];
  composer: Omit<ComposerSettings, 'toneMappingExposure'>;
  stats: GpuTiming & Partial<RenderStats>;
  setComposerOptions(options: ComposerOptions): this;
}
export interface RendererLifecycle<C extends RendererCanvas = RendererCanvas> {
  readonly domElement: C;
  readonly isDisposed: boolean;
  readonly isContextLost: boolean;
  pixelRatio: number;
  width?: number; height?: number;
  dispose(): void;
  onContextLost(callback: (reason?: unknown) => void): () => void;
  onContextRestored(callback: (event: unknown) => void): () => void;
  setSize(width: number, height: number, updateStyle?: boolean): void;
  setPixelRatio(dpr: number): void;
}
export interface WebGPUBackendBase<C extends RendererCanvas = RendererCanvas> extends RendererSettings<'webgpu'>, RendererLifecycle<C>, ComputeRenderer {
  readonly backend: 'webgpu';
  readonly gpu: string;
  readonly sampleCount: 1 | 4;
  readonly device: WebGPUDevice;
  readonly capabilities: RendererCapabilities<'webgpu'>;
  render(scene: Scene, camera: Camera, settings?: RendererSettings): RenderStats;
}
export interface WebGPUBackend<C extends RendererCanvas = RendererCanvas> extends WebGPUBackendBase<C> { readonly xr: WebXRManager }
export interface WebGL2Renderer<C extends RendererCanvas = RendererCanvas> extends RendererSettings<'webgl2'>, RendererLifecycle<C> {
  readonly xr: WebXRManager;
}
export class WebGL2Renderer<C extends RendererCanvas = RendererCanvas> {
  constructor(options?: RendererOptions<C>);
  readonly capabilities: RendererCapabilities<'webgl2'>;
  readonly device?: undefined;
  readonly backend: 'webgl2';
  readonly gl: WebGL2RenderingContext;
  readonly gpu: string;
  readonly sampleCount: number;
  getContext(): WebGL2RenderingContext;
  render(scene: Scene, camera: Camera, settings?: RendererSettings): RenderStats;
}
export { WebGL2Renderer as WebGLRenderer };
export interface WebGPURendererBase<C extends RendererCanvas, B extends Backend> extends RendererSettings<B>, RendererLifecycle<C>, ComputeRenderer {
  readonly backend?: B;
  readonly gpu?: string;
  readonly sampleCount?: number;
  readonly device?: WebGPUDevice;
  readonly capabilities?: RendererCapabilities<B>;
  readonly initializing?: Promise<this>;
  render(scene: Scene, camera: Camera): RenderStats;
  renderAsync(scene: Scene, camera: Camera): Promise<RenderStats>;
}
export interface WebGPURenderer<C extends RendererCanvas = RendererCanvas> extends WebGPURendererBase<C, Backend> {}
export class WebGPURenderer<C extends RendererCanvas = RendererCanvas> {
  constructor(options?: RendererOptions<C>);
  readonly options: Omit<RendererOptions<C>, 'backend'> & { canvas: C; backend: string | null };
  readonly xr: WebXRManager;
  readonly impl?: WebGPUBackend<C> | WebGL2Renderer<C>;
  init(): Promise<this & InitializedRenderer<C>>;
}
export type InitializedRenderer<C extends RendererCanvas = RendererCanvas> = WebGPURenderer<C> & (
  | { readonly backend: 'webgpu'; readonly impl: WebGPUBackend<C>; readonly device: WebGPUDevice; readonly capabilities: RendererCapabilities<'webgpu'> }
  | { readonly backend: 'webgl2'; readonly impl: WebGL2Renderer<C>; readonly device: undefined; readonly capabilities: RendererCapabilities<'webgl2'> }
);
export function createAutoRenderer<C extends RendererCanvas = HTMLCanvasElement>(options?: RendererOptions<C>): Promise<InitializedRenderer<C>>;
export type Renderer = WebGPURenderer | WebGL2Renderer | WebGPUBackend;
type PassRenderer = Renderer | WebGPURendererBase<RendererCanvas, 'webgpu'> | WebGPUBackendBase;
export interface ComposerPass {
  name?: string;
  enabled?: boolean;
  value?: NonNullable<ComposerOptions[keyof ComposerOptions]>;
  scene?: Scene;
  camera?: Camera;
  setSize?(width: number, height: number): void;
  dispose?(): void;
}
export interface EffectComposer<R extends PassRenderer = PassRenderer> extends ComposerSettings {}
export class EffectComposer<R extends PassRenderer = PassRenderer> {
  constructor(renderer: R, options?: ComposerOptions);
  renderer: R;
  readonly isDisposed: boolean;
  passes: ComposerPass[];
  setComposerOptions(options: ComposerOptions): this;
  setSize(width: number, height: number): void;
  addPass(pass: ComposerPass | string): this;
  insertPass(pass: ComposerPass | string, index: number): this;
  removePass(pass: ComposerPass | string): this;
  render(scene: Scene, camera: Camera): RenderStats | undefined;
  /** Disposes the passes and the renderer. */
  dispose(): void;
}

// JSM-style loaders, exporter and DOM renderers.
export interface FontData {
  glyphs: Record<string, { ha?: number; o?: string; x_min?: number; x_max?: number }>;
  resolution?: number; lineHeight?: number; ascender?: number; descender?: number; underlineThickness?: number;
  boundingBox?: { xMin?: number; xMax?: number; yMin?: number; yMax?: number };
  [key: string]: unknown;
}
export class Font {
  constructor(data: FontData); readonly isFont: true; type: 'Font'; data: FontData;
  generateShapes(text: string, size?: number): Shape[];
}
export class FontLoader extends Loader<Font, AssetURL, FontData | undefined> { parse(json: string | FontData): Font }
export interface TextGeometryParameters extends ExtrudeOptions { font?: Font; size?: number; height?: number }
export class TextGeometry extends BufferGeometry {
  constructor(text?: string, parameters?: TextGeometryParameters);
  type: 'TextGeometry'; parameters: { text: string; shapes: Shape[]; options: Required<ExtrudeOptions> & { font?: Font; size: number } };
}
export interface SVGElementData {
  tagName: string; nodeName: string; attributes: Record<string, string>; textContent: string; children: SVGElementData[];
  getAttribute(key: string): string | null; hasAttribute(key: string): boolean;
}
export interface SVGStrokeStyle {
  strokeWidth: number; strokeColor: string; strokeLineJoin: string; strokeLineCap: string; strokeMiterLimit: number;
}
export interface SVGStyle extends SVGStrokeStyle {
  stroke: string; fill: string; color: string; fillRule: string; opacity: number; fillOpacity: number; strokeOpacity: number; visibility: string;
}
export interface SVGResult {
  paths: (ShapePath & { userData: { node: SVGElementData; style: SVGStyle } })[]; xml: SVGElementData;
}
export class SVGLoader extends Loader<SVGResult, AssetURL, string | undefined> {
  defaultDPI: number; defaultUnit: string; parse(text: string): SVGResult;
  static createShapes(path: ShapePath): Shape[];
  static getStrokeStyle(width?: number, color?: string, lineJoin?: string, lineCap?: string, miterLimit?: number): SVGStrokeStyle;
  static pointsToStroke(points: readonly Vector2[], style?: Partial<SVGStrokeStyle>, arcDivisions?: number, minDistance?: number): BufferGeometry | null;
}
export class FBXLoader extends Loader<Group, AssetURL, ArrayBuffer | undefined> { parse(buffer: string | AssetBytes, path?: string): Group }
export interface GLTFExporterOptions { binary?: boolean; onlyVisible?: boolean; trs?: boolean; animations?: readonly AnimationClip[] }
type GLTFExportInput = Object3D | readonly Object3D[];
type GLTFExportResult<B extends boolean> = B extends true ? ArrayBuffer : GLTFDocument;
export class GLTFExporter {
  parseAsync<B extends boolean = false>(input: GLTFExportInput, options?: GLTFExporterOptions & { binary?: B }): Promise<GLTFExportResult<B>>;
  parse<B extends boolean = false, R = void, E = never>(input: GLTFExportInput, onDone: (result: GLTFExportResult<B>) => R,
    onError?: (error: Error) => E, options?: GLTFExporterOptions & { binary?: B }): Promise<Awaited<R> | Awaited<E>>;
}
declare class CSSObject extends Object3D {
  constructor(element?: HTMLElement); element: HTMLElement; isDisposed?: boolean; dispose(): void;
}
export class CSS2DObject extends CSSObject { readonly isCSS2DObject: true; center: Vector2 }
export class CSS3DObject extends CSSObject { readonly isCSS3DObject: true }
export class CSS3DSprite extends CSS3DObject { readonly isCSS3DSprite: true; rotation2D: number }
declare class CSSRenderer {
  constructor(options?: { element?: HTMLElement }); domElement: HTMLElement;
  getSize(): ImageSize; setSize(width: number, height: number): void; render(scene: Object3D, camera: Camera): void;
}
export class CSS2DRenderer extends CSSRenderer {}
export class CSS3DRenderer extends CSSRenderer {}

// TSL expression graphs. Numeric widths and stage restrictions are checked by the graph builder.
export type NodeType = 'float' | 'int' | 'uint' | 'bool' | 'vec2' | 'vec3' | 'vec4' | 'bvec2' | 'bvec3' | 'bvec4' | 'mat3' | 'mat4';
export type NodeValue = number | boolean | Vector2 | Vector3 | Vector4 | Quaternion | Color | Matrix3 | Matrix4 | readonly number[] | NumericArray;
export type NodeInput = Node | NodeValue;
type NodeBranch = NodeInput | (() => NodeInput);
type NodeSwizzle = 'x' | 'y' | 'z' | 'w' | 'r' | 'g' | 'b' | 'a' | 's' | 't' | 'xy' | 'yx' | 'xz' | 'yz' | 'zw'
  | 'rg' | 'gb' | 'ba' | 'st' | 'xyz' | 'rgb' | 'bgr' | 'zyx' | 'xyzw' | 'rgba';
export interface Node<Value = unknown> extends Readonly<Record<NodeSwizzle, Node>> {}
export class Node<Value = unknown> {
  constructor(nodeType: NodeType, op: string, args?: Node[], value?: Value);
  readonly isNode: true; nodeType: NodeType; op: string; args: Node[]; value: Value; perLight: boolean;
  getNodeType(): NodeType; toVar(): Node; swizzle(mask: string): Node;
  add(b: NodeInput, ...rest: NodeInput[]): Node; sub(b: NodeInput, ...rest: NodeInput[]): Node;
  mul(b: NodeInput, ...rest: NodeInput[]): Node; div(b: NodeInput, ...rest: NodeInput[]): Node;
  mod(b: NodeInput, ...rest: NodeInput[]): Node; negate(): Node; abs(): Node; sign(): Node;
  floor(): Node; ceil(): Node; round(): Node; fract(): Node; sqrt(): Node; pow(b: NodeInput): Node;
  exp(): Node; log(): Node; sin(): Node; cos(): Node; tan(): Node; asin(): Node; acos(): Node; atan(b?: NodeInput): Node;
  min(b: NodeInput): Node; max(b: NodeInput): Node; clamp(low?: NodeInput, high?: NodeInput): Node; saturate(): Node;
  mix(b: NodeInput, t: NodeInput): Node; step(x: NodeInput): Node; smoothstep(low: NodeInput, high: NodeInput): Node;
  dot(b: NodeInput): Node; cross(b: NodeInput): Node; length(): Node; distance(b: NodeInput): Node; normalize(): Node;
  reflect(normal: NodeInput): Node; refract(normal: NodeInput, eta: NodeInput): Node; fwidth(): Node; oneMinus(): Node;
  lessThan(b: NodeInput): Node; lessThanEqual(b: NodeInput): Node; greaterThan(b: NodeInput): Node; greaterThanEqual(b: NodeInput): Node;
  equal(b: NodeInput): Node; notEqual(b: NodeInput): Node; select(yes: NodeInput, no: NodeInput): Node;
}
export { Node as ShaderNode };
export function float(value?: NodeInput): Node;
export function int(value?: NodeInput): Node;
export function uint(value?: NodeInput): Node;
export function bool(value?: NodeInput): Node;
export function vec2(...values: NodeInput[]): Node;
export function vec3(...values: NodeInput[]): Node;
export function vec4(...values: NodeInput[]): Node;
export function color(value?: string | NodeInput): Node;
export function color(r: NodeInput, g: NodeInput, b: NodeInput): Node;
export function uniform<T extends NodeValue>(value: T, type?: NodeType): Node<T extends number ? number : T extends boolean ? boolean : T>;
export function attribute(name: string, type?: 'float' | 'int' | 'uint' | 'vec2' | 'vec3' | 'vec4'): Node<string>;
export function varying(value: NodeInput): Node;
export function texture(source: Texture | AnyRenderTarget, coords?: NodeInput): Node;
export function Fn(fn: (args: Node[]) => NodeInput): (...args: NodeInput[]) => Node;
export function If(condition: NodeInput, yes: NodeBranch, no: NodeBranch): Node;
export function If(condition: NodeInput, yes: NodeBranch): {
  Else(no: NodeBranch): Node; ElseIf(test: NodeInput, then: NodeBranch): { Else(no: NodeBranch): Node };
};
type UnaryOp = (a: NodeInput) => Node;
type BinaryOp = (a: NodeInput, b: NodeInput) => Node;
type FoldOp = (a: NodeInput, b: NodeInput, ...rest: NodeInput[]) => Node;
export const add: FoldOp;
export const sub: FoldOp;
export const mul: FoldOp;
export const div: FoldOp;
export const mod: FoldOp;
export const lessThan: BinaryOp;
export const lessThanEqual: BinaryOp;
export const greaterThan: BinaryOp;
export const greaterThanEqual: BinaryOp;
export const equal: BinaryOp;
export const notEqual: BinaryOp;
export function select(condition: NodeInput, yes: NodeInput, no: NodeInput): Node;
export const negate: UnaryOp;
export const abs: UnaryOp;
export const sign: UnaryOp;
export const floor: UnaryOp;
export const ceil: UnaryOp;
export const round: UnaryOp;
export const fract: UnaryOp;
export const sqrt: UnaryOp;
export const exp: UnaryOp;
export const log: UnaryOp;
export const sin: UnaryOp;
export const cos: UnaryOp;
export const tan: UnaryOp;
export const asin: UnaryOp;
export const acos: UnaryOp;
export function atan(a: NodeInput, b?: NodeInput): Node;
export const length: UnaryOp;
export const normalize: UnaryOp;
export const fwidth: UnaryOp;
export const pow: BinaryOp;
export const min: BinaryOp;
export const max: BinaryOp;
export const step: BinaryOp;
export const dot: BinaryOp;
export const distance: BinaryOp;
export const reflect: BinaryOp;
export const cross: BinaryOp;
export const saturate: UnaryOp;
export const oneMinus: UnaryOp;
export function clamp(x: NodeInput, low?: NodeInput, high?: NodeInput): Node;
export function mix(a: NodeInput, b: NodeInput, t: NodeInput): Node;
export function smoothstep(low: NodeInput, high: NodeInput, x: NodeInput): Node;
export function refract(incident: NodeInput, normal: NodeInput, eta: NodeInput): Node;
export function fresnel(power?: NodeInput, normal?: NodeInput, view?: NodeInput): Node;
export function uv(index?: number): Node;
export const modelWorldMatrix: Node;
export const modelViewProjection: Node;
export const positionLocal: Node;
export const positionWorld: Node;
export const positionView: Node;
export const normalLocal: Node;
export const normalWorld: Node;
export const normalView: Node;
export const vertexColor: Node;
export const cameraPosition: Node;
export const frontFacing: Node;
export const time: Node;
export const screenUV: Node;
type NodeSlot = 'color' | 'opacity' | 'position' | 'normal' | 'fragment' | 'vertex' | 'alphaTest' | 'roughness' | 'metalness'
  | 'emissive' | 'ao' | 'clearcoat' | 'clearcoatRoughness' | 'sheen' | 'iridescence' | 'ior' | 'transmission' | 'size';
type NodeSlots = Record<`${NodeSlot}Node`, NodeInput | null>;
export interface NodeMaterialParameters extends MaterialParameters, Partial<NodeSlots> {
  ao?: number; iridescence?: number; ior?: number; size?: number; rotation?: number; sizeAttenuation?: boolean;
}
export interface NodeMaterial extends NodeSlots {}
export class NodeMaterial extends ShaderMaterial {
  constructor(parameters?: NodeMaterialParameters); readonly isNodeMaterial: true;
  ao: number; iridescence: number; ior: number; size: number;
  readonly wgsl: string; readonly vertexShader: string; readonly fragmentShader: string;
  readonly uniforms: Uniforms; readonly vertexLayout: VertexAttributeLayout[];
  compileNodes(): this; packUniforms: PackUniforms;
}
export class MeshBasicNodeMaterial extends NodeMaterial { readonly isMeshBasicNodeMaterial: true }
export class MeshStandardNodeMaterial extends NodeMaterial { readonly isMeshStandardNodeMaterial: true }
export class MeshPhysicalNodeMaterial extends MeshStandardNodeMaterial { readonly isMeshPhysicalNodeMaterial: true }
export class PointsNodeMaterial extends NodeMaterial { readonly isPointsNodeMaterial: true; readonly isPointsMaterial: true }
export class SpriteNodeMaterial extends NodeMaterial {
  readonly isSpriteNodeMaterial: true; readonly isSpriteMaterial: true; rotation: number; sizeAttenuation: boolean;
}
export function compileNodeMaterial<T extends NodeMaterial>(material: T): T;
export const TSL: Readonly<Pick<typeof import('three-rattle'),
  'Node' | 'ShaderNode' | 'float' | 'int' | 'uint' | 'bool' | 'vec2' | 'vec3' | 'vec4' | 'color' | 'uniform' | 'attribute' | 'varying'
  | 'texture' | 'Fn' | 'If' | 'add' | 'sub' | 'mul' | 'div' | 'mod' | 'negate' | 'abs' | 'sign' | 'floor' | 'ceil' | 'round' | 'fract'
  | 'sqrt' | 'pow' | 'exp' | 'log' | 'sin' | 'cos' | 'tan' | 'asin' | 'acos' | 'atan' | 'min' | 'max' | 'clamp' | 'saturate' | 'mix'
  | 'step' | 'smoothstep' | 'dot' | 'cross' | 'length' | 'distance' | 'normalize' | 'reflect' | 'refract' | 'fwidth' | 'oneMinus'
  | 'lessThan' | 'lessThanEqual' | 'greaterThan' | 'greaterThanEqual' | 'equal' | 'notEqual' | 'select' | 'fresnel' | 'positionLocal'
  | 'positionWorld' | 'positionView' | 'normalLocal' | 'normalWorld' | 'normalView' | 'uv' | 'vertexColor' | 'cameraPosition' | 'time'
  | 'modelWorldMatrix' | 'modelViewProjection' | 'frontFacing' | 'screenUV' | 'compileNodeMaterial' | 'NodeMaterial'
  | 'MeshBasicNodeMaterial' | 'MeshStandardNodeMaterial' | 'MeshPhysicalNodeMaterial' | 'PointsNodeMaterial' | 'SpriteNodeMaterial'>>;

// Gaussian splats (three-rattle/splats).
export interface SplatData {
  centers: Float32Array; colors: Float32Array; scales: Float32Array; rotations: Float32Array;
}
export function parseSplatPLY(buffer: AssetBytes): SplatData & { count: number };
type SplatEngine = EngineMemory & Pick<EngineExports, 'rattle_sort_splats'>;
export class SplatSorter {
  constructor(wasm?: SplatEngine | null); wasm?: SplatEngine | null; attachWasm(wasm?: SplatEngine | null): this;
  visibleCount: number; sortedIndices?: Uint32Array; order: Uint32Array; histogram: Uint32Array;
  /** Release reusable WASM scratch. The next sort can allocate again. */
  dispose(): void;
  /** The returned scratch view is valid until the next sort. Pass null to the constructor to force JS. */
  sort(centers: ArrayLike<number>, viewCol2: ArrayLike<number>, nearClip?: number, farClip?: number): Uint32Array;
}
export class GaussianSplatCloud extends Mesh<InstancedBufferGeometry, ShaderMaterial> {
  constructor(data: SplatData, options?: { sorter?: SplatSorter });
  data: SplatData; sorter: SplatSorter; visibleCount: number;
  /** Call before rendering so instanceCount reflects the clipped set. */
  sort(camera: Camera): this; dispose(): void;
}

// Meshlet clustering and view-dependent LOD (three-rattle/meshlet).
export interface Meshlet {
  vertexOffset: number; vertexCount: number; triangleOffset: number; triangleCount: number;
  boundCenter: Vector3; boundRadius: number; coneAxis: Vector3; coneCutoff: number;
  lodLevel: number; parentError: number; clusterError: number;
}
export interface MeshletOptions { maxVertices?: number; maxTriangles?: number; engine?: EngineExports | null }
export class MeshletHierarchy {
  constructor(geometry: BufferGeometry); geometry: BufferGeometry; meshlets: Meshlet[]; lodCount: number;
  meshletVertices: number[] | Uint32Array; meshletTriangles: number[] | Uint8Array; indexCount?: number;
  patches: { first: number; end: number; error: number }[][];
}
export type BuiltMeshletHierarchy = MeshletHierarchy & { meshletVertices: Uint32Array; meshletTriangles: Uint8Array; indexCount: number };
export class MeshletBuilder {
  static build(geometry: BufferGeometry, options?: MeshletOptions): BuiltMeshletHierarchy;
}
export class MeshletMesh extends Group {
  constructor(source: MeshletHierarchy | BufferGeometry, material?: SurfaceMaterial | null, options?: MeshletOptions & { backfaceCull?: boolean });
  hierarchy: MeshletHierarchy; mesh: Mesh<BufferGeometry, SurfaceMaterial>; backfaceCull: boolean; visibleIndices: Uint32Array;
  stats: { totalMeshlets: number; visibleMeshlets: number; culledBackface: number; culledFrustum: number;
    lodLevels: number; visibleTriangles: number; maxVisibleLod: number };
  update(camera: Camera, screenHeight?: number, errorThresholdPx?: number): this; dispose(): void;
}

// Navigation and crowd steering (three-rattle/nav).
type NavPoint = Vector3Like | ArrayLike<number>;
export interface NavPolygon { vertices: number[]; neighbors: number[]; center: Vector3; area: number; normal: Vector3 }
export class NavMeshBuilder {
  static fromGeometry(geometry: BufferGeometry, options?: { maxSlopeAngle?: number; engine?: EngineExports | null }): NavMesh;
}
export class NavMesh {
  constructor(vertices?: Vector3[], polys?: NavPolygon[]); vertices: Vector3[]; polys: NavPolygon[];
  findNearestPoly(point: NavPoint): number; findPath(start: NavPoint, goal: NavPoint): Vector3[];
  createDebugHelper(color?: ColorRepresentation): LineSegments<BufferGeometry, LineBasicMaterial>;
  dispose(): void;
}
export interface NavAgent {
  id: number; position: Vector3; velocity: Vector3; desiredVelocity: Vector3; radius: number; maxSpeed: number;
  path: Vector3[]; waypoint: number;
}
export class NavCrowd {
  constructor(navMesh: NavMesh); navMesh: NavMesh; agents: Map<number, NavAgent>;
  addAgent(position: NavPoint, options?: { radius?: number; maxSpeed?: number }): number;
  getAgent(id: number): NavAgent | undefined; setAgentTarget(id: number, goal: NavPoint): boolean;
  removeAgent(id: number): boolean; update(dt: number): this;
}

// Animation, camera motion and world-space IK (three-rattle/animgraph). Times are seconds.
type TweenValues<T> = { [K in keyof T as T[K] extends number ? K : never]?: number };
export class Tween<T extends object = Record<string, number>> {
  constructor(object: T); object: T; duration: number; wait: number; elapsed?: number; playing: boolean;
  end: TweenValues<T>; from?: TweenValues<T>; curve: (t: number) => number;
  to(values: TweenValues<T>, duration?: number): this; delay(seconds: number): this;
  easing(curve: Exclude<keyof typeof Easing, 'eval' | 'evaluate'> | ((t: number) => number)): this;
  onUpdate(fn: (object: T, t: number) => void): this; onComplete(fn: (object: T) => void): this;
  start(): this; update(dt: number): this;
}
export class Timeline {
  entries: { tween: Pick<Tween, 'duration' | 'wait' | 'playing' | 'start' | 'update'>; at: number }[];
  duration: number; playing: boolean; time?: number; next?: number;
  add<T extends object>(tween: Tween<T>, at?: number): this; start(): this; update(dt: number): this;
}
export class Spring<T extends number | Vector3 = number> {
  constructor(value?: T, options?: { stiffness?: number; damping?: number; mass?: number });
  value: T extends number ? number : Vector3; velocity: T extends number ? number : Vector3;
  stiffness: number; damping: number; mass: number;
  step(target: T extends number ? number : Vector3Like, dt: number): T extends number ? number : Vector3;
  update(target: T extends number ? number : Vector3Like, dt: number): T extends number ? number : Vector3;
}
export interface CameraRigOptions {
  target?: Vector3; damping?: number; decay?: number; frequency?: number; translation?: number; rotation?: number;
}
type CameraPath = TubePath | ((progress: number) => Vector3Like);
export interface CameraRig extends Required<CameraRigOptions> {}
export class CameraRig {
  constructor(camera: Camera, options?: CameraRigOptions); camera: Camera; position: Vector3; focus: Vector3;
  time: number; trauma: number; path?: CameraPath; pathTime?: number; duration?: number; loop?: boolean;
  shake(amount?: number): this; followPath(path: CameraPath, duration?: number, loop?: boolean): this; update(dt: number): this;
}
export class BlendSpace1D {
  constructor(thresholds?: Iterable<number>); samples: number[];
  addSample(x: number): this; weights(x: number): number[];
}
export class BlendSpace2D {
  constructor(samples?: Iterable<readonly [number, number]>); samples: [number, number][];
  addSample(x: number, y: number): this; weights(x: number, y: number): number[];
}
export interface StateAction { play?(): void; stop?(): void; setEffectiveWeight?(weight: number): void }
export interface StateTransition<Params> { condition?: (params: Params) => boolean; trigger?: string; duration?: number; priority?: number }
type StateEvent = 'enter' | 'exit';
export class AnimStateMachine<Params extends object = Record<string, number | boolean>> {
  states: Map<string, StateAction | null>; params: Params; triggers: Set<string>;
  transitions: (StateTransition<Params> & { from: string; to: string })[];
  active: string | null; target: string | null; blend: number; elapsed?: number; duration?: number;
  on(event: StateEvent, listener: (name: string, machine: this) => void): this;
  off(event: StateEvent, listener: (name: string, machine: this) => void): this;
  addState(name: string, action?: StateAction | null): this;
  setFloat(key: keyof Params & string, value: number): this; setBool(key: keyof Params & string, value: boolean): this;
  setTrigger(key: string): this; addTransition(from: string, to: string, options?: StateTransition<Params>): this;
  weight(name: string): number; update(dt: number): this;
}
export interface FabrikIKResult { iterations: number; residual: number; reached: boolean }
export interface AimIKOptions { forward?: Vector3; up?: Vector3; maxAngle?: number }
export interface SkeletonPoseArrays {
  translations: Float32Array | ArrayLike<number>;
  rotations: Float32Array | ArrayLike<number>;
  scales: Float32Array | ArrayLike<number>;
}
export interface SkeletonPoseBlendOptions {
  boneWeights?: Float32Array | ArrayLike<number> | null;
  weight?: number;
  boneCount?: number | null;
  out?: { translations: Float32Array; rotations: Float32Array; scales: Float32Array } | null;
}
export interface SkeletonPoseBlendResult {
  translations: Float32Array;
  rotations: Float32Array;
  scales: Float32Array;
  boneCount: number;
}
export type MorphTargetBlendInput =
  | { posDeltas?: Float32Array | ArrayLike<number>; positions?: Float32Array | ArrayLike<number>; normalDeltas?: Float32Array | ArrayLike<number> | null; normals?: Float32Array | ArrayLike<number> | null; targetCount?: number }
  | readonly { posDeltas?: Float32Array | ArrayLike<number>; positions?: Float32Array | ArrayLike<number>; normalDeltas?: Float32Array | ArrayLike<number> | null; normals?: Float32Array | ArrayLike<number> | null }[];
export interface MorphTargetBlendOptions {
  baseNormals?: Float32Array | ArrayLike<number> | null;
  outPositions?: Float32Array | null;
  outNormals?: Float32Array | null;
}
export interface MorphTargetBlendResult {
  positions: Float32Array;
  normals: Float32Array | null;
  vertexCount: number;
}
export interface SkinMeshCofactorOptions {
  vertexCount?: number | null;
  boneCount?: number | null;
  outPositions?: Float32Array | null;
  outNormals?: Float32Array | null;
}
export interface SkinMeshCofactorResult {
  positions: Float32Array;
  normals: Float32Array;
  vertexCount: number;
}
export class TwoBoneIK {
  constructor(root: Object3D, mid: Object3D, end: Object3D); joints: [Object3D, Object3D, Object3D]; hingeAngle?: number;
  solve(target: Vector3, pole?: Vector3): { root: Vector3; mid: Vector3; end: Vector3; bendNormal: Vector3; reached: boolean; hingeAngle: number };
}
export class FabrikIK {
  constructor(joints: readonly Object3D[], options?: { iterations?: number; tolerance?: number; pole?: Vector3 | null });
  joints: readonly Object3D[]; iterations: number; tolerance: number; pole: Vector3 | null; lastResult: FabrikIKResult;
  solve(target: Vector3, iterations?: number, tolerance?: number, pole?: Vector3 | null): boolean;
}
export class AimIK {
  constructor(node: Object3D, options?: AimIKOptions);
  node: Object3D; forward: Vector3; up: Vector3; maxAngle: number;
  static solveDirection(origin: Vector3 | ArrayLike<number>, currentForward: Vector3 | ArrayLike<number>, target: Vector3 | ArrayLike<number>, upHint?: Vector3 | ArrayLike<number>, maxAngle?: number): Quaternion;
  solve(target: Vector3 | ArrayLike<number>, maxAngle?: number, up?: Vector3 | ArrayLike<number>): Quaternion;
}
export function blendSkeletonPoses(a: SkeletonPoseArrays, b: SkeletonPoseArrays, options?: SkeletonPoseBlendOptions): SkeletonPoseBlendResult;
export function blendMorphTargets(basePositions: Float32Array | ArrayLike<number>, targets: MorphTargetBlendInput, weights: Float32Array | ArrayLike<number>, options?: MorphTargetBlendOptions): MorphTargetBlendResult;
export function skinMeshCofactor(basePositions: Float32Array | ArrayLike<number>, baseNormals: Float32Array | ArrayLike<number>, joints: Uint16Array | ArrayLike<number>, weights: Float32Array | ArrayLike<number>, skinMatrices: Float32Array | ArrayLike<number>, options?: SkinMeshCofactorOptions): SkinMeshCofactorResult;

// CPU and WebGPU particles (three-rattle/vfx).
type ParticleRange = number | readonly [number, number];
type ParticleColor = ColorRepresentation | readonly number[] | NumericArray;
export interface Particle { position: Vector3; velocity: Vector3; age: number; lifetime: number; size: number; color: Float32Array }
export interface EmitterOptions {
  origin?: Vector3; angle?: number; speed?: ParticleRange; lifetime?: ParticleRange; size?: ParticleRange; color?: ParticleColor;
}
export interface ParticleEmitter { emit(particle: Particle, rng: () => number): void }
export class ConeEmitter implements ParticleEmitter {
  constructor(options?: EmitterOptions); origin: Vector3; angle: number; speed: ParticleRange; lifetime: ParticleRange; size: ParticleRange;
  color: number[]; emit(particle: Particle, rng: () => number): void;
}
export class SphereEmitter extends ConeEmitter { constructor(options?: EmitterOptions & { radius?: number }); radius: number }
type ParticleParameter = (...values: number[]) => string;
export interface ParticleModule { update(particle: Particle, dt: number, time: number): void; wgsl(param: ParticleParameter): string }
export class GravityModule implements ParticleModule {
  constructor(gravity?: Vector3); gravity: Vector3; update(p: Particle, dt: number): void; wgsl(param: ParticleParameter): string;
}
export class DragModule implements ParticleModule {
  constructor(drag?: number); drag: number; update(p: Particle, dt: number): void; wgsl(param: ParticleParameter): string;
}
export class TurbulenceModule implements ParticleModule {
  constructor(strength?: number); strength: number; update(p: Particle, dt: number, time: number): void; wgsl(param: ParticleParameter): string;
}
export class ColorOverLifeModule implements ParticleModule {
  constructor(start?: ParticleColor, end?: ParticleColor); start: number[]; end: number[];
  update(p: Particle): void; wgsl(param: ParticleParameter): string;
}
export class SizeOverLifeModule implements ParticleModule {
  constructor(start?: number, end?: number); start: number; end: number; update(p: Particle): void; wgsl(param: ParticleParameter): string;
}
export interface VfxGraphOptions { emitter?: ParticleEmitter; modules?: readonly ParticleModule[]; emissionRate?: number; burstCount?: number }
export class VfxGraph {
  constructor(options?: VfxGraphOptions); emitter: ParticleEmitter; modules: ParticleModule[]; emissionRate: number; burstCount: number;
  add(module: ParticleModule): this;
}
export interface ParticleSystemOptions extends VfxGraphOptions {
  capacity?: number; useCompute?: boolean; renderer?: Renderer | null; seed?: number; graph?: VfxGraph;
}
export class ParticleSystem extends Mesh<InstancedBufferGeometry, ShaderMaterial> {
  constructor(options?: ParticleSystemOptions); graph: VfxGraph; capacity: number; useCompute: boolean; renderer: Renderer | null;
  time: number; seed: number; carry: number; pending: number; particles: Particle[]; free: Particle[]; random(): number;
  ages?: Float32Array; life?: Float32Array; births?: Float32Array; highWater?: number; buffer?: StorageBuffer;
  burst(count?: number): this; step(dt: number, renderer?: Renderer | null): this;
  update(dt: number, renderer?: Renderer | null): this; dispose(): void;
}
export interface TerrainDecalHeightfield {
  heights: Float32Array | ArrayLike<number>;
  cols: number;
  rows: number;
  originX?: number;
  originZ?: number;
  cellSize?: number;
}
export interface TerrainDecal3DInput {
  position?: Vector3Like | ArrayLike<number>;
  pos?: Vector3Like | ArrayLike<number>;
  normal?: Vector3Like | ArrayLike<number>;
  size?: number;
  yaw?: number;
  age?: number;
  lifetime?: number;
  color?: ParticleColor;
}
export interface BuildTerrainDecalsOptions {
  count?: number;
  yBias?: number;
  maxSlopeCos?: number;
  outVertices?: Float32Array | null;
  outIndices?: Uint32Array | null;
  engine?: BloodEngineExports | null;
}
export interface TerrainDecalMeshResult {
  decalsEmitted: number;
  vertexCount: number;
  indexCount: number;
  vertices: Float32Array;
  indices: Uint32Array;
}
export function buildTerrainDecalsMesh(
  decals: Float32Array | readonly TerrainDecal3DInput[],
  heightfield: TerrainDecalHeightfield,
  options?: BuildTerrainDecalsOptions,
): TerrainDecalMeshResult;
export class TerrainDecalPool {
  constructor(capacity?: number);
  capacity: number;
  data: Float32Array;
  head: number;
  count: number;
  clear(): this;
  spawn(decal?: TerrainDecal3DInput): boolean;
  spawnOnHeightfield(heightfield: TerrainDecalHeightfield, wx: number, wz: number, options?: Omit<TerrainDecal3DInput, 'position' | 'pos' | 'normal'>): boolean;
  update(dt: number): this;
  buildMesh(heightfield: TerrainDecalHeightfield, options?: BuildTerrainDecalsOptions): TerrainDecalMeshResult;
  toBufferGeometry(heightfield: TerrainDecalHeightfield, options?: BuildTerrainDecalsOptions): BufferGeometry;
}
export interface RibbonPoint3DInput {
  position?: Vector3Like | ArrayLike<number>;
  pos?: Vector3Like | ArrayLike<number>;
  age?: number;
  width?: number;
  color?: ParticleColor;
}
export interface BuildRibbon3DOptions {
  head?: number;
  count?: number;
  lifetime?: number;
  endWidthScale?: number;
  uvScroll?: number;
  fadeAlpha?: boolean;
  outVertices?: Float32Array | null;
  outIndices?: Uint32Array | null;
  engine?: BloodEngineExports | null;
}
export interface Ribbon3DMeshResult {
  ok: boolean;
  vertexCount: number;
  indexCount: number;
  vertices: Float32Array;
  indices: Uint32Array;
}
export function buildRibbon3DMesh(
  points: Float32Array | readonly RibbonPoint3DInput[],
  cameraPos: Vector3Like | ArrayLike<number>,
  options?: BuildRibbon3DOptions,
): Ribbon3DMeshResult;
export interface RibbonTrail3DOptions {
  capacity?: number;
  lifetime?: number;
  minDistance?: number;
  endWidthScale?: number;
  uvScroll?: number;
  fadeAlpha?: boolean;
}
export class RibbonTrail3D {
  constructor(options?: RibbonTrail3DOptions);
  capacity: number;
  lifetime: number;
  minDistance: number;
  endWidthScale: number;
  uvScroll: number;
  fadeAlpha: boolean;
  data: Float32Array;
  head: number;
  count: number;
  clear(): this;
  pushPoint(position: Vector3Like | ArrayLike<number>, options?: { width?: number; color?: ParticleColor }): boolean;
  update(dt: number): this;
  buildMesh(cameraPos: Vector3Like | ArrayLike<number>, options?: Pick<BuildRibbon3DOptions, 'endWidthScale' | 'uvScroll' | 'fadeAlpha' | 'engine'>): Ribbon3DMeshResult;
  toBufferGeometry(cameraPos: Vector3Like | ArrayLike<number>, options?: Pick<BuildRibbon3DOptions, 'endWidthScale' | 'uvScroll' | 'fadeAlpha' | 'engine'>): BufferGeometry;
}

// XPBD tetrahedral soft bodies (three-rattle/softbody).
export interface XpbdOptions {
  gravity?: Vector3; floorY?: number; restitution?: number; damping?: number; substeps?: number; iterations?: number;
  spheres?: { center: Vector3; radius: number }[];
}
export interface XpbdEdge { a: number; b: number; restLen: number; compliance: number; maxStretch: number; torn: boolean; lambda?: number }
export interface XpbdTet { ids: number[]; edges: XpbdEdge[]; restVolume: number; compliance: number; torn: boolean; lambda?: number }
export interface XpbdSolver extends Required<XpbdOptions> {}
export class XpbdSolver {
  constructor(options?: XpbdOptions); positions: Vector3[]; previous: Vector3[]; velocities: Vector3[]; invMass: number[];
  edges: XpbdEdge[]; tets: XpbdTet[]; readonly volume: number; topologyDirty?: boolean;
  addVertex(position: Vector3, invMass?: number): number; pin(index: number, position?: Vector3Like): this;
  unpin(index: number, invMass?: number): this; addSphere(center: Vector3, radius: number): this;
  regrowTornConstraints(): this; step(dt: number): this;
}
export interface LatticeOptions extends XpbdOptions {
  nx?: number; ny?: number; nz?: number; spacing?: number; origin?: Vector3Like;
  edgeCompliance?: number; volumeCompliance?: number; maxStretch?: number; engine?: EngineExports | null;
}
export class SoftBodyLattice extends XpbdSolver {
  constructor(options?: LatticeOptions); geometry: BufferGeometry; nx: number; ny: number; nz: number; spacing: number;
  static buildTetBox(nx: number, ny: number, nz: number, spacing?: number, options?: LatticeOptions): SoftBodyLattice;
  /** Invalidate the cached topology after editing edge/tet indices or rest values in place. */
  markTopologyDirty(): this;
  index(x: number, y: number, z: number): number; syncGeometry(): this; dispose(): void;
}

export interface WasmMemoryExports {
  memory: WebAssembly.Memory;
}
/** Minimal Rattle ABI for injected fixtures. Blood has a separate allocator. */
export interface EngineMemory extends WasmMemoryExports {
  rattle_alloc(bytes: number): number;
  rattle_free(ptr: number, bytes: number): void;
}
/** The included import-free engine. Pointers are byte offsets, not owned JavaScript data. */
export interface EngineExports extends EngineMemory {
  rattle_parse_obj(ptr: number, len: number): number;
  rattle_parse_stl(ptr: number, len: number): number;
  rattle_parse_ply(ptr: number, len: number): number;
  rattle_obj_positions_ptr(): number; rattle_obj_positions_len(): number;
  rattle_obj_normals_ptr(): number; rattle_obj_normals_len(): number;
  rattle_obj_uvs_ptr(): number; rattle_obj_uvs_len(): number;
  rattle_obj_indices_ptr(): number; rattle_obj_indices_len(): number;
  rattle_parse_glb(ptr: number, len: number): number;
  rattle_parse_glb_full(ptr: number, len: number): number;
  rattle_glb_prim_positions_ptr(i: number): number; rattle_glb_prim_positions_len(i: number): number;
  rattle_glb_prim_normals_ptr(i: number): number; rattle_glb_prim_normals_len(i: number): number;
  rattle_glb_prim_uvs_ptr(i: number): number; rattle_glb_prim_uvs_len(i: number): number;
  rattle_glb_prim_indices_ptr(i: number): number; rattle_glb_prim_indices_len(i: number): number;
  rattle_glb_prim_material_out(i: number, ptr: number): number;
  rattle_glb_prim_matrix_out(i: number, ptr: number): number;
  rattle_glb_prim_base_tex(i: number): number;
  rattle_glb_skin_count(): number; rattle_glb_anim_count(): number;
  rattle_glb_image_count(): number;
  rattle_glb_image_width(i: number): number; rattle_glb_image_height(i: number): number;
  rattle_glb_image_rgba_ptr(i: number): number; rattle_glb_image_rgba_len(i: number): number;
  rattle_encode_png_rgba(ptr: number, width: number, height: number): number;
  rattle_png_out_ptr(): number; rattle_png_out_len(): number;
  rattle_gen_hull_textures(size: number): number;
  rattle_tex_albedo_ptr(): number; rattle_tex_normal_ptr(): number; rattle_tex_orm_ptr(): number;
  rattle_build_geometry(kind: number, p0: number, p1: number, p2: number, p3: number): number;
  rattle_build_skinned_walker_mesh(): number;
  rattle_skin_indices_ptr(): number; rattle_skin_indices_len(): number;
  rattle_skin_weights_ptr(): number; rattle_skin_weights_len(): number;
  rattle_eval_walker_skeleton(timeSeconds: number): number;
  rattle_bone_palette_ptr(): number; rattle_bone_palette_byte_len(): number;
  rattle_gen_pmrem_ibl(baseSize: number): number;
  rattle_pmrem_mip_size(mip: number): number;
  rattle_pmrem_face_ptr(mip: number, face: number): number;
  rattle_pmrem_face_byte_len(mip: number, face: number): number;
  rattle_gen_brdf_lut(size: number): number;
  rattle_brdf_lut_ptr(): number; rattle_brdf_lut_byte_len(): number;
  rattle_eval_easing(kind: number, t: number): number;
  rattle_oklab_lerp_rgb(r0: number, g0: number, b0: number, r1: number, g1: number, b1: number, t: number, outPtr: number): number;
  /** Returns max(1, submesh count) on success, zero on failure. */
  rattle_parse_alo(ptr: number, len: number): number;
  rattle_alo_submesh_count(): number;
  rattle_alo_bone_count(): number;
  rattle_alo_mesh_count(): number;
  rattle_alo_proxy_count(): number;
  rattle_alo_submesh_bone_index(i: number): number;
  rattle_alo_sub_positions_ptr(i: number): number; rattle_alo_sub_positions_len(i: number): number;
  rattle_alo_sub_normals_ptr(i: number): number; rattle_alo_sub_normals_len(i: number): number;
  rattle_alo_sub_uvs_ptr(i: number): number; rattle_alo_sub_uvs_len(i: number): number;
  rattle_alo_sub_indices_ptr(i: number): number; rattle_alo_sub_indices_len(i: number): number;
  rattle_alo_sub_skin_indices_ptr(i: number): number; rattle_alo_sub_skin_indices_len(i: number): number;
  rattle_alo_sub_skin_weights_ptr(i: number): number; rattle_alo_sub_skin_weights_len(i: number): number;
  rattle_alo_sub_bone_map_ptr(i: number): number; rattle_alo_sub_bone_map_len(i: number): number;
  rattle_alo_sub_shader_ptr(i: number): number; rattle_alo_sub_shader_len(i: number): number;
  rattle_decode_bc(fmt: 1 | 3 | 4 | 5, ptr: number, len: number, width: number, height: number): number;
  rattle_bc_out_ptr(): number; rattle_bc_out_len(): number;
  eaw_alloc(bytes: number): number;
  eaw_free(ptr: number, bytes: number): void;
  eaw_init(count: number, seed: number, indexCountsPtr: number, firstIndicesPtr: number, baseVerticesPtr: number,
    radiiPtr: number, colorsPtr: number, meshCount: number): number;
  eaw_step_frame(timeSeconds: number, aspect: number, fovRadians: number, near: number, far: number, cameraOutPtr: number): number;
  eaw_instances_ptr(): number; eaw_instances_byte_len(): number;
  eaw_commands_ptr(): number; eaw_commands_count(): number;
  eaw_visible_triangles(): number; eaw_total_ships(): number;
  atmo_set_planet_preset(planetId: number): number;
  /** Pass a live 100-byte input range and a count of 25 f32 elements. */
  atmo_set_custom_params(ptr: number, len: number): number;
  atmo_generate_luts(transW: number, transH: number, irrW: number, irrH: number,
    rSlices: number, muH: number, muSW: number, nuSlices: number): number;
  /** LUT lengths are u16 element counts. */
  atmo_transmittance_ptr(): number; atmo_transmittance_len(): number;
  atmo_irradiance_ptr(): number; atmo_irradiance_len(): number;
  atmo_scattering_ptr(): number; atmo_scattering_len(): number;
  atmo_clear(): number;
  clouds_generate_shape_3d(size: number, seed: number): number; clouds_shape_ptr(): number;
  clouds_generate_detail_3d(size: number, seed: number): number; clouds_detail_ptr(): number;
  clouds_generate_curl_2d(size: number, seed: number): number; clouds_curl_ptr(): number;
  clouds_generate_weather_2d(size: number, seed: number, coverageBias: number, anvilBias: number): number;
  clouds_weather_ptr(): number;
  clouds_clear(): number;
  sky_generate_stars(count: number, seed: number): number; sky_stars_ptr(): number;
  terrain_build_curved_grid(gridRes: number, outerRadius: number, planetRadius: number, altitude: number): number;
  terrain_vertices_ptr(): number; terrain_vertices_len(): number;
  terrain_indices_ptr(): number; terrain_indices_len(): number;
  sky_terrain_clear(): number;
  test_atmosphere_clouds_sky(): number;
  rattle_parse_rgbe_hdr(ptr: number, len: number): number;
  rattle_rgbe_width(): number; rattle_rgbe_height(): number;
  /** Borrowed linear RGBA; length counts f32 elements, not bytes. */
  rattle_rgbe_data_ptr(): number; rattle_rgbe_data_len(): number;
  rattle_rgbe_clear(): number; test_v04_parity(): number;
  /** Sort packed f32 XYZ triples; returns the valid prefix length of the caller's u32 output. */
  rattle_sort_splats(xyzPtr: number, count: number, vx: number, vy: number, vz: number, vw: number,
    near: number, far: number, outPtr: number): number;
  test_crates_a(): number; test_crates_b(): number;
  /** Section 14: General-purpose SoA scene, SIMD frustum culling, and indirect draw packing. */
  rattle_soa_create(capacity: number): number;
  rattle_soa_destroy(sceneId: number): number;
  rattle_soa_spawn(sceneId: number, parent: number, meshId: number, materialId: number, localRadius: number): number;
  rattle_soa_despawn(sceneId: number, index: number): number;
  rattle_soa_set_parent(sceneId: number, index: number, parent: number): number;
  rattle_soa_set_transform(sceneId: number, index: number, px: number, py: number, pz: number,
    qx: number, qy: number, qz: number, qw: number, sx: number, sy: number, sz: number): number;
  rattle_soa_set_meta(sceneId: number, index: number, visible: number, meshId: number, materialId: number,
    localRadius: number, r: number, g: number, b: number, a: number): number;
  rattle_soa_apply_deltas(sceneId: number, ptr: number, count: number): number;
  rattle_soa_set_meshes(sceneId: number, ptr: number, count: number): number;
  rattle_soa_update_and_cull(sceneId: number, planesPtr: number, numMaterials: number): number;
  rattle_soa_visible_ptr(sceneId: number): number; rattle_soa_visible_len(sceneId: number): number;
  rattle_soa_world_matrices_ptr(sceneId: number): number; rattle_soa_world_matrices_len(sceneId: number): number;
  rattle_soa_instances_ptr(sceneId: number): number; rattle_soa_instances_byte_len(sceneId: number): number;
  rattle_soa_commands_ptr(sceneId: number): number; rattle_soa_commands_count(sceneId: number): number;
  rattle_soa_qbvh_build(sceneId: number): number;
  rattle_soa_qbvh_raycast(sceneId: number, ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, outTPtr: number): number;
  rattle_soa_qbvh_raycast_batch(sceneId: number, raysPtr: number, count: number, outIdsPtr: number, outTPtr: number): number;
  rattle_soa_qbvh_query_box(sceneId: number, minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number): number;
  rattle_soa_qbvh_hits_ptr(sceneId: number): number; rattle_soa_qbvh_hits_len(sceneId: number): number;
  rattle_cull_spheres(planesPtr: number, spheresPtr: number, count: number, outMaskPtr: number): number;
  rattle_mat4_mul_batch_simd(
    unitsPtr: number, unitCount: number, localsPtr: number, localCount: number,
    jobsPtr: number, jobCount: number, outPtr: number, outCount: number,
  ): number;
  /** Section 15: Batched skeletal hierarchy and compact skin palette evaluation. */
  rattle_rig_create(parentsPtr: number, localMatsPtr: number, invBindPtr: number, boneCount: number): number;
  rattle_rig_destroy(rigId: number): number;
  rattle_rig_set_locals(rigId: number, matsPtr: number, startBone: number, count: number): number;
  rattle_rig_set_trs(rigId: number, trsPtr: number, startBone: number, count: number): number;
  rattle_rig_update(rigId: number): number;
  rattle_rig_pack_palette(rigId: number, mapPtr: number, mapLen: number, outPtr: number): number;
  rattle_rig_world_ptr(rigId: number): number; rattle_rig_world_len(rigId: number): number;
  rattle_rig_palette_ptr(rigId: number): number; rattle_rig_palette_len(rigId: number): number;
  rattle_skin_eval_batch(worldPtr: number, invBindPtr: number, boneCount: number, boneMapPtr: number,
    paletteCount: number, bindPairPtr: number, outPtr: number): number;
  /** Section 16: Meshlet cluster and LOD hierarchy builder + cut selector. */
  rattle_meshlet_build(posPtr: number, posFloats: number, idxPtr: number, idxCount: number, maxVerts: number, maxTris: number): number;
  rattle_meshlet_count(): number; rattle_meshlet_lod_count(): number;
  rattle_meshlet_headers_ptr(): number; rattle_meshlet_headers_len(): number;
  rattle_meshlet_vertices_ptr(): number; rattle_meshlet_vertices_len(): number;
  rattle_meshlet_triangles_ptr(): number; rattle_meshlet_triangles_len(): number;
  rattle_meshlet_select_cut(cx: number, cy: number, cz: number, projScale: number, errorPx: number, backfaceCull: number): number;
  rattle_meshlet_cut_ptr(): number; rattle_meshlet_cut_len(): number;
  rattle_meshlet_clear(): number;
  /** Section 17: XPBD tetrahedral soft-body solver. */
  rattle_softbody_create_box(nx: number, ny: number, nz: number, spacing: number, ox: number, oy: number, oz: number,
    edgeComp: number, volComp: number, maxStretch: number): number;
  rattle_softbody_destroy(id: number): number;
  rattle_softbody_set_params(id: number, gx: number, gy: number, gz: number, floorY: number, restitution: number,
    damping: number, substeps: number, iterations: number): number;
  rattle_softbody_set_state(id: number, posPtr: number, velPtr: number, invMassPtr: number, vertCount: number): number;
  rattle_softbody_set_spheres(id: number, ptr: number, count: number): number;
  rattle_softbody_regrow(id: number): number;
  rattle_softbody_step(id: number, dt: number): number;
  rattle_softbody_volume(id: number): number;
  rattle_softbody_positions_ptr(id: number): number; rattle_softbody_positions_len(id: number): number;
  rattle_softbody_velocities_ptr(id: number): number; rattle_softbody_velocities_len(id: number): number;
  rattle_softbody_torn_edges_ptr(id: number): number; rattle_softbody_torn_edges_len(id: number): number;
  rattle_softbody_torn_tets_ptr(id: number): number; rattle_softbody_torn_tets_len(id: number): number;
  /** Section 18: NavMesh builder, A* + funnel pathfinding, and crowd steering. */
  rattle_nav_build(posPtr: number, posFloats: number, idxPtr: number, idxCount: number, maxSlopeCos: number): number;
  rattle_nav_destroy(id: number): number;
  rattle_nav_poly_count(id: number): number;
  rattle_nav_poly_verts_ptr(id: number): number; rattle_nav_poly_neighbors_ptr(id: number): number;
  rattle_nav_find_nearest(id: number, x: number, y: number, z: number): number;
  rattle_nav_find_path(id: number, sx: number, sy: number, sz: number, gx: number, gy: number, gz: number): number;
  rattle_nav_path_ptr(id: number): number; rattle_nav_path_len(id: number): number;
  rattle_nav_step_crowd(navId: number, agentsPtr: number, count: number, dt: number): number;
}
export interface SoaRaycastHit { index: number; distance: number }
export interface SoaRaycastBatchResult { hitCount: number; ids: Int32Array; distances: Float32Array | null }
export interface SoaSceneOptions { capacity?: number; engine?: EngineExports | BloodEngineExports }
export interface SoaSpawnOptions { parent?: number; meshId?: number; materialId?: number; radius?: number }
export interface SoaMetaOptions {
  visible?: boolean; meshId?: number; materialId?: number; radius?: number;
  color?: Color | readonly [number, number, number, number] | ArrayLike<number>;
}
export interface SoaMeshArchetype { indexCount: number; firstIndex?: number; baseVertex?: number }
export interface SoaDelta {
  index: number; px: number; py: number; pz: number;
  qx?: number; qy?: number; qz?: number; qw?: number; hasRot?: boolean; visible?: boolean;
}
export class RattleSoaScene {
  constructor(options?: SoaSceneOptions);
  handle: number; isDisposed: boolean;
  spawn(options?: SoaSpawnOptions): number;
  despawn(index: number): boolean;
  setParent(index: number, parent?: number): boolean;
  setTransform(index: number, px: number, py: number, pz: number, qx?: number, qy?: number, qz?: number,
    qw?: number, sx?: number, sy?: number, sz?: number): this;
  setMeta(index: number, options?: SoaMetaOptions): this;
  setMeshes(meshes: ArrayLike<SoaMeshArchetype>): this;
  applyDeltas(deltas: ArrayLike<SoaDelta> | ArrayBufferView, count?: number): number;
  readonly lastUpdatedNodes: number;
  updateDirtyTransforms(): number;
  updateAndCull(frustumOrPlanes: Frustum | ArrayLike<number>, numMaterials?: number): number;
  /** Borrowed views into WASM memory; reacquire after any allocating call. */
  visibleIndicesView(): Uint32Array;
  worldMatricesView(): Float32Array;
  instancesBytesView(): Uint8Array;
  commandsBytesView(): Uint8Array;
  bindIndirectMesh<T extends InstancedMesh>(mesh: T): T;
  buildQbvh(): number;
  raycast(origin: Vector3Like | ArrayLike<number>, direction: Vector3Like | ArrayLike<number>): SoaRaycastHit | null;
  raycastBatch(rays: ArrayLike<number>, outIds?: Int32Array, outDistances?: Float32Array | null): SoaRaycastBatchResult;
  queryBox(box: Box3): Uint32Array;
  queryBox(min: Vector3Like | ArrayLike<number>, max: Vector3Like | ArrayLike<number>): Uint32Array;
  qbvhHitsView(): Uint32Array;
  dispose(): void;
}
export interface SphereCullResult { visibleCount: number; mask: Uint8Array }
export class RattleSphereCuller {
  constructor(engine?: EngineExports | null);
  isDisposed: boolean;
  setSpheres(spheres: ArrayLike<number>, count?: number): this;
  updateSphere(index: number, x: number, y: number, z: number, r: number): this;
  cullResident(frustumOrPlanes: Frustum | ArrayLike<number>, count?: number, outMask?: Uint8Array): SphereCullResult;
  cull(frustumOrPlanes: Frustum | ArrayLike<number>, spheres: ArrayLike<number>, outMask?: Uint8Array): SphereCullResult;
  dispose(): void;
}
export function cullSpheresBatch(frustumOrPlanes: Frustum | ArrayLike<number>, spheres: ArrayLike<number>,
  outMask?: Uint8Array, engine?: EngineExports | null): SphereCullResult;
export class RattleMatrixBatch {
  constructor(engine?: EngineExports | null);
  unitCount: number;
  localCount: number;
  jobCount: number;
  isDisposed: boolean;
  slot(): number;
  setLocal(slot: number, elements: ArrayLike<number>): void;
  begin(): void;
  addUnit(elements: ArrayLike<number>): number;
  add(unitIdx: number, localSlot: number, outIdx: number): void;
  run(outCount?: number): Float32Array;
  dispose(): void;
}
export interface RattleRigOptions {
  localMatrices?: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>;
  inverseBindMatrices?: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>;
  engine?: EngineExports;
}
export class RattleRig {
  constructor(parents: ArrayLike<number>, options?: RattleRigOptions);
  handle: number; readonly boneCount: number; isDisposed: boolean;
  setLocals(matrices: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>, startBone?: number, count?: number): this;
  /** Ten floats per bone: px, py, pz, qx, qy, qz, qw, sx, sy, sz. */
  setTRS(trs: ArrayLike<number>, startBone?: number, count?: number): this;
  update(): number;
  worldMatricesView(): Float32Array;
  paletteView(): Float32Array;
  packPalette(boneMap: ArrayLike<number>, out?: Float32Array): Float32Array;
  writeAtlasRow(atlas: InstancedSkinAtlas, instanceIndex: number, boneMap?: ArrayLike<number>): this;
  dispose(): void;
}
export interface EvalSkinBatchOptions {
  boneMap?: ArrayLike<number> | null;
  bindMatrix?: Matrix4 | ArrayLike<number> | null;
  bindMatrixInverse?: Matrix4 | ArrayLike<number> | null;
  out?: Float32Array | null;
  engine?: EngineExports | null;
}
export interface RattleSkinEvalOptions {
  boneMap?: ArrayLike<number> | null;
  bindMatrix?: Matrix4 | ArrayLike<number> | null;
  bindMatrixInverse?: Matrix4 | ArrayLike<number> | null;
  out?: Float32Array | null;
  staticInverseBind?: boolean;
}
export class RattleSkinEvaluator {
  constructor(engine?: EngineExports | null);
  isDisposed: boolean;
  invalidateCache(): void;
  eval(
    worldMatrices: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>,
    inverseBindMatrices: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>,
    options?: RattleSkinEvalOptions,
  ): Float32Array;
  dispose(): void;
}
export function evalSkinBatch(
  worldMatrices: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>,
  inverseBindMatrices: ArrayLike<number> | ArrayLike<Matrix4 | Object3D>,
  options?: EvalSkinBatchOptions,
): Float32Array;
export class RattleFramePrep {
  constructor(engine?: BloodEngineExports | null);
  isDisposed: boolean;
  packInstancesTRS(
    trs: Float32Array, count: number, camLod: Float32Array, planes: Float32Array | null,
    outMats: Float32Array, outIndices: Uint32Array, outLods: Uint8Array,
  ): number;
  radixSortU32(keys: Uint32Array, count: number, outOrder: Uint32Array): number;
  packMat4Masked(srcMats: Float32Array, mask: Uint8Array, count: number, dstMats: Float32Array, dstIndices: Uint32Array): number;
  dispose(): void;
}
export class RattleSpatialQuery {
  constructor(engine?: BloodEngineExports | null);
  isDisposed: boolean;
  raycastBatch(boxesSoa: Float32Array, boxCount: number, rays: Float32Array, rayCount: number, outIds: Int32Array, outTs: Float32Array): number;
  queryBox(boxesSoa: Float32Array, boxCount: number, minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number, outHits: Uint32Array): number;
  dispose(): void;
}
/** Each Blood slice is passed as a byte pointer and an element count. */
export interface BloodEngineExports extends WasmMemoryExports {
  blood_alloc(bytes: number, align: number): number;
  blood_free(ptr: number, bytes: number): void;
  __wasm_call_ctors(): void;
  __blood_last_trap_ptr(): number;
  blood_cull_spheres(planesPtr: number, planesLen: number, spheresPtr: number, spheresLen: number, outPtr: number, outLen: number): number;
  blood_cull_spheres_soa(planesPtr: number, planesLen: number, xsPtr: number, xsLen: number, ysPtr: number, ysLen: number, zsPtr: number, zsLen: number, rsPtr: number, rsLen: number, outPtr: number, outLen: number): number;
  blood_cull_spheres_f64(planesPtr: number, planesLen: number, spheresSoaPtr: number, spheresSoaLen: number, count: number, outBitsPtr: number, outBitsLen: number): number;
  blood_pack_instances_trs(planesPtr: number, planesLen: number, camPtr: number, camLen: number, trsPtr: number, trsLen: number, count: number, outMatsPtr: number, outMatsLen: number, outIdxPtr: number, outIdxLen: number, outLodPtr: number, outLodLen: number): number;
  blood_radix_sort_u32(keysPtr: number, keysLen: number, count: number, outOrderPtr: number, outOrderLen: number, scratchPtr: number, scratchLen: number): number;
  blood_pack_mat4_masked(srcPtr: number, srcLen: number, maskPtr: number, maskLen: number, count: number, dstPtr: number, dstLen: number, outIdxPtr: number, outIdxLen: number): number;
  blood_skin_eval_contig(worldPtr: number, worldLen: number, invPtr: number, invLen: number, count: number, outPtr: number, outLen: number): number;
  blood_skin_eval_batch(worldPtr: number, worldLen: number, invPtr: number, invLen: number, boneCount: number, mapPtr: number, mapLen: number, paletteCount: number, bindPtr: number, bindLen: number, outPtr: number, outLen: number): number;
  blood_decode_bc(fmt: number, blocksPtr: number, blocksLen: number, width: number, height: number, outPtr: number, outLen: number): number;
  blood_mat4_mul_batch(unitsPtr: number, unitsLen: number, localsPtr: number, localsLen: number, jobsPtr: number, jobsLen: number, outPtr: number, outLen: number): number;
  blood_mat4_mul_contig(aPtr: number, aLen: number, bPtr: number, bLen: number, count: number, outPtr: number, outLen: number): number;
  blood_alo_inspect(bytesPtr: number, bytesLen: number, statsPtr: number, statsLen: number): number;
  blood_alo_deinterleave(rawPtr: number, rawLen: number, nVerts: number, stride: number, flags: number, posPtr: number, posLen: number, nrmPtr: number, nrmLen: number, uvPtr: number, uvLen: number, tanPtr: number, tanLen: number, binPtr: number, binLen: number, colPtr: number, colLen: number, skinIdxPtr: number, skinIdxLen: number, skinWPtr: number, skinWLen: number): number;
  blood_supplied_worlds(planetCount: number, homeIdx: number, depotIdx: number, depotActive: number, availPtr: number, availLen: number, offsetsPtr: number, offsetsLen: number, targetsPtr: number, targetsLen: number, queuePtr: number, queueLen: number, outPtr: number, outLen: number): number;
  blood_orbit_step(curPlanet: number, curRecon: number, action: number, targetPlanet: number, flags: number, outStatePtr: number, outStateLen: number): number;
  blood_pose_live(parentsPtr: number, parentsLen: number, restInvPtr: number, restInvLen: number, orderPtr: number, orderLen: number,
    trsPtr: number, trsLen: number, boneCount: number, outWorldPtr: number, outWorldLen: number, outSkinPtr: number, outSkinLen: number): number;
  blood_pose_blend(srcAPtr: number, srcALen: number, srcBPtr: number, srcBLen: number, k: number, idxPtr: number, idxLen: number,
    n: number, flagsPtr: number, flagsLen: number, xsPtr: number, xsLen: number, outPtr: number, outLen: number): number;
  blood_pose_gather(srcPtr: number, srcLen: number, idxPtr: number, idxLen: number, n: number, outPtr: number, outLen: number): number;
  blood_pose_frame(parentsPtr: number, parentsLen: number, restPtr: number, restLen: number, restInvPtr: number, restInvLen: number,
    orderPtr: number, orderLen: number, recI32Ptr: number, recI32Len: number, recF32Ptr: number, recF32Len: number,
    transU16Ptr: number, transU16Len: number, rotI16Ptr: number, rotI16Len: number, boneCount: number, frame: number,
    outWorldPtr: number, outWorldLen: number, outSkinPtr: number, outSkinLen: number): number;
  blood_grid_los(passPtr: number, passLen: number, n: number, cx0: number, cy0: number, cx1: number, cy1: number): number;
  blood_jps_find_path(passPtr: number, passLen: number, n: number, sx: number, sy: number, gx: number, gy: number, maxExp: number,
    gScorePtr: number, gScoreLen: number, parentPtr: number, parentLen: number, closedPtr: number, closedLen: number,
    heapIdPtr: number, heapIdLen: number, heapFPtr: number, heapFLen: number, outXYPtr: number, outXYLen: number, outStatsPtr: number, outStatsLen: number): number;
  blood_lazy_theta_find_path(passPtr: number, passLen: number, n: number, sx: number, sy: number, gx: number, gy: number, maxExp: number,
    gScorePtr: number, gScoreLen: number, parentPtr: number, parentLen: number, closedPtr: number, closedLen: number,
    heapIdPtr: number, heapIdLen: number, heapFPtr: number, heapFLen: number, outXYPtr: number, outXYLen: number, outStatsPtr: number, outStatsLen: number): number;
  blood_f32_to_f16(srcBitsPtr: number, srcBitsLen: number, dstPtr: number, dstLen: number): number;
  blood_f32_to_f16_cell(srcPtr: number, srcLen: number, dstPtr: number, dstLen: number): number;
  blood_particle_step_soa(pxPtr: number, pxLen: number, pyPtr: number, pyLen: number, pzPtr: number, pzLen: number,
    vxPtr: number, vxLen: number, vyPtr: number, vyLen: number, vzPtr: number, vzLen: number,
    agePtr: number, ageLen: number, lifePtr: number, lifeLen: number, count: number, dt: number, dragMul: number,
    gx: number, gy: number, gz: number, outAlivePtr: number, outAliveLen: number): number;
  blood_sky_generate_stars(count: number, seed: number, outPtr: number, outLen: number): number;
  blood_terrain_build_curved_grid(gridRes: number, outerRadius: number, planetRadius: number, altitude: number, vertsPtr: number, vertsLen: number, idxPtr: number, idxLen: number): number;
  blood_clouds_generate_shape_3d(size: number, seed: number, outPtr: number, outLen: number): number;
  blood_clouds_generate_detail_3d(size: number, seed: number, outPtr: number, outLen: number): number;
  blood_clouds_generate_curl_2d(size: number, seed: number, outPtr: number, outLen: number): number;
  blood_clouds_generate_weather_2d(size: number, seed: number, coverageBias: number, anvilBias: number, outPtr: number, outLen: number): number;
  blood_sort_splats(xyzPtr: number, xyzLen: number, count: number, vx: number, vy: number, vz: number, vw: number, near: number, far: number,
    keysPtr: number, keysLen: number, tempPtr: number, tempLen: number, outOrderPtr: number, outOrderLen: number): number;
  /** Returns the node count. Nodes have 28 words each; keys/order/temp each require boxCount words. */
  blood_qbvh_build(boxesPtr: number, boxesLen: number, boxCount: number, nodesPtr: number, nodesLen: number, keysPtr: number, keysLen: number, orderPtr: number, orderLen: number, tempPtr: number, tempLen: number): number;
  blood_qbvh_raycast_batch(nodesPtr: number, nodesLen: number, nodeCount: number, raysPtr: number, raysLen: number, rayCount: number, outIdsPtr: number, outIdsLen: number, outTsPtr: number, outTsLen: number): number;
  blood_qbvh_query_box(nodesPtr: number, nodesLen: number, nodeCount: number, minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number, outPtr: number, outLen: number): number;
  blood_aabb_raycast_batch(boxesPtr: number, boxesLen: number, boxCount: number, raysPtr: number, raysLen: number, rayCount: number, outIdsPtr: number, outIdsLen: number, outTsPtr: number, outTsLen: number): number;
  blood_aabb_query_box(boxesPtr: number, boxesLen: number, boxCount: number, minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number, outPtr: number, outLen: number): number;
  blood_state_hash(worldTime: number, rngStatePtr: number, rngStateLen: number, playerCreditsPtr: number, playerCreditsLen: number,
    playerIdsPtr: number, playerIdsLen: number, projCount: number, unitIdsPtr: number, unitIdsLen: number,
    unitF64x5Ptr: number, unitF64x5Len: number, unitCount: number, outUnitHashesPtr: number, outUnitHashesLen: number): number;
  blood_lockstep_step(op: number, arg1: number, arg2: number, statePtr: number, stateLen: number): number;
  blood_conquest_hyperlane_route(planetCount: number, src: number, dst: number, allowedPtr: number, allowedLen: number,
    adjOffsetsPtr: number, adjOffsetsLen: number, adjTargetsPtr: number, adjTargetsLen: number, queuePtr: number, queueLen: number,
    parentPtr: number, parentLen: number, outPathPtr: number, outPathLen: number): number;
  blood_conquest_production_step(op: number, arg1: number, arg2: number, arg3: number, statePtr: number, stateLen: number): number;
  blood_conquest_autoresolve(attPower: number, defPower: number, stationBonus: number, seed: number, outResPtr: number, outResLen: number): number;
  blood_ala_inspect(bytesPtr: number, bytesLen: number, statsPtr: number, statsLen: number): number;
  blood_ted_inspect(bytesPtr: number, bytesLen: number, statsPtr: number, statsLen: number): number;
  blood_meg_inspect(bytesPtr: number, bytesLen: number, statsPtr: number, statsLen: number): number;
  blood_ala_pose_frame(p0Ptr: number, p0Len: number, p1Ptr: number, p1Len: number, r0Ptr: number, r0Len: number, r1Ptr: number, r1Len: number, count: number, k: number, outPtr: number, outLen: number): number;
  blood_sync_skins_batch(worldsPtr: number, worldsLen: number, restPtr: number, restLen: number, flagsPtr: number, flagsLen: number, relPtr: number, relLen: number, pinX: number, pinY: number, pinZ: number, count: number, outPtr: number, outLen: number): number;
  blood_batch_modelview_and_motion(camPtr: number, camLen: number, worldsPtr: number, worldsLen: number, prevPtr: number, prevLen: number, count: number, outMvPtr: number, outMvLen: number, outMovedPtr: number, outMovedLen: number): number;
  blood_edt_2d(blockedPtr: number, blockedLen: number, n: number, cell: number, wgPtr: number, wgLen: number, wfPtr: number, wfLen: number, wdPtr: number, wdLen: number, wvPtr: number, wvLen: number, wzPtr: number, wzLen: number, outPtr: number, outLen: number): number;
  blood_pibt_step(passPtr: number, passLen: number, gridN: number, agentsPtr: number, agentsLen: number, count: number, clearGrid: number, occNowPtr: number, occNowLen: number, occNextPtr: number, occNextLen: number, outPtr: number, outLen: number): number;
  blood_stamp_land_fog(seenPtr: number, seenLen: number, lightPtr: number, lightLen: number, size: number, cell: number, eyesPtr: number, eyesLen: number, horPtr: number, horLen: number, eyeCount: number, dt: number, regrow: number, featherCells: number): number;
  blood_pack_fog_u8(seenPtr: number, seenLen: number, lightPtr: number, lightLen: number, count: number, outPtr: number, outLen: number): number;
  blood_terrain_height_batch(hPtr: number, hLen: number, w: number, h: number, stride: number, cell: number, tris: number, xyPtr: number, xyLen: number, count: number, outPtr: number, outLen: number): number;
  blood_terrain_strike_batch(hPtr: number, hLen: number, w: number, h: number, stride: number, cell: number, segsPtr: number, segsLen: number, count: number, outPtr: number, outLen: number): number;
  blood_bpack_validate(bytesPtr: number, bytesLen: number, outHeaderPtr: number, outHeaderLen: number): number;
  blood_bpack_lookup_path(bytesPtr: number, bytesLen: number, pathPtr: number, pathLen: number, outEntryPtr: number, outEntryLen: number): number;
  blood_bpack_batch_exists(bytesPtr: number, bytesLen: number, pathsPtr: number, pathsLen: number, offsetsPtr: number, offsetsLen: number,
    lensPtr: number, lensLen: number, count: number, outStatusPtr: number, outStatusLen: number): number;
  blood_alo_strip_positions(aloPtr: number, aloLen: number, outPtr: number, outLen: number): number;
  blood_atmo_generate_luts(planetId: number, paramsPtr: number, paramsLen: number, dimsPtr: number, dimsLen: number, outTransPtr: number, outTransLen: number, outIrrPtr: number, outIrrLen: number, outScatPtr: number, outScatLen: number): number;
  blood_ai_bake_threat_grid(unitsPtr: number, unitsLen: number, count: number, cols: number, rows: number, l1Ptr: number, l1Len: number, l2Ptr: number, l2Len: number, l3Ptr: number, l3Len: number, ltotPtr: number, ltotLen: number): number;
  blood_ai_score_targets(targetsPtr: number, targetsLen: number, count: number, weightsPtr: number, weightsLen: number, outScoresPtr: number, outScoresLen: number): number;
  blood_social_force_batch(agentsPtr: number, agentsLen: number, count: number, hazardsPtr: number, hazardsLen: number, hazardCount: number, paramsPtr: number, paramsLen: number, outPtr: number, outLen: number): number;
  blood_bolt_build_strand(endpointsPtr: number, endpointsLen: number, dispPtr: number, dispLen: number, seed: number, outPtr: number, outLen: number): number;
  blood_particle_step_emitter_soa(posLifePtr: number, posLifeLen: number, velRotPtr: number, velRotLen: number, auxPtr: number, auxLen: number, paramsPtr: number, paramsLen: number, rotTrackPtr: number, rotTrackLen: number, count: number, cap: number): number;
  blood_space_path_search(pPtr: number, pLen: number, stillF64Ptr: number, stillF64Len: number, stillI32Ptr: number, stillI32Len: number, trackF32Ptr: number, trackF32Len: number, trackF64Ptr: number, trackF64Len: number, trackI32Ptr: number, trackI32Len: number, nodesF64Ptr: number, nodesF64Len: number, nodesI32Ptr: number, nodesI32Len: number, hashI32Ptr: number, hashI32Len: number, hashF64Ptr: number, hashF64Len: number): number;
  blood_orca_batch(agentsPtr: number, agentsLen: number, count: number, paramsPtr: number, paramsLen: number, outVelPtr: number, outVelLen: number): number;
  blood_land_crowd_step(agentsPtr: number, agentsLen: number, count: number, hazardsPtr: number, hazardsLen: number, hazardCount: number, paramsPtr: number, paramsLen: number, outPtr: number, outLen: number): number;
  blood_finish_atlas_filter(pxPtr: number, pxLen: number, size: number, outPtr: number, outLen: number): number;
  blood_surface_relief_sun(hPtr: number, hLen: number, stride: number, width: number, height: number, sunDirPtr: number, sunDirLen: number, outPtr: number, outLen: number): number;
  blood_surface_relief_raster(hPtr: number, hLen: number, cellPtr: number, cellLen: number, shadePtr: number, shadeLen: number, sunPtr: number, sunLen: number, tilesPtr: number, tilesLen: number, offPtr: number, offLen: number, metaPtr: number, metaLen: number, untexPtr: number, untexLen: number, paramsPtr: number, paramsLen: number, outPtr: number, outLen: number): number;
  blood_eval_easing(kind: number, t: number): number;
  blood_oklab_lerp_rgb(ar: number, ag: number, ab: number, br: number, bg: number, bb: number, t: number, outPtr: number, outLen: number): number;
  blood_gen_brdf_lut(size: number, outPtr: number, outLen: number): number;
  blood_gen_pmrem_face(size: number, face: number, roughness: number, isMip0: number, outPtr: number, outLen: number): number;
  blood_parse_rgbe_hdr(bytesPtr: number, bytesLen: number, pStart: number, rows: number, span: number, revMajor: number, revMinor: number, majorX: number, width: number, height: number, rowPtr: number, rowLen: number, outPtr: number, outLen: number): number;
  blood_trs_to_mat4_batch(trsPtr: number, trsLen: number, count: number, outPtr: number, outLen: number): number;
  blood_rig_update(parentsPtr: number, parentsLen: number, localsPtr: number, localsLen: number, invPtr: number, invLen: number, boneCount: number, outWorldPtr: number, outWorldLen: number, outSkinPtr: number, outSkinLen: number): number;
  blood_rig_pack_palette(skinPtr: number, skinLen: number, boneCount: number, mapPtr: number, mapLen: number, count: number, outPtr: number, outLen: number): number;
  /** Reuses an unchanged full update's world matrices and seven-column boxes buffer (bounds plus world radii). */
  blood_soa_cull_cached(alivePtr: number, aliveLen: number, visPtr: number, visLen: number, meshIdsPtr: number, meshIdsLen: number, colorsPtr: number, colorsLen: number, count: number, planesPtr: number, planesLen: number, meshesPtr: number, meshesLen: number, meshCount: number, worldPtr: number, worldLen: number, boxesPtr: number, boxesLen: number, outVisPtr: number, outVisLen: number, outInstPtr: number, outInstLen: number, outCmdsPtr: number, outCmdsLen: number, outCountsPtr: number, outCountsLen: number): number;
  blood_soa_update_and_cull(parentsPtr: number, parentsLen: number, alivePtr: number, aliveLen: number, visPtr: number, visLen: number, trsPtr: number, trsLen: number, radiiPtr: number, radiiLen: number, meshIdsPtr: number, meshIdsLen: number, matIdsPtr: number, matIdsLen: number, colorsPtr: number, colorsLen: number, count: number, planesPtr: number, planesLen: number, meshesPtr: number, meshesLen: number, meshCount: number, worldPtr: number, worldLen: number, boxesPtr: number, boxesLen: number, outVisPtr: number, outVisLen: number, outInstPtr: number, outInstLen: number, outCmdsPtr: number, outCmdsLen: number, outCountsPtr: number, outCountsLen: number): number;
  blood_softbody_step_xpbd(posPtr: number, posLen: number, prevPtr: number, prevLen: number, velPtr: number, velLen: number, invPtr: number, invLen: number, vertCount: number, edgeIdsPtr: number, edgeIdsLen: number, edgeRestPtr: number, edgeRestLen: number, edgeLamPtr: number, edgeLamLen: number, edgeTornPtr: number, edgeTornLen: number, edgeCount: number, tetIdsPtr: number, tetIdsLen: number, tetEdgesPtr: number, tetEdgesLen: number, tetRestPtr: number, tetRestLen: number, tetLamPtr: number, tetLamLen: number, tetTornPtr: number, tetTornLen: number, tetCount: number, sphPtr: number, sphLen: number, sphCount: number, paramsPtr: number, paramsLen: number): number;
  blood_nav_find_nearest(vertsPtr: number, vertsLen: number, pvPtr: number, pvLen: number, pnPtr: number, pnLen: number, polyCount: number, px: number, py: number, pz: number, outPtPtr: number, outPtLen: number): number;
  blood_nav_step_crowd(vertsPtr: number, vertsLen: number, pvPtr: number, pvLen: number, pnPtr: number, pnLen: number, polyCount: number, agentsPtr: number, agentsLen: number, agentCount: number, dt: number): number;
  blood_solve_two_bone_ik_3d(rx: number, ry: number, rz: number, lenUpper: number, lenLower: number, tx: number, ty: number, tz: number, px: number, py: number, pz: number, outPtr: number, outLen: number): number;
  blood_solve_fabrik_3d(jointsPtr: number, jointsLen: number, lengthsPtr: number, lengthsLen: number, jointCount: number, tx: number, ty: number, tz: number, px: number, py: number, pz: number, tolerance: number, maxIters: number, outStatsPtr: number, outStatsLen: number): number;
  blood_solve_aim_ik_3d(ox: number, oy: number, oz: number, fx: number, fy: number, fz: number, tx: number, ty: number, tz: number, ux: number, uy: number, uz: number, maxAngleRad: number, outQuatPtr: number, outQuatLen: number): number;
  blood_blend_skeleton_poses(aTPtr: number, aTLen: number, aRPtr: number, aRLen: number, aSPtr: number, aSLen: number, bTPtr: number, bTLen: number, bRPtr: number, bRLen: number, bSPtr: number, bSLen: number, boneWeightsPtr: number, boneWeightsLen: number, boneCount: number, globalWeight: number, outTPtr: number, outTLen: number, outRPtr: number, outRLen: number, outSPtr: number, outSLen: number): number;
  blood_blend_morph_targets(basePosPtr: number, basePosLen: number, baseNrmPtr: number, baseNrmLen: number, posDeltasPtr: number, posDeltasLen: number, nrmDeltasPtr: number, nrmDeltasLen: number, vertCount: number, targetCount: number, weightsPtr: number, weightsLen: number, outPosPtr: number, outPosLen: number, outNrmPtr: number, outNrmLen: number): number;
  blood_skin_mesh_cofactor(basePosPtr: number, basePosLen: number, baseNrmPtr: number, baseNrmLen: number, jointsPtr: number, jointsLen: number, weightsPtr: number, weightsLen: number, skinMatsPtr: number, skinMatsLen: number, vertCount: number, boneCount: number, outPosPtr: number, outPosLen: number, outNrmPtr: number, outNrmLen: number): number;
  blood_decal_build_terrain_mesh(decalsPtr: number, decalsLen: number, count: number, heightsPtr: number, heightsLen: number, cols: number, rows: number, originX: number, originZ: number, cellSize: number, yBias: number, maxSlopeCos: number, outVertsPtr: number, outVertsLen: number, outIdxPtr: number, outIdxLen: number, outCountsPtr: number, outCountsLen: number): number;
  blood_ribbon3d_build_mesh(pointsPtr: number, pointsLen: number, head: number, count: number, lifetime: number, endWidthScale: number, uvScroll: number, fadeAlpha: number, camX: number, camY: number, camZ: number, outVertsPtr: number, outVertsLen: number, outIdxPtr: number, outIdxLen: number, outCountsPtr: number, outCountsLen: number): number;
  blood_transform_graph_update_dirty(parentsPtr: number, parentsLen: number, firstChildPtr: number, firstChildLen: number, nextSiblingPtr: number, nextSiblingLen: number, alivePtr: number, aliveLen: number, trsPtr: number, trsLen: number, radiiPtr: number, radiiLen: number, count: number, dirtyIdxPtr: number, dirtyIdxLen: number, dirtyCount: number, dirtyFlagsPtr: number, dirtyFlagsLen: number, stackPtr: number, stackLen: number, visitedPtr: number, visitedLen: number, worldPtr: number, worldLen: number, boxesPtr: number, boxesLen: number): number;
  blood_soa_update_dirty_and_cull(parentsPtr: number, parentsLen: number, firstChildPtr: number, firstChildLen: number, nextSiblingPtr: number, nextSiblingLen: number, alivePtr: number, aliveLen: number, visPtr: number, visLen: number, trsPtr: number, trsLen: number, radiiPtr: number, radiiLen: number, meshIdsPtr: number, meshIdsLen: number, matIdsPtr: number, matIdsLen: number, colorsPtr: number, colorsLen: number, count: number, dirtyIdxPtr: number, dirtyIdxLen: number, dirtyCount: number, dirtyFlagsPtr: number, dirtyFlagsLen: number, stackPtr: number, stackLen: number, planesPtr: number, planesLen: number, meshesPtr: number, meshesLen: number, meshCount: number, worldPtr: number, worldLen: number, boxesPtr: number, boxesLen: number, outVisPtr: number, outVisLen: number, outInstPtr: number, outInstLen: number, outCmdsPtr: number, outCmdsLen: number, outCountsPtr: number, outCountsLen: number): number;
  blood_replay_fnv1a64(bytesPtr: number, bytesLen: number, outHashPtr: number, outHashLen: number): number;
  blood_replay_encode(seedLo: number, seedHi: number, frameCount: number, framesPtr: number, framesLen: number, outBytesPtr: number, outBytesLen: number): number;
  blood_replay_decode(bytesPtr: number, bytesLen: number, outMetaPtr: number, outMetaLen: number, outFramesPtr: number, outFramesLen: number): number;
  blood_image_diff_rgba8(aPtr: number, aLen: number, bPtr: number, bLen: number, width: number, height: number, channelTolerance: number, outMetricsPtr: number, outMetricsLen: number, outDiffPtr: number, outDiffLen: number): number;
}
type BloodSource = RequestInfo | URL | WebAssembly.Module | BloodEngineExports | WebAssembly.Exports;
export interface EngineOptions {
  required?: boolean;
  blood?: boolean | BloodSource | null;
  bloodOnly?: boolean;
  mode?: 'blood' | 'auto' | 'compat';
}
type BloodMode = EngineOptions & ({ mode: 'blood' } | { bloodOnly: true });
type RattleMode = EngineOptions & { mode?: 'auto' | 'compat'; bloodOnly?: false };
type EngineSource = RequestInfo | URL | WebAssembly.Exports | EngineMemory | BloodEngineExports;
/** null detaches the Blood WASM accelerator. Omit the URL to load the bundled SIMD128 module. */
export function initBloodEngine(url: null, options?: { required?: boolean }): Promise<null>;
export function initBloodEngine<T extends BloodEngineExports>(exports: T, options: { required: true }): Promise<T>;
export function initBloodEngine<T extends BloodEngineExports>(exports: T, options?: { required?: boolean }): Promise<T | null>;
export function initBloodEngine(source: BloodSource | undefined, options: { required: true }): Promise<BloodEngineExports>;
export function initBloodEngine(source?: BloodSource | null, options?: { required?: boolean }): Promise<BloodEngineExports | null>;
/** null detaches the engine. Omit the URL to resolve the bundled binary relative to this module. */
export function initRattleEngine(url: null, options?: EngineOptions): Promise<null>;
export function initRattleEngine(source: EngineSource | undefined, options: BloodMode & { required: true }): Promise<BloodEngineExports>;
export function initRattleEngine(source: EngineSource | undefined, options: BloodMode): Promise<BloodEngineExports | null>;
export function initRattleEngine<T extends EngineMemory>(exports: T, options: RattleMode & { required: true }): Promise<T>;
export function initRattleEngine<T extends EngineMemory>(exports: T, options?: RattleMode): Promise<T | null>;
export function initRattleEngine(url: RequestInfo | URL | WebAssembly.Exports | undefined, options: RattleMode & { required: true }): Promise<EngineExports>;
export function initRattleEngine(url?: RequestInfo | URL | WebAssembly.Exports | null, options?: RattleMode): Promise<EngineExports | null>;
export function initRattleEngine(source?: EngineSource | null, options?: EngineOptions): Promise<EngineExports | BloodEngineExports | null>;
