export const REPLAY_MAGIC: 'FRPL';
export const REPLAY_VERSION: 1;
export const REPLAY_HEADER_BYTES: 20;
export const REPLAY_FRAME_BYTES: 44;
export const REPLAY_FRAME_WORDS: 11;
export const MAX_REPLAY_FRAMES: 432000;

export const REPLAY_FLAG_CLOSE: 1;
export const REPLAY_FLAG_GP_CONNECTED: 2;
export const REPLAY_FLAG_GP_POST_DZ: 4;

export const ReplayErrorCode: Readonly<{
  INVALID_HEADER: -1;
  UNSUPPORTED_VERSION: -2;
  TRUNCATED: -3;
  FRAME_LIMIT_EXCEEDED: -4;
  INVALID_FRAME: -5;
  OUTPUT_TOO_SMALL: -6;
}>;

export type ReplayErrorCodeValue = (typeof ReplayErrorCode)[keyof typeof ReplayErrorCode];

export type ReplayBytesInput = Uint8Array | ArrayBufferView | ArrayBuffer;

export interface ReplayFrameInit {
  dt?: number;
  mouseX?: number;
  mouseY?: number;
  wheel?: number;
  mouseButtons?: number;
  flags?: number;
  gpButtons?: number;
  gpAxisX?: number;
  gpAxisY?: number;
  keyBits?: ArrayLike<number>;
}

export interface ReplayCodecOptions {
  preferWasm?: boolean;
}

export interface ReplayEncodeOptions extends ReplayCodecOptions {
  out?: Uint8Array | null;
}

export interface ReplaySource {
  seed?: bigint | number;
  frames?: Iterable<ReplayFrame | ReplayFrameInit>;
}

export type ReplayDecodeResult =
  | { ok: true; replay: InputReplay; errorCode: 0 }
  | { ok: false; replay: null; errorCode: ReplayErrorCodeValue | number; error: string };

export interface ImageDiffOptions {
  channelTolerance?: number;
  maxMismatchRatio?: number;
  minPsnrDb?: number;
  maxAllowedDelta?: number;
  writeDiff?: boolean;
  diffOut?: Uint8Array | null;
  preferWasm?: boolean;
}

export interface ImageDiffResult {
  width: number;
  height: number;
  totalPixels: number;
  mismatchPixels: number;
  maxChannelDelta: number;
  mse: number;
  psnrDb: number;
  mismatchRatio: number;
  passed: boolean;
  diffRgba: Uint8Array | null;
}

export class ReplayDecodeError extends Error {
  readonly code: ReplayErrorCodeValue | number;
  constructor(code: ReplayErrorCodeValue | number, message?: string);
}

export class ReplayFrame {
  dt: number;
  mouseX: number;
  mouseY: number;
  wheel: number;
  mouseButtons: number;
  flags: number;
  gpButtons: number;
  gpAxisX: number;
  gpAxisY: number;
  keyBits: Uint32Array;

  constructor(init?: ReplayFrameInit | null);
  static zero(dt?: number): ReplayFrame;
  static unpackWords(src: Uint32Array | ArrayLike<number>, wordOffset?: number): ReplayFrame;

  setKey(keyIndex: number, down?: boolean): this;
  isKeyDown(keyIndex: number): boolean;
  setMouseButton(button: number, down?: boolean): this;
  isMouseButtonDown(button: number): boolean;
  setGamepadButton(button: number, down?: boolean): this;
  isGamepadButtonDown(button: number): boolean;
  clone(): ReplayFrame;
  packWords(dst: Uint32Array, wordOffset?: number): Uint32Array;
}

export class InputReplay implements Iterable<ReplayFrame> {
  version: number;
  seed: bigint;
  frames: ReplayFrame[];
  cursor: number;

  constructor(init?: { version?: number; seed?: bigint | number; frames?: ReadonlyArray<ReplayFrame | ReplayFrameInit> });
  readonly length: number;
  readonly remaining: number;

  isFinished(): boolean;
  reset(): this;
  seek(index: number): this;
  peek(): ReplayFrame | null;
  nextFrame(): ReplayFrame | null;
  toBytes(options?: ReplayEncodeOptions): Uint8Array;
  checksum64(options?: ReplayCodecOptions): bigint;
  static fromBytes(bytes: ReplayBytesInput, options?: ReplayCodecOptions): InputReplay;
  [Symbol.iterator](): IterableIterator<ReplayFrame>;
}

export class InputRecorder {
  seed: bigint;
  frames: ReplayFrame[];
  droppedFrames: number;

  constructor(seed?: bigint | number);
  recordFrame(frame: ReplayFrame | ReplayFrameInit): boolean;
  finish(): InputReplay;
  toBytes(options?: ReplayEncodeOptions): Uint8Array;
}

export function replayChecksum64(input: ReplayBytesInput, options?: ReplayCodecOptions): bigint;
export function encodeReplay(replay: ReplaySource, options?: ReplayEncodeOptions): Uint8Array;
export function decodeReplay(input: ReplayBytesInput, options?: ReplayCodecOptions): InputReplay;
export function tryDecodeReplay(input: ReplayBytesInput, options?: ReplayCodecOptions): ReplayDecodeResult;
export function imageDiff(
  a: ReplayBytesInput,
  b: ReplayBytesInput,
  width: number,
  height: number,
  options?: ImageDiffOptions
): ImageDiffResult;
