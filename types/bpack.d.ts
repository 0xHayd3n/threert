export type BpackInputEntries =
  | Map<string, Uint8Array | ArrayBufferView | string | null>
  | Array<[string, Uint8Array | ArrayBufferView | string | null]>
  | Record<string, Uint8Array | ArrayBufferView | string | null>;

export interface BpackEncodeResult {
  bytes: Uint8Array;
  entryCount: number;
  embeddedCount: number;
  fingerprintHex: string;
}

export interface BpackHeader {
  version: number;
  flags: number;
  entryCount: number;
  hashOff: number;
  metaOff: number;
  namesOff: number;
  namesLen: number;
  tedCount: number;
  tedOff: number;
  payloadOff: number;
  payloadLen: number;
  totalBytes: number;
}

export declare function canonicalBpackPath(raw: string): string;
export declare function fnv1a64Path(raw: string): bigint;
export declare function encodeBpack(entries: BpackInputEntries, options?: { flags?: number }): BpackEncodeResult;

export declare class BpackArchive {
  readonly bytes: Uint8Array;
  readonly header: BpackHeader;
  readonly entryCount: number;
  readonly validatedBy: 'blood-wasm' | 'js-fallback';
  static fromBytes(input: Uint8Array | ArrayBuffer): BpackArchive;
  has(path: string): boolean;
  readBytes(path: string): Uint8Array | null;
  readText(path: string): string | null;
  readJson<T = unknown>(path: string): T | null;
  dispose(): void;
}
