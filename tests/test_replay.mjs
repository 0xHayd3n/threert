import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { initBloodEngine } from '../src/blood_runtime.mjs';
import {
  REPLAY_MAGIC,
  REPLAY_VERSION,
  REPLAY_HEADER_BYTES,
  REPLAY_FRAME_BYTES,
  REPLAY_FRAME_WORDS,
  MAX_REPLAY_FRAMES,
  REPLAY_FLAG_CLOSE,
  REPLAY_FLAG_GP_CONNECTED,
  REPLAY_FLAG_GP_POST_DZ,
  ReplayErrorCode,
  ReplayDecodeError,
  ReplayFrame,
  InputRecorder,
  InputReplay,
  replayChecksum64,
  encodeReplay,
  decodeReplay,
  tryDecodeReplay,
  imageDiff,
} from '../src/addon_replay.mjs';

let bloodLoaded = false;
async function ensureBlood() {
  if (bloodLoaded) return;
  const bytes = await readFile(new URL('../wasm/threert_blood.wasm', import.meta.url));
  const { instance } = await WebAssembly.instantiate(bytes, {});
  await initBloodEngine(instance.exports, { required: true });
  bloodLoaded = true;
}

test('FRPL v1 FNV-1a-64 checksum matches standard RFC vectors in both JS and Blood WASM', async () => {
  await ensureBlood();
  const empty = new Uint8Array(0);
  const foobar = new TextEncoder().encode('foobar');
  assert.equal(replayChecksum64(empty, { preferWasm: false }), 0xcbf29ce484222325n);
  assert.equal(replayChecksum64(empty, { preferWasm: true }), 0xcbf29ce484222325n);
  assert.equal(replayChecksum64(foobar, { preferWasm: false }), 0x85944171f73967e8n);
  assert.equal(replayChecksum64(foobar, { preferWasm: true }), 0x85944171f73967e8n);
});

test('FRPL v1 InputRecorder -> encodeReplay -> decodeReplay bit-exact parity (JS vs Blood WASM)', async () => {
  await ensureBlood();
  const seed = 0x123456789abcdef0n;
  const rec = new InputRecorder(seed);
  const f0 = ReplayFrame.zero(1 / 60)
    .setKey(0, true)
    .setKey(31, true)
    .setKey(64, true)
    .setKey(127, true)
    .setMouseButton(0, true)
    .setMouseButton(2, true)
    .setGamepadButton(0, true)
    .setGamepadButton(15, true);
  f0.mouseX = 640.5;
  f0.mouseY = 360.25;
  f0.wheel = -1.5;
  f0.flags = REPLAY_FLAG_GP_CONNECTED | REPLAY_FLAG_GP_POST_DZ;
  f0.gpAxisX = -0.75;
  f0.gpAxisY = 1.5; // clamps to 1.0

  const f1 = new ReplayFrame({
    dt: -0.5, // clamps to 0
    mouseX: Number.NaN, // sanitizes to 0
    mouseY: Number.POSITIVE_INFINITY,
    wheel: 2.25,
    flags: REPLAY_FLAG_CLOSE,
    gpAxisX: -2.0, // clamps to -1.0
    gpAxisY: 0.25,
  });
  assert.equal(rec.recordFrame(f0), true);
  assert.equal(rec.recordFrame(f1), true);
  assert.equal(rec.droppedFrames, 0);

  const bytesJs = rec.toBytes({ preferWasm: false });
  const bytesWasm = rec.toBytes({ preferWasm: true });
  assert.equal(bytesJs.byteLength, REPLAY_HEADER_BYTES + 2 * REPLAY_FRAME_BYTES);
  assert.deepEqual(bytesWasm, bytesJs);
  assert.equal(new TextDecoder().decode(bytesWasm.subarray(0, 4)), REPLAY_MAGIC);
  assert.equal(replayChecksum64(bytesWasm, { preferWasm: true }), replayChecksum64(bytesJs, { preferWasm: false }));

  const decodedJs = decodeReplay(bytesJs, { preferWasm: false });
  const decodedWasm = decodeReplay(bytesWasm, { preferWasm: true });
  assert.equal(decodedWasm.version, REPLAY_VERSION);
  assert.equal(decodedWasm.seed, seed);
  assert.equal(decodedWasm.length, 2);
  assert.equal(decodedJs.seed, seed);
  assert.equal(decodedWasm.checksum64({ preferWasm: true }), decodedJs.checksum64({ preferWasm: false }));

  const a0 = decodedWasm.nextFrame();
  assert.equal(a0.isKeyDown(0), true);
  assert.equal(a0.isKeyDown(31), true);
  assert.equal(a0.isKeyDown(64), true);
  assert.equal(a0.isKeyDown(127), true);
  assert.equal(a0.isKeyDown(1), false);
  assert.equal(a0.isMouseButtonDown(0), true);
  assert.equal(a0.isMouseButtonDown(2), true);
  assert.equal(a0.isGamepadButtonDown(15), true);
  assert.equal(a0.mouseX, 640.5);
  assert.equal(a0.mouseY, 360.25);
  assert.equal(a0.wheel, -1.5);
  assert.equal(a0.gpAxisX, -0.75);
  assert.equal(a0.gpAxisY, 1.0);

  const a1 = decodedWasm.nextFrame();
  assert.equal(a1.dt, 0);
  assert.equal(a1.mouseX, 0);
  assert.equal(a1.mouseY, 0);
  assert.equal(a1.wheel, 2.25);
  assert.equal(a1.flags, REPLAY_FLAG_CLOSE);
  assert.equal(a1.gpAxisX, -1.0);
  assert.equal(a1.gpAxisY, 0.25);
  assert.equal(decodedWasm.isFinished(), true);
  assert.equal(decodedWasm.nextFrame(), null);

  // Zero-frame replay round-trip
  const emptyReplay = new InputReplay({ seed: 42n, frames: [] });
  const emptyBytesJs = encodeReplay(emptyReplay, { preferWasm: false });
  const emptyBytesWasm = encodeReplay(emptyReplay, { preferWasm: true });
  assert.deepEqual(emptyBytesWasm, emptyBytesJs);
  assert.equal(emptyBytesWasm.byteLength, REPLAY_HEADER_BYTES);
  const decEmpty = InputReplay.fromBytes(emptyBytesWasm, { preferWasm: true });
  assert.equal(decEmpty.seed, 42n);
  assert.equal(decEmpty.length, 0);
});

test('FRPL v1 defensive error codes match across JS and Blood WASM on invalid inputs', async () => {
  await ensureBlood();
  const valid = encodeReplay({ seed: 7n, frames: [ReplayFrame.zero(0.016)] });

  const cases = [
    ['truncated header', valid.subarray(0, 12), ReplayErrorCode.TRUNCATED],
    ['bad magic', (() => { const b = valid.slice(); b[0] = 0x58; return b; })(), ReplayErrorCode.INVALID_HEADER],
    ['unsupported version', (() => { const b = valid.slice(); b[4] = 2; return b; })(), ReplayErrorCode.UNSUPPORTED_VERSION],
    ['frame limit exceeded', (() => {
      const b = new Uint8Array(REPLAY_HEADER_BYTES);
      b.set([0x46, 0x52, 0x50, 0x4c], 0);
      const dv = new DataView(b.buffer);
      dv.setUint32(4, 1, true);
      dv.setUint32(16, MAX_REPLAY_FRAMES + 1, true);
      return b;
    })(), ReplayErrorCode.FRAME_LIMIT_EXCEEDED],
    ['truncated frame body', valid.subarray(0, valid.byteLength - 4), ReplayErrorCode.TRUNCATED],
    ['trailing extra bytes', (() => { const b = new Uint8Array(valid.byteLength + 1); b.set(valid); return b; })(), ReplayErrorCode.INVALID_FRAME],
    ['negative dt', (() => {
      const b = valid.slice();
      new DataView(b.buffer).setFloat32(REPLAY_HEADER_BYTES, -0.01, true);
      return b;
    })(), ReplayErrorCode.INVALID_FRAME],
    ['NaN mouseX', (() => {
      const b = valid.slice();
      new DataView(b.buffer).setFloat32(REPLAY_HEADER_BYTES + 4, Number.NaN, true);
      return b;
    })(), ReplayErrorCode.INVALID_FRAME],
  ];

  for (const [label, buf, expectedCode] of cases) {
    const rJs = tryDecodeReplay(buf, { preferWasm: false });
    const rWasm = tryDecodeReplay(buf, { preferWasm: true });
    assert.equal(rJs.ok, false, `JS should reject ${label}`);
    assert.equal(rWasm.ok, false, `WASM should reject ${label}`);
    assert.equal(rJs.errorCode, expectedCode, `JS errorCode for ${label}`);
    assert.equal(rWasm.errorCode, expectedCode, `WASM errorCode for ${label}`);
    assert.throws(() => decodeReplay(buf, { preferWasm: true }), err => err instanceof ReplayDecodeError && err.code === expectedCode);
  }

  assert.throws(
    () => encodeReplay({ seed: 1n, frames: [ReplayFrame.zero(0.016)] }, { out: new Uint8Array(10) }),
    err => err instanceof ReplayDecodeError && err.code === ReplayErrorCode.OUTPUT_TOO_SMALL
  );
});

test('imageDiff golden-frame metrics and visual diff buffer match bit-for-bit (JS vs Blood WASM)', async () => {
  await ensureBlood();
  const w = 4, h = 4;
  const a = new Uint8Array(w * h * 4);
  for (let i = 0; i < a.length; i++) a[i] = (i * 17) & 0xff;
  const b = a.slice();

  // Exact match
  const exactJs = imageDiff(a, b, w, h, { preferWasm: false, writeDiff: true });
  const exactWasm = imageDiff(a, b, w, h, { preferWasm: true, writeDiff: true });
  assert.equal(exactWasm.passed, true);
  assert.equal(exactWasm.mismatchPixels, 0);
  assert.equal(exactWasm.maxChannelDelta, 0);
  assert.equal(exactWasm.mse, 0);
  assert.equal(exactWasm.psnrDb, 999);
  assert.equal(exactWasm.mismatchRatio, 0);
  assert.deepEqual(exactWasm.diffRgba, exactJs.diffRgba);

  // Modify 2 pixels: one small delta (+2), one large delta (+40)
  b[0] = (b[0] + 2) & 0xff;
  b[4 * 5 + 1] = Math.min(255, b[4 * 5 + 1] + 40);
  const diffJs = imageDiff(a, b, w, h, {
    channelTolerance: 3,
    maxMismatchRatio: 0.1,
    minPsnrDb: 20,
    writeDiff: true,
    preferWasm: false,
  });
  const diffWasm = imageDiff(a, b, w, h, {
    channelTolerance: 3,
    maxMismatchRatio: 0.1,
    minPsnrDb: 20,
    writeDiff: true,
    preferWasm: true,
  });
  assert.equal(diffWasm.totalPixels, 16);
  assert.equal(diffWasm.mismatchPixels, 1); // only pixel 5 exceeds tolerance 3
  assert.equal(diffWasm.maxChannelDelta, 40);
  assert.equal(diffWasm.passed, true); // 1/16 = 0.0625 <= 0.1, psnr > 20
  assert.equal(diffWasm.mismatchPixels, diffJs.mismatchPixels);
  assert.equal(diffWasm.maxChannelDelta, diffJs.maxChannelDelta);
  assert.ok(Math.abs(diffWasm.mse - diffJs.mse) < 1e-5);
  assert.ok(Math.abs(diffWasm.psnrDb - diffJs.psnrDb) < 1e-4);
  assert.equal(diffWasm.mismatchRatio, diffJs.mismatchRatio);
  assert.deepEqual(diffWasm.diffRgba, diffJs.diffRgba);
  // Highlighted pixel 5 is bright red/orange (255, min(255, 40*4)=160, 32, 255)
  assert.deepEqual([...diffWasm.diffRgba.subarray(20, 24)], [255, 160, 32, 255]);

  // Strict tolerance gate fails when ratio exceeds threshold
  const failRes = imageDiff(a, b, w, h, { channelTolerance: 0, maxMismatchRatio: 0.05, preferWasm: true });
  assert.equal(failRes.mismatchPixels, 2);
  assert.equal(failRes.passed, false);
  assert.equal(REPLAY_FRAME_WORDS, 11);
});
