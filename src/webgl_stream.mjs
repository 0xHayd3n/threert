// Keep the 96-byte WASM packet intact. Matrix and tint occupy the first five
// aligned vec4s; the trailing IDs are not vertex attributes.
export const INSTANCE_STRIDE = 96;
export function instanceStream(gl, capacity = 0) {
  const slots = Array.from({length:3}, () => ({buffer:gl.createBuffer(), bytes:0}));
  let next = 0;
  return {
    upload(data) {
      const slot = slots[next];
      next = (next+1)%slots.length;
      gl.bindBuffer(gl.ARRAY_BUFFER,slot.buffer);
      if (slot.bytes < data.byteLength) {
        slot.bytes = Math.max(capacity,data.byteLength);
        gl.bufferData(gl.ARRAY_BUFFER,slot.bytes,gl.STREAM_DRAW);
      }
      gl.bufferSubData(gl.ARRAY_BUFFER,0,data);
      return slot.buffer;
    },
    dispose() { for (const slot of slots) gl.deleteBuffer(slot.buffer); slots.length = 0; }
  };
}
