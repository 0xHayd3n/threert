// Matrix and tint occupy five aligned vec4s. Only legacy packets append IDs.
export const INSTANCE_STRIDE = 96;
export function instanceStream(gl, capacity = 0) {
  const slots = Array.from({length:3}, () => ({buffer:gl.createBuffer(), bytes:0}));
  let next = 0;
  return {
    stride: INSTANCE_STRIDE,
    upload(data, stride = INSTANCE_STRIDE) {
      this.stride = stride;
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
    bindAttributes(firstInstance) {
      for (let i = 0; i < 5; i++) {
        gl.enableVertexAttribArray(5+i);
        gl.vertexAttribPointer(5+i,4,gl.FLOAT,false,this.stride,firstInstance*this.stride+16*i);
        gl.vertexAttribDivisor(5+i,1);
      }
    },
    dispose() { for (const slot of slots) gl.deleteBuffer(slot.buffer); slots.length = 0; }
  };
}
