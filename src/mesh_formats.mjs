// Section 8 fallbacks for builds that predate the STL and PLY exports.
import { BufferAttribute, BufferGeometry } from './scene.impl.mjs';
import { asBytes } from './engine_abi.mjs';

function mesh(positions,indices,normals,uvs) {
  if (!positions.length || positions.length%3 || !positions.every(Number.isFinite)) throw new Error('Invalid vertex data');
  const g = new BufferGeometry().setAttribute('position',new BufferAttribute(Float32Array.from(positions),3));
  if (indices?.length) g.setIndex(indices);
  if (normals?.length === positions.length && normals.some(x => x !== 0)) g.setAttribute('normal',new BufferAttribute(Float32Array.from(normals),3));
  else g.computeVertexNormals();
  if (uvs?.length) g.setAttribute('uv',new BufferAttribute(Float32Array.from(uvs),2));
  return g;
}
export function parseSTL(data) {
  const bytes = asBytes(data), view = new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  const count = bytes.length >= 84 ? view.getUint32(80,true) : 0, positions = [], normals = [];
  if (count && 84+50*count <= bytes.length) {
    for (let i = 0; i < count; i++) {
      const start = 84+i*50;
      for (let j = 0; j < 9; j++) {
        normals.push(view.getFloat32(start+(j%3)*4,true)); positions.push(view.getFloat32(start+12+j*4,true));
      }
    }
  } else {
    const text = new TextDecoder().decode(bytes);
    for (const match of text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) positions.push(+match[1],+match[2],+match[3]);
    if (positions.length%9) throw new Error('Incomplete STL triangle');
  }
  return mesh(positions,null,normals);
}
const plyTypes = {char:'Int8',uchar:'Uint8',short:'Int16',ushort:'Uint16',int:'Int32',uint:'Uint32',float:'Float32',double:'Float64'};
for (const type of Object.values(plyTypes)) plyTypes[type.toLowerCase()] = type;
export function parsePLY(data) {
  const bytes = asBytes(data), view = new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  const header = /^ply\r?\n[\s\S]*?\bend_header[ \t]*\r?\n/.exec(new TextDecoder('latin1').decode(bytes.subarray(0,65536)))?.[0];
  if (!header) throw new Error('Missing PLY header');
  const elements = [];
  let format, offset = header.length, token = 0;
  for (const line of header.split('\n')) {
    const [key,...fields] = line.trim().split(/\s+/);
    if (key === 'format') format = fields[0];
    if (key === 'element') elements.push({name:fields[0],count:Number(fields[1]),props:[]});
    if (key === 'property') elements.at(-1).props.push(fields);
  }
  if (!['ascii','binary_little_endian'].includes(format)) throw new Error(`Unsupported PLY format ${format}`);
  const tokens = format === 'ascii' && new TextDecoder().decode(bytes.subarray(offset)).trim().split(/\s+/);
  function read(type) {
    if (tokens) {
      if (token >= tokens.length) throw new Error('Truncated PLY');
      return Number(tokens[token++]);
    }
    const name = plyTypes[type];
    if (!name) throw new Error(`Invalid PLY type ${type}`);
    const value = view['get'+name](offset,true); offset += parseInt(name.match(/\d+/)[0],10)/8;
    return value;
  }
  const positions = [], normals = [], uv = [], indices = [];
  for (const {name,count,props} of elements) {
    if (!Number.isSafeInteger(count) || count < 0 || count > bytes.length) throw new Error('Invalid PLY count');
    for (let i=0;i<count;i++) {
      const row = Object.create(null);
      for (const [type,a,b,key] of props) {
        if (type !== 'list') { row[a] = read(type); continue; }
        const n = read(a);
        if (!Number.isSafeInteger(n) || n < 0 || n > bytes.length) throw new Error('Invalid PLY list length');
        row[key] = Array.from({length:n},() => read(b));
      }
      if (name === 'vertex') {
        positions.push(row.x,row.y,row.z);
        if (row.nx != null) normals.push(row.nx,row.ny,row.nz);
        if ((row.u ?? row.s ?? row.texture_u) != null) uv.push(row.u ?? row.s ?? row.texture_u,row.v ?? row.t ?? row.texture_v);
      } else if (name === 'face') {
        const f = row.vertex_indices ?? row.vertex_index;
        for (let j=2;j<f.length;j++) indices.push(f[0],f[j-1],f[j]);
      }
    }
  }
  if (indices.some(x => !Number.isInteger(x) || x < 0 || x >= positions.length/3)) throw new Error('Invalid PLY index');
  return mesh(positions,indices,normals,uv);
}
