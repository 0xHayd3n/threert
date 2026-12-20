import {
  AnimationClip, Bone, Box3, BufferGeometry, Color, Group, Matrix4, Mesh, MeshLambertMaterial,
  Object3D, Quaternion, Skeleton, SkinnedMesh, Vector2, Vector3, Vector4,
} from './scene.impl.mjs';
import { EllipseCurve, Shape, ShapePath, ShapeUtils } from './three_curves.mjs';
import {
  buildExtrudeGeometry, Float32BufferAttribute, Uint16BufferAttribute, Uint32BufferAttribute,
} from './three_geometry_ext.mjs';
import { Loader, LoaderUtils } from './three_loaders.mjs';
import { MeshPhongMaterial } from './three_materials_ext.mjs';
import { PropertyBinding, QuaternionKeyframeTrack, VectorKeyframeTrack } from './three_animation.mjs';

const radians = Math.PI / 180;
const tau = 2 * Math.PI;

const align4 = n => Math.ceil(n/4)*4;
function glb(json,bytes) {
  const text = new TextEncoder().encode(JSON.stringify(json)), end = 20+align4(text.length);
  const result = new Uint8Array(end+(bytes.length ? 8+align4(bytes.length) : 0));
  const view = new DataView(result.buffer);
  const word = (offset,value) => view.setUint32(offset,value,true);
  word(0,0x46546c67); word(4,2); word(8,result.length);
  word(12,end-20); word(16,0x4e4f534a); result.set(text,20); result.fill(32,20+text.length,end);
  if (bytes.length) { word(end,align4(bytes.length)); word(end+4,0x004e4942); result.set(bytes,end+8); }
  return result.buffer;
}
function binaryURI(bytes) {
  // A multiple of three avoids padding between chunks and bounded chunks avoid stack overflow.
  let uri = 'data:application/octet-stream;base64,';
  for (let i=0;i<bytes.length;i+=24576) uri += btoa(String.fromCharCode(...bytes.subarray(i,i+24576)));
  return uri;
}
const semantics = {position:'POSITION',normal:'NORMAL',uv:'TEXCOORD_0',uv1:'TEXCOORD_1',color:'COLOR_0',tangent:'TANGENT'};
const paths = {position:'translation',quaternion:'rotation',scale:'scale',morphTargetInfluences:'weights'};
const saturate = n => Math.max(0,Math.min(1,n));

// All references are indices into this export's document. No global state is
// retained between exports and no scene objects are reparented or modified.
class GLTFWriter {
  json = {asset:{version:'2.0',generator:'threert'},scene:0,scenes:[]};
  nodes = new Map(); materials = new Map(); chunks = []; length = 0;
  constructor(options) { this.options = options; }
  push(key,value) { return (this.json[key] ??= []).push(value)-1; }
  accessor(data,size,target,bounds = false) {
    if (!data.length || data.length%size) throw new Error('Invalid glTF accessor dimensions');
    const view = {buffer:0,byteOffset:this.length,byteLength:data.byteLength};
    if (target) view.target = target;
    const def = {bufferView:this.push('bufferViews',view),componentType:data instanceof Float32Array ? 5126 : 5125,
      count:data.length/size,type:['','SCALAR','VEC2','VEC3','VEC4'][size]};
    if (bounds) { def.min = Array(size).fill(Infinity); def.max = Array(size).fill(-Infinity); }
    for (let i=0;i<data.length;i++) {
      const v = data[i], k = i%size;
      if (!Number.isFinite(v)) throw new Error('Nonfinite glTF component');
      if (bounds) { def.min[k] = Math.min(def.min[k],v); def.max[k] = Math.max(def.max[k],v); }
    }
    this.chunks.push(new Uint8Array(data.buffer,data.byteOffset,data.byteLength));
    this.length += align4(data.byteLength); return this.push('accessors',def);
  }
  attribute(key,a,base) {
    const size = base && key==='tangent' ? 3 : a.itemSize;
    const data = new Float32Array(a.count*size);
    for (let i=0;i<a.count;i++) for (let j=0;j<size;j++) {
      data[i*size+j] = a.getComponent(i,j)-(base ? base.getComponent(i,j) : 0);
    }
    return this.accessor(data,size,34962,key==='position');
  }
  material(m) {
    if (this.materials.has(m)) return this.materials.get(m);
    const color = m.color?.toArray() ?? [1,1,1];
    const def = {pbrMetallicRoughness:{baseColorFactor:[...color,m.opacity ?? 1].map(saturate),
      metallicFactor:saturate(m.metalness ?? 0),roughnessFactor:saturate(m.roughness ?? 1)}};
    if (m.name) def.name = m.name;
    if (m.side===2) def.doubleSided = true;
    if (m.transparent) def.alphaMode = 'BLEND';
    else if (m.alphaTest>0) { def.alphaMode = 'MASK'; def.alphaCutoff = m.alphaTest; }
    if (m.emissive) def.emissiveFactor = m.emissive.toArray().map(c => saturate(c*(m.emissiveIntensity ?? 1)));
    if (m.isMeshBasicMaterial) {
      def.extensions = {KHR_materials_unlit:{}};
      this.json.extensionsUsed ??= ['KHR_materials_unlit'];
    }
    const id = this.push('materials',def); this.materials.set(m,id); return id;
  }
  mesh(obj) {
    const g = obj.geometry, pos = g.attributes.position;
    if (!pos?.count) return undefined;
    const attributes = {}, targets = [], def = {primitives:[]};
    if (g.name) def.name = g.name;
    for (const [key,semantic] of Object.entries(semantics)) {
      const a = g.attributes[key]; if (!a) continue;
      if (a.count!==pos.count) throw new Error(`Inconsistent ${key} attribute count`);
      attributes[semantic] = this.attribute(key,a);
      if (!['position','normal','tangent'].includes(key)) continue;
      g.morphAttributes[key]?.forEach((attr,i) => {
        (targets[i] ??= {})[semantic] = this.attribute(key,attr,g.morphTargetsRelative ? null : a);
      });
    }
    if (targets.length) def.weights = targets.map((_,i) => obj.morphTargetInfluences?.[i] ?? 0);
    const mode = obj.isPoints ? 0 : obj.isLineSegments ? 1 : obj.isLineLoop ? 2 : obj.isLine ? 3 : 4;
    const multiple = Array.isArray(obj.material), count = g.index?.count ?? pos.count;
    const groups = multiple && g.groups.length ? g.groups : [{start:0,count,materialIndex:0}];
    for (const group of groups) {
      const m = multiple ? obj.material[group.materialIndex] : obj.material;
      const start = Math.max(group.start,g.drawRange.start,0);
      const end = Math.min(count,group.start+group.count,g.drawRange.start+g.drawRange.count);
      if (end<=start) continue;
      const primitive = {attributes,mode};
      if (targets.length) primitive.targets = targets;
      if (m) primitive.material = this.material(m);
      if (g.index || start || end!==count) {
        const indices = new Uint32Array(end-start);
        for (let i=start;i<end;i++) {
          const value = g.index ? g.index.getX(i) : i;
          if (!Number.isInteger(value) || value<0 || value>=pos.count) throw new RangeError('Invalid glTF vertex index');
          indices[i-start] = value;
        }
        primitive.indices = this.accessor(indices,1,34963);
      }
      def.primitives.push(primitive);
    }
    if (def.primitives.length) return this.push('meshes',def);
  }
  node(obj) {
    if (this.options.onlyVisible!==false && !obj.visible) return undefined;
    const node = {}, id = this.push('nodes',node); this.nodes.set(obj,id);
    if (obj.name) node.name = obj.name;
    if (obj.matrixAutoUpdate || this.options.trs || this.options.animations?.length) {
      const {position:p,quaternion:q,scale:s} = obj;
      const trs = obj.matrixAutoUpdate ? [p,q,s] : [new Vector3(),new Quaternion(),new Vector3()];
      if (!obj.matrixAutoUpdate) obj.matrix.decompose(...trs);
      node.translation = trs[0].toArray(); node.rotation = trs[1].clone().normalize().toArray(); node.scale = trs[2].toArray();
    } else node.matrix = obj.matrix.toArray();
    if (obj.isMesh || obj.isLine || obj.isPoints) {
      const mesh = this.mesh(obj); if (mesh!==undefined) node.mesh = mesh;
    }
    const children = obj.children.map(child => this.node(child)).filter(i => i!==undefined);
    if (children.length) node.children = children; return id;
  }
  animation(clip,roots) {
    const animation = {samplers:[],channels:[]};
    if (clip.name) animation.name = clip.name;
    for (const track of clip.tracks) {
      const binding = PropertyBinding.parseTrackName(track.name);
      const name = binding.objectName==='bones' ? binding.objectIndex : binding.nodeName;
      const obj = roots.map(root => PropertyBinding.findNode(root,name)).find(o => this.nodes.has(o));
      const path = paths[binding.propertyName];
      if (!path || !obj || binding.propertyIndex!==undefined) continue;
      const times = Float32Array.from(track.times), values = Float32Array.from(track.values);
      if (times.some((time,i) => time<0 || (i && time<=times[i-1]))) throw new Error('Invalid glTF animation timeline');
      const cubic = track.interpolation==='CUBICSPLINE' || track.createInterpolant?.isInterpolantFactoryMethodGLTFCubicSpline;
      const step = track.interpolation==='STEP' || track.getInterpolation?.()===2300;
      const size = path==='rotation' ? 4 : path==='weights' ? 1 : 3;
      const width = path==='weights' ? obj.morphTargetInfluences?.length : size;
      if (values.length!==times.length*width*(cubic ? 3 : 1)) throw new Error(`Invalid animation samples: ${track.name}`);
      const sampler = animation.samplers.push({input:this.accessor(times,1,undefined,true),output:this.accessor(values,size),
        interpolation:cubic ? 'CUBICSPLINE' : step ? 'STEP' : 'LINEAR'})-1;
      animation.channels.push({sampler,target:{node:this.nodes.get(obj),path}});
    }
    if (animation.channels.length) this.push('animations',animation);
  }
  write(input) {
    const roots = Array.isArray(input) ? input : [input];
    if (!roots.length || !roots.every(o => o?.isObject3D)) throw new TypeError('Expected a scene or Object3D');
    const scenes = roots.filter(o => o.isScene), loose = roots.filter(o => !o.isScene);
    if (loose.length) scenes.push({children:loose});
    for (const scene of scenes) {
      const def = {}, nodes = scene.children.map(o => this.node(o)).filter(i => i!==undefined);
      if (scene.name) def.name = scene.name;
      if (nodes.length) def.nodes = nodes;
      this.json.scenes.push(def);
    }
    for (const clip of this.options.animations ?? roots.flatMap(o => o.animations ?? [])) this.animation(clip,roots);
    const bytes = new Uint8Array(this.length); let offset = 0;
    for (const chunk of this.chunks) { bytes.set(chunk,offset); offset += align4(chunk.length); }
    if (bytes.length) this.json.buffers = [{byteLength:bytes.length}];
    if (this.options.binary) return glb(this.json,bytes);
    if (bytes.length) this.json.buffers[0].uri = binaryURI(bytes);
    return this.json;
  }
}
export class GLTFExporter {
  parse(input,onDone,onError,options) { return this.parseAsync(input,options).then(onDone,onError); }
  async parseAsync(input,options = {}) { return new GLTFWriter(options).write(input); }
}

// Typeface outlines store the endpoint BEFORE the control points, unlike Canvas/SVG.
export class Font {
  isFont = true;
  type = 'Font';
  constructor(data) { this.data = data; }
  generateShapes(text, size = 100) {
    const { glyphs, resolution = 1000, boundingBox, ascender, descender, underlineThickness = 0 } = this.data;
    const scale = size / resolution;
    const height = this.data.lineHeight ?? ((boundingBox?.yMax ?? ascender ?? resolution) -
      (boundingBox?.yMin ?? descender ?? 0) + underlineThickness);
    let x = 0, y = 0;
    const shapes = [];
    for (const ch of String(text).replace(/\r\n?/g, '\n')) {
      if (ch === '\n') { x = 0; y -= height * scale; continue; }
      const glyph = glyphs[ch] ?? glyphs['?'];
      if (!glyph) continue;
      if (glyph.o?.trim()) {
        const path = new ShapePath(), tokens = glyph.o.trim().split(/\s+/);
        let i = 0;
        const point = () => [Number(tokens[i++]) * scale + x, Number(tokens[i++]) * scale + y];
        while (i < tokens.length) {
          const op = tokens[i++], end = point();
          switch (op) {
            case 'm': path.moveTo(...end); break;
            case 'l': path.lineTo(...end); break;
            case 'q': path.quadraticCurveTo(...point(), ...end); break;
            case 'b': path.bezierCurveTo(...point(), ...point(), ...end); break;
            default: throw new Error(`Font: unknown glyph command ${op}`);
          }
        }
        // Some converters reverse both the solid and counter contours.
        let outer = 0;
        for (const part of path.subPaths) {
          const area = ShapeUtils.area(part.getPoints());
          if (Math.abs(area) > Math.abs(outer)) outer = area;
        }
        shapes.push(...path.toShapes(outer > 0));
      }
      x += (glyph.ha ?? 0) * scale;
    }
    return shapes;
  }
}

export class FontLoader extends Loader {
  load(url, onLoad, onProgress, onError) {
    return this._file('json').load(url, data => onLoad?.(this.parse(data)), onProgress, onError);
  }
  parse(json) { return new Font(typeof json === 'string' ? JSON.parse(json) : json); }
}

export class TextGeometry extends BufferGeometry {
  type = 'TextGeometry';
  constructor(text = '', parameters = {}) {
    super();
    const { font, size = 100, depth = parameters.height ?? 50, curveSegments = 12, steps = 1,
      bevelEnabled = false, bevelThickness = 10, bevelSize = 8, bevelOffset = 0, bevelSegments = 3 } = parameters;
    const options = { depth, curveSegments, steps, bevelEnabled, bevelThickness, bevelSize, bevelOffset, bevelSegments };
    const shapes = font ? font.generateShapes(text, size) : [];
    const source = buildExtrudeGeometry(shapes, options);
    this.parameters = { text, shapes, options: { ...options, font, size } };
    this.groups = source.groups;
    // Index the triangle soup without welding across flat normals or UV seams. Group
    // ranges are in triangle-corner order and therefore stay valid after indexing.
    const { position, normal, uv } = source.attributes;
    const lookup = new Map(), positions = [], normals = [], uvs = [], indices = [];
    for (let i = 0; i < position.count; i++) {
      const p = position.array.subarray(3*i, 3*i+3), n = normal.array.subarray(3*i, 3*i+3);
      const t = uv.array.subarray(2*i, 2*i+2), key = `${p},${n},${t}`;
      if (!lookup.has(key)) {
        lookup.set(key, lookup.size);
        positions.push(...p); normals.push(...n); uvs.push(...t);
      }
      indices.push(lookup.get(key));
    }
    this.setAttribute('position', new Float32BufferAttribute(positions, 3));
    this.setAttribute('normal', new Float32BufferAttribute(normals, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
    this.setIndex(new Uint32BufferAttribute(indices, 1));
  }
  computeBoundingBox() {
    const box = this.boundingBox = new Box3(), p = new Vector3(), data = this.attributes.position.array;
    for (let i = 0; i < data.length; i += 3) box.expandByPoint(p.fromArray(data, i));
  }
}

// SVG ------------------------------------------------------------------------
// Keep an inert XML tree, not live DOM nodes. No external entity or resource loading.
function unescapeXML(text) {
  const entities = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
  return text.replace(/&(amp|lt|gt|quot|apos|#x[\da-fA-F]+|#\d+);/g, (_, key) =>
    entities[key] ?? String.fromCodePoint(key[1] === 'x' ? parseInt(key.slice(2), 16) : Number(key.slice(1))));
}

function svgTree(text) {
  const root = { children: [] }, stack = [root], styles = [];
  const tokens = /<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>|<(?:"[^"]*"|'[^']*'|[^'">])*>|[^<]+/g;
  for (const [token] of text.matchAll(tokens)) {
    const parent = stack.at(-1);
    if (token[0] !== '<' || token.startsWith('<![CDATA[')) {
      if (parent.nodeName === 'style') parent.textContent += token[0] === '<' ? token.slice(9,-3) : unescapeXML(token);
    } else if (token.startsWith('</')) {
      if (stack.length < 2 || token.slice(2,-1).trim() !== parent.tagName) throw new Error('SVGLoader: mismatched end tag');
      stack.pop();
    } else if (!/^<[!?]/.test(token)) {
      const tagName = token.match(/^<([^\s/>]+)/)?.[1];
      if (!tagName) throw new Error('SVGLoader: invalid tag');
      const attributes = Object.create(null);
      for (const [, key, a, b] of token.matchAll(/([^\s=<>]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g)) {
        attributes[key] = unescapeXML(a ?? b);
      }
      const node = { tagName, nodeName: tagName.split(':').at(-1), attributes, children: [], textContent: '',
        getAttribute(key) { return attributes[key] ?? null; }, hasAttribute(key) { return key in attributes; } };
      parent.children.push(node);
      if (node.nodeName === 'style') styles.push(node);
      if (!/\/\s*>$/.test(token)) stack.push(node);
    }
  }
  if (stack.length !== 1 || root.children[0]?.nodeName !== 'svg') throw new Error('SVGLoader: invalid SVG document');
  const rules = [];
  for (const style of styles) {
    const css = style.textContent.replace(/\/\*[\s\S]*?\*\//g, '');
    for (const [, selectors, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      for (const selector of selectors.split(',')) {
        const parts = selector.trim().match(/[.#]?[\w-]+|\*/g) ?? [];
        if (parts.join('') !== selector.trim()) continue;
        const rank = parts.reduce((n, p) => n + (p[0] === '#' ? 100 : p[0] === '.' ? 10 : p === '*' ? 0 : 1), 0);
        rules.push({ parts, rank, body });
      }
    }
  }
  return { xml: root.children[0], rules: rules.sort((a,b) => a.rank-b.rank) };
}

const numberPattern = /[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g;
const numbers = text => (text?.match(numberPattern) ?? []).map(Number);
const identity2 = [1,0,0,1,0,0];
function compose2([a,b,c,d,e,f], [g,h,i,j,k,l]) {
  return [a*g+c*h, b*g+d*h, a*i+c*j, b*i+d*j, a*k+c*l+e, b*k+d*l+f];
}
function svgTransform(text = '') {
  let result = identity2;
  for (const [, name, args] of text.matchAll(/([a-zA-Z]+)\s*\(([^)]*)\)/g)) {
    const values = numbers(args), [v, x = 0, y = 0] = values;
    const c = Math.cos(v*radians), s = Math.sin(v*radians);
    let m;
    switch (name) {
      case 'translate': m = [1,0,0,1,v,x]; break;
      case 'scale': m = [v,0,0,values[1] ?? v,0,0]; break;
      case 'rotate': m = [c,s,-s,c,x-c*x+s*y,y-s*x-c*y]; break;
      case 'skewX': m = [1,0,Math.tan(v*radians),1,0,0]; break;
      case 'skewY': m = [1,Math.tan(v*radians),0,1,0,0]; break;
      case 'matrix': m = values; break;
      default: continue;
    }
    if (m.length !== 6 || !m.every(Number.isFinite)) throw new Error(`SVGLoader: invalid ${name} transform`);
    result = compose2(result, m);
  }
  return result;
}

function viewport(a, length) {
  const [x, y, w, h] = numbers(a.viewBox);
  let tx = length(a.x), ty = length(a.y, 1);
  if (!(w > 0 && h > 0)) return [1,0,0,1,tx,ty];
  const width = length(a.width) || w, height = length(a.height, 1) || h;
  let sx = width/w, sy = height/h;
  const align = a.preserveAspectRatio ?? 'xMidYMid meet';
  if (!align.includes('none')) {
    sx = sy = align.includes('slice') ? Math.max(sx,sy) : Math.min(sx,sy);
    tx += (width - w*sx) * (align.includes('xMin') ? 0 : align.includes('xMax') ? 1 : .5);
    ty += (height - h*sy) * (align.includes('YMin') ? 0 : align.includes('YMax') ? 1 : .5);
  }
  return [sx,0,0,sy,tx-x*sx,ty-y*sy];
}

const styleNames = { 'stroke-linecap':'strokeLineCap', 'stroke-linejoin':'strokeLineJoin', 'stroke-miterlimit':'strokeMiterLimit' };
function svgStyle(node, parent, rules, length) {
  const a = node.attributes, classes = (a.class ?? '').split(/\s+/), css = { ...a };
  function declarations(text) {
    for (const item of text.split(';')) {
      const colon = item.indexOf(':');
      if (colon > 0) css[item.slice(0,colon).trim()] = item.slice(colon+1).trim().replace(/\s*!important$/, '');
    }
  }
  for (const { parts, body } of rules) {
    if (parts.every(p => p[0] === '#' ? a.id === p.slice(1) : p[0] === '.' ? classes.includes(p.slice(1)) :
      p === '*' || p === node.nodeName)) declarations(body);
  }
  declarations(a.style ?? '');
  const style = { ...parent };
  for (const key of ['fill','fill-rule','fill-opacity','stroke','stroke-width','stroke-opacity','stroke-linecap',
    'stroke-linejoin','stroke-miterlimit','opacity','visibility','display','color']) {
    let v = css[key];
    if (v == null || v === 'inherit') continue;
    if (key.endsWith('opacity')) {
      v = Math.max(0, Math.min(1, parseFloat(v)/(v.endsWith('%') ? 100 : 1)));
      if (key === 'opacity') v *= parent.opacity;
    } else if (key === 'stroke-width') v = length(v);
    else if (key === 'stroke-miterlimit') v = parseFloat(v);
    style[styleNames[key] ?? key.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = v;
  }
  style.strokeColor = style.stroke;
  return style;
}

// CSS named colors, in sRGB like hexadecimal SVG paints. Grey aliases are
// normalized before lookup; Color performs the conversion to linear RGB.
const namedColors = {
  aliceblue:0xf0f8ff, antiquewhite:0xfaebd7, aqua:0x00ffff, aquamarine:0x7fffd4, azure:0xf0ffff,
  beige:0xf5f5dc, bisque:0xffe4c4, black:0, blanchedalmond:0xffebcd, blue:0x0000ff, blueviolet:0x8a2be2,
  brown:0xa52a2a, burlywood:0xdeb887, cadetblue:0x5f9ea0, chartreuse:0x7fff00, chocolate:0xd2691e,
  coral:0xff7f50, cornflowerblue:0x6495ed, cornsilk:0xfff8dc, crimson:0xdc143c, cyan:0x00ffff,
  darkblue:0x00008b, darkcyan:0x008b8b, darkgoldenrod:0xb8860b, darkgray:0xa9a9a9, darkgreen:0x006400,
  darkkhaki:0xbdb76b, darkmagenta:0x8b008b, darkolivegreen:0x556b2f, darkorange:0xff8c00, darkorchid:0x9932cc,
  darkred:0x8b0000, darksalmon:0xe9967a, darkseagreen:0x8fbc8f, darkslateblue:0x483d8b, darkslategray:0x2f4f4f,
  darkturquoise:0x00ced1, darkviolet:0x9400d3, deeppink:0xff1493, deepskyblue:0x00bfff, dimgray:0x696969,
  dodgerblue:0x1e90ff, firebrick:0xb22222, floralwhite:0xfffaf0, forestgreen:0x228b22, fuchsia:0xff00ff,
  gainsboro:0xdcdcdc, ghostwhite:0xf8f8ff, gold:0xffd700, goldenrod:0xdaa520, gray:0x808080, green:0x008000,
  greenyellow:0xadff2f, honeydew:0xf0fff0, hotpink:0xff69b4, indianred:0xcd5c5c, indigo:0x4b0082, ivory:0xfffff0,
  khaki:0xf0e68c, lavender:0xe6e6fa, lavenderblush:0xfff0f5, lawngreen:0x7cfc00, lemonchiffon:0xfffacd,
  lightblue:0xadd8e6, lightcoral:0xf08080, lightcyan:0xe0ffff, lightgoldenrodyellow:0xfafad2, lightgray:0xd3d3d3,
  lightgreen:0x90ee90, lightpink:0xffb6c1, lightsalmon:0xffa07a, lightseagreen:0x20b2aa, lightskyblue:0x87cefa,
  lightslategray:0x778899, lightsteelblue:0xb0c4de, lightyellow:0xffffe0, lime:0x00ff00, limegreen:0x32cd32,
  linen:0xfaf0e6, magenta:0xff00ff, maroon:0x800000, mediumaquamarine:0x66cdaa, mediumblue:0x0000cd,
  mediumorchid:0xba55d3, mediumpurple:0x9370db, mediumseagreen:0x3cb371, mediumslateblue:0x7b68ee,
  mediumspringgreen:0x00fa9a, mediumturquoise:0x48d1cc, mediumvioletred:0xc71585, midnightblue:0x191970,
  mintcream:0xf5fffa, mistyrose:0xffe4e1, moccasin:0xffe4b5, navajowhite:0xffdead, navy:0x000080,
  oldlace:0xfdf5e6, olive:0x808000, olivedrab:0x6b8e23, orange:0xffa500, orangered:0xff4500, orchid:0xda70d6,
  palegoldenrod:0xeee8aa, palegreen:0x98fb98, paleturquoise:0xafeeee, palevioletred:0xdb7093, papayawhip:0xffefd5,
  peachpuff:0xffdab9, peru:0xcd853f, pink:0xffc0cb, plum:0xdda0dd, powderblue:0xb0e0e6, purple:0x800080,
  rebeccapurple:0x663399, red:0xff0000, rosybrown:0xbc8f8f, royalblue:0x4169e1, saddlebrown:0x8b4513,
  salmon:0xfa8072, sandybrown:0xf4a460, seagreen:0x2e8b57, seashell:0xfff5ee, sienna:0xa0522d, silver:0xc0c0c0,
  skyblue:0x87ceeb, slateblue:0x6a5acd, slategray:0x708090, snow:0xfffafa, springgreen:0x00ff7f, steelblue:0x4682b4,
  tan:0xd2b48c, teal:0x008080, thistle:0xd8bfd8, tomato:0xff6347, turquoise:0x40e0d0, violet:0xee82ee,
  wheat:0xf5deb3, white:0xffffff, whitesmoke:0xf5f5f5, yellow:0xffff00, yellowgreen:0x9acd32,
};
function svgColor(paint) {
  paint = paint.trim().toLowerCase().replace('grey','gray');
  if (/^#[\da-f]{3,4}$/.test(paint)) paint = paint.slice(0,4).replace(/[\da-f]/g, '$&$&');
  if (/^(rgb|hsl)a?\(/.test(paint)) {
    const parts = paint.slice(paint.indexOf('(')+1,-1).trim().split(/[\s,/]+/);
    let values;
    if (paint.startsWith('hsl')) {
      const [h,s,l] = parts.map(parseFloat), light = l/100, amplitude = s/100*Math.min(light,1-light);
      const degrees = h*(parts[0].endsWith('turn') ? 360 : parts[0].endsWith('rad') ? 1/radians : 1);
      values = [0,8,4].map(n => {
        const k = (n+(degrees%360+360)/30)%12;
        return 255*(light-amplitude*Math.max(-1,Math.min(k-3,9-k,1)));
      });
    } else values = parts.map(v => v.endsWith('%') ? parseFloat(v)*255/100 : Number(v));
    const [r,g,b] = values.map(v => Math.max(0,Math.min(255,Math.round(v))));
    return new Color((r<<16) | (g<<8) | b);
  }
  return new Color(namedColors[paint] ?? paint.slice(0,7));
}

// Preserve the exact shared endpoints of adjacent arcs. Reconstructing them
// with sin/cos leaves near-duplicate vertices at joins in the triangulator.
class SVGArc extends EllipseCurve {
  getPoint(t, out = new Vector2()) {
    if (t === 0) return out.copy(this.start);
    if (t === 1) return out.copy(this.end);
    if (!this.full) return super.getPoint(t,out);
    // Do not reduce a transformed full turn modulo 2π: roundoff can turn it
    // into an almost zero sweep when the ellipse basis is rotated.
    const angle = this.aStartAngle + (this.aClockwise ? -tau : tau)*t;
    const x = this.xRadius*Math.cos(angle), y = this.yRadius*Math.sin(angle);
    const c = Math.cos(this.aRotation), s = Math.sin(this.aRotation);
    return out.set(this.aX+c*x-s*y,this.aY+s*x+c*y);
  }
  copy(source) {
    super.copy(source);
    this.start = source.start.clone(); this.end = source.end.clone(); this.full = source.full;
    return this;
  }
}
function appendArc(path, curve, x, y) {
  curve.start = path.currentPath.currentPoint.clone();
  curve.end = new Vector2(x,y);
  curve.full = curve.start.x === x && curve.start.y === y;
  path.currentPath.add(curve).currentPoint.set(x,y);
}

// SVG endpoint-to-center conversion in the ellipse's local coordinate system.
function arcTo(path, x0, y0, rx, ry, degrees, large, sweep, x, y) {
  if (x === x0 && y === y0) return;
  if (!rx || !ry) { path.lineTo(x,y); return; }
  rx = Math.abs(rx); ry = Math.abs(ry);
  const phi = degrees*radians, c = Math.cos(phi), s = Math.sin(phi);
  const u = (c*(x0-x)+s*(y0-y))/2, v = (c*(y0-y)-s*(x0-x))/2;
  const lambda = (u/rx)**2 + (v/ry)**2;
  if (lambda > 1) { rx *= Math.sqrt(lambda); ry *= Math.sqrt(lambda); }
  const factor = (large === sweep ? -1 : 1) * Math.sqrt(Math.max(0, 1/lambda-1));
  const cx = factor*rx*v/ry, cy = -factor*ry*u/rx;
  const from = Math.atan2((v-cy)/ry, (u-cx)/rx), to = Math.atan2((-v-cy)/ry, (-u-cx)/rx);
  appendArc(path,new SVGArc((x0+x)/2+c*cx-s*cy, (y0+y)/2+s*cx+c*cy, rx, ry, from, to, !sweep, phi),x,y);
}

function svgPath(data) {
  const path = new ShapePath();
  const numeric = new RegExp(numberPattern.source, 'y');
  let i = 0, cmd, last, x = 0, y = 0, startX, startY, cx, cy;
  function skip() { while (i < data.length && /[\s,]/.test(data[i])) i++; }
  function read(flag = false) {
    skip();
    if (flag && (data[i] === '0' || data[i] === '1')) return Number(data[i++]);
    numeric.lastIndex = i;
    const m = numeric.exec(data);
    if (!m || flag) throw new Error(`SVGLoader: invalid path parameter at ${i}`);
    i = numeric.lastIndex;
    return Number(m[0]);
  }
  while (true) {
    skip();
    if (i === data.length) break;
    if (/[a-z]/i.test(data[i])) cmd = data[i++];
    if (!cmd) throw new Error(`SVGLoader: missing path command at ${i}`);
    const op = cmd.toUpperCase(), rel = op !== cmd;
    const X = () => read() + (rel ? x : 0), Y = () => read() + (rel ? y : 0);
    if (op !== 'M' && !path.currentPath) throw new Error('SVGLoader: path must begin with moveto');
    if (last === 'Z' && op !== 'M' && op !== 'Z') path.moveTo(x,y);
    let nx = x, ny = y;
    switch (op) {
      case 'M':
        path.moveTo(startX = nx = X(), startY = ny = Y());
        cmd = rel ? 'l' : 'L'; break;
      case 'L': path.lineTo(nx = X(), ny = Y()); break;
      case 'H': path.lineTo(nx = X(), y); break;
      case 'V': path.lineTo(x, ny = Y()); break;
      case 'C': case 'S': {
        const reflect = last === 'C' || last === 'S';
        const ax = op === 'C' ? X() : reflect ? 2*x-cx : x;
        const ay = op === 'C' ? Y() : reflect ? 2*y-cy : y;
        path.bezierCurveTo(ax, ay, cx = X(), cy = Y(), nx = X(), ny = Y()); break;
      }
      case 'Q': case 'T': {
        const reflect = last === 'Q' || last === 'T';
        cx = op === 'Q' ? X() : reflect ? 2*x-cx : x;
        cy = op === 'Q' ? Y() : reflect ? 2*y-cy : y;
        path.quadraticCurveTo(cx, cy, nx = X(), ny = Y()); break;
      }
      case 'A': arcTo(path, x, y, read(), read(), read(), read(true), read(true), nx = X(), ny = Y()); break;
      case 'Z':
        path.currentPath.closePath(); path.currentPath.autoClose = true;
        path.currentPath.currentPoint.set(nx = startX, ny = startY);
        cmd = null; break;
      default: throw new Error(`SVGLoader: unknown path command ${cmd}`);
    }
    last = op; x = nx; y = ny;
  }
  return path;
}

function svgPrimitive({ nodeName, attributes: a }, length) {
  const path = new ShapePath(), X = key => length(a[key]), Y = key => length(a[key], 1);
  switch (nodeName) {
    case 'path': return svgPath(a.d ?? '');
    case 'line': return path.moveTo(X('x1'),Y('y1')).lineTo(X('x2'),Y('y2'));
    case 'polygon': case 'polyline': {
      const p = numbers(a.points);
      if (p.length < 4) return;
      path.moveTo(p[0],p[1]);
      for (let i = 2; i+1 < p.length; i += 2) path.lineTo(p[i],p[i+1]);
      if (nodeName === 'polygon') { path.currentPath.closePath(); path.currentPath.autoClose = true; }
      return path;
    }
    case 'circle': case 'ellipse': {
      const x = X('cx'), y = Y('cy'), rx = X(nodeName === 'circle' ? 'r' : 'rx'), ry = nodeName === 'circle' ? rx : Y('ry');
      if (rx <= 0 || ry <= 0) return;
      path.moveTo(x+rx,y);
      appendArc(path,new SVGArc(x,y,rx,ry,0,tau,false),x+rx,y);
      path.currentPath.autoClose = true;
      return path;
    }
    case 'rect': {
      const x = X('x'), y = Y('y'), w = X('width'), h = Y('height');
      if (w <= 0 || h <= 0) return;
      const rx = Math.min(w/2, Math.max(0, a.rx == null ? Y('ry') : X('rx')));
      const ry = Math.min(h/2, Math.max(0, a.ry == null ? X('rx') : Y('ry')));
      if (!rx || !ry) return svgPath(`M${x} ${y}h${w}v${h}h${-w}z`);
      const corner = `a${rx} ${ry} 0 0 1 `;
      return svgPath(`M${x+rx} ${y}h${w-2*rx}${corner}${rx} ${ry}v${h-2*ry}${corner}${-rx} ${ry}` +
        `h${2*rx-w}${corner}${-rx} ${-ry}v${2*ry-h}${corner}${rx} ${-ry}z`);
    }
  }
}

function transformPath(path, [a,b,c,d,e,f]) {
  const apply = p => p.set(a*p.x+c*p.y+e, b*p.x+d*p.y+f);
  for (const part of path.subPaths) {
    apply(part.currentPoint);
    for (const curve of part.curves) {
      if (!curve.isEllipseCurve) {
        for (const key of ['v0','v1','v2','v3']) if (curve[key]) apply(curve[key]);
        continue;
      }
      apply(curve.start); apply(curve.end);
      // Diagonalize B B^T for the transformed ellipse basis B. The remaining
      // right rotation/reflection changes the parameter angles and sweep.
      const { aRotation: phi, xRadius: rx, yRadius: ry, aX, aY } = curve;
      const cos = Math.cos(phi), sin = Math.sin(phi);
      const u = rx*(a*cos+c*sin), v = rx*(b*cos+d*sin), w = ry*(c*cos-a*sin), z = ry*(d*cos-b*sin);
      const angle = Math.atan2(2*(u*v+w*z), u*u+w*w-v*v-z*z)/2;
      const ca = Math.cos(angle), sa = Math.sin(angle), sign = a*d-b*c < 0 ? -1 : 1;
      const m = ca*u+sa*v, n = ca*w+sa*z, shift = Math.atan2(n,m);
      curve.aX = a*aX+c*aY+e; curve.aY = b*aX+d*aY+f;
      curve.xRadius = Math.hypot(m,n); curve.yRadius = Math.hypot(ca*v-sa*u,ca*z-sa*w);
      curve.aRotation = angle;
      curve.aStartAngle = sign*(curve.aStartAngle-shift);
      curve.aEndAngle = sign*(curve.aEndAngle-shift);
      if (sign < 0) curve.aClockwise = !curve.aClockwise;
    }
  }
}

function containsPoint(ring, point) {
  let inside = false;
  for (let i = 0, j = ring.length-1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a.y > point.y) !== (b.y > point.y) && point.x < a.x+(point.y-a.y)*(b.x-a.x)/(b.y-a.y)) inside = !inside;
  }
  return inside;
}

function filledShapes(path) {
  const evenOdd = path.userData?.style?.fillRule === 'evenodd', shapes = [];
  const rings = path.subPaths.map(part => {
    const points = part.getPoints(24);
    return { part, points, area: ShapeUtils.area(points) };
  }).filter(r => r.area).sort((a,b) => Math.abs(b.area)-Math.abs(a.area));
  // Only transitions between zero and nonzero winding create a boundary.
  for (let i = 0; i < rings.length; i++) {
    const ring = rings[i];
    let parent;
    for (let j = i-1; j >= 0; j--) {
      if (containsPoint(rings[j].points, ring.points[0])) { parent = rings[j]; break; }
    }
    const outside = parent?.winding ?? 0;
    ring.winding = evenOdd ? 1-outside : outside + Math.sign(ring.area);
    ring.owner = parent?.owner;
    if (!outside && ring.winding) {
      const shape = new Shape();
      shape.curves = ring.part.curves; shape.autoClose = ring.part.autoClose;
      shape.currentPoint.copy(ring.part.currentPoint);
      shapes.push(shape); ring.owner = shape;
    } else if (outside && !ring.winding) ring.owner.holes.push(ring.part);
  }
  return shapes;
}

// Offset each segment on both sides, intersect adjacent edges at joins, then
// triangulate. Bevel and round joins share the inner corner with both strips.
function strokeGeometry(points, style, divisions, minDistance) {
  const radius = style.strokeWidth/2, p = [];
  const distance = (a,b) => Math.hypot(a.x-b.x, a.y-b.y);
  for (const pt of points) if (!p.length || distance(pt,p.at(-1)) > minDistance) p.push(pt);
  if (!(radius > 0) || p.length < 2) return null;
  const closed = p.length > 2 && distance(p[0],p.at(-1)) <= minDistance;
  if (closed) p.pop();
  const pos = [], uv = [], normals = [], edges = [];
  function triangle(a,b,c) {
    const area = (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    if (!area) return;
    for (const v of area < 0 ? [a,c,b] : [a,b,c]) {
      pos.push(v.x,v.y,0); normals.push(0,0,1); uv.push(v.u,v.v);
    }
  }
  function fan(pivot, center, from, to, sweep) {
    const count = Math.max(1, Math.ceil(Math.abs(sweep)*divisions/Math.PI));
    const start = Math.atan2(from.y-center.y, from.x-center.x);
    let last = from;
    for (let i = 1; i <= count; i++) {
      const t = i/count, a = start+sweep*t;
      const next = i === count ? to : { x:center.x+radius*Math.cos(a), y:center.y+radius*Math.sin(a),
        u:from.u+t*(to.u-from.u), v:from.v+t*(to.v-from.v) };
      triangle(pivot,last,next); last = next;
    }
  }
  let length = 0;
  for (let i = 0; i < p.length-(closed ? 0 : 1); i++) {
    const a = p[i], b = p[(i+1)%p.length], len = distance(a,b);
    const dx = (b.x-a.x)/len, dy = (b.y-a.y)/len;
    const pair = (pt,u) => [1,-1].map((s,v) => ({ x:pt.x-s*dy*radius, y:pt.y+s*dx*radius, u, v }));
    edges.push({ dx, dy, len, start:pair(a,length), end:pair(b,length+len) });
    length += len;
  }
  for (const edge of edges) for (const v of [...edge.start,...edge.end]) v.u /= length;
  for (let i = closed ? 0 : 1; i < edges.length; i++) {
    const prev = edges.at(i-1), next = edges[i], center = p[i];
    const cross = prev.dx*next.dy-prev.dy*next.dx, dot = prev.dx*next.dx+prev.dy*next.dy;
    if (1+dot < 1e-10) {
      if (style.strokeLineJoin === 'round') fan({ ...center, u:prev.end[0].u, v:.5 }, center, prev.end[1], prev.end[0], Math.PI);
      continue;
    }
    const mx = -(prev.dy+next.dy)/(1+dot), my = (prev.dx+next.dx)/(1+dot);
    const inner = cross >= 0 ? 0 : 1, outer = 1-inner;
    function meet(side, scale) {
      const offset = scale*(side ? -radius : radius);
      for (const v of [prev.end[side],next.start[side]]) {
        v.x = center.x+offset*mx; v.y = center.y+offset*my;
      }
    }
    const inset = radius*Math.abs(cross)/(1+dot);
    meet(inner, inset ? Math.min(1, prev.len/inset, next.len/inset) : 1);
    if (style.strokeLineJoin === 'miter' && Math.hypot(mx,my) <= style.strokeMiterLimit) meet(outer,1);
    else if (style.strokeLineJoin === 'round') fan(prev.end[inner],center,prev.end[outer],next.start[outer],Math.atan2(cross,dot));
    else triangle(prev.end[inner],prev.end[outer],next.start[outer]);
  }
  if (!closed) {
    for (const sign of [-1,1]) {
      const start = sign < 0, edge = start ? edges[0] : edges.at(-1), pair = start ? edge.start : edge.end;
      const center = start ? p[0] : p.at(-1);
      if (style.strokeLineCap === 'square') {
        for (const v of pair) { v.x += sign*radius*edge.dx; v.y += sign*radius*edge.dy; }
      } else if (style.strokeLineCap === 'round') {
        fan({ x:center.x, y:center.y, u:pair[0].u, v:.5 },center,pair[0],pair[1],-sign*Math.PI);
      }
    }
  }
  for (const { start:[a,b], end:[c,d] } of edges) { triangle(a,b,c); triangle(b,d,c); }
  return new BufferGeometry().setAttribute('position', new Float32BufferAttribute(pos,3))
    .setAttribute('normal', new Float32BufferAttribute(normals,3)).setAttribute('uv', new Float32BufferAttribute(uv,2));
}

export class SVGLoader extends Loader {
  defaultDPI = 90;
  defaultUnit = 'px';
  load(url, onLoad, onProgress, onError) {
    return this._file('text').load(url, text => onLoad?.(this.parse(text)), onProgress, onError);
  }
  parse(text) {
    const { xml, rules } = svgTree(text), paths = [];
    const dpi = this.defaultDPI, units = { px:1, in:dpi, mm:dpi/25.4, cm:dpi/2.54, pt:dpi/72, pc:dpi/6 };
    const visit = (node, parent, matrix, size) => {
      const a = node.attributes;
      if (['defs','style','clipPath','mask','symbol','script','metadata'].includes(node.nodeName)) return;
      const length = (value, axis = 0) => {
        if (!value) return 0;
        if (value.endsWith('%')) return parseFloat(value)*size[axis]/100;
        const unit = value.match(/[a-z]+$/i)?.[0] ?? 'px';
        return parseFloat(value)*(units[unit] ?? 1)/(units[this.defaultUnit] ?? 1);
      };
      const style = svgStyle(node,parent,rules,length);
      if (style.display === 'none') return;
      let local = compose2(matrix,svgTransform(a.transform));
      if (node.nodeName === 'svg') {
        local = compose2(local,viewport(a,length));
        const box = numbers(a.viewBox);
        size = [box[2] ?? length(a.width),box[3] ?? length(a.height,1)];
      }
      if (style.visibility !== 'hidden' && style.visibility !== 'collapse') {
        const path = svgPrimitive(node,length);
        if (path?.subPaths.length) {
          transformPath(path,local);
          const paint = style.fill === 'currentColor' ? style.color : style.fill;
          if (paint !== 'none' && !paint.startsWith('url(')) path.color = svgColor(paint);
          path.userData = { node, style };
          paths.push(path);
        }
      }
      for (const child of node.children) visit(child,style,local,size);
    };
    const defaults = { ...SVGLoader.getStrokeStyle(1,'none'), stroke:'none', fill:'#000', color:'black', fillRule:'nonzero',
      opacity:1, fillOpacity:1, strokeOpacity:1, visibility:'visible' };
    visit(xml,defaults,identity2,[0,0]);
    return { paths, xml };
  }
  static createShapes(path) { return filledShapes(path); }
  static getStrokeStyle(width = 1, color = '#000', lineJoin = 'miter', lineCap = 'butt', miterLimit = 4) {
    return { strokeWidth:width, strokeColor:color, strokeLineJoin:lineJoin, strokeLineCap:lineCap, strokeMiterLimit:miterLimit };
  }
  static pointsToStroke(points, style, arcDivisions = 12, minDistance = .001) {
    return strokeGeometry(points, { ...SVGLoader.getStrokeStyle(), ...style }, Math.max(2,arcDivisions), Math.max(0,minDistance));
  }
}

// FBX ------------------------------------------------------------------------
// FBX stores each compressed numeric array as one zlib member. Parsing must be
// synchronous, including in browsers. The property header gives an exact output
// size, so there is no growing window or unbounded output buffer.
function inflateArray(bytes, size) {
  const fail = () => { throw new Error('FBXLoader: invalid compressed array'); };
  if (bytes.length < 8 || (bytes[0]&15) !== 8 || (bytes[0]>>4) > 7 || (bytes[1]&32) ||
      ((bytes[0]<<8)+bytes[1])%31 || size > bytes.length*1032) fail();
  const output = new Uint8Array(size), limit = (bytes.length-4)*8;
  let bit = 16, out = 0;
  function read(n) {
    const i = Math.floor(bit/8), shift = bit%8;
    bit += n;
    if (bit > limit) fail();
    return ((bytes[i] | bytes[i+1]<<8 | bytes[i+2]<<16) >>> shift) & ((1<<n)-1);
  }
  // Canonical Huffman codes are transmitted MSB first (unlike extra bits).
  function decoder(lengths) {
    const count = new Uint16Array(16), first = new Uint16Array(16), offset = new Uint16Array(16), symbols = [];
    for (const n of lengths) if (n) count[n]++;
    for (let n = 1; n <= 15; n++) {
      first[n] = (first[n-1]+count[n-1])*2;
      if (first[n]+count[n] > 1<<n) fail();
      offset[n] = symbols.length;
      for (let i = 0; i < lengths.length; i++) if (lengths[i] === n) symbols.push(i);
    }
    return () => {
      let code = 0;
      for (let n = 1; n <= 15; n++) {
        code = code*2+read(1);
        const i = code-first[n];
        if (i >= 0 && i < count[n]) return symbols[offset[n]+i];
      }
      fail();
    };
  }
  function tables(type) {
    if (type === 1) return [decoder(Array.from({length:288}, (_,i) => i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8)),
      decoder(Array(32).fill(5))];
    const literals = read(5)+257, distances = read(5)+1, n = read(4)+4;
    const order = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15], codes = Array(19).fill(0);
    for (let i = 0; i < n; i++) codes[order[i]] = read(3);
    const next = decoder(codes), lengths = [];
    while (lengths.length < literals+distances) {
      const symbol = next();
      if (symbol < 16) lengths.push(symbol);
      else {
        if (symbol === 16 && !lengths.length) fail();
        const repeat = symbol === 16 ? read(2)+3 : symbol === 17 ? read(3)+3 : read(7)+11;
        const value = symbol === 16 ? lengths.at(-1) : 0;
        for (let i = 0; i < repeat; i++) lengths.push(value);
      }
    }
    if (lengths.length !== literals+distances || !lengths[256]) fail();
    return [decoder(lengths.slice(0,literals)),decoder(lengths.slice(literals))];
  }
  const bases = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
  let final;
  do {
    final = read(1);
    const type = read(2);
    if (type === 3) fail();
    if (type === 0) {
      bit = Math.ceil(bit/8)*8;
      const len = read(16);
      if ((len ^ read(16)) !== 65535 || out+len > size || bit+len*8 > limit) fail();
      output.set(bytes.subarray(bit/8,bit/8+len),out);
      out += len; bit += 8*len;
      continue;
    }
    const [literal, distance] = tables(type);
    for (;;) {
      const code = literal();
      if (code === 256) break;
      if (code < 256) {
        if (out >= size) fail();
        output[out++] = code;
        continue;
      }
      if (code > 285) fail();
      const index = code-257, length = bases[index]+read(index === 28 ? 0 : Math.max(0,(index>>2)-1));
      const dist = distance(), extra = (dist>>1)-1;
      const back = dist < 4 ? dist+1 : ((2+(dist&1))<<extra)+1+read(extra);
      if (dist > 29 || back > out || out+length > size) fail();
      for (let i = 0; i < length; i++,out++) output[out] = output[out-back];
    }
  } while (!final);
  if (out !== size || Math.ceil(bit/8) !== bytes.length-4) fail();
  let a = 1, b = 0;
  for (const byte of output) { a = (a+byte)%65521; b = (b+a)%65521; }
  if (new DataView(bytes.buffer,bytes.byteOffset).getUint32(bytes.length-4) !== b*65536+a) fail();
  return output;
}

const utf8 = new TextDecoder();
const binaryMagic = 'Kaydara FBX Binary  \0';
const arrayTypes = { d:[Float64Array,'getFloat64'], f:[Float32Array,'getFloat32'], i:[Int32Array,'getInt32'],
  l:[Float64Array,'getBigInt64'], b:[Uint8Array,'getUint8'], c:[Uint8Array,'getUint8'] };

function binaryFBX(bytes) {
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let cursor = 23;
  function take(n) {
    const pos = cursor;
    cursor += n;
    if (cursor > bytes.length) throw new Error('FBXLoader: truncated binary data');
    return pos;
  }
  const u32 = () => view.getUint32(take(4),true);
  const version = u32(), wide = version >= 7500, header = wide ? 25 : 13;
  const offset = wide ? () => Number(view.getBigUint64(take(8),true)) : u32;
  const byte = () => view.getUint8(take(1));
  const block = n => bytes.subarray(take(n),cursor);
  function property() {
    const type = String.fromCharCode(byte());
    switch (type) {
      case 'C': case 'B': return !!byte();
      case 'Y': return view.getInt16(take(2),true);
      case 'I': return view.getInt32(take(4),true);
      case 'F': return view.getFloat32(take(4),true);
      case 'D': return view.getFloat64(take(8),true);
      case 'L': {
        const value = view.getBigInt64(take(8),true);
        return Number.isSafeInteger(Number(value)) ? Number(value) : String(value);
      }
      case 'R': return block(u32());
      case 'S': return utf8.decode(block(u32()));
    }
    if (!arrayTypes[type]) throw new Error(`FBXLoader: unsupported property type ${type}`);
    const [Type, getter] = arrayTypes[type], count = u32(), encoding = u32(), length = u32();
    const stride = Type.BYTES_PER_ELEMENT, size = count*stride;
    if (encoding > 1 || (!encoding && length && length !== size)) throw new Error('FBXLoader: invalid property array');
    const source = encoding ? inflateArray(block(length),size) : block(size);
    const data = new DataView(source.buffer,source.byteOffset,source.byteLength), result = new Type(count);
    for (let i = 0; i < count; i++) result[i] = Number(data[getter](i*stride,true));
    return result;
  }
  function nodes(limit, depth) {
    const children = [];
    if (depth > 512) throw new Error('FBXLoader: excessive node depth');
    while (cursor+header <= limit) {
      const end = offset(), count = offset(), length = offset(), n = byte();
      if (!end) break; // null record (footer follows the root record)
      const name = utf8.decode(block(n)), stop = cursor+length;
      if (end > limit || stop > end || count > length) throw new Error('FBXLoader: invalid node bounds');
      const props = [];
      for (let i = 0; i < count; i++) props.push(property());
      if (cursor !== stop) throw new Error('FBXLoader: invalid property list length');
      children.push({ name, props, children:nodes(end,depth+1) });
      cursor = end;
    }
    return children;
  }
  return { children:nodes(bytes.length,0) };
}

// The ASCII grammar uses comma-separated property lists and braces. Detect the
// next name by its colon, not newline: arrays may wrap and nodes may share lines.
function asciiFBX(text) {
  const lex = /;[^\r\n]*|"(?:[^"\\]|\\.)*"|[{}:,]|[^\s{}:,";]+/g;
  function token() {
    let match;
    do { match = lex.exec(text); } while (match?.[0][0] === ';');
    return match?.[0];
  }
  let current = token(), next = token();
  function advance() {
    const value = current;
    current = next; next = current == null ? undefined : token();
    return value;
  }
  function value(raw) {
    if (raw[0] === '"') return raw.slice(1,-1).replace(/\\(["\\])/g, '$1');
    const num = Number(raw);
    return !Number.isFinite(num) || (Number.isInteger(num) && !Number.isSafeInteger(num)) ? raw : num;
  }
  function nodes(depth) {
    if (depth > 512) throw new Error('FBXLoader: excessive node depth');
    const children = [];
    while (current != null && current !== '}') {
      if (current === ',') { advance(); continue; }
      const name = advance();
      if (advance() !== ':') throw new Error(`FBXLoader: expected ':' after ${name}`);
      const props = [];
      while (current != null && current !== '}' && current !== '{' && next !== ':') {
        const item = advance();
        if (item !== ',') props.push(value(item));
      }
      let nested = [];
      if (current === '{') {
        advance(); nested = nodes(depth+1);
        if (advance() !== '}') throw new Error('FBXLoader: unterminated node');
      }
      children.push({ name, props, children:nested });
    }
    return children;
  }
  return { children:nodes(0) };
}

const child = (node, name) => node?.children.find(n => n.name === name);
const field = (node, name) => child(node,name)?.props[0];
function arrayField(node, name) {
  const entry = child(node,name);
  if (!entry) return [];
  if (ArrayBuffer.isView(entry.props[0])) return entry.props[0];
  return child(entry,'a')?.props ?? entry.props;
}
function propertyTable(node) {
  const entries = new Map();
  for (const p of (child(node,'Properties70') ?? child(node,'Properties60'))?.children ?? []) {
    const data = p.props.slice(p.name === 'P' ? 4 : 3);
    entries.set(p.props[0],data.length > 1 ? data : data[0]);
  }
  for (const p of node.children) {
    if (!entries.has(p.name) && p.props.length) entries.set(p.name,p.props.length > 1 ? p.props : p.props[0]);
  }
  return (name, fallback) => entries.get(name) ?? entries.get(name.replaceAll(' ','_')) ?? fallback;
}

function fbxMaterial(node) {
  const get = propertyTable(node);
  const color = (key,fallback) => {
    const v = get(`${key}Color`,get(key));
    return v?.length >= 3 ? new Color(Number(v[0]),Number(v[1]),Number(v[2])) : new Color(fallback);
  };
  const opacity = Math.min(1,Math.max(0,Number(get('Opacity',1-Number(get('TransparencyFactor',0))))));
  const params = { name:node.label, color:color('Diffuse',0xcccccc), emissive:color('Emissive',0),
    emissiveIntensity:Number(get('EmissiveFactor',1)), opacity, transparent:opacity < 1 };
  if (String(get('ShadingModel',node.kind)).toLowerCase() === 'lambert') return new MeshLambertMaterial(params);
  return new MeshPhongMaterial({ ...params, specular:color('Specular',0x111111), shininess:Number(get('Shininess',get('ShininessExponent',30))) });
}

function layerReader(layer, name, width, indexNames) {
  const data = arrayField(layer,name);
  if (!data.length) return null;
  const map = field(layer,'MappingInformationType'), reference = field(layer,'ReferenceInformationType');
  const indexed = reference === 'IndexToDirect' || reference === 'Index';
  const indices = indexed ? indexNames.map(key => arrayField(layer,key)).find(a => a.length) : null;
  return (control, corner, polygon, out) => {
    let i = map === 'ByVertice' || map === 'ByVertex' || map === 'ByControlPoint' ? control :
      map === 'ByPolygon' ? polygon : map === 'AllSame' ? 0 : corner;
    if (indices) i = indices[i];
    if (width === 1) return data[i] ?? 0;
    if (!(i >= 0 && (i+1)*width <= data.length)) throw new Error(`FBXLoader: ${name} index out of bounds`);
    for (let k = 0; k < Math.min(3,width); k++) out.push(data[i*width+k]);
  };
}

function skinData(skin) {
  const clusters = skin.inputs.filter(c => c.kind === 'Cluster');
  const influences = new Map(), links = [];
  for (const cluster of clusters) {
    const bone = cluster.inputs.find(c => c.name === 'Model');
    if (!bone) continue;
    const indices = arrayField(cluster,'Indexes'), weights = arrayField(cluster,'Weights');
    const slot = links.length;
    links.push({ bone, matrix:arrayField(cluster,'TransformLink') });
    for (let i = 0; i < indices.length; i++) {
      if (!(weights[i] > 0)) continue;
      if (!influences.has(indices[i])) influences.set(indices[i],[]);
      influences.get(indices[i]).push({ slot, weight:weights[i] });
    }
  }
  for (const list of influences.values()) {
    list.sort((a,b) => b.weight-a.weight);
    list.length = Math.min(list.length,4);
    const sum = list.reduce((n,v) => n+v.weight,0);
    for (const v of list) v.weight /= sum;
  }
  return { links, influences, bind:arrayField(clusters[0],'Transform') };
}

function fbxGeometry(node, skin) {
  const geometry = new BufferGeometry();
  geometry.name = node.label;
  const vertices = arrayField(node,'Vertices'), polygonIndices = arrayField(node,'PolygonVertexIndex');
  const position = [], layers = [], skinIndex = [], skinWeight = [];
  const material = layerReader(child(node,'LayerElementMaterial'),'Materials',1,[]);
  function addLayer(layer, property, attribute, size, indexNames) {
    const read = layerReader(layer,property,size,indexNames);
    if (read) layers.push({ read, attribute, size:Math.min(3,size), data:[] });
  }
  addLayer(child(node,'LayerElementNormal'),'Normals','normal',3,['NormalsIndex','NormalIndex']);
  addLayer(child(node,'LayerElementColor'),'Colors','color',4,['ColorIndex','ColorsIndex']);
  node.children.filter(n => n.name === 'LayerElementUV').forEach((uv,i) => addLayer(uv,'UV',`uv${i || ''}`,2,['UVIndex']));
  let first = 0, polygon = 0;
  const controlPoint = i => polygonIndices[i] < 0 ? -polygonIndices[i]-1 : polygonIndices[i];
  function emit(corner) {
    const control = controlPoint(corner), j = control*3;
    if (j < 0 || j+2 >= vertices.length) throw new Error('FBXLoader: invalid control point index');
    position.push(vertices[j],vertices[j+1],vertices[j+2]);
    for (const layer of layers) layer.read(control,corner,polygon,layer.data);
    if (skin) {
      const list = skin.influences.get(control);
      for (let k = 0; k < 4; k++) {
        skinIndex.push(list?.[k]?.slot ?? 0);
        skinWeight.push(list?.[k]?.weight ?? (!list && k === 0 ? 1 : 0));
      }
    }
  }
  for (let i = 0; i < polygonIndices.length; i++) {
    if (polygonIndices[i] >= 0) continue;
    const start = position.length/3;
    for (let j = first+1; j < i; j++) { emit(first); emit(j); emit(j+1); }
    if (material && position.length/3 > start) {
      const index = Math.max(0,material(controlPoint(first),first,polygon)), last = geometry.groups.at(-1);
      if (last?.materialIndex === index) last.count = position.length/3-last.start;
      else geometry.addGroup(start,position.length/3-start,index);
    }
    first = i+1; polygon++;
  }
  if (first !== polygonIndices.length) throw new Error('FBXLoader: incomplete polygon');
  geometry.setAttribute('position',new Float32BufferAttribute(position,3));
  for (const layer of layers) geometry.setAttribute(layer.attribute,new Float32BufferAttribute(layer.data,layer.size));
  if (!geometry.attributes.normal) geometry.computeVertexNormals();
  if (skin) {
    geometry.setAttribute('skinIndex',new Uint16BufferAttribute(skinIndex,4));
    geometry.setAttribute('skinWeight',new Float32BufferAttribute(skinWeight,4));
  }
  return geometry;
}

const axes = [new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1)];
const rotationOrders = ['XYZ','XZY','YZX','YXZ','ZXY','ZYX'];
function fbxRotation(degrees, order = 0) {
  const rotation = new Quaternion(), step = new Quaternion();
  // FBX uses extrinsic axes. Apply the first rotation on the right.
  for (const ch of [...(rotationOrders[order] ?? 'XYZ')].reverse()) {
    const i = 'XYZ'.indexOf(ch);
    rotation.multiply(step.setFromAxisAngle(axes[i],degrees[i]*radians));
  }
  return rotation;
}
function modelTransform(node) {
  const get = propertyTable(node), identity = [0,0,0];
  const pre = fbxRotation(get('PreRotation',identity)), post = fbxRotation(get('PostRotation',identity));
  post.set(-post.x,-post.y,-post.z,post.w);
  return { position:get('Lcl Translation',identity), rotation:get('Lcl Rotation',identity), scale:get('Lcl Scaling',[1,1,1]),
    quaternion:angles => pre.clone().multiply(fbxRotation(angles,get('RotationOrder',0))).multiply(post).normalize() };
}

const tickRate = 46186158000;
function fbxTrack(curveNode, target, property) {
  const channels = [], keys = new Set();
  for (const curve of curveNode.inputs) {
    if (curve.name !== 'AnimationCurve') continue;
    const axis = 'XYZ'.indexOf(curve.outputs.find(c => c.node === curveNode)?.property?.at(-1));
    const times = arrayField(curve,'KeyTime'), values = arrayField(curve,'KeyValueFloat');
    if (axis < 0 || !times.length || times.length !== values.length) continue;
    const seconds = Array.from(times,t => Number(t)/tickRate);
    for (const t of seconds) keys.add(t);
    let i = 0;
    channels[axis] = t => {
      while (i+1 < seconds.length && seconds[i+1] <= t) i++;
      if (t <= seconds[i] || i+1 === seconds.length) return Number(values[i]);
      return Number(values[i])+(values[i+1]-values[i])*(t-seconds[i])/(seconds[i+1]-seconds[i]);
    };
  }
  if (!keys.size) return;
  const transform = target.transform, rotation = property === 'quaternion';
  const base = rotation ? transform.rotation : transform[property];
  const times = [], values = [];
  let previous, previousTime;
  for (const time of [...keys].sort((a,b) => a-b)) {
    const v = base.map((n,i) => channels[i]?.(time) ?? n);
    if (rotation) {
      // Preserve full turns by splitting spans too wide for shortest-path slerp.
      const steps = previous ? Math.max(1,...v.map((angle,i) => Math.ceil(Math.abs(angle-previous[i])/180))) : 1;
      if (steps > 65536) throw new Error('FBXLoader: invalid rotation span');
      for (let k = 1; k <= steps; k++) {
        const q = transform.quaternion(k === steps ? v : v.map((n,i) => previous[i]+(n-previous[i])*k/steps));
        const sign = values.length && values.at(-4)*q.x+values.at(-3)*q.y+values.at(-2)*q.z+values.at(-1)*q.w < 0 ? -1 : 1;
        values.push(sign*q.x,sign*q.y,sign*q.z,sign*q.w);
        times.push(k === steps ? time : previousTime+(time-previousTime)*k/steps);
      }
    } else { times.push(time); values.push(...v); }
    previous = v; previousTime = time;
  }
  const Track = rotation ? QuaternionKeyframeTrack : VectorKeyframeTrack;
  const track = new Track(`${target.object.name}.${property}`,times,values);
  track.target = target.object; track.property = property;
  return track;
}

function fbxAnimations(objects) {
  const stacks = objects.filter(o => o.name === 'AnimationStack'), clips = [];
  const properties = { T:'position', R:'quaternion', S:'scale', 'Lcl Translation':'position',
    'Lcl Rotation':'quaternion', 'Lcl Scaling':'scale' };
  const makeClip = (name,nodes) => {
    const tracks = [];
    for (const channel of nodes) {
      if (channel.name !== 'AnimationCurveNode') continue;
      for (const { node, property } of channel.outputs) {
        if (node.name !== 'Model') continue;
        const key = properties[property?.replaceAll('_',' ')] ?? properties[channel.label];
        if (!['position','quaternion','scale'].includes(key)) continue;
        const track = fbxTrack(channel,node,key);
        if (track) tracks.push(track);
      }
    }
    if (tracks.length) clips.push(new AnimationClip(name,-1,tracks));
  };
  for (const stack of stacks) {
    const nodes = stack.inputs.flatMap(n => n.name === 'AnimationLayer' ? n.inputs : [n]);
    makeClip(stack.label,nodes);
  }
  if (!stacks.length) makeClip('Default',objects);
  return clips;
}

function buildFBX(root) {
  const objects = child(root,'Objects')?.children;
  if (!objects) throw new Error('FBXLoader: missing Objects section');
  const byID = new Map(), group = new Group(), bindPoses = new Map();
  for (const node of objects) {
    const [id, name, kind] = node.props;
    const label = String(name ?? '').split('\0')[0].replace(/^.*::/,'');
    Object.assign(node,{ id, label, kind, inputs:[], outputs:[] });
    byID.set(id,node);
    if (node.name === 'Material') node.material = fbxMaterial(node);
    if (node.name === 'Pose' && kind === 'BindPose') {
      for (const pose of node.children.filter(c => c.name === 'PoseNode')) bindPoses.set(field(pose,'Node'),arrayField(pose,'Matrix'));
    }
  }
  for (const link of child(root,'Connections')?.children ?? []) {
    const [type,from,to,property] = link.props, src = byID.get(from), dest = byID.get(to);
    if (!src || !dest || (type !== 'OO' && type !== 'OP')) continue;
    src.outputs.push({ node:dest, property }); dest.inputs.push(src);
  }
  const models = objects.filter(o => o.name === 'Model'), names = new Set();
  for (const model of models) {
    const geometry = model.inputs.find(n => n.name === 'Geometry' && n.kind !== 'Shape');
    let object;
    if (model.kind === 'LimbNode' || model.kind === 'Root' || model.outputs.some(c => c.node.kind === 'Cluster')) {
      object = new Bone();
    } else if (geometry) {
      const skin = geometry.inputs.find(n => n.kind === 'Skin');
      if (skin) model.skin = skinData(skin);
      const geo = fbxGeometry(geometry,model.skin);
      const materials = model.inputs.filter(n => n.material).map(n => n.material);
      if (!materials.length) materials.push(new MeshPhongMaterial());
      if (geo.attributes.color) for (const material of materials) material.vertexColors = true;
      const MeshType = skin ? SkinnedMesh : Mesh;
      object = new MeshType(geo,materials.length === 1 ? materials[0] : materials);
    } else object = new Group();
    const name = PropertyBinding.sanitizeNodeName(model.label) || `Model_${model.id}`;
    object.name = names.has(name) ? `${name}_${model.id}` : name;
    names.add(object.name); object.ID = model.id;
    object.userData.originalName = model.label;
    const transform = model.transform = modelTransform(model);
    object.position.fromArray(transform.position); object.scale.fromArray(transform.scale);
    object.quaternion.copy(transform.quaternion(transform.rotation));
    model.object = object;
  }
  for (const model of models) {
    const parent = model.outputs.find(c => c.node.name === 'Model')?.node.object;
    (parent ?? group).add(model.object);
  }
  group.updateMatrixWorld();
  for (const { object, skin, id } of models) {
    if (!skin) continue;
    const bones = skin.links.map(link => link.bone.object);
    const inverses = skin.links.map(({ matrix, bone }) =>
      (matrix.length === 16 ? new Matrix4().fromArray(matrix) : bone.object.matrixWorld.clone()).invert());
    const bind = bindPoses.get(id) ?? skin.bind;
    object.bind(new Skeleton(bones,inverses),bind.length === 16 ? new Matrix4().fromArray(bind) : object.matrixWorld);
  }
  group.animations = fbxAnimations(objects);
  return group;
}

export class FBXLoader extends Loader {
  load(url, onLoad, onProgress, onError) {
    const path = this.resourcePath || this.path || LoaderUtils.extractUrlBase(url);
    return this._file().load(url, data => onLoad?.(this.parse(data,path)), onProgress, onError);
  }
  parse(buffer, path = '') {
    if (typeof buffer === 'string') return buildFBX(asciiFBX(buffer));
    const bytes = ArrayBuffer.isView(buffer) ? new Uint8Array(buffer.buffer,buffer.byteOffset,buffer.byteLength) : new Uint8Array(buffer);
    const binary = utf8.decode(bytes.subarray(0,binaryMagic.length)) === binaryMagic;
    return buildFBX(binary ? binaryFBX(bytes) : asciiFBX(utf8.decode(bytes)));
  }
}

// CSS renderers --------------------------------------------------------------
// A supplied element can come from an iframe or a small headless DOM. Only
// create nodes on demand; importing the loaders never requires a document.
function div(parent) {
  const doc = parent?.ownerDocument ?? globalThis.document;
  if (doc?.createElement) return doc.createElement('div');
  return {
    style:{}, children:[], parentNode:null,
    appendChild(element) {
      detach(element); this.children.push(element); element.parentNode = this;
      return element;
    },
    removeChild(element) {
      const i = this.children.indexOf(element);
      if (i >= 0) { this.children.splice(i,1); element.parentNode = null; }
      return element;
    },
  };
}
function detach(element) {
  if (element?.parentNode?.removeChild) element.parentNode.removeChild(element);
  else element?.remove?.();
}
function prepareElement(element, is3D) {
  element.style ??= {};
  Object.assign(element.style,{ position:'absolute', userSelect:'none' });
  if (is3D) element.style.pointerEvents = 'auto';
  element.setAttribute?.('draggable','false');
  return element;
}
function cloneElement(element) {
  if (element.cloneNode) return element.cloneNode(true);
  const copy = div(element);
  Object.assign(copy.style,element.style);
  for (const key of ['textContent','className','id']) if (key in element) copy[key] = element[key];
  for (const child of element.children ?? []) copy.appendChild(cloneElement(child));
  return copy;
}

class CSSObject extends Object3D {
  constructor(element, is3D) {
    super();
    this.element = prepareElement(element ?? div(),is3D);
    this.addEventListener('removed', () => this.traverse(o => {
      if (o.isCSS2DObject || o.isCSS3DObject) detach(o.element);
    }));
  }
  copy(source, recursive = true) {
    if (source === this) return this;
    detach(this.element);
    this.element = prepareElement(cloneElement(source.element),this.isCSS3DObject);
    for (const key of ['name','visible','matrixAutoUpdate','castShadow','receiveShadow','renderOrder','frustumCulled',
      'onBeforeRender','onAfterRender']) this[key] = source[key];
    for (const key of ['position','quaternion','scale','up','matrix','matrixWorld']) this[key].copy(source[key]);
    this.layers.mask = source.layers.mask; this.userData = { ...source.userData };
    if (this.center) this.center.copy(source.center);
    if (this.isCSS3DSprite) this.rotation2D = source.rotation2D;
    if (recursive) for (const child of source.children) this.add(child.clone());
    return this;
  }
  clone(recursive = true) { return new this.constructor().copy(this,recursive); }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    if (this.parent) this.parent.remove(this);
    else detach(this.element);
    this.dispatchEvent({ type:'dispose' });
  }
}

export class CSS2DObject extends CSSObject {
  isCSS2DObject = true;
  center = new Vector2(.5,.5);
  constructor(element) { super(element,false); }
}
export class CSS3DObject extends CSSObject {
  isCSS3DObject = true;
  constructor(element) { super(element,true); }
}
export class CSS3DSprite extends CSS3DObject {
  isCSS3DSprite = true;
  rotation2D = 0;
}

class CSSRenderer {
  constructor({ element } = {}) {
    this.domElement = element ?? div();
    this.domElement.style ??= {};
    this.domElement.style.overflow = 'hidden';
    this._attached = new Set();
    this._width = this._height = 0;
  }
  getSize() { return { width:this._width, height:this._height }; }
  setSize(width,height) {
    this._width = width; this._height = height;
    for (const element of [this.domElement,this._view,this._camera]) {
      if (element) Object.assign(element.style,{ width:`${width}px`, height:`${height}px` });
    }
  }
  _update(scene,camera) {
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.matrixWorldAutoUpdate !== false) camera.updateWorldMatrix(true,false);
  }
  _render(scene, camera, flag, container, transform) {
    const attached = new Set();
    const visit = (object, visible) => {
      visible = visible && object.visible;
      if (object[flag]) {
        const el = object.element;
        const draw = visible && !object.isDisposed && object.layers.test(camera.layers) && transform(object);
        el.style.display = draw ? '' : 'none';
        if (draw) {
          object.onBeforeRender?.(this,scene,camera);
          if (el.style.transform !== draw) el.style.transform = draw;
          if (el.parentNode !== container) container.appendChild(el);
          object.onAfterRender?.(this,scene,camera);
        }
        if (el.parentNode === container) attached.add(el);
      }
      for (const child of object.children) visit(child,visible);
    };
    visit(scene,true);
    // Also handle removal of an ordinary Group containing labels.
    for (const el of this._attached) if (!attached.has(el) && el.parentNode === container) detach(el);
    this._attached = attached;
  }
}

export class CSS2DRenderer extends CSSRenderer {
  render(scene,camera) {
    this._update(scene,camera);
    const eye = new Vector3().setFromMatrixPosition(camera.matrixWorld), clip = new Vector4(), ordered = [];
    this._render(scene,camera,'isCSS2DObject',this.domElement,object => {
      const e = object.matrixWorld.elements;
      clip.set(e[12],e[13],e[14],1).applyMatrix4(camera.matrixWorldInverse);
      const depth = -clip.z;
      // At large far/near ratios the Float32 projection rounds the far plane
      // substantially. Use view distance as well as homogeneous clip bounds.
      const eps = 1e-7*Math.max(1,Math.abs(e[12]),Math.abs(e[13]),Math.abs(e[14]),Math.abs(depth));
      if (depth < camera.near-eps || depth > camera.far+eps) return;
      clip.applyMatrix4(camera.projectionMatrix);
      const near = camera.depthClip === 'zero-to-one' ? 0 : -clip.w;
      if (clip.w <= 0 || clip.z < near-eps || clip.z > clip.w+eps) return;
      const x = (1+clip.x/clip.w)*this._width/2, y = (1-clip.y/clip.w)*this._height/2;
      const distance = (e[12]-eye.x)**2+(e[13]-eye.y)**2+(e[14]-eye.z)**2;
      ordered.push({ object, distance });
      return `translate(${-100*object.center.x}%,${-100*object.center.y}%) translate(${x}px,${y}px)`;
    });
    ordered.sort((a,b) => b.object.renderOrder-a.object.renderOrder || a.distance-b.distance);
    ordered.forEach(({object},i) => { object.element.style.zIndex = String(ordered.length-i); });
  }
}

function cssMatrix(matrix, camera) {
  // Flip the CSS Y axis on the left for the camera, on the right for a node.
  const values = matrix.toArray().map((v,i) => {
    if (Math.abs(v) < 1e-10) return 0;
    return (camera ? i%4 === 1 : i >= 4 && i < 8) ? -v : v;
  });
  return `matrix3d(${values.join(',')})`;
}
function billboard(sprite,camera) {
  const m = sprite.matrixWorld.elements, basis = camera.matrixWorld.elements;
  const right = new Vector3().fromArray(basis).normalize(), up = new Vector3().fromArray(basis,4).normalize();
  const forward = new Vector3().fromArray(basis,8).normalize();
  const c = Math.cos(sprite.rotation2D), s = Math.sin(sprite.rotation2D);
  const world = new Matrix4();
  const scale = i => Math.hypot(m[i],m[i+1],m[i+2]);
  right.clone().multiplyScalar(c).add(up.clone().multiplyScalar(s)).multiplyScalar(scale(0)).toArray(world.elements);
  up.multiplyScalar(c).sub(right.multiplyScalar(s)).multiplyScalar(scale(4)).toArray(world.elements,4);
  forward.multiplyScalar(scale(8)).toArray(world.elements,8);
  return world.setPosition(m[12],m[13],m[14]);
}

export class CSS3DRenderer extends CSSRenderer {
  constructor(parameters) {
    super(parameters);
    this._view = div(this.domElement); this._camera = div(this.domElement);
    this._view.style.transformOrigin = '0 0';
    Object.assign(this._camera.style,{ transformStyle:'preserve-3d', pointerEvents:'none' });
    this._view.appendChild(this._camera); this.domElement.appendChild(this._view);
  }
  render(scene,camera) {
    this._update(scene,camera);
    const w = this._width/2, h = this._height/2, projection = camera.projectionMatrix.elements;
    const view = camera.view?.enabled ? camera.view : null;
    const fov = Number((projection[5]*h*(view ? view.height/view.fullHeight : 1)).toPrecision(12));
    this._view.style.transform = view ? `translate(${-view.offsetX*this._width/view.width}px,${-view.offsetY*this._height/view.height}px) ` +
      `scale(${view.fullWidth/view.width},${view.fullHeight/view.height})` : '';
    let projectionCSS;
    if (camera.isOrthographicCamera) {
      const x = -(camera.right+camera.left)/2, y = (camera.top+camera.bottom)/2;
      projectionCSS = `scale(${fov}) translate(${x}px,${y}px)`;
    } else projectionCSS = `perspective(${fov}px) translateZ(${fov}px)`;
    const transform = `${projectionCSS} ${cssMatrix(camera.matrixWorldInverse,true)} translate(${w}px,${h}px)`;
    if (this._camera.style.transform !== transform) this._camera.style.transform = transform;
    this._render(scene,camera,'isCSS3DObject',this._camera,object => {
      const matrix = object.isCSS3DSprite ? billboard(object,camera) : object.matrixWorld;
      return `translate(-50%,-50%) ${cssMatrix(matrix,false)}`;
    });
  }
}
