// A typed expression DAG. Only the backend knows how a value is spelled or bound.
import { ShaderMaterial } from './shader_materials.mjs';
import { Color, Vector3 } from './scene.impl.mjs';
import { MAX_LIGHTS } from './renderer_common.mjs';

const width = t => /^(?:b?vec|mat)[234]$/.test(t) ? +t.at(-1) : 1;
const vector = n => n === 1 ? 'float' : `vec${n}`;
const matrix = t => t.startsWith('mat');
const logical = t => t === 'bool' || t.startsWith('bvec');
const types = {float:'f32',int:'i32',uint:'u32',bool:'bool',vec2:'vec2f',vec3:'vec3f',vec4:'vec4f',
  bvec2:'vec2<bool>',bvec3:'vec3<bool>',bvec4:'vec4<bool>',mat3:'mat3x3f',mat4:'mat4x4f'};

export class Node {
  isNode = true;
  constructor(nodeType,op,args = [],value) {
    if (!Object.hasOwn(types,nodeType)) throw new TypeError(`Unsupported node type: ${nodeType}`);
    this.nodeType = nodeType; this.op = op; this.args = args; this.value = value;
    // Only expressions depending on the current light belong inside the light loop.
    this.perLight = op === 'light' || (op !== 'sum' && args.some(a => a.perLight));
  }
  getNodeType() { return this.nodeType; }
  toVar() { return new Node(this.nodeType,'var',[this]); }
  swizzle(mask) {
    if (!/^(?:[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4})$/.test(mask)) throw new TypeError(`Invalid swizzle: ${mask}`);
    const xyzw = mask.replace(/[rgbastpq]/g,k => 'xyzw'['rgbastpq'.indexOf(k)%4]);
    if (matrix(this.nodeType) || [...xyzw].some(k => 'xyzw'.indexOf(k) >= width(this.nodeType))) {
      throw new TypeError(`${this.nodeType} has no .${mask}`);
    }
    const type = logical(this.nodeType) ? (mask.length === 1 ? 'bool' : `bvec${mask.length}`) : vector(mask.length);
    if (width(this.nodeType) === 1) return mask.length === 1 ? this : new Node(type,'construct',[this]);
    return new Node(type,'swizzle',[this],xyzw);
  }
}
export { Node as ShaderNode };
for (const mask of ['x','y','z','w','r','g','b','a','s','t','xy','yx','xz','yz','zw','rg','gb','ba','st','xyz','rgb','bgr','zyx','xyzw','rgba']) {
  Object.defineProperty(Node.prototype,mask,{get() { return this.swizzle(mask); }});
}

const arrayOf = v => v?.elements ?? v?.toArray?.() ?? (Array.isArray(v) || ArrayBuffer.isView(v) ? v : null);
function valueType(value) {
  if (typeof value === 'number') return 'float';
  if (typeof value === 'boolean') return 'bool';
  const n = arrayOf(value)?.length;
  if (n === 9 || n === 16) return n === 9 ? 'mat3' : 'mat4';
  if (n >= 2 && n <= 4) return vector(n);
  throw new TypeError('Expected a scalar, vector, color or matrix');
}
function node(value) {
  if (value instanceof Node) return value;
  const t = valueType(value);
  if (matrix(t)) return uniform(value,t);
  if (width(t) > 1) return construct(t,Array.from(arrayOf(value)));
  if (t === 'float' && !Number.isFinite(value)) throw new RangeError('Non-finite shader literal');
  return new Node(t,'literal',[],value);
}
function cast(value,t) {
  const a = node(value), from = a.nodeType;
  if (from === t) return a;
  if (matrix(from) || matrix(t)) throw new TypeError(`Cannot convert ${from} to ${t}`);
  const n = width(t), m = width(from);
  if (m > n) return cast(a.swizzle('xyzw'.slice(0,n)),t);
  if (n > 1 && m === 1) return new Node(t,'construct',[cast(a,logical(t) ? 'bool' : 'float')]);
  if (n > m) return construct(t,[a,...Array.from({length:n-m},(_,i) => i+m === 3 ? 1 : 0)]);
  if (logical(from) || logical(t)) {
    if (m !== 1) throw new TypeError(`Cannot convert ${from} to ${t}`);
    return logical(t) ? notEqual(a,cast(0,from)) : select(a,cast(1,t),cast(0,t));
  }
  return new Node(t,'construct',[a]);
}
function construct(t,values) {
  if (!values.length) return cast(0,t);
  if (values.length === 1) return cast(values[0],t);
  const args = values.map(value => {
    const a = node(value);
    return width(a.nodeType) === 1 ? cast(a,'float') : a;
  });
  if (args.some(a => matrix(a.nodeType) || logical(a.nodeType)) || args.reduce((n,a) => n+width(a.nodeType),0) !== width(t)) {
    throw new TypeError(`Invalid ${t}(${args.map(a => a.nodeType)})`);
  }
  return new Node(t,'construct',args);
}
export const float = (v=0) => cast(v,'float'), int = (v=0) => cast(v,'int'), uint = (v=0) => cast(v,'uint'), bool = (v=false) => cast(v,'bool');
export const vec2 = (...v) => construct('vec2',v), vec3 = (...v) => construct('vec3',v), vec4 = (...v) => construct('vec4',v);
export function color(r=0xffffff,g,b) {
  if (g !== undefined) return vec3(r,g,b);
  return vec3(typeof r === 'string' || typeof r === 'number' ? new Color(r) : r);
}
export function uniform(value,type = valueType(value)) { return new Node(type,'uniform',[],value); }
export function attribute(name,type = ({position:'vec3',normal:'vec3',uv:'vec2',color:'vec4'})[name] ?? 'float') {
  if (!name || logical(type) || matrix(type)) throw new TypeError(`Invalid vertex attribute: ${name}`);
  return new Node(type,'attribute',[],name);
}
export function varying(value) {
  const a = node(value);
  if (matrix(a.nodeType) || logical(a.nodeType)) throw new TypeError('Varyings must be numerical scalars or vectors');
  return new Node(a.nodeType,'varying',[a]);
}
export function texture(tex,coords=uv()) {
  if (!(tex?.isTexture || tex?.isRenderTarget) || tex.isCubeTexture || tex.isData3DTexture || tex.isDataArrayTexture) {
    throw new TypeError('texture() expects a 2D texture');
  }
  return new Node('vec4','texture',[vec2(coords)],tex);
}
export function Fn(fn) { return (...args) => node(fn(args.map(node))); }
// Value-producing branches. Evaluate the builders at graph construction, not at draw time.
export function If(condition,yes,no) {
  const build = f => typeof f === 'function' ? f() : f;
  const Else = other => select(condition,build(yes),build(other));
  return no === undefined ? {Else,ElseIf:(test,then) => ({Else:last => Else(If(test,then,last))})} : Else(no);
}

const arithmetic = {add:'+',sub:'-',mul:'*',div:'/',mod:'%'};
const comparisons = {lessThan:'<',lessThanEqual:'<=',greaterThan:'>',greaterThanEqual:'>=',equal:'==',notEqual:'!='};
function common(args,exact=false) {
  const t = args[0].nodeType;
  if (exact && args.every(a => a.nodeType === t)) return t;
  if (args.some(a => matrix(a.nodeType))) throw new TypeError('Incompatible matrix operands');
  return vector(Math.max(...args.map(a => width(a.nodeType))));
}
function binary(op,left,right) {
  const a = node(left), b = node(right), x = a.nodeType, y = b.nodeType;
  if (op === 'mul' && (matrix(x) || matrix(y))) {
    const t = matrix(x) ? x : y, v = matrix(x) ? y : x;
    if (v !== t && v !== vector(width(t)) && v !== 'float') throw new TypeError(`Cannot multiply ${x} by ${y}`);
    return new Node(v === 'float' ? t : v,op,[a,b]);
  }
  const cmp = Object.hasOwn(comparisons,op), t = common([a,b],true);
  if ((logical(t) && !['equal','notEqual'].includes(op)) || (matrix(t) && !['add','sub'].includes(op))) {
    throw new TypeError(`Invalid ${op} on ${t}`);
  }
  const result = cmp ? (width(t) === 1 ? 'bool' : `bvec${width(t)}`) : t;
  return new Node(result,op,[cast(a,t),cast(b,t)]);
}
const fold = op => (a,b,...more) => more.reduce((r,v) => binary(op,r,v),binary(op,a,b));
export const add = fold('add'), sub = fold('sub'), mul = fold('mul'), div = fold('div'), mod = fold('mod');
export const lessThan = (a,b) => binary('lessThan',a,b), lessThanEqual = (a,b) => binary('lessThanEqual',a,b),
  greaterThan = (a,b) => binary('greaterThan',a,b), greaterThanEqual = (a,b) => binary('greaterThanEqual',a,b),
  equal = (a,b) => binary('equal',a,b), notEqual = (a,b) => binary('notEqual',a,b);
export function select(condition,yes,no) {
  const c = node(condition), args = [node(yes),node(no)];
  let t = common(args,true);
  if (width(c.nodeType) > 1) {
    if (!logical(c.nodeType)) throw new TypeError('Vector select requires a boolean mask');
    t = vector(width(c.nodeType));
  }
  if (matrix(t)) throw new TypeError('Cannot select matrices');
  return new Node(t,'select',[logical(c.nodeType) ? c : bool(c),...args.map(v => cast(v,t))]);
}
function math(op,...values) {
  const args = values.map(node), t = common(args);
  const out = ['distance','dot','length'].includes(op) ? 'float' : t;
  if (t === 'float') {
    if (op === 'length') return abs(args[0]);
    if (op === 'distance') return abs(sub(...args));
    if (op === 'dot') return mul(...args);
    if (op === 'normalize') return sign(args[0]);
  }
  return new Node(out,op,args.map(v => cast(v,t)));
}
const unary = op => a => math(op,a), pair = op => (a,b) => math(op,a,b);
export const negate = unary('negate'), abs = unary('abs'), sign = unary('sign'), floor = unary('floor'), ceil = unary('ceil'),
  round = unary('round'), fract = unary('fract'), sqrt = unary('sqrt'), exp = unary('exp'), log = unary('log'),
  sin = unary('sin'), cos = unary('cos'), tan = unary('tan'), asin = unary('asin'), acos = unary('acos'),
  atan = (a,b) => b === undefined ? math('atan',a) : math('atan2',a,b), length = unary('length'),
  normalize = unary('normalize'), fwidth = unary('fwidth'), pow = pair('pow'), min = pair('min'), max = pair('max'),
  step = pair('step'), dot = pair('dot'), distance = pair('distance'), reflect = pair('reflect');
export const clamp = (x,a=0,b=1) => math('clamp',x,a,b), saturate = x => clamp(x), oneMinus = x => sub(1,x),
  mix = (a,b,t) => math('mix',a,b,t), smoothstep = (a,b,x) => math('smoothstep',a,b,x),
  cross = (a,b) => new Node('vec3','cross',[vec3(a),vec3(b)]);
export function refract(i,n,eta) {
  const args = [node(i),node(n)], t = common(args);
  return new Node(t,'refract',[cast(args[0],t),cast(args[1],t),float(eta)]);
}
const operators = {add,sub,mul,div,mod,negate,abs,sign,floor,ceil,round,fract,sqrt,pow,exp,log,sin,cos,tan,asin,acos,atan,
  min,max,clamp,saturate,mix,step,smoothstep,dot,cross,length,distance,normalize,reflect,refract,fwidth,oneMinus,
  lessThan,lessThanEqual,greaterThan,greaterThanEqual,equal,notEqual,select};
for (const [key,fn] of Object.entries(operators)) {
  Object.defineProperty(Node.prototype,key,{value(...args) {
    // TSL also accepts factor.mix(a,b) and x.smoothstep(low,high).
    if (key === 'mix' && width(this.nodeType) === 1 && width(node(args[1]).nodeType) > 1) return mix(...args,this);
    if (key === 'smoothstep') return smoothstep(...args,this);
    return fn(this,...args);
  }});
}

const builtin = (name,type) => new Node(type,'builtin',[],name);
const modelViewMatrix = builtin('modelViewMatrix','mat4'), viewMatrix = builtin('viewMatrix','mat4');
const normalMatrix = builtin('normalMatrix','mat3'), projection = builtin('projectionMatrix','mat4');
export const modelWorldMatrix = builtin('modelMatrix','mat4'), modelViewProjection = builtin('mvp','mat4');
export const positionLocal = attribute('position'), normalLocal = attribute('normal'), vertexColor = attribute('color');
const uv0 = attribute('uv');
export const uv = (index=0) => index === 0 ? uv0 : attribute(`uv${index}`,'vec2');
export const positionWorld = modelWorldMatrix.mul(vec4(positionLocal,1)).xyz;
export const positionView = modelViewMatrix.mul(vec4(positionLocal,1)).xyz;
export const normalView = normalMatrix.mul(normalLocal).normalize();
const inverseViewRotation = new Node('mat4','transpose',[viewMatrix]);
export const normalWorld = inverseViewRotation.mul(vec4(normalView,0)).xyz.normalize();
export const cameraPosition = builtin('cameraPosition','vec3'), frontFacing = new Node('bool','front');
export const time = new Node('float','time');
const clip = new Node('vec4','clip');
export const screenUV = clip.xy.div(clip.w).mul(.5).add(.5);
const viewDirection = select(new Node('bool','ortho',[projection]),inverseViewRotation.mul(vec4(0,0,1,0)).xyz,
  cameraPosition.sub(positionWorld).normalize());
export function fresnel(power=5,normal=normalWorld,view=viewDirection) {
  // Accept either fresnel(power, normal, view) or fresnel(normal, view, power).
  if (width(node(power).nodeType) > 1) {
    const n = power, hasView = arguments.length > 1 && width(node(normal).nodeType) > 1;
    power = hasView ? (arguments[2] ?? 5) : (arguments[1] ?? 5);
    view = hasView ? normal : viewDirection; normal = n;
  }
  return dot(normal,view).saturate().oneMinus().pow(power);
}

// The material's numeric defaults are uniforms too. Changing them never recompiles the graph.
function input(m,key,type='float') {
  const slot = m[`${key}Node`];
  return slot != null ? cast(slot,type) : new Node(type,'property',[],key);
}
const sky = new Node('vec3','frame',[],'sky'), ground = new Node('vec3','frame',[],'ground');
const lightDir = new Node('vec3','light',[],'direction'), radiance = new Node('vec3','light',[],'radiance');
const PI = Math.PI;
// Trowbridge-Reitz distribution times height-correlated Smith visibility (G / 4 NoL NoV).
function ggx(rough,nl,nv,nh) {
  const a2 = rough.mul(rough).toVar().pow(2), d = nh.mul(nh).mul(a2.sub(1)).add(1);
  const lambda = x => x.mul(x).mul(a2.oneMinus()).add(a2).sqrt();
  const visibility = div(.5,nl.mul(lambda(nv)).add(nv.mul(lambda(nl))).max(1e-6));
  return a2.div(d.mul(d,PI).max(1e-10)).mul(visibility);
}
function shade(m,base) {
  const physical = m.isMeshPhysicalNodeMaterial;
  const n = m.normalNode == null ? normalWorld : vec3(m.normalNode).normalize();
  // A light exactly opposite the eye must not normalize a zero half vector.
  const v = viewDirection, halfway = lightDir.add(v), h = halfway.div(halfway.length().max(1e-6)), ndl = n.dot(lightDir);
  const nv = n.dot(v).saturate().max(1e-4), nl = ndl.saturate(), nh = n.dot(h).saturate();
  const grazing = v.dot(h).saturate().oneMinus().pow(5);
  const metal = input(m,'metalness').saturate(), rough = input(m,'roughness').clamp(.065,1);
  const albedo = base.mul(metal.oneMinus()), hemi = n.y.mul(.5).add(.5);
  let f0 = vec3(.04), diffuse = albedo;
  if (physical) {
    const ior = input(m,'ior').max(1), r = ior.sub(1).div(ior.add(1));
    f0 = vec3(r.mul(r));
    // Thin-film approximation at three visible wavelengths, with a 350 nm film.
    const phase = nv.mul(nv).sub(1).add(ior.mul(ior)).max(0).sqrt().mul(4*PI*350).div(vec3(650,510,475));
    f0 = mix(f0,f0.mul(phase.cos().add(1)).saturate(),input(m,'iridescence').saturate());
    diffuse = albedo.mul(input(m,'transmission').saturate().oneMinus());
  }
  f0 = mix(f0,base,metal);
  const F = mix(f0,vec3(1),grazing);
  let direct = F.oneMinus().mul(diffuse).div(PI).add(F.mul(ggx(rough,nl,nv,nh)));
  let ambient = mix(ground,sky,hemi).mul(diffuse.add(f0));
  if (physical) {
    const coat = input(m,'clearcoat').saturate().mul(mix(.04,1,grazing));
    const lobe = ggx(input(m,'clearcoatRoughness').clamp(.065,1),nl,nv,nh);
    // Charlie sheen with Neubelt visibility and a diffuse, two-sided transmission lobe.
    const inv = div(1,rough), sheen = input(m,'sheen','vec3').max(0);
    const charlie = inv.add(2).mul(nh.mul(nh).oneMinus().max(0).pow(inv.mul(.5))).div(2*PI);
    const velvet = sheen.mul(charlie).div(nl.add(nv).sub(nl.mul(nv)).mul(4).max(1e-5));
    direct = direct.add(velvet).mul(coat.oneMinus()).add(coat.mul(lobe));
    const transmitted = albedo.sub(diffuse);
    ambient = ambient.add(mix(sky,ground,hemi).mul(transmitted));
    direct = direct.mul(nl).add(transmitted.mul(F.oneMinus(),ndl.negate().max(0)).div(PI));
  } else direct = direct.mul(nl);
  const sum = new Node('vec3','sum',[direct.mul(radiance)]);
  return ambient.mul(input(m,'ao').saturate()).add(sum,input(m,'emissive','vec3'));
}
function graph(m) {
  const local = m.positionNode == null ? positionLocal : vec3(m.positionNode);
  const vertex = m.vertexNode == null ? modelViewProjection.mul(vec4(local,1)) : vec4(m.vertexNode);
  const source = node(m.fragmentNode ?? m.colorNode ?? input(m,'color','vec3'));
  const lit = !!m.isMeshStandardNodeMaterial && m.fragmentNode == null;
  const rgb = lit ? shade(m,vec3(source)) : vec3(source);
  const opacity = input(m,'opacity'), alpha = width(source.nodeType) === 4 ? opacity.mul(source.a) : opacity;
  return {local,vertex,lit,fragment:vec4(rgb,alpha),alphaTest:input(m,'alphaTest'),size:m.isPointsNodeMaterial ? input(m,'size') : null};
}

// WebGL2Renderer binds the std140 Frame UBO to binding 0 (the WebGL default).
// Use its prefix through lights, including the five unused vec4s in each record.
const glFrame = `struct TslLight { vec4 direction, radiance, padding[5]; };
layout(std140) uniform TslFrame {
  mat4 vp, view; vec4 eye, sky, ground; TslLight lights[${MAX_LIGHTS}];
} frame;`;
const gpuFrame = `struct TslLight { direction:vec4f, radiance:vec4f }
struct TslFrame { sky:vec4f, ground:vec4f, lights:array<TslLight,${MAX_LIGHTS}> }
@group(0) @binding(1) var<uniform> frame:TslFrame;`;
// The programmable WebGPU pass provides the scene via packUniforms, not a frame binding.
// Grouped draws and different node materials share one snapshot per camera and frame.
const lightCaches = new WeakMap();
function frameLights(scene,camera,renderer) {
  const render = renderer?.info?.render;
  if (render?.frame == null) return packLights(scene,camera);
  let scenes = lightCaches.get(render);
  if (!scenes) lightCaches.set(render,scenes = new WeakMap());
  let cameras = scenes.get(scene);
  if (!cameras) scenes.set(scene,cameras = new WeakMap());
  const mask = camera.layers.mask, cached = cameras.get(camera);
  if (cached?.frame === render.frame && cached.mask === mask) return cached.data;
  const data = packLights(scene,camera);
  cameras.set(camera,{frame:render.frame,mask,data});
  return data;
}
// Mirror the renderer's visibility, layer, light limit, target and intensity conventions.
function packLights(scene,camera) {
  const data = new Float32Array(8+8*MAX_LIGHTS), dir = new Vector3(), target = new Vector3();
  const accumulate = (offset,c,k) => { data[offset] += c.r*k; data[offset+1] += c.g*k; data[offset+2] += c.b*k; };
  let count = 0;
  scene.traverseVisible(l => {
    if (!l.isLight || l.isLightProbe || !l.layers.test(camera.layers)) return;
    if (l.isAmbientLight || l.isHemisphereLight) {
      accumulate(0,l.color,l.intensity); accumulate(4,l.groundColor ?? l.color,l.intensity);
    } else if (count < MAX_LIGHTS) {
      const offset = 8+8*count++;
      if (!l.isDirectionalLight) { data[offset+3] = 1; return; }
      dir.setFromMatrixPosition(l.matrixWorld).sub(l.target.parent ? target.setFromMatrixPosition(l.target.matrixWorld) : l.target.position)
        .normalize().toArray(data,offset);
      accumulate(offset+4,l.color,l.intensity);
    }
  });
  data[3] = count;
  return data;
}

// Each stage owns a node -> SSA name table. Fragment attribute reads request a
// vertex output; explicit varying() can move an entire subgraph across the seam.
class Stage {
  constructor(program,vertex) {
    this.program = program; this.vertex = vertex; this.gpu = program.gpu;
    this.lines = []; this.loop = []; this.cache = new Map(); this.next = 0;
  }
  type(t) { return this.gpu ? types[t] : t; }
  temporary(n,expr) {
    const name = `_n${this.next++}`;
    (n.perLight ? this.loop : this.lines).push(`${this.gpu ? 'let' : this.type(n.nodeType)} ${name} = ${expr};`);
    return name;
  }
  emit(n) {
    if (this.cache.has(n)) return this.cache.get(n);
    const result = this.expression(n);
    this.cache.set(n,result); return result;
  }
  expression(n) {
    const {op,value,nodeType:t} = n, p = this.program;
    if (op === 'literal') {
      const s = String(value);
      return t === 'float' && !/[.e]/i.test(s) ? s+'.0' : s;
    }
    if (op === 'attribute') {
      if (this.vertex) return p.attribute(n);
      return p.varying(n === positionLocal ? p.graph.local : n);
    }
    if (op === 'varying') return this.vertex ? this.emit(n.args[0]) : p.varying(n.args[0]);
    if (op === 'clip') {
      if (this.vertex) throw new TypeError('screenUV is a fragment input');
      return p.varying(p.graph.vertex);
    }
    if (op === 'front') {
      if (this.vertex) throw new TypeError('frontFacing is a fragment input');
      return this.gpu ? 'face' : 'gl_FrontFacing';
    }
    if (op === 'frame') return `frame.${value}.rgb`;
    if (op === 'light') return `frame.lights[j].${value}.xyz`;
    if (['builtin','uniform','property','time'].includes(op)) return p.field(n);
    if (op === 'fwidth' && this.vertex) throw new TypeError('fwidth requires fragment derivatives');
    const args = n.args.map(a => this.emit(a)), [a,b,c] = args;
    const tmp = expr => this.temporary(n,expr);
    if (op === 'sum') {
      this.lines.push(this.gpu ? 'var direct = vec3f(0.0);' : 'vec3 direct = vec3(0.0);',
        `for (${this.gpu ? 'var j:i32' : 'int j'} = 0; j < ${this.type('int')}(frame.sky.w); j++) {`,
        '  if (frame.lights[j].direction.w == 0.0) {',...this.loop.map(line => '    '+line),`    direct += ${a};`,'  }','}');
      return 'direct';
    }
    if (op === 'texture') {
      const name = p.texture(n);
      if (this.gpu) return tmp(this.vertex ? `textureSampleLevel(${name},${name}Sampler,${a},0.0)` : `textureSample(${name},${name}Sampler,${a})`);
      return tmp(this.vertex ? `textureLod(${name},${a},0.0)` : `texture(${name},${a})`);
    }
    if (op === 'construct') return tmp(`${this.type(t)}(${args.join(', ')})`);
    if (op === 'swizzle') return tmp(`${a}.${value}`);
    if (op === 'var') return tmp(a);
    if (op === 'ortho') return tmp(`${a}[3].w == 1.0`);
    if (op === 'negate') return tmp(`-(${a})`);
    if (op === 'select') {
      if (this.gpu) return tmp(`select(${c}, ${b}, ${a})`);
      return tmp(width(n.args[0].nodeType) > 1 ? `mix(${c}, ${b}, ${a})` : `${a} ? ${b} : ${c}`);
    }
    if (op === 'mod' && t !== 'int' && t !== 'uint') return tmp(`${a} - ${b} * floor(${a} / ${b})`);
    if (Object.hasOwn(arithmetic,op)) return tmp(`${a} ${arithmetic[op]} ${b}`);
    if (Object.hasOwn(comparisons,op) && (this.gpu || t === 'bool')) return tmp(`${a} ${comparisons[op]} ${b}`);
    const fn = !this.gpu && op === 'atan2' ? 'atan' : !this.gpu && op === 'round' ? 'roundEven' : op;
    return tmp(`${fn}(${args.join(', ')})`);
  }
}
class Program {
  constructor(material,graph,gpu) {
    this.material = material; this.graph = graph; this.gpu = gpu;
    this.vertex = new Stage(this,true); this.fragment = new Stage(this,false);
    this.attributes = new Map(); this.varyings = new Map(); this.fields = new Map();
    this.names = new Map(); this.textures = new Map(); this.uniforms = {};
  }
  attribute({value:name,nodeType:t}) {
    if (!this.attributes.has(name)) this.attributes.set(name,{name,location:this.attributes.size,type:types[t],t});
    const a = this.attributes.get(name);
    if (a.t !== t) throw new TypeError(`Conflicting types for attribute ${name}`);
    return `tslA${a.location}`;
  }
  varying(n) {
    if (!this.varyings.has(n)) {
      const expr = this.vertex.emit(n);
      this.varyings.set(n,{name:`v${this.varyings.size}`,type:n.nodeType,expr});
    }
    return (this.gpu ? 'v.' : '')+this.varyings.get(n).name;
  }
  field(n) {
    const {op,nodeType:t,value} = n;
    if (!this.names.has(n)) {
      const name = op === 'builtin' ? value : `u${this.names.size}`;
      this.names.set(n,name); this.fields.set(name,t === 'bool' ? 'int' : t);
      const m = this.material;
      if (op === 'uniform') this.uniforms[name] = n;
      if (op === 'time') this.uniforms[name] = {get value() { return performance.now()*.001; }};
      if (op === 'property') this.uniforms[name] = {get value() {
        const current = m[value];
        return t === 'vec3' && typeof current === 'number' ? [current,current,current] : current;
      }};
    }
    const ref = (this.gpu ? 'u.' : '')+this.names.get(n);
    return t === 'bool' ? `(${ref} != 0)` : ref;
  }
  texture(n) {
    if (!this.textures.has(n.value)) {
      const name = `tex${this.textures.size}`;
      this.textures.set(n.value,name); this.uniforms[name] = {value:n.value};
    }
    return this.textures.get(n.value);
  }
  build() {
    const {graph:g,vertex:vs,fragment:fs,gpu} = this;
    const pos = vs.emit(g.vertex), size = g.size && vs.emit(g.size);
    const result = fs.emit(g.fragment), threshold = fs.emit(g.alphaTest);
    const attrs = [...this.attributes.values()], vary = [...this.varyings.values()];
    const fields = [...this.fields], tex = [...this.textures.values()];
    const flat = v => ['int','uint'].includes(v.type);
    const discard = `if (${result}.a < ${threshold}) { discard; }`;
    if (gpu) {
      const params = fields.map(([name,t]) => `${name}:${types[t]}`).join(', ');
      const inputs = attrs.map(a => `@location(${a.location}) tslA${a.location}:${a.type}`);
      const outputs = vary.map((v,i) => `@location(${i}) ${flat(v) ? '@interpolate(flat) ' : ''}${v.name}:${types[v.type]}`);
      // WebGPU point-list rasterizes one pixel; it has no programmable point size.
      const position = size ? `select(vec4f(2.0,2.0,2.0,1.0), ${pos}, ${size} > 0.0)` : pos;
      const wgsl = [...(params ? [`struct Params { ${params} }`, '@group(0) @binding(0) var<uniform> u:Params;'] : []),
        ...(g.lit ? [gpuFrame] : []),
        ...tex.flatMap((name,i) => [`@group(0) @binding(${2+i*2}) var ${name}:texture_2d<f32>;`,
          `@group(0) @binding(${3+i*2}) var ${name}Sampler:sampler;`]),
        `struct V { ${['@builtin(position) position:vec4f',...outputs].join(', ')} }`,
        `@vertex fn vs(${inputs.join(', ')}) -> V {`,...vs.lines.map(s => '  '+s),
        `  return V(${[position,...vary.map(v => v.expr)].join(', ')});`,'}',
        '@fragment fn fs(v:V, @builtin(front_facing) face:bool) -> @location(0) vec4f {',
        ...fs.lines.map(s => '  '+s),'  '+discard,`  return ${result};`,'}'].join('\n');
      return {wgsl,uniforms:this.uniforms,vertexLayout:attrs.map(({name,location,type}) => ({name,location,type}))};
    }
    const common = ['#version 300 es','precision highp float; precision highp int; precision highp sampler2D;',
      ...fields.map(([name,t]) => `uniform ${t} ${name};`),...tex.map(name => `uniform sampler2D ${name};`)];
    const io = direction => vary.map(v => `${flat(v) ? 'flat ' : ''}${direction} ${v.type} ${v.name};`);
    const vertexShader = [...common,...attrs.map(a => `layout(location=${a.location}) in ${a.t} tslA${a.location};`),
      ...io('out'),'void main() {',...vs.lines.map(s => '  '+s),...vary.map(v => `  ${v.name} = ${v.expr};`),
      `  gl_Position = ${pos};`,...(size ? [`  gl_PointSize = ${size};`,`  if (${size} <= 0.0) gl_Position = vec4(2.0,2.0,2.0,1.0);`] : []),'}'].join('\n');
    const fragmentShader = [...common,...(g.lit ? [glFrame] : []),...io('in'),'out vec4 tslColor;','void main() {',
      ...fs.lines.map(s => '  '+s),'  '+discard,`  tslColor = ${result};`,'}'].join('\n');
    return {vertexShader,fragmentShader};
  }
}

const slots = ['color','opacity','position','normal','fragment','vertex','alphaTest','roughness','metalness','emissive','ao',
  'clearcoat','clearcoatRoughness','sheen','iridescence','ior','transmission','size'];
export class NodeMaterial extends ShaderMaterial {
  isNodeMaterial = true;
  constructor(params={}) {
    super();
    this._compiled = null;
    for (const key of slots) {
      let current = null;
      Object.defineProperty(this,`${key}Node`,{enumerable:true,get:() => current,set:next => {
        if (next !== current) { current = next; this._compiled = null; this.needsUpdate = true; }
      }});
    }
    // ShaderMaterial owns data fields, so install lazy accessors on the instance.
    for (const key of ['wgsl','vertexShader','fragmentShader','uniforms','vertexLayout']) {
      Object.defineProperty(this,key,{enumerable:false,get:() => { this.compileNodes(); return this._compiled[key]; }});
    }
    Object.assign(this,{roughness:1,metalness:0,ao:1,clearcoat:0,clearcoatRoughness:.1,sheen:0,iridescence:0,ior:1.5,transmission:0,size:1},params);
    this.color = new Color(params.color ?? 0xffffff); this.emissive = new Color(params.emissive ?? 0);
  }
  compileNodes() {
    if (!this._compiled) {
      const roots = graph(this);
      this._compiled = {...new Program(this,roots,true).build(),...new Program(this,roots,false).build()};
    }
    return this;
  }
  packUniforms(_uniforms,{entry,scene,camera,renderer}) {
    // All remaining bindings use the renderer's reflected WGSL packing.
    if (entry.name === 'frame') return frameLights(scene,camera,renderer);
  }
}
export class MeshBasicNodeMaterial extends NodeMaterial { isMeshBasicNodeMaterial = true; }
export class MeshStandardNodeMaterial extends NodeMaterial { isMeshStandardNodeMaterial = true; }
export class MeshPhysicalNodeMaterial extends MeshStandardNodeMaterial { isMeshPhysicalNodeMaterial = true; }
export class PointsNodeMaterial extends NodeMaterial { isPointsNodeMaterial = true; isPointsMaterial = true; }
export class SpriteNodeMaterial extends NodeMaterial {
  isSpriteNodeMaterial = true; isSpriteMaterial = true;
  constructor(params={}) { super({transparent:true,rotation:0,sizeAttenuation:true,...params}); }
}
export function compileNodeMaterial(material) { return material.compileNodes(); }
export const TSL = Object.freeze({Node,ShaderNode:Node,float,int,uint,bool,vec2,vec3,vec4,color,uniform,attribute,varying,texture,Fn,If,
  ...operators,fresnel,positionLocal,positionWorld,positionView,normalLocal,normalWorld,normalView,uv,vertexColor,cameraPosition,time,
  modelWorldMatrix,modelViewProjection,frontFacing,screenUV,compileNodeMaterial,NodeMaterial,MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,MeshPhysicalNodeMaterial,PointsNodeMaterial,SpriteNodeMaterial});
