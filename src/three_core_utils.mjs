import { Color, Matrix3, Plane, Vector2, Vector3 } from './scene.impl.mjs';
import { LinearSRGBColorSpace, SRGBColorSpace, LinearDisplayP3ColorSpace, DisplayP3ColorSpace,
  NoColorSpace, LinearTransfer, SRGBTransfer, Rec709Primaries, P3Primaries, StaticDrawUsage } from './three_constants.mjs';

export class EventDispatcher {
  addEventListener(type, listener) {
    this._listeners ??= Object.create(null);
    (this._listeners[type] ??= new Set()).add(listener);
  }
  hasEventListener(type, listener) { return this._listeners?.[type]?.has(listener) ?? false; }
  removeEventListener(type, listener) { this._listeners?.[type]?.delete(listener); }
  dispatchEvent(event) {
    const listeners = this._listeners?.[event.type];
    if (!listeners) return;
    event.target = this;
    try { for (const fn of [...listeners]) fn.call(this,event); }
    finally { event.target = null; }
  }
}

export class Clock {
  startTime = 0; oldTime = 0; elapsedTime = 0; running = false;
  constructor(autoStart = true) { this.autoStart = autoStart; }
  start() {
    this.startTime = this.oldTime = performance.now();
    this.elapsedTime = 0; this.running = true;
  }
  stop() { this.getElapsedTime(); this.running = this.autoStart = false; }
  getElapsedTime() { this.getDelta(); return this.elapsedTime; }
  getDelta() {
    if (!this.running) { if (this.autoStart) this.start(); return 0; }
    const now = performance.now(), dt = (now-this.oldTime)/1000;
    this.oldTime = now; this.elapsedTime += dt; return dt;
  }
}

const clamp = (x,lo,hi) => Math.max(lo,Math.min(x,hi));
const lerp = (a,b,t) => a*(1-t)+b*t;
const euclideanModulo = (x,m) => ((x%m)+m)%m;
const DEG2RAD = Math.PI/180, RAD2DEG = 180/Math.PI;
let seed = 1234567;
function generateUUID() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g,k => {
    const n = Math.floor(Math.random()*16);
    return (k === 'x' ? n : 8 | (n&3)).toString(16);
  });
}
function integerScale(array) {
  switch (array.constructor) {
    case Float32Array: case Float64Array: return 0;
    case Uint8ClampedArray: case Uint8Array: return 255;
    case Uint16Array: return 65535;
    case Uint32Array: return 4294967295;
    case Int8Array: return 127;
    case Int16Array: return 32767;
    case Int32Array: return 2147483647;
    default: throw new TypeError('Unsupported component array');
  }
}
export const MathUtils = {
  DEG2RAD, RAD2DEG, generateUUID, clamp, euclideanModulo, lerp,
  mapLinear:(x,a,b,c,d) => c+(x-a)*(d-c)/(b-a),
  inverseLerp:(a,b,x) => a === b ? 0 : (x-a)/(b-a),
  damp:(a,b,lambda,dt) => lerp(a,b,1-Math.exp(-lambda*dt)),
  pingpong:(x,length = 1) => length-Math.abs(euclideanModulo(x,2*length)-length),
  smoothstep(x,a,b) { if (x <= a) return 0; if (x >= b) return 1; const t = (x-a)/(b-a); return t*t*(3-2*t); },
  smootherstep(x,a,b) { if (x <= a) return 0; if (x >= b) return 1; const t = (x-a)/(b-a); return t**3*(t*(6*t-15)+10); },
  randInt:(a,b) => a+Math.floor(Math.random()*(b-a+1)),
  randFloat:(a,b) => a+Math.random()*(b-a), randFloatSpread:range => range*(.5-Math.random()),
  seededRandom(s) {
    // Mulberry32, retaining the stream position between calls.
    if (s !== undefined) seed = s;
    seed = (seed+0x6d2b79f5)|0;
    let x = Math.imul(seed^(seed>>>15),seed|1);
    x ^= x+Math.imul(x^(x>>>7),x|61);
    return ((x^(x>>>14))>>>0)/4294967296;
  },
  degToRad:x => x*DEG2RAD, radToDeg:x => x*RAD2DEG,
  isPowerOfTwo:x => x !== 0 && (x & (x-1)) === 0,
  ceilPowerOfTwo:x => 2**Math.ceil(Math.log2(x)), floorPowerOfTwo:x => 2**Math.floor(Math.log2(x)),
  setQuaternionFromProperEuler(q,a,b,c,order) {
    const i = 'XYZ'.indexOf(order[0]), j = 'XYZ'.indexOf(order[1]);
    if (i < 0 || j < 0 || i === j || order[0] !== order[2]) throw new RangeError('Expected a proper Euler order');
    const v = [0,0,0];
    v[i] = Math.cos(b/2)*Math.sin((a+c)/2);
    v[j] = Math.sin(b/2)*Math.cos((a-c)/2);
    v[3-i-j] = ((i+1)%3 === j ? 1 : -1)*Math.sin(b/2)*Math.sin((a-c)/2);
    q.set(...v,Math.cos(b/2)*Math.cos((a+c)/2));
  },
  normalize(value,array) { const scale = integerScale(array); return scale ? Math.round(value*scale) : value; },
  denormalize(value,array) { const scale = integerScale(array); return scale ? Math.max(-1,value/scale) : value; }
};

const decode = x => x < .04045 ? x/12.92 : ((x+.055)/1.055)**2.4;
const encode = x => x < .0031308 ? x*12.92 : 1.055*x**(1/2.4)-.055;
function transformRGB(color,fn) { return color.setRGB(fn(color.r),fn(color.g),fn(color.b)); }
function colorSpace(primaries, transfer) {
  const p3 = primaries === P3Primaries;
  return {
    primaries, transfer, luminanceCoefficients:p3 ? [.2289,.6917,.0793] : [.2126,.7152,.0722],
    toReference(color) {
      if (transfer === SRGBTransfer) transformRGB(color,decode);
      const {r,g,b} = color;
      return p3 ? color.setRGB(1.2249401*r-.2249404*g,-.0420569*r+1.0420571*g,-.0196376*r-.0786361*g+1.0982735*b) : color;
    },
    fromReference(color) {
      const {r,g,b} = color;
      if (p3) color.setRGB(.8224621*r+.177538*g,.0331941*r+.9668058*g,.0170827*r+.0723974*g+.9105199*b);
      return transfer === SRGBTransfer ? transformRGB(color,encode) : color;
    }
  };
}
export const ColorManagement = {
  enabled:true, _workingColorSpace:LinearSRGBColorSpace,
  spaces:{
    [NoColorSpace]:colorSpace(null,LinearTransfer),
    [LinearSRGBColorSpace]:colorSpace(Rec709Primaries,LinearTransfer), [SRGBColorSpace]:colorSpace(Rec709Primaries,SRGBTransfer),
    [LinearDisplayP3ColorSpace]:colorSpace(P3Primaries,LinearTransfer), [DisplayP3ColorSpace]:colorSpace(P3Primaries,SRGBTransfer)
  },
  get workingColorSpace() { return this._workingColorSpace; },
  set workingColorSpace(name) {
    if (!name || this.spaces[name]?.transfer !== LinearTransfer) throw new Error(`Unsupported working color space: ${name}`);
    this._workingColorSpace = name;
  },
  define(spaces) { Object.assign(this.spaces,spaces); },
  convert(color,source,target) {
    if (!this.enabled || !source || !target || source === target) return color;
    return this.spaces[target].fromReference(this.spaces[source].toReference(color));
  },
  fromWorkingColorSpace(color,target) { return this.convert(color,this.workingColorSpace,target); },
  toWorkingColorSpace(color,source) { return this.convert(color,source,this.workingColorSpace); },
  getPrimaries(space = this.workingColorSpace) { return this.spaces[space].primaries; },
  getTransfer(space = this.workingColorSpace) { return this.spaces[space].transfer; },
  getLuminanceCoefficients(target,space = this.workingColorSpace) { return target.fromArray(this.spaces[space].luminanceCoefficients); }
};

export const DataUtils = {
  toHalfFloat(value) {
    const sign = value < 0 || Object.is(value,-0) ? 0x8000 : 0, x = Math.abs(value);
    if (Number.isNaN(x)) return 0x7e00;
    if (x >= 65520) return sign | 0x7c00;
    // Subnormals use the same spacing as the smallest normal. Round ties to even.
    const exponent = Math.max(-14,Math.floor(Math.log2(x)));
    const scaled = x * 2**(10-exponent), n = Math.floor(scaled);
    const rounded = scaled-n === .5 ? n+(n&1) : Math.round(scaled);
    return sign | ((exponent+14)*1024+rounded);
  },
  fromHalfFloat(bits) {
    const sign = bits&32768 ? -1 : 1, e = (bits>>>10)&31, m = bits&1023;
    if (e === 31) return m ? NaN : sign*Infinity;
    return sign*(e === 0 ? m*2**-24 : (1024+m)*2**(e-25));
  }
};

function imageJSON(image) {
  if (image?.isDataTexture) image = image.image;
  if (image?.data && ArrayBuffer.isView(image.data)) return {
    data:Array.from(image.data), width:image.width, height:image.height, type:image.data.constructor.name
  };
  return image?.toDataURL?.() ?? image?.src ?? image ?? '';
}
export class Source {
  isSource = true; dataReady = true; version = 0;
  constructor(data = null) { this.data = data; }
  get uuid() {
    const value = generateUUID();
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
    return value;
  }
  set uuid(value) {
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
  }
  set needsUpdate(value) { if (value) this.version++; }
  toJSON(meta) {
    const images = meta && typeof meta === 'object' ? (meta.images ??= {}) : null;
    if (images?.[this.uuid]) return images[this.uuid];
    const result = {uuid:this.uuid,url:Array.isArray(this.data) ? this.data.map(imageJSON) : imageJSON(this.data)};
    if (images) images[this.uuid] = result;
    return result;
  }
}

function cloneValue(value) {
  if (!value || typeof value !== 'object') return value;
  if (value.isRenderTargetTexture) return null;
  if (value.clone) return value.clone();
  if (ArrayBuffer.isView(value)) return value.slice();
  if (Array.isArray(value)) return value.map(cloneValue);
  if (Object.getPrototypeOf(value) !== Object.prototype) return value;
  return Object.fromEntries(Object.entries(value).map(([key,v]) => [key,cloneValue(v)]));
}
export class Uniform {
  constructor(value) { this.value = value; }
  clone() { return new this.constructor(cloneValue(this.value)); }
}
let groupId = 0;
export class UniformsGroup extends EventDispatcher {
  isUniformsGroup = true; id = groupId++; name = ''; usage = StaticDrawUsage; uniforms = [];
  add(uniform) { this.uniforms.push(uniform); return this; }
  remove(uniform) { const i = this.uniforms.indexOf(uniform); if (i !== -1) this.uniforms.splice(i,1); return this; }
  setName(name) { this.name = name; return this; }
  setUsage(usage) { this.usage = usage; return this; }
  dispose() { this.dispatchEvent({type:'dispose'}); return this; }
  copy(src) { this.name = src.name; this.usage = src.usage; this.uniforms = cloneValue(src.uniforms); return this; }
  clone() { return new this.constructor().copy(this); }
}
export function cloneUniforms(uniforms) {
  return Object.fromEntries(Object.entries(uniforms).map(([key,value]) => [key,cloneValue(value)]));
}
export function mergeUniforms(blocks) { return Object.assign({},...blocks.map(cloneUniforms)); }
export function cloneUniformsGroups(groups) { return groups.map(group => group.clone()); }
export const UniformsUtils = {clone:cloneUniforms,merge:mergeUniforms,cloneUniforms,mergeUniforms,cloneUniformsGroups};

function block(values) { return Object.fromEntries(Object.entries(values).map(([key,value]) => [key,{value}])); }
function maps(...names) {
  const values = {};
  for (const name of names) { values[name] = null; values[name+'Transform'] = new Matrix3(); }
  return values;
}
function structs(fields) {
  return {value:[],properties:Object.fromEntries(fields.split(' ').map(key => [key,{}]))};
}
const lightData = {
  ...block({ambientLightColor:[],lightProbe:[],ltc_1:null,ltc_2:null,spotLightMap:[],spotLightMatrix:[]}),
  directionalLights:structs('direction color'), spotLights:structs('color position direction distance coneCos penumbraCos decay'),
  pointLights:structs('color position decay distance'), hemisphereLights:structs('direction skyColor groundColor'),
  rectAreaLights:structs('color position width height')
};
for (const type of ['directional','spot','point']) {
  const extra = type === 'point' ? ' shadowCameraNear shadowCameraFar' : '';
  lightData[type+'LightShadows'] = structs('shadowIntensity shadowBias shadowNormalBias shadowRadius shadowMapSize'+extra);
  lightData[type+'ShadowMap'] = {value:[]};
  if (type !== 'spot') lightData[type+'ShadowMatrix'] = {value:[]};
}
export const UniformsLib = {
  common:block({diffuse:new Color(),opacity:1,...maps('map','alphaMap'),alphaTest:0}),
  fog:block({fogDensity:.00025,fogNear:1,fogFar:2000,fogColor:new Color()}), lights:lightData,
  points:block({diffuse:new Color(),opacity:1,size:1,scale:1,map:null,...maps('alphaMap'),alphaTest:0,uvTransform:new Matrix3()}),
  sprite:block({diffuse:new Color(),opacity:1,rotation:0,center:new Vector2(.5,.5),...maps('map','alphaMap'),alphaTest:0}),
  bumpmap:block({...maps('bumpMap'),bumpScale:1}), normalmap:block({...maps('normalMap'),normalScale:new Vector2(1,1)}),
  displacementmap:block({...maps('displacementMap'),displacementScale:1,displacementBias:0}),
  roughnessmap:block(maps('roughnessMap')), metalnessmap:block(maps('metalnessMap')), emissivemap:block(maps('emissiveMap')),
  specularmap:block(maps('specularMap')), gradientmap:block({gradientMap:null}),
  aomap:block({...maps('aoMap'),aoMapIntensity:1}), lightmap:block({...maps('lightMap'),lightMapIntensity:1}),
  envmap:block({envMap:null,envMapRotation:new Matrix3(),flipEnvMap:-1,reflectivity:1,ior:1.5,refractionRatio:.98})
};

// Standalone GLSL for ShaderMaterial. Expand shared chunks here so consumers do not need an include preprocessor.
export const ShaderChunk = {
  common:`const float PI = 3.141592653589793;\nfloat saturate(float x){return clamp(x,0.,1.);}`,
  begin_vertex:'vec3 transformed = position;',
  project_vertex:'vec4 mvPosition = modelViewMatrix * vec4(transformed,1.); gl_Position = projectionMatrix * mvPosition;',
  uv_pars_vertex:'varying vec2 vUv;', uv_vertex:'vUv = uv;', uv_pars_fragment:'varying vec2 vUv;',
  map_pars_fragment:'#ifdef USE_MAP\nuniform sampler2D map;\n#endif',
  map_fragment:'#ifdef USE_MAP\ndiffuseColor *= texture2D(map,vUv);\n#endif',
  fog_pars_vertex:'#ifdef USE_FOG\nvarying float vFogDepth;\n#endif',
  fog_vertex:'#ifdef USE_FOG\nvFogDepth = -mvPosition.z;\n#endif',
  fog_pars_fragment:`#ifdef USE_FOG
varying float vFogDepth; uniform vec3 fogColor; uniform float fogNear, fogFar, fogDensity;
#endif`,
  fog_fragment:`#ifdef USE_FOG
#ifdef FOG_EXP2
float fogFactor = 1. - exp(-pow(fogDensity * vFogDepth,2.));
#else
float fogFactor = smoothstep(fogNear,fogFar,vFogDepth);
#endif
gl_FragColor.rgb = mix(gl_FragColor.rgb,fogColor,fogFactor);
#endif`,
  opaque_fragment:'gl_FragColor = vec4(outgoingLight,diffuseColor.a);'
};
const sc = ShaderChunk;
const meshVertex = `${sc.uv_pars_vertex}
varying vec3 vNormal, vView;
${sc.fog_pars_vertex}
void main(){
  ${sc.uv_vertex} ${sc.begin_vertex} ${sc.project_vertex}
  vNormal = normalMatrix * normal; vView = -mvPosition.xyz;
  ${sc.fog_vertex}
}`;
function fragment(body, declarations = '') {
  return `${sc.uv_pars_fragment}
varying vec3 vNormal, vView;
uniform vec3 diffuse; uniform float opacity;
${sc.map_pars_fragment}
${sc.fog_pars_fragment}
${declarations}
void main(){
  vec4 diffuseColor = vec4(diffuse,opacity);
  ${sc.map_fragment}
  ${body}
  ${sc.fog_fragment}
}`;
}
export const ShaderLib = {};
function shader(name,blocks,values,vertexShader,fragmentShader,chunkName = name) {
  const uniforms = mergeUniforms([...blocks.map(key => UniformsLib[key]),block(values)]);
  ShaderLib[name] = {uniforms,vertexShader,fragmentShader};
  sc[chunkName+'_vert'] = vertexShader; sc[chunkName+'_frag'] = fragmentShader;
  sc[name+'_vert'] = vertexShader; sc[name+'_frag'] = fragmentShader;
}
const surface = ['common','fog','envmap','aomap','lightmap','specularmap'];
const lit = [...surface,'lights','bumpmap','normalmap','displacementmap','emissivemap'];
shader('basic',surface,{},meshVertex,fragment('gl_FragColor = diffuseColor;'),'meshbasic');
const lighting = `vec3 n = normalize(vNormal), v = normalize(vView);
  vec3 l = normalize(lightDirection); float ndl = max(dot(n,l),0.);
  float ndh = max(dot(n,normalize(l+v)),0.);`;
const litParams = {emissive:new Color(0),lightDirection:new Vector3(.5,1,1),lightColor:new Color()};
function litShader(name,formula,params = {},extra = '',blocks = lit) {
  shader(name,blocks,{...litParams,...params},meshVertex,fragment(`${lighting}
  vec3 outgoingLight = emissive + lightColor * (${formula});
  ${sc.opaque_fragment}`,`uniform vec3 emissive, lightDirection, lightColor; ${extra}`),'mesh'+name);
}
litShader('lambert','diffuseColor.rgb * ndl');
litShader('phong','diffuseColor.rgb * ndl + specular * pow(ndh,shininess)',{specular:new Color(0x111111),shininess:30},'uniform vec3 specular; uniform float shininess;');
litShader('toon','diffuseColor.rgb * floor(3.*ndl+.5)/3.',{},'',[...lit,'gradientmap']);
const brdf = `(diffuseColor.rgb*(1.-metalness) + mix(vec3(.04),diffuseColor.rgb,metalness)*pow(ndh,mix(128.,2.,roughness))) * ndl`;
const standard = {roughness:1,metalness:0,envMapIntensity:1};
const pbr = [...lit,'roughnessmap','metalnessmap'];
litShader('standard',brdf,standard,'uniform float roughness, metalness;',pbr);
litShader('physical',`mix(${brdf},diffuseColor.rgb,transmission) + vec3(clearcoat*pow(ndh,mix(256.,4.,clearcoatRoughness)))`,
  {...standard,clearcoat:0,clearcoatRoughness:0,clearcoatNormalScale:new Vector2(1,1),transmission:0,thickness:0,
    transmissionSamplerSize:new Vector2(),transmissionSamplerMap:null,
    attenuationDistance:0,attenuationColor:new Color(),specularIntensity:1,specularColor:new Color(),sheen:0,
    sheenColor:new Color(0),sheenRoughness:1,iridescence:0,iridescenceIOR:1.3,iridescenceThicknessMinimum:100,
    iridescenceThicknessMaximum:400,anisotropyVector:new Vector2(),dispersion:0,
    ...maps('clearcoatMap','clearcoatNormalMap','clearcoatRoughnessMap','transmissionMap','thicknessMap','sheenColorMap','sheenRoughnessMap','specularColorMap','specularIntensityMap','iridescenceMap','iridescenceThicknessMap','anisotropyMap')},
  'uniform float roughness, metalness, clearcoat, clearcoatRoughness, transmission;',pbr);
shader('matcap',['common','fog','normalmap','bumpmap','displacementmap'],{matcap:null},meshVertex,
  fragment('gl_FragColor = diffuseColor * texture2D(matcap,normalize(vNormal).xy*.495+.5);','uniform sampler2D matcap;'),'meshmatcap');
shader('normal',['common','normalmap','bumpmap','displacementmap'],{opacity:1},meshVertex,
  fragment('gl_FragColor = vec4(normalize(vNormal)*.5+.5,opacity);'),'meshnormal');
shader('depth',['common','displacementmap'],{},meshVertex,fragment('gl_FragColor = vec4(vec3(1.-gl_FragCoord.z),opacity);'));
shader('points',['points','fog'],{},`uniform float size, scale;
${sc.fog_pars_vertex}
void main(){ ${sc.begin_vertex} ${sc.project_vertex} gl_PointSize = size;
#ifdef USE_SIZEATTENUATION
gl_PointSize *= scale / -mvPosition.z;
#endif
${sc.fog_vertex}
}`,`uniform vec3 diffuse; uniform float opacity;
${sc.map_pars_fragment}
${sc.fog_pars_fragment}
void main(){ vec2 vUv=vec2(gl_PointCoord.x,1.-gl_PointCoord.y); vec4 diffuseColor=vec4(diffuse,opacity);
${sc.map_fragment}
gl_FragColor=diffuseColor;
${sc.fog_fragment}
}`);
shader('dashed',['common','fog'],{scale:1,dashSize:1,totalSize:2},`attribute float lineDistance; varying float vDistance; uniform float scale;
${sc.fog_pars_vertex}
void main(){ vDistance=scale*lineDistance; ${sc.begin_vertex} ${sc.project_vertex}
${sc.fog_vertex}
}`,`varying float vDistance; uniform float dashSize,totalSize,opacity; uniform vec3 diffuse;
${sc.fog_pars_fragment}
void main(){ if(mod(vDistance,totalSize)>dashSize) discard; gl_FragColor=vec4(diffuse,opacity);
${sc.fog_fragment}
}`,'linedashed');
shader('sprite',['sprite','fog'],{},`uniform float rotation; uniform vec2 center; varying vec2 vUv;
${sc.fog_pars_vertex}
void main(){ vUv=uv; vec4 mvPosition=modelViewMatrix[3]; float c=cos(rotation),s=sin(rotation);
  mvPosition.xy += mat2(c,s,-s,c)*((position.xy+.5-center)*vec2(length(modelMatrix[0].xyz),length(modelMatrix[1].xyz)));
  gl_Position=projectionMatrix*mvPosition;
  ${sc.fog_vertex}
}`,fragment('gl_FragColor=diffuseColor;'));
shader('background',[],{t2D:null,uvTransform:new Matrix3(),backgroundIntensity:1},
  'varying vec2 vUv; uniform mat3 uvTransform; void main(){vUv=(uvTransform*vec3(uv,1.)).xy;gl_Position=vec4(position.xy,1.,1.);}',
  'varying vec2 vUv; uniform sampler2D t2D; uniform float backgroundIntensity; void main(){gl_FragColor=texture2D(t2D,vUv)*vec4(vec3(backgroundIntensity),1.);}');
const skyVertex = `varying vec3 vDirection; void main(){vDirection=mat3(modelMatrix)*position;
  vec4 clip=projectionMatrix*vec4(mat3(viewMatrix)*vDirection,1.); gl_Position=clip.xyww;}`;
shader('backgroundCube',[],{envMap:null,flipEnvMap:-1,backgroundIntensity:1,backgroundBlurriness:0,backgroundRotation:new Matrix3()},skyVertex,
  `varying vec3 vDirection; uniform samplerCube envMap; uniform float flipEnvMap,backgroundIntensity; uniform mat3 backgroundRotation;
  void main(){vec3 d=backgroundRotation*vDirection;d.x*=flipEnvMap;gl_FragColor=textureCube(envMap,d)*vec4(vec3(backgroundIntensity),1.);}`);
shader('equirect',[],{tEquirect:null},skyVertex,`varying vec3 vDirection; uniform sampler2D tEquirect;
  void main(){vec3 d=normalize(vDirection);vec2 st=vec2(atan(d.z,d.x)*.15915494,asin(clamp(d.y,-1.,1.))*.31830989)+.5; gl_FragColor=texture2D(tEquirect,st);}`);

function hex(color) {
  const byte = v => Math.round(255*clamp(encode(v),0,1));
  return (byte(color.r)<<16) | (byte(color.g)<<8) | byte(color.b);
}
export class Fog {
  isFog = true; name = '';
  constructor(color,near = 1,far = 1000) { this.color = new Color(color); this.near = near; this.far = far; }
  clone() { return Object.assign(new Fog(this.color,this.near,this.far),{name:this.name}); }
  toJSON() { return {type:'Fog',name:this.name,color:hex(this.color),near:this.near,far:this.far}; }
}
export class FogExp2 {
  isFogExp2 = true; name = '';
  constructor(color,density = .00025) { this.color = new Color(color); this.density = density; }
  clone() { return Object.assign(new FogExp2(this.color,this.density),{name:this.name}); }
  toJSON() { return {type:'FogExp2',name:this.name,color:hex(this.color),density:this.density}; }
}

const equal2 = (a,b) => a.x === b.x && a.y === b.y;
const equal3 = (a,b) => equal2(a,b) && a.z === b.z;
export class Box2 {
  isBox2 = true;
  constructor(min = new Vector2(Infinity,Infinity),max = new Vector2(-Infinity,-Infinity)) { this.min = min; this.max = max; }
  set(min,max) { this.min.copy(min); this.max.copy(max); return this; }
  setFromPoints(points) { this.makeEmpty(); for (const p of points) this.expandByPoint(p); return this; }
  setFromCenterAndSize(c,s) { this.min.set(c.x-s.x/2,c.y-s.y/2); this.max.set(c.x+s.x/2,c.y+s.y/2); return this; }
  clone() { return new this.constructor().copy(this); }
  copy(b) { return this.set(b.min,b.max); }
  makeEmpty() { this.min.set(Infinity,Infinity); this.max.set(-Infinity,-Infinity); return this; }
  isEmpty() { return this.min.x > this.max.x || this.min.y > this.max.y; }
  getCenter(out = new Vector2()) { return this.isEmpty() ? out.set(0,0) : out.set((this.min.x+this.max.x)/2,(this.min.y+this.max.y)/2); }
  getSize(out = new Vector2()) { return this.isEmpty() ? out.set(0,0) : out.set(this.max.x-this.min.x,this.max.y-this.min.y); }
  expandByPoint(p) {
    this.min.set(Math.min(this.min.x,p.x),Math.min(this.min.y,p.y));
    this.max.set(Math.max(this.max.x,p.x),Math.max(this.max.y,p.y)); return this;
  }
  expandByVector(v) { this.min.x -= v.x; this.min.y -= v.y; this.max.x += v.x; this.max.y += v.y; return this; }
  expandByScalar(s) { return this.expandByVector({x:s,y:s}); }
  containsPoint(p) { return p.x >= this.min.x && p.x <= this.max.x && p.y >= this.min.y && p.y <= this.max.y; }
  containsBox(b) { return this.min.x <= b.min.x && this.min.y <= b.min.y && this.max.x >= b.max.x && this.max.y >= b.max.y; }
  getParameter(p,out = new Vector2()) { return out.set((p.x-this.min.x)/(this.max.x-this.min.x),(p.y-this.min.y)/(this.max.y-this.min.y)); }
  intersectsBox(b) { return b.max.x >= this.min.x && b.max.y >= this.min.y && b.min.x <= this.max.x && b.min.y <= this.max.y; }
  clampPoint(p,out = new Vector2()) { return out.set(clamp(p.x,this.min.x,this.max.x),clamp(p.y,this.min.y,this.max.y)); }
  distanceToPoint(p) { const q = this.clampPoint(p); return Math.hypot(p.x-q.x,p.y-q.y); }
  intersect(b) {
    this.min.set(Math.max(this.min.x,b.min.x),Math.max(this.min.y,b.min.y));
    this.max.set(Math.min(this.max.x,b.max.x),Math.min(this.max.y,b.max.y)); return this.isEmpty() ? this.makeEmpty() : this;
  }
  union(b) { return b.isEmpty() ? this : this.expandByPoint(b.min).expandByPoint(b.max); }
  translate(v) { this.min.x += v.x; this.min.y += v.y; this.max.x += v.x; this.max.y += v.y; return this; }
  equals(b) { return equal2(this.min,b.min) && equal2(this.max,b.max); }
}
export class Matrix2 {
  isMatrix2 = true; elements = [1,0,0,1];
  constructor(...values) { if (values.length) this.set(...values); }
  identity() { return this.set(1,0,0,1); }
  set(a,b,c,d) { const e = this.elements; e[0] = a; e[1] = c; e[2] = b; e[3] = d; return this; }
  fromArray(a,i = 0) { return this.set(a[i],a[i+2],a[i+1],a[i+3]); }
  toArray(a = [],i = 0) { for (let j=0;j<4;j++) a[i+j] = this.elements[j]; return a; }
  determinant() { const [a,c,b,d] = this.elements; return a*d-b*c; }
  invert() { const [a,c,b,d] = this.elements, det = this.determinant(); return det ? this.set(d/det,-b/det,-c/det,a/det) : this.set(0,0,0,0); }
  transpose() { const [a,c,b,d] = this.elements; return this.set(a,c,b,d); }
  multiply(m) { return this.multiplyMatrices(this,m); }
  premultiply(m) { return this.multiplyMatrices(m,this); }
  multiplyMatrices(left,right) {
    const [a,c,b,d] = left.elements, [e,g,f,h] = right.elements;
    return this.set(a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h);
  }
  multiplyScalar(s) { for (let i=0;i<4;i++) this.elements[i] *= s; return this; }
  clone() { return new this.constructor().copy(this); }
  copy(m) { return this.fromArray(m.elements); }
}
export class Line3 {
  isLine3 = true;
  constructor(start = new Vector3(),end = new Vector3()) { this.start = start; this.end = end; }
  set(start,end) { this.start.copy(start); this.end.copy(end); return this; }
  clone() { return new this.constructor().copy(this); }
  copy(l) { return this.set(l.start,l.end); }
  getCenter(out = new Vector3()) { return this.at(.5,out); }
  delta(out = new Vector3()) { return out.subVectors(this.end,this.start); }
  distanceSq() { const d = this.delta(); return d.dot(d); }
  distance() { return this.start.distanceTo(this.end); }
  at(t,out = new Vector3()) { const a = this.start,b = this.end; return out.set(lerp(a.x,b.x,t),lerp(a.y,b.y,t),lerp(a.z,b.z,t)); }
  closestPointToPointParameter(p,clampToLine) {
    const d = this.delta(), t = new Vector3().subVectors(p,this.start).dot(d)/(d.dot(d) || 1);
    return clampToLine ? clamp(t,0,1) : t;
  }
  closestPointToPoint(p,clampToLine,out = new Vector3()) { return this.at(this.closestPointToPointParameter(p,clampToLine),out); }
  applyMatrix4(m) { this.start.applyMatrix4(m); this.end.applyMatrix4(m); return this; }
  equals(l) { return equal3(this.start,l.start) && equal3(this.end,l.end); }
}
const diff = (a,b) => new Vector3().subVectors(a,b);
function readPoint(attr,i,out) {
  if (attr.getX) return out.set(attr.getX(i),attr.getY(i),attr.getZ(i));
  return out.fromArray(attr.array,i*attr.itemSize);
}
export class Triangle {
  isTriangle = true;
  constructor(a = new Vector3(),b = new Vector3(),c = new Vector3()) { Object.assign(this,{a,b,c}); }
  static getNormal(a,b,c,out = new Vector3()) { return out.crossVectors(diff(b,a),diff(c,a)).normalize(); }
  static getBarycoord(p,a,b,c,out = new Vector3()) {
    const u = diff(b,a), v = diff(c,a), r = diff(p,a);
    const uu = u.dot(u), uv = u.dot(v), vv = v.dot(v), det = uu*vv-uv*uv;
    if (!det) { out.setScalar(0); return null; }
    const y = (r.dot(u)*vv-r.dot(v)*uv)/det, z = (r.dot(v)*uu-r.dot(u)*uv)/det;
    return out.set(1-y-z,y,z);
  }
  static containsPoint(p,a,b,c) { const r = Triangle.getBarycoord(p,a,b,c); return !!r && r.x >= 0 && r.y >= 0 && r.z >= 0; }
  static getInterpolation(p,a,b,c,v1,v2,v3,out = v1.clone()) {
    const weights = Triangle.getBarycoord(p,a,b,c);
    for (const k of ['x','y','z','w']) if (k in out) out[k] = weights ? weights.x*v1[k]+weights.y*v2[k]+weights.z*v3[k] : 0;
    return weights ? out : null;
  }
  static isFrontFacing(a,b,c,direction) { return diff(b,a).cross(diff(c,a)).dot(direction) < 0; }
  set(a,b,c) { this.a.copy(a); this.b.copy(b); this.c.copy(c); return this; }
  setFromPointsAndIndices(points,i,j,k) { return this.set(points[i],points[j],points[k]); }
  setFromAttributeAndIndices(attr,i,j,k) { readPoint(attr,i,this.a); readPoint(attr,j,this.b); readPoint(attr,k,this.c); return this; }
  clone() { return new this.constructor().copy(this); }
  copy(tri) { return this.set(tri.a,tri.b,tri.c); }
  getArea() { return .5*diff(this.b,this.a).cross(diff(this.c,this.a)).length(); }
  getMidpoint(out = new Vector3()) { return out.copy(this.a).add(this.b).add(this.c).multiplyScalar(1/3); }
  getNormal(out) { return Triangle.getNormal(this.a,this.b,this.c,out); }
  getPlane(out = new Plane()) { this.getNormal(out.normal); out.constant = -out.normal.dot(this.a); return out; }
  getBarycoord(p,out) { return Triangle.getBarycoord(p,this.a,this.b,this.c,out); }
  getInterpolation(p,v1,v2,v3,out) { return Triangle.getInterpolation(p,this.a,this.b,this.c,v1,v2,v3,out); }
  containsPoint(p) { return Triangle.containsPoint(p,this.a,this.b,this.c); }
  isFrontFacing(d) { return Triangle.isFrontFacing(this.a,this.b,this.c,d); }
  intersectsBox(box) {
    if (box.isEmpty()) return false;
    // Separating axes: face normals of both solids and all edge cross products.
    const center = box.getCenter(new Vector3()), half = box.getSize(new Vector3()).multiplyScalar(.5);
    const a = diff(this.a,center), b = diff(this.b,center), c = diff(this.c,center);
    const axes = [new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1),this.getNormal()];
    for (const edge of [diff(b,a),diff(c,b),diff(a,c)]) for (let i=0;i<3;i++) axes.push(edge.clone().cross(axes[i]));
    return axes.every(n => {
      const r = Math.abs(n.x)*half.x+Math.abs(n.y)*half.y+Math.abs(n.z)*half.z;
      const x = n.dot(a), y = n.dot(b), z = n.dot(c);
      return Math.min(x,y,z) <= r && Math.max(x,y,z) >= -r;
    });
  }
  closestPointToPoint(p,out = new Vector3()) {
    const {a,b,c} = this;
    if (this.containsPoint(p)) return this.getInterpolation(p,a,b,c,out);
    let best = Infinity;
    const q = new Vector3(), result = new Vector3();
    for (const edge of [new Line3(a,b),new Line3(b,c),new Line3(c,a)]) {
      const d = edge.closestPointToPoint(p,true,q).distanceTo(p);
      if (d < best) { best = d; result.copy(q); }
    }
    return out.copy(result);
  }
  equals(t) { return equal3(this.a,t.a) && equal3(this.b,t.b) && equal3(this.c,t.c); }
}
export class Spherical {
  constructor(radius = 1,phi = 0,theta = 0) { this.set(radius,phi,theta); }
  set(radius,phi,theta) { Object.assign(this,{radius,phi,theta}); return this; }
  copy(s) { return this.set(s.radius,s.phi,s.theta); }
  makeSafe() { this.phi = clamp(this.phi,1e-6,Math.PI-1e-6); return this; }
  setFromVector3(v) { return this.setFromCartesianCoords(v.x,v.y,v.z); }
  setFromCartesianCoords(x,y,z) { const r = Math.hypot(x,y,z); return r ? this.set(r,Math.acos(clamp(y/r,-1,1)),Math.atan2(x,z)) : this.set(0,0,0); }
  clone() { return new this.constructor().copy(this); }
}
export class Cylindrical {
  constructor(radius = 1,theta = 0,y = 0) { this.set(radius,theta,y); }
  set(radius,theta,y) { Object.assign(this,{radius,theta,y}); return this; }
  copy(s) { return this.set(s.radius,s.theta,s.y); }
  setFromVector3(v) { return this.setFromCartesianCoords(v.x,v.y,v.z); }
  setFromCartesianCoords(x,y,z) { return this.set(Math.hypot(x,z),Math.atan2(x,z),y); }
  clone() { return new this.constructor().copy(this); }
}
function addScaled(a,b,s) { return a.set(a.x+s*b.x,a.y+s*b.y,a.z+s*b.z); }
export class SphericalHarmonics3 {
  isSphericalHarmonics3 = true;
  coefficients = Array.from({length:9},() => new Vector3());
  set(values) { this.coefficients.forEach((v,i) => v.copy(values[i])); return this; }
  zero() { for (const v of this.coefficients) v.setScalar(0); return this; }
  static getBasisAt({x,y,z},out = []) {
    out[0] = .282095; out[1] = .488603*y; out[2] = .488603*z; out[3] = .488603*x;
    out[4] = 1.092548*x*y; out[5] = 1.092548*y*z; out[6] = .315392*(3*z*z-1);
    out[7] = 1.092548*x*z; out[8] = .546274*(x*x-y*y); return out;
  }
  _evaluate(basis,out) { out.setScalar(0); this.coefficients.forEach((v,i) => addScaled(out,v,basis[i])); return out; }
  getAt(n,out = new Vector3()) { return this._evaluate(SphericalHarmonics3.getBasisAt(n),out); }
  getIrradianceAt({x,y,z},out = new Vector3()) {
    return this._evaluate([.886227,1.023328*y,1.023328*z,1.023328*x,.858086*x*y,.858086*y*z,
      .743125*z*z-.247708,.858086*x*z,.429043*(x*x-y*y)],out);
  }
  add(sh) { return this.addScaledSH(sh,1); }
  addScaledSH(sh,s) { this.coefficients.forEach((v,i) => addScaled(v,sh.coefficients[i],s)); return this; }
  scale(s) { for (const v of this.coefficients) v.multiplyScalar(s); return this; }
  lerp(sh,t) { if (this !== sh) this.scale(1-t).addScaledSH(sh,t); return this; }
  equals(sh) { return this.coefficients.every((v,i) => equal3(v,sh.coefficients[i])); }
  copy(sh) { return this.set(sh.coefficients); }
  clone() { return new this.constructor().copy(this); }
  fromArray(a,i = 0) { this.coefficients.forEach((v,j) => v.fromArray(a,i+3*j)); return this; }
  toArray(a = [],i = 0) { this.coefficients.forEach((v,j) => v.toArray(a,i+3*j)); return a; }
}
