import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';
import {
  AnimationClip, Bone, BufferGeometry, Color, Group, Matrix4, Mesh, MeshLambertMaterial, Object3D,
  OrthographicCamera, PerspectiveCamera, Scene, Skeleton, SkinnedMesh, Vector2, Vector3,
} from '../src/scene.mjs';
import { Shape, ShapePath, ShapeUtils } from '../src/three_curves.mjs';
import { ShapeGeometry } from '../src/three_geometry_ext.mjs';
import { Loader, LoadingManager } from '../src/three_loaders.mjs';
import { MeshPhongMaterial } from '../src/three_materials_ext.mjs';
import { QuaternionKeyframeTrack, VectorKeyframeTrack } from '../src/three_animation.mjs';
import {
  Font, FontLoader, TextGeometry, SVGLoader, FBXLoader, CSS2DObject, CSS2DRenderer,
  CSS3DObject, CSS3DSprite, CSS3DRenderer,
} from '../src/three_jsm_extras.mjs';

function near(actual, expected, tolerance = 1e-5) {
  assert.ok(Math.abs(actual-expected) <= tolerance, `${actual} ≉ ${expected}`);
}
function nearArray(actual, expected, tolerance) {
  assert.equal(actual.length,expected.length);
  actual.forEach((v,i) => near(v,expected[i],tolerance));
}
const xy = point => point.toArray();
const dataURI = (type, data) => `data:${type};base64,${Buffer.from(data).toString('base64')}`;
function checkGeometry(geometry, indexed = false) {
  assert.ok(geometry instanceof BufferGeometry);
  const { position, normal, uv } = geometry.attributes;
  assert.ok(position.count > 0);
  assert.equal(position.itemSize,3);
  assert.equal(normal.count,position.count);
  assert.equal(uv.count,position.count);
  assert.equal(uv.itemSize,2);
  for (const attribute of Object.values(geometry.attributes)) assert.ok(attribute.array.every(Number.isFinite));
  for (let i = 0; i < normal.array.length; i += 3) near(Math.hypot(...normal.array.subarray(i,i+3)),1);
  if (indexed) assert.ok(geometry.index?.count > 0);
  if (geometry.index) {
    assert.ok(geometry.index.array.every(i => Number.isInteger(i) && i >= 0 && i < position.count));
    assert.equal(geometry.index.count%3,0);
  } else assert.equal(position.count%3,0);
}
function triangleArea(geometry) {
  const position = geometry.attributes.position, index = geometry.index;
  const at = i => (index ? index.array[i] : i)*3, p = position.array;
  let area = 0;
  for (let i = 0; i < (index?.count ?? position.count); i += 3) {
    const a = at(i), b = at(i+1), c = at(i+2);
    const cross = (p[b]-p[a])*(p[c+1]-p[a+1])-(p[b+1]-p[a+1])*(p[c]-p[a]);
    assert.ok(cross > 0, 'expected CCW triangle');
    area += cross/2;
  }
  return area;
}

const typeface = {
  familyName:'Fixture Sans', resolution:100, boundingBox:{ yMin:-10, yMax:110 },
  ascender:100, descender:-10, lineHeight:125,
  glyphs:{
    H:{ ha:90, o:'m 0 0 l 0 100 l 20 100 l 20 60 l 60 60 l 60 100 l 80 100 l 80 0 l 60 0 l 60 40 l 20 40 l 20 0 l 0 0' },
    I:{ ha:40, o:'m 0 0 l 0 100 l 20 100 l 20 0 l 0 0' },
    A:{ ha:110, o:'m 0 0 l 100 0 l 50 100 l 0 0 m 35 20 l 50 50 l 65 20 l 35 20' },
    O:{ ha:110, o:'m 0 50 q 50 100 0 100 q 100 50 100 100 q 50 0 100 0 q 0 50 0 0 ' +
      'm 20 50 b 50 20 20 33 33 20 b 80 50 67 20 80 33 b 50 80 80 67 67 80 b 20 50 33 80 20 67' },
    ' ':{ ha:30 }, '?':{ ha:50, o:'m 0 0 l 10 0 l 10 10 l 0 10 l 0 0' },
  },
};

test('FontLoader parses typefaces, supports FileLoader callbacks, loadAsync and manager errors',async () => {
  const urls = [], errors = [];
  const manager = new LoadingManager(undefined,url => urls.push(url),url => errors.push(url));
  const loader = new FontLoader(manager), uri = dataURI('application/json',JSON.stringify(typeface));
  assert.ok(loader instanceof Loader);
  assert.equal(loader.parse(typeface).data,typeface);
  const font = await loader.loadAsync(uri);
  assert.ok(font instanceof Font && font.isFont);
  assert.equal(font.type,'Font');
  assert.equal(font.data.familyName,typeface.familyName);
  const result = await new Promise((resolve,reject) => loader.load(uri,resolve,undefined,reject));
  assert.deepEqual(result.data,typeface);
  assert.equal(urls.length,2);
  await assert.rejects(loader.loadAsync(dataURI('application/json','{')),SyntaxError);
  assert.equal(errors.length,1);
});

test('Font: advance, line metrics, Unicode fallback, quadratic and cubic contours in either winding',() => {
  const font = new Font(typeface), [h,i,o] = font.generateShapes('HI\nO',10);
  assert.ok(h instanceof Shape && i instanceof Shape && o instanceof Shape);
  assert.deepEqual(xy(i.curves[0].v1),[9,0]);
  assert.equal(o.holes.length,1);
  const q = o.curves[0], b = o.holes[0].curves[0];
  assert.ok(q.isQuadraticBezierCurve && b.isCubicBezierCurve);
  nearArray(xy(q.v0),[0,-7.5]); nearArray(xy(q.v1),[0,-2.5]); nearArray(xy(q.v2),[5,-2.5]);
  nearArray(xy(b.v1),[2,-9.2]); nearArray(xy(b.v2),[3.3,-10.5]); nearArray(xy(b.v3),[5,-10.5]);
  const [a] = font.generateShapes('A');
  assert.equal(a.holes.length,1);
  near(triangleArea(new ShapeGeometry(a)),4550);
  const fallback = new Font({ ...typeface, lineHeight:undefined, underlineThickness:5 });
  const shapes = fallback.generateShapes('🙂 I\r\nI');
  assert.equal(shapes.length,3);
  assert.equal(shapes[1].curves[0].v1.x,80);
  assert.equal(shapes[2].curves[0].v1.y,-125);
});

test('TextGeometry indexes caps and sides, preserving exact multiline bounds, UVs and flat normals',() => {
  const options = Object.freeze({ font:new Font(typeface), size:10, depth:3, curveSegments:8 });
  const text = new TextGeometry('HI\nO',options);
  checkGeometry(text,true);
  assert.equal(text.type,'TextGeometry');
  assert.equal(text.groups.length,6);
  let start = 0;
  text.groups.forEach((g,i) => {
    assert.equal(g.start,start); assert.equal(g.materialIndex,i%2);
    assert.ok(g.count > 0); start += g.count;
  });
  assert.equal(start,text.index.count);
  assert.ok(text.index.count > text.attributes.position.count);
  text.computeBoundingBox();
  nearArray(text.boundingBox.min.toArray(),[0,-12.5,0]);
  nearArray(text.boundingBox.getSize().toArray(),[11,22.5,3]);
  assert.equal(new TextGeometry(' ',options).index.count,0);
});

test('TextGeometry bevel rings increase tessellation, height and depth',() => {
  const options = { font:new Font(typeface), size:100, depth:8, bevelThickness:1.5, bevelSize:1, bevelOffset:.5, bevelSegments:4 };
  const plain = new TextGeometry('IA',options), beveled = new TextGeometry('IA',{ ...options, bevelEnabled:true });
  checkGeometry(beveled,true);
  assert.ok(beveled.index.count > plain.index.count);
  beveled.computeBoundingBox();
  near(beveled.boundingBox.min.z,-1.5); near(beveled.boundingBox.max.z,9.5);
  assert.ok(beveled.boundingBox.getSize().y > 100);
});

const vectorArt = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
  <style><![CDATA[.ink, .other { fill: #f00; stroke: #0000ff; stroke-width: 2; stroke-linecap: round;
    stroke-linejoin: bevel; stroke-miterlimit: 7; fill-opacity: .5; stroke-opacity: 25%; }
    .hidden {display:none;} path.ink {fill-rule:evenodd}]]></style>
  <g transform="translate(10,20) scale(2)" opacity=".8">
    <path id="windows" class="ink" d="M0 0 H10 V10 H0 Z M2 2 L8 2 8 8 2 8Z"/>
    <path class="ink" style="fill:rgb(0,255,0);opacity:0.5" d="M0 0L1 1H2V3C3 4 4 4 5 3S7 2 8 3Q9 4 10 3T12 3A4 3 20 0 1 20 5Z"/>
    <rect width="4" height="6" x="3" y="2"/><circle cx="10" cy="10" r="5"/>
    <ellipse cx="10" cy="8" rx="4" ry="2"/><polygon points="0,0 4,0 4,2 0,2"/>
    <polyline points="0 0 2 3 4 2" fill="none"/><line x1="1" y1="2" x2="3" y2="4"/>
    <g class="hidden"><rect width="1" height="2"/></g><circle r="8" visibility="hidden"/>
    <g style="display:none"><path d="M0 0H1"/></g>
  </g>
</svg>`;

test('SVGLoader: inert XML, CSS cascade, inherited opacity, transforms, primitives and hidden subtrees',async () => {
  const loader = new SVGLoader();
  assert.ok(loader instanceof Loader);
  const { paths,xml } = await loader.loadAsync(dataURI('image/svg+xml',vectorArt));
  assert.equal(xml.nodeName,'svg'); assert.equal(xml.getAttribute('viewBox'),'0 0 200 200');
  assert.equal(paths.length,8); assert.ok(paths.every(p => p instanceof ShapePath));
  const [windows,curves,rect,circle,ellipse,polygon,polyline,line] = paths;
  assert.equal(windows.userData.node.getAttribute('id'),'windows');
  const { style } = windows.userData;
  assert.equal(style.fillRule,'evenodd'); assert.equal(style.stroke,'#0000ff');
  assert.equal(style.strokeWidth,2); assert.equal(style.strokeLineCap,'round');
  assert.equal(style.strokeLineJoin,'bevel'); assert.equal(style.strokeMiterLimit,7);
  near(style.fillOpacity,.5); near(style.strokeOpacity,.25); near(curves.userData.style.opacity,.4);
  assert.deepEqual(windows.color,new Color(0xff0000)); assert.deepEqual(curves.color,new Color(0x00ff00));
  const [shape] = SVGLoader.createShapes(windows);
  assert.equal(shape.holes.length,1);
  assert.deepEqual(xy(shape.getPoints()[0]),[10,20]);
  near(triangleArea(new ShapeGeometry(shape)),256);
  near(triangleArea(new ShapeGeometry(SVGLoader.createShapes(rect))),96);
  near(triangleArea(new ShapeGeometry(SVGLoader.createShapes(polygon))),32);
  const area = p => Math.abs(ShapeUtils.area(p.subPaths[0].getPoints(128)));
  near(area(circle),100*Math.PI,.04); near(area(ellipse),32*Math.PI,.02);
  assert.equal(polyline.subPaths[0].autoClose,false); assert.equal(polyline.subPaths[0].curves.length,2);
  assert.deepEqual(line.subPaths[0].getPoints().map(xy),[[12,24],[16,28]]);
  const parts = curves.subPaths[0].curves;
  assert.deepEqual(xy(parts[4].v1),[22,24]); assert.deepEqual(xy(parts[6].v1),[32,24]);
  assert.ok(parts[7].isEllipseCurve); nearArray(xy(parts[7].getPoint(1)),[50,30]);
});

const parseSVG = body => new SVGLoader().parse(`<svg>${body}</svg>`).paths;
test('SVGLoader: inherited currentColor, named, short hex, percent RGB and HSL paints convert to linear color',() => {
  const colors = ['currentColor','darkslategrey','#a0f','rgb(50% 0% 100%)','hsl(0.5turn 100% 50%)'];
  const paths = parseSVG(`<g color="SteelBlue">${colors.map(fill => `<circle fill="${fill}" r="1"/>`).join('')}</g>`);
  const expected = [0x4682b4,0x2f4f4f,0xaa00ff,0x8000ff,0x00ffff];
  assert.deepEqual(paths.map(p => p.color),expected.map(c => new Color(c)));
});

test('SVGLoader: nested winding transitions distinguish nonzero, evenodd, islands and disjoint solids',() => {
  const same = 'M0 0h10v10h-10z M2 2h6v6h-6z M4 4h2v2h-2z M20 0h1v1h-1z';
  const [nonzero,evenodd,reversed] = parseSVG(`<path d="${same}"/><path d="${same}" fill-rule="evenodd"/>
    <path d="M2 2v6h6v-6z M0 0h10v10h-10z"/>`);
  for (const [path,count,area] of [[nonzero,2,101],[evenodd,3,69],[reversed,1,64]]) {
    const shapes = SVGLoader.createShapes(path);
    assert.equal(shapes.length,count);
    near(triangleArea(new ShapeGeometry(shapes)),area);
  }
});

test('SVGLoader: relative commands, packed arc flags, smooth control reflection and repeated moveto coordinates',() => {
  const [path] = parseSVG('<path d="m1e1 10 2-1 h3 v2 c1 2 3 4 5 6 s7 8 9 10 q1-1 2 2 t4 3 a5 7 30 0110-2 z m1 2l.5-.5"/>');
  const c = path.subPaths[0].curves;
  assert.deepEqual(xy(c[0].v2),[12,9]); assert.deepEqual(xy(c[2].v2),[15,11]);
  assert.deepEqual(xy(c[4].v1),[22,19]); assert.deepEqual(xy(c[6].v1),[32,32]);
  assert.ok(c[7].isEllipseCurve); nearArray(xy(c[7].getPoint(0)),[35,32]); nearArray(xy(c[7].getPoint(1)),[45,30]);
  assert.deepEqual(path.subPaths[1].getPoints().map(xy),[[11,12],[11.5,11.5]]);
  assert.throws(() => parseSVG('<path d="M2 3H4L"/>'),/parameter/);
});

test('SVGLoader: viewBox, rotate about center, skew, matrix and rounded rectangle',() => {
  const { paths } = new SVGLoader().parse(`<svg width="200" height="60" viewBox="10 5 50 30" preserveAspectRatio="none">
    <g transform="translate(10,5)"><line x1="0" y1="0" x2="50" y2="30"/></g></svg>`);
  assert.deepEqual(paths[0].subPaths[0].getPoints().map(xy),[[0,0],[200,60]]);
  const [p,rect] = parseSVG(`<g transform="matrix(1 0 0 1 10 20) skewX(45) skewY(45)">
    <path transform="rotate(90, 1,1)" d="M1 1L2 1"/></g><rect width="10" height="6" rx="2"/>`);
  const [a,b] = p.subPaths[0].getPoints(); nearArray(xy(a),[13,22]); nearArray(xy(b),[14,23]);
  assert.equal(rect.subPaths[0].curves.filter(c => c.isEllipseCurve).length,4);
  near(ShapeUtils.area(rect.subPaths[0].getPoints(64)),44+4*Math.PI,.001);
});

test('SVGLoader: endpoint-to-center arcs retain shape and sweep through a nonuniform reflected affine transform',() => {
  const d = 'M2 1A8 5 33 1 0 10 3';
  const [original,transformed,small,flat] = parseSVG(`<path d="${d}"/><path transform="matrix(-2 1 0.25 3 7 4)" d="${d}"/>
    <path d="M0 0A1 1 0 0 1 10 0"/><path d="M0 0A0 2 0 1 1 3 4"/>`);
  const a = original.currentPath.curves[0], b = transformed.currentPath.curves[0];
  assert.ok(a.aClockwise && !b.aClockwise);
  for (const t of [0,.125,.5,.75,1]) {
    const { x,y } = a.getPoint(t);
    nearArray(xy(b.getPoint(t)),[-2*x+.25*y+7,x+3*y+4]);
  }
  nearArray(xy(small.currentPath.curves[0].getPoint(.5)),[5,-5]);
  assert.ok(flat.currentPath.curves[0].isLineCurve);
});

test('SVGLoader: full ellipses survive rotated axes and arc joins do not create sliver triangles',() => {
  const [circle,donut] = parseSVG(`<circle r="10" transform="rotate(120)"/>
    <path d="M0 10A10 10 0 0 1 20 10A10 10 0 0 1 0 10Z M6 10A4 4 0 0 0 14 10A4 4 0 0 0 6 10Z"/>`);
  const [disk] = SVGLoader.createShapes(circle);
  assert.ok(disk);
  near(Math.abs(ShapeUtils.area(disk.getPoints(128))),100*Math.PI,.04);
  assert.equal(new ShapeGeometry(disk).index.count,3*(24-2));
  const [ring] = SVGLoader.createShapes(donut);
  assert.equal(ring.holes.length,1); assert.equal(ring.getPoints().length,49);
  const geometry = new ShapeGeometry(ring);
  assert.equal(geometry.index.count,3*96);
  near(triangleArea(geometry),48*(100-16)*Math.sin(2*Math.PI/48)/2,.001);
});

test('SVGLoader.pointsToStroke: butt/square/round caps, repeated point filtering and CCW triangle area',() => {
  const points = [new Vector2(),new Vector2(.0001,0),new Vector2(10,0)];
  for (const [cap,area] of [['butt',20],['square',24],['round',20+Math.PI]]) {
    const style = SVGLoader.getStrokeStyle(2,'red','miter',cap);
    assert.equal(style.strokeColor,'red');
    const geometry = SVGLoader.pointsToStroke(points,style,64);
    checkGeometry(geometry); near(triangleArea(geometry),area,.002);
    if (cap === 'butt') assert.equal(geometry.attributes.position.count,6);
  }
  assert.equal(SVGLoader.pointsToStroke([points[0]],{}),null);
});

test('SVGLoader.pointsToStroke: closed seam, miter-limit fallback, bevel and round corners',() => {
  const p = [[0,0],[10,0],[10,10]].map(a => new Vector2(...a));
  for (const [join,limit,area] of [['miter',4,40],['miter',1,39.5],['bevel',4,39.5],['round',4,39+Math.PI/4]]) {
    const g = SVGLoader.pointsToStroke(p,SVGLoader.getStrokeStyle(2,'black',join,'butt',limit),64);
    checkGeometry(g); near(triangleArea(g),area,.001);
  }
  const square = [...p,new Vector2(0,10),p[0]];
  const closed = SVGLoader.pointsToStroke(square,SVGLoader.getStrokeStyle(2));
  checkGeometry(closed); near(triangleArea(closed),80);
});

// Independent FBX encoder for fixtures. Offsets are absolute and every non-leaf
// list has the null record required by its version of the binary format.
const node = (name,props = [],children = []) => ({ name,props,children });
const int = value => {
  const bytes = Buffer.alloc(4); bytes.writeUInt32LE(value); return bytes;
};
function encoded(type, value, compression) {
  const tag = Buffer.from(type);
  if (type === 'S') {
    const data = Buffer.from(value);
    return Buffer.concat([tag,int(data.length),data]);
  }
  const [bytes,method] = { d:[8,'writeDoubleLE'], f:[4,'writeFloatLE'], l:[8,'writeBigInt64LE'], i:[4,'writeInt32LE'] }[type.toLowerCase()];
  const array = Array.isArray(value), values = array ? value : [value], data = Buffer.alloc(bytes*values.length);
  values.forEach((v,i) => data[method](type.toLowerCase() === 'l' ? BigInt(v) : v,i*bytes));
  if (!array) return Buffer.concat([tag,data]);
  const payload = compression == null ? data : deflateSync(data,{ level:compression });
  return Buffer.concat([tag,int(value.length),int(Number(compression != null)),int(payload.length),payload]);
}
function binaryDocument(version, roots) {
  const wide = version >= 7500, unit = wide ? 8 : 4, headerSize = unit*3+1;
  const signature = Buffer.concat([Buffer.from('Kaydara FBX Binary  \0\x1a\0'),int(version)]);
  let offset = signature.length;
  function serialize(n) {
    const name = Buffer.from(n.name), header = Buffer.alloc(headerSize);
    const props = Buffer.concat(n.props.map(v => Buffer.isBuffer(v) ? v : encoded(typeof v === 'string' ? 'S' : 'L',v)));
    offset += headerSize+name.length+props.length;
    const kids = n.children.map(serialize);
    if (kids.length) { kids.push(Buffer.alloc(headerSize)); offset += headerSize; }
    [offset,n.props.length,props.length].forEach((value,i) => {
      if (wide) header.writeBigUInt64LE(BigInt(value),i*unit);
      else header.writeUInt32LE(value,i*unit);
    });
    header[headerSize-1] = name.length;
    return Buffer.concat([header,name,props,...kids]);
  }
  return Buffer.concat([signature,...roots.map(serialize),Buffer.alloc(headerSize),Buffer.alloc(160,0xfa)]);
}
const arrayNode = (name,type,values,compression) => node(name,[encoded(type,values,compression)]);
const P = (name,...v) => node('P',[name,name,'','A',...v.map(n => encoded('D',n))]);
const OO = (from,to) => node('C',['OO',from,to]);
const OP = (from,to,key) => node('C',['OP',from,to,key]);
const ticks = 46186158000;
function binaryScene(version) {
  const meshID = 9007199254740993n, geometryID = 9007199254740992n;
  const geometry = node('Geometry',[geometryID,'Plate\0\x01Geometry','Mesh'],[
    arrayNode('Vertices','d',[0,0,0, 2,0,0, 2,3,0, 0,3,0],9),
    arrayNode('PolygonVertexIndex','i',[0,1,2,-4],0),
    node('LayerElementNormal',[0],[node('MappingInformationType',['ByPolygonVertex']),node('ReferenceInformationType',['Direct']),
      arrayNode('Normals','d',[0,0,1, 0,0,1, 0,0,1, 0,0,1])]),
    node('LayerElementUV',[0],[node('MappingInformationType',['ByPolygonVertex']),node('ReferenceInformationType',['IndexToDirect']),
      arrayNode('UV','d',[1,1, 0,1, 0,0, 1,0]),arrayNode('UVIndex','i',[2,3,0,1],6)]),
    node('LayerElementMaterial',[0],[node('MappingInformationType',['AllSame']),node('ReferenceInformationType',['IndexToDirect']),
      arrayNode('Materials','i',[0])]),
  ]);
  const mesh = node('Model',[meshID,'Panel\0\x01Model','Mesh'],[node('Properties70',[],[
    P('Lcl Translation',4,5,6),P('Lcl Rotation',0,0,90),P('Lcl Scaling',2,3,4),
  ])]);
  const material = node('Material',[3,'Material::Enamel',''],[node('ShadingModel',['phong']),node('Properties70',[],[
    P('DiffuseColor',.25,.5,.75), P('EmissiveColor',.1,.2,.3),P('SpecularColor',1,.75,.5),P('Shininess',42),P('Opacity',.6),
  ])]);
  const bone = (id,name,y) => node('Model',[id,name,'LimbNode'],[node('Properties70',[],[P('Lcl Translation',0,y,0)])]);
  const cluster = (id,weights,y) => node('Deformer',[id,'SubDeformer::Weights','Cluster'],[
    arrayNode('Indexes','i',[0,1,2,3]),arrayNode('Weights','d',weights,6),
    arrayNode('TransformLink','d',new Matrix4().makeTranslation(0,y,0).toArray()),
    arrayNode('Transform','d',new Matrix4().makeTranslation(4,5,6).toArray()),
  ]);
  const curve = (id,times,values) => node('AnimationCurve',[id,'AnimCurve::',''],[
    arrayNode('KeyTime','l',times.map(t => t*ticks),9),arrayNode('KeyValueFloat','f',values,6),
  ]);
  const objects = node('Objects',[],[geometry,mesh,material,bone(4,'BoneA',2),bone(5,'BoneB',3),
    node('Deformer',[6,'Skin','Skin']),cluster(7,[1,.75,.5,0],2),cluster(8,[0,.25,.5,1],5),
    node('AnimationStack',[10,'AnimStack::Move','']),node('AnimationLayer',[11,'Base','']),
    node('AnimationCurveNode',[12,'AnimCurveNode::T','']),curve(13,[0,2],[4,12]),curve(14,[0,1,2],[5,9,13]),
    node('AnimationCurveNode',[15,'AnimCurveNode::R','']),curve(16,[0,2],[0,90]),
    node('AnimationCurveNode',[17,'AnimCurveNode::S','']),curve(18,[0,2],[4,8]),
  ]);
  const connections = node('Connections',[],[
    OO(geometryID,meshID),OO(3,meshID),OO(meshID,0),OO(4,0),OO(5,4),OO(4,7),OO(5,8),OO(7,6),OO(8,6),OO(6,geometryID),
    OO(11,10),OO(12,11),OP(12,meshID,'Lcl Translation'),OP(13,12,'d|X'),OP(14,12,'d|Y'),
    OO(15,11),OP(15,5,'Lcl Rotation'),OP(16,15,'d|Z'),OO(17,11),OP(17,meshID,'Lcl Scaling'),OP(18,17,'d|Z'),
  ]);
  return binaryDocument(version,[objects,connections]);
}

for (const version of [7400,7500]) {
  test(`FBXLoader binary ${version}: compressed arrays, quad fan, corner attributes, 64-bit IDs and Phong properties`,() => {
    const buffer = binaryScene(version);
    const input = version === 7400 ? buffer.buffer.slice(buffer.byteOffset,buffer.byteOffset+buffer.byteLength) : buffer;
    const scene = new FBXLoader().parse(input,'');
    assert.ok(scene instanceof Group);
    const mesh = scene.children.find(o => o.isMesh);
    assert.ok(mesh instanceof SkinnedMesh);
    assert.equal(mesh.name,'Panel'); assert.equal(mesh.geometry.name,'Plate');
    nearArray(mesh.position.toArray(),[4,5,6]); near(mesh.rotation.z,Math.PI/2);
    nearArray(mesh.scale.toArray(),[2,3,4]);
    checkGeometry(mesh.geometry);
    const { position,normal,uv } = mesh.geometry.attributes;
    nearArray(position.array,[0,0,0,2,0,0,2,3,0, 0,0,0,2,3,0,0,3,0]);
    nearArray(normal.array,Array(6).fill([0,0,1]).flat());
    nearArray(uv.array,[0,0,1,0,1,1, 0,0,1,1,0,1]);
    near(triangleArea(mesh.geometry),6);
    assert.deepEqual(mesh.geometry.groups,[{ start:0,count:6,materialIndex:0 }]);
    assert.ok(mesh.material instanceof MeshPhongMaterial && mesh.material.transparent);
    nearArray(mesh.material.color.toArray(),[.25,.5,.75]); nearArray(mesh.material.specular.toArray(),[1,.75,.5]);
    nearArray(mesh.material.emissive.toArray(),[.1,.2,.3]); near(mesh.material.opacity,.6); near(mesh.material.shininess,42);
  });
}

test('FBXLoader: skin clusters map control points to duplicated corners; inverse bind links drive the live palette',() => {
  const scene = new FBXLoader().parse(binaryScene(7400));
  const mesh = scene.children[0], { skeleton } = mesh;
  assert.ok(skeleton instanceof Skeleton); assert.ok(skeleton.bones.every(b => b instanceof Bone));
  assert.deepEqual(skeleton.bones.map(b => b.name),['BoneA','BoneB']);
  assert.equal(skeleton.bones[1].parent,skeleton.bones[0]);
  assert.equal(skeleton.boneInverses[1].elements[13],-5);
  nearArray(mesh.bindMatrix.toArray().slice(12),[4,5,6,1]);
  const { skinIndex,skinWeight } = mesh.geometry.attributes;
  nearArray(skinWeight.array,[1,0,0,0, .75,.25,0,0, .5,.5,0,0, 1,0,0,0, .5,.5,0,0, 1,0,0,0]);
  nearArray(skinIndex.array,[0,0,0,0, 0,1,0,0, 0,1,0,0, 0,0,0,0, 0,1,0,0, 1,0,0,0]);
  skeleton.bones[1].position.x = 3; scene.updateMatrixWorld();
  const palette = mesh.getPalette(); assert.ok(palette.every(Number.isFinite));
  assert.notEqual(palette[13],palette[16+13]);
});

test('FBXLoader.loadAsync: tick conversion, sparse axes, linear resampling, quaternion and scale playback',async () => {
  const loader = new FBXLoader(); assert.ok(loader instanceof Loader);
  const scene = await loader.loadAsync(dataURI('application/octet-stream',binaryScene(7500)));
  assert.equal(scene.animations.length,1);
  const [clip] = scene.animations;
  assert.ok(clip instanceof AnimationClip); assert.equal(clip.name,'Move'); near(clip.duration,2);
  const [move,turn,scale] = clip.tracks;
  assert.ok(move instanceof VectorKeyframeTrack && turn instanceof QuaternionKeyframeTrack && scale instanceof VectorKeyframeTrack);
  assert.equal(move.name,'Panel.position'); assert.equal(turn.name,'BoneB.quaternion'); assert.equal(scale.name,'Panel.scale');
  nearArray(move.times,[0,1,2]); nearArray(move.values,[4,5,6,8,9,6,12,13,6]);
  nearArray(turn.values,[0,0,0,1,0,0,Math.SQRT1_2,Math.SQRT1_2]); nearArray(scale.values,[2,3,4,2,3,8]);
  clip.sample(1);
  const mesh = scene.children[0];
  nearArray(mesh.position.toArray(),[8,9,6]); nearArray(mesh.scale.toArray(),[2,3,6]);
  near(mesh.skeleton.bones[1].rotation.z,Math.PI/4);
});

test('FBXLoader: dynamic Huffman blocks inflate synchronously, malformed checksums and offsets are rejected',() => {
  const vertices = Array.from({ length:3072 },(_,i) => (i*31)%257);
  const compressed = encoded('d',vertices,9);
  assert.equal((compressed[15]>>1)&3,2,'fixture must use dynamic Huffman codes');
  const document = () => binaryDocument(7500,[node('Objects',[],[
    node('Geometry',[1,'Geo','Mesh'],[node('Vertices',[compressed]),arrayNode('PolygonVertexIndex','i',[0,500,-1024])]),
    node('Model',[2,'Mesh','Mesh']),
  ]),node('Connections',[],[OO(1,2)])]);
  const loader = new FBXLoader(), valid = document();
  nearArray(loader.parse(valid).children[0].geometry.attributes.position.array,
    [...vertices.slice(0,3),...vertices.slice(1500,1503),...vertices.slice(-3)]);
  compressed[compressed.length-1] ^= 1;
  assert.throws(() => loader.parse(document()),/compressed array/);
  valid.writeBigUInt64LE(2n**34n,27);
  assert.throws(() => loader.parse(valid),/node bounds/);
});

const ascii = `; FBX 7.4.0 project file
FBXHeaderExtension: { FBXVersion: 7400 }
Objects: {
  Model: 100, "Model::Parent", "Null" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A", 2,3,4 } }
  Model: 101, "Model::Child", "Mesh" { Properties70: {
    P: "Lcl Translation", "Lcl Translation", "", "A", 5,6,7
    P: "Lcl Scaling", "Lcl Scaling", "", "A", 2,2,2
  } }
  Geometry: 102, "Geometry::Quad", "Mesh" {
    Vertices: *12 { a: 0,0,0,1,0,0,
       1,1,0,0,1e0,0 }
    PolygonVertexIndex: *6 { a: 0,1,-3,0,2,-4 }
    LayerElementNormal: 0 {
      MappingInformationType: "ByVertice" ReferenceInformationType: "IndexToDirect"
      Normals: *6 { a: 0,0,1,0,1,0 } NormalsIndex: *4 { a: 0,1,0,1 }
    }
    LayerElementUV: 0 {
      MappingInformationType: "ByVertice" ReferenceInformationType: "Direct"
      UV: *8 { a: 0,0,1,0,1,1,0,1 }
    }
    LayerElementColor: 0 {
      MappingInformationType: "ByPolygonVertex" ReferenceInformationType: "IndexToDirect"
      Colors: *8 { a: 1,0,0,1,0,0,1,1 } ColorIndex: *6 { a: 0,0,0,1,1,1 }
    }
    LayerElementMaterial: 0 {
      MappingInformationType: "ByPolygon" ReferenceInformationType: "IndexToDirect"
      Materials: *2 { a: 1,0 }
    }
  }
  Material: 103, "Material::Clay", "" {
    ShadingModel: "Lambert"
    Properties70: {
      P: "DiffuseColor", "Color", "", "A", .5,.25,1
      P: "TransparencyFactor", "Number", "", "A", .25
    }
  }
  Material: 104, "Material::Paint", "" { ShadingModel: "Phong" }
}
Connections: {
  C: "OO",100,0
  C: "OO",101,100 ; child model
  C: "OO",102,101
  C: "OO",103,101
  C: "OO",104,101
}`;

test('ASCII FBX: hierarchy, indexed ByVertice normals, direct UVs, corner colors, multi-material groups and Lambert',() => {
  const scene = new FBXLoader().parse(new TextEncoder().encode(ascii));
  assert.deepEqual(scene.animations,[]);
  const [parent] = scene.children, [mesh] = parent.children;
  assert.ok(parent instanceof Group && mesh instanceof Mesh && !mesh.isSkinnedMesh);
  assert.equal(parent.name,'Parent'); assert.equal(mesh.name,'Child');
  nearArray(new Vector3().setFromMatrixPosition(mesh.matrixWorld).toArray(),[7,9,11]);
  nearArray(mesh.scale.toArray(),[2,2,2]);
  const [clay,paint] = mesh.material;
  assert.ok(clay instanceof MeshLambertMaterial && paint instanceof MeshPhongMaterial);
  assert.ok(clay.vertexColors && paint.vertexColors);
  assert.equal(clay.name,'Clay'); nearArray(clay.color.toArray(),[.5,.25,1]); near(clay.opacity,.75);
  checkGeometry(mesh.geometry);
  const { normal,uv,color } = mesh.geometry.attributes;
  nearArray(normal.array,[0,0,1,0,1,0,0,0,1, 0,0,1,0,0,1,0,1,0]);
  nearArray(uv.array,[0,0,1,0,1,1, 0,0,1,1,0,1]);
  nearArray(color.array,[1,0,0,1,0,0,1,0,0, 0,0,1,0,0,1,0,0,1]);
  assert.deepEqual(mesh.geometry.groups,[{ start:0,count:3,materialIndex:1 },{ start:3,count:3,materialIndex:0 }]);
  assert.throws(() => new FBXLoader().parse(ascii.replace('0,1,-3','0,9,-3')),/control point/);
});

test('ASCII FBX: full-turn rotation keys are split for quaternion interpolation',() => {
  const scene = new FBXLoader().parse(`Objects: {
    Model: 1, "Model::Pivot", "Null" {}
    AnimationStack: 2, "AnimStack::Turn", "" {}
    AnimationLayer: 3, "Base", "" {}
    AnimationCurveNode: 4, "AnimCurveNode::R", "" {}
    AnimationCurve: 5, "Spin", "" {
      KeyTime: *2 { a: 0,${ticks} } KeyValueFloat: *2 { a: 0,360 }
    }
  } Connections: {
    C: "OO",3,2 C: "OO",4,3 C: "OP",4,1,"Lcl Rotation" C: "OP",5,4,"d|Y"
  }`);
  const [clip] = scene.animations, [track] = clip.tracks;
  assert.equal(clip.name,'Turn'); nearArray(track.times,[0,.5,1]);
  nearArray(track.sample(.25),[0,Math.SQRT1_2,0,Math.SQRT1_2]);
  nearArray(track.sample(.75),[0,Math.SQRT1_2,0,-Math.SQRT1_2]);
});

function element() {
  return {
    ownerDocument:{ createElement:element }, style:{}, children:[], parentNode:null,
    setAttribute(key,value) { this[key] = value; },
    appendChild(child) { child.parentNode?.removeChild(child); this.children.push(child); child.parentNode = this; },
    removeChild(child) {
      const i = this.children.indexOf(child); assert.notEqual(i,-1);
      this.children.splice(i,1); child.parentNode = null;
    },
    cloneNode(deep) {
      const copy = element(); copy.style = { ...this.style }; copy.textContent = this.textContent;
      if (deep) for (const child of this.children) copy.appendChild(child.cloneNode(true));
      return copy;
    },
  };
}

test('CSS2DObject: copy and clone have independent elements, transforms, layers and centers; removal/disposal detach DOM',() => {
  const original = new CSS2DObject(element());
  original.element.appendChild(element()); original.name = 'Marker'; original.position.set(1,2,3);
  original.center.set(.25,1); original.layers.set(2); original.add(new CSS2DObject(element()));
  assert.ok(original instanceof Object3D && original.isCSS2DObject);
  const copy = original.clone();
  assert.notEqual(copy.element,original.element); assert.notEqual(copy.element.children[0],original.element.children[0]);
  assert.notEqual(copy.children[0],original.children[0]); assert.equal(copy.element.draggable,'false');
  assert.deepEqual(copy.position,original.position); assert.equal(copy.layers.mask,4);
  assert.deepEqual(copy.center,original.center); assert.notEqual(copy.center,original.center);
  const shallow = new CSS2DObject(element()).copy(copy,false); assert.equal(shallow.children.length,0);
  const container = element(), scene = new Scene(); scene.add(copy);
  container.appendChild(copy.element); container.appendChild(copy.children[0].element);
  let removed = 0; copy.addEventListener('removed',() => removed++);
  scene.remove(copy); assert.equal(removed,1); assert.equal(container.children.length,0);
  scene.add(copy); container.appendChild(copy.element); copy.dispose(); copy.dispose();
  assert.equal(removed,2); assert.equal(copy.parent,null); assert.equal(container.children.length,0);
});

test('CSS2DRenderer: world-to-pixel projection, near/far clipping, depth order, visibility, layers and stale group cleanup',() => {
  const root = element(), renderer = new CSS2DRenderer({ element:root });
  const scene = new Scene(), camera = new PerspectiveCamera(90,2,1,20), group = new Group();
  renderer.setSize(800,400); assert.deepEqual(renderer.getSize(),{ width:800,height:400 });
  assert.equal(renderer.domElement,root); assert.equal(root.style.height,'400px');
  camera.position.z = 4; group.position.x = 2; scene.add(group);
  const [nearer,farther,behind,tooNear,tooFar] = [0,-4,6,3.5,-20].map(z => {
    const label = new CSS2DObject(element()); label.position.set(0,1,z); group.add(label); return label;
  });
  farther.center.set(.25,1);
  renderer.render(scene,camera);
  assert.equal(nearer.element.style.transform,'translate(-50%,-50%) translate(500px,150px)');
  assert.equal(farther.element.style.transform,'translate(-25%,-100%) translate(450px,175px)');
  assert.ok(+nearer.element.style.zIndex > +farther.element.style.zIndex);
  for (const label of [behind,tooNear,tooFar]) assert.equal(label.element.style.display,'none');
  assert.equal(root.children.length,2);
  farther.renderOrder = 3; renderer.render(scene,camera);
  assert.ok(+nearer.element.style.zIndex < +farther.element.style.zIndex);
  nearer.layers.set(1); renderer.render(scene,camera); assert.equal(nearer.element.style.display,'none');
  group.visible = false; renderer.render(scene,camera); assert.equal(farther.element.style.display,'none');
  scene.remove(group); renderer.render(scene,camera); assert.equal(root.children.length,0);
});

test('CSS2DRenderer includes the exact near and far boundaries even with translated cameras',() => {
  const renderer = new CSS2DRenderer(), scene = new Scene(), camera = new PerspectiveCamera(60,1,.1,1000);
  const label = new CSS2DObject(); scene.add(label); camera.position.z = 100;
  for (const [distance,display] of [[.1,''],[1000,''],[.09,'none'],[1000.1,'none']]) {
    label.position.z = camera.position.z-distance; renderer.render(scene,camera);
    assert.equal(label.element.style.display,display);
  }
});

test('CSS2DRenderer: orthographic clipping and default headless elements',() => {
  const renderer = new CSS2DRenderer(), scene = new Scene(), camera = new OrthographicCamera(-2,2,2,-2,1,10);
  const label = new CSS2DObject(); label.position.set(1,1,-3); scene.add(label);
  renderer.setSize(100,100); renderer.render(scene,camera);
  assert.equal(label.element.style.transform,'translate(-50%,-50%) translate(75px,25px)');
  label.position.z = -.25; renderer.render(scene,camera); assert.equal(label.element.style.display,'none');
  camera.depthClip = 'negative-one-to-one'; camera.updateProjectionMatrix();
  label.position.z = -2; renderer.render(scene,camera); assert.equal(label.element.style.display,'');
});

test('CSS3DRenderer: exact perspective and object matrix strings, clone, visibility and removal',() => {
  const root = element(), renderer = new CSS3DRenderer({ element:root }), camera = new PerspectiveCamera(90,2,1,100);
  const scene = new Scene(), object = new CSS3DObject(element());
  assert.ok(object.isCSS3DObject && object instanceof Object3D);
  camera.position.set(1,2,10); object.position.set(3,4,5); object.scale.set(2,3,4); scene.add(object);
  renderer.setSize(600,300); renderer.render(scene,camera);
  assert.deepEqual(renderer.getSize(),{ width:600,height:300 });
  const cameraElement = object.element.parentNode;
  assert.equal(cameraElement.parentNode.parentNode,root); assert.equal(cameraElement.style.transformStyle,'preserve-3d');
  assert.equal(cameraElement.style.transform,'perspective(150px) translateZ(150px) matrix3d(1,0,0,0,0,-1,0,0,0,0,1,0,-1,2,-10,1) translate(300px,150px)');
  assert.equal(object.element.style.transform,'translate(-50%,-50%) matrix3d(2,0,0,0,0,-3,0,0,0,0,4,0,3,4,5,1)');
  const clone = object.clone(); assert.notEqual(clone.element,object.element); assert.deepEqual(clone.scale,object.scale);
  object.visible = false; renderer.render(scene,camera); assert.equal(object.element.style.display,'none');
  scene.remove(object); assert.equal(cameraElement.children.length,0);
});

test('CSS3DRenderer: asymmetric orthographic camera applies zoom and frustum center without perspective',() => {
  const renderer = new CSS3DRenderer({ element:element() }), camera = new OrthographicCamera(-2,6,3,-1,.1,20);
  const scene = new Scene(), obj = new CSS3DObject(element()); scene.add(obj);
  camera.zoom = 2; camera.updateProjectionMatrix(); camera.position.z = 8;
  renderer.setSize(800,400); renderer.render(scene,camera);
  assert.equal(obj.element.parentNode.style.transform,'scale(200) translate(-2px,1px) matrix3d(1,0,0,0,0,-1,0,0,0,0,1,0,0,0,-8,1) translate(400px,200px)');
  assert.equal(obj.element.style.transform,'translate(-50%,-50%) matrix3d(1,0,0,0,0,-1,0,0,0,0,1,0,0,0,0,1)');
});

test('CSS3DSprite: world orientation follows camera, with independent roll and world scale',() => {
  const renderer = new CSS3DRenderer({ element:element() }), camera = new PerspectiveCamera();
  const scene = new Scene(), sprite = new CSS3DSprite(element());
  assert.ok(sprite instanceof CSS3DObject && sprite.isCSS3DSprite); assert.equal(sprite.rotation2D,0);
  camera.rotation.y = Math.PI/2; sprite.rotation.x = .4; sprite.position.set(-5,0,0); sprite.scale.set(2,3,4);
  scene.add(sprite); renderer.setSize(640,480); renderer.render(scene,camera);
  const values = () => sprite.element.style.transform.split('matrix3d(')[1].slice(0,-1).split(',').map(Number);
  nearArray(values(),[0,0,-2,0,0,-3,0,0,4,0,0,0,-5,0,0,1]);
  sprite.rotation2D = Math.PI/2; renderer.render(scene,camera);
  nearArray(values(),[0,2,0,0,0,0,-3,0,4,0,0,0,-5,0,0,1]);
  const copy = sprite.clone(); assert.equal(copy.rotation2D,sprite.rotation2D); assert.notEqual(copy.element,sprite.element);
  camera.rotation.y = 0; renderer.render(scene,camera);
  nearArray(values(),[0,2,0,0,3,0,0,0,0,0,4,0,-5,0,0,1]);
  sprite.dispose(); assert.equal(sprite.element.parentNode,null);
});
