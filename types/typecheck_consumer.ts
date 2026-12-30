// Compile as a consumer of the package exports, not via relative declaration imports.
import {
  ACESFilmicToneMapping, AgXToneMapping, AmbientLight, AnimationClip, AnimationMixer, Bone, BoxGeometry,
  BufferAttribute, BufferGeometry, CapsuleGeometry, CircleGeometry, Color, ColorRamp, ConeGeometry,
  CubeTexture, CylinderGeometry, DataTexture, DirectionalLight, DoubleSide, Easing, EdgesGeometry,
  EffectComposer, ExtrudeGeometry, FlyControls, GLTFLoader, Group, HemisphereLight,
  IcosahedronGeometry, InstancedMesh, LatheGeometry, Matrix4, Mesh, MeshBasicMaterial,
  MeshLambertMaterial, MeshPhysicalMaterial, MeshStandardMaterial, OBJLoader, OrbitControls,
  OctahedronGeometry, OrthographicCamera, PLYLoader, PMREMGenerator, PerspectiveCamera, PlaneGeometry, PointLight,
  Quaternion, RectAreaLight, RingGeometry, STLLoader, Skeleton, SkinnedMesh, SphereGeometry,
  SpotLight, TetrahedronGeometry, TorusGeometry, TorusKnotGeometry, TrackballControls, TubeGeometry, Vector2,
  Vector3, WebGPURenderer, WebGLRenderer, createAutoRenderer, createWalker, encodePNG,
  hullTextures, initRattleEngine, type ComposerOptions, type GLTF, type RendererOptions,
  generateAtmosphereLuts, generateCloudVolumes, generateStarCatalog, buildCurvedTerrainGrid,
  Data3DTexture, FloatType, HalfFloatType, UnsignedByteType, RGBA32FFormat, R16FFormat, float32ToFloat16Array,
} from 'three-rattle';
import {
  ALOLoader, BC1Format, BC5Format, Box3, CanvasTexture, CompactSkinPalette, CompressedArrayTexture,
  CompressedTexture, DataArrayTexture, DepthTexture, FrameGraph, Frustum, InstancedBufferAttribute,
  InstancedBufferGeometry, InstancedSkinAtlas, Line, LineBasicMaterial, LineSegments, Matrix3,
  PingPongTarget, Points, PointsMaterial, RawShaderMaterial, Raycaster, RenderTarget, Scene,
  ShaderFamilyRegistry, ShaderMaterial, Sprite, SpriteMaterial, Vector4, simple, type ALOModel,
} from 'three-rattle/scene';
import { decodeCompressedBlock, type ComputePass } from 'three-rattle/webgpu';
import * as T from 'three-rattle';
import * as Core from 'three-rattle/core';
import { collectInspectorSnapshot, collectSceneTree, mountInspector, type InspectorSnapshot, type SceneInspector } from 'three-rattle/inspector';
import * as GPU from 'three-rattle/webgpu';
import * as GL from 'three-rattle/webgl2';
import * as Graph from 'three-rattle/scene';
import { Fn, If, TSL, ShaderNode, MeshPhysicalNodeMaterial, compileNodeMaterial, uniform, uv, vec3 } from 'three-rattle/tsl';
import { GaussianSplatCloud, SplatSorter, parseSplatPLY } from 'three-rattle/splats';
import { MeshletBuilder, MeshletMesh } from 'three-rattle/meshlet';
import { NavMeshBuilder, NavCrowd } from 'three-rattle/nav';
import {
  AimIK, AnimStateMachine, Spring, Timeline, Tween, BlendSpace2D, CameraRig, TwoBoneIK, FabrikIK,
  blendMorphTargets, blendSkeletonPoses, skinMeshCofactor,
} from 'three-rattle/animgraph';
import {
  ParticleSystem, VfxGraph, SphereEmitter, GravityModule, DragModule, ColorOverLifeModule,
  TerrainDecalPool, buildTerrainDecalsMesh, RibbonTrail3D, buildRibbon3DMesh,
} from 'three-rattle/vfx';
import { SoftBodyLattice, XpbdSolver } from 'three-rattle/softbody';
import {
  BodyKind, ClothPinMode, CollisionWorld2D, CollisionWorld3D, DofLock, HitKind,
  PhysicsWorld2D, PhysicsWorld3D, SweepShapeKind, ensureCompiledPhysicsModule,
  getCompiledPhysicsModule, initPhysicsEngine, isPhysicsReady,
  type CharacterState2D, type CharacterState3D, type Cloth3D, type Ragdoll3D,
} from 'three-rattle/physics';
import {
  Ktx2Format, Ktx2FormatName, MeshoptFilter, MeshoptMode, createMeshoptDecoder,
  decodeBc3Rgba, decodeBc7Rgba, decodeMeshoptBufferView, decodeMeshoptFilter,
  decodeMeshoptIndexBuffer, decodeMeshoptIndexSequence, decodeMeshoptVertexBuffer,
  encodeKtx2, encodeMeshoptIndexBuffer, encodeMeshoptVertexBuffer,
  ensureCompiledMeshToolsModule, generateLodChain, getCompiledMeshToolsModule,
  initMeshTools, isMeshToolsReady, lodProjectedFraction, parseKtx2, selectLodLevel,
  simplifyGeometry, simplifyMesh, validateKtx2,
  type BloodMeshoptDecoder, type LodChainResult, type ParsedKtx2, type SimplifiedMesh,
} from 'three-rattle/mesh-tools';
import {
  AUDIO_WORKLET_LOW_WATER_FRAMES, AUDIO_WORKLET_PROCESSOR_NAME, AUDIO_WORKLET_PROCESSOR_SOURCE,
  AUDIO_WORKLET_RING_FRAMES, AudioAttenuation, AudioBus, AudioDuckMode, AudioEffect,
  AudioEffectKind, AudioListener3D, AudioMixer, AudioSfxPreset, AudioSource3D, AudioWaveKind,
  AudioWorkletRingBuffer, AudioWorkletStreamer, createAudioWorkletStreamer, deinterleaveStereo,
  encodeQoaStereo, ensureCompiledAudioModule, getAudioCapabilities, getCompiledAudioModule,
  initAudioEngine, isAudioReady, measurePeakRms, mixGainAccumulate,
  type AudioCapabilities, type AudioPeakRms, type AudioPlanarResult,
} from 'three-rattle/audio';
import {
  REPLAY_MAGIC, REPLAY_VERSION, REPLAY_HEADER_BYTES, REPLAY_FRAME_BYTES, REPLAY_FRAME_WORDS,
  MAX_REPLAY_FRAMES, REPLAY_FLAG_CLOSE, REPLAY_FLAG_GP_CONNECTED, REPLAY_FLAG_GP_POST_DZ,
  ReplayErrorCode, ReplayDecodeError, ReplayFrame, InputRecorder, InputReplay,
  replayChecksum64, encodeReplay, decodeReplay, tryDecodeReplay, imageDiff,
  type ImageDiffResult, type ReplayDecodeResult,
} from 'three-rattle/replay';
import { ensureCompiledBloodModule, float32ToFloat16Fast, isBloodReady, mulMat4Batch, packTrsMatrices, radixSortU32, stepParticlesSoA } from 'three-rattle/blood';
import { GridNavMap, computeDistanceField2D, findPathJPS, findPathLazyTheta } from 'three-rattle/grid-nav';
import { Crowd2D, stepFusedCrowdBatch, stepOrcaBatch, stepPibtBatch, stepSocialForceBatch } from 'three-rattle/crowd2d';
import { BpackArchive, encodeBpack, fnv1a64Path } from 'three-rattle/bpack';
import { CascadedShadowSystem } from 'three-rattle/csm';
import { WebGpuOitSystem } from 'three-rattle/oit';
import { WebGpuTaaSystem } from 'three-rattle/taa';
import { GpuDrivenScene } from 'three-rattle/gpu-driven';
import { GPUCuller, cullSphereCPU, extractFrustumPlanes } from 'three-rattle/gpu-cull';
import { HiZOcclusionSystem, computeHiZMipDims } from 'three-rattle/hiz';
import { ClusteredForwardSystem, makeProjectedDecal } from 'three-rattle/clustered-lighting';
import { WorldSdfLighting, bakeWorldSdf, patchWorldSdfCrater, sampleWorldSdfCPU } from 'three-rattle/world-sdf';
import { NavierStokesSmokePlume, buildSmokeShaders } from 'three-rattle/smoke-ns';
import { VgmMeshletEngine, buildMeshletClusters, packClusterMetaBuffer } from 'three-rattle/meshlet-gpu';
import { GpuHdrProbeSystem } from 'three-rattle/gpu-pmrem';
import { GpuComputeParticles, GpuSkinBlender } from 'three-rattle/gpu-skin-particles';
import { GPUWeatherField, createSeededWeatherParticles } from 'three-rattle/weather-gpu';
import { spatialFragment, spatialShader } from 'three-rattle/spatial-upscale';
import { WebGpuBloomCompute } from 'three-rattle/bloom';
import * as ColorScience from 'three-rattle/color-science';
import * as Ibl from 'three-rattle/ibl';
import * as Lighting from 'three-rattle/lighting';
import * as Fog from 'three-rattle/volumetrics';
import * as Sky from 'three-rattle/space-sky';
import * as Rig from 'three-rattle/anim-rig';
import * as Energy from 'three-rattle/energy-fx';
import * as Nebula from 'three-rattle/nebula-fx';
import { initBloodEngine, type BloodEngineExports } from 'three-rattle/blood';
import { moltenLavaShader } from 'three-rattle/molten-fx';
import { spomConfigForTier, spomSurfaceReliefShader } from 'three-rattle/spom-fx';
import { physicalWaterShader } from 'three-rattle/water-fx';
import { weatherCloudShadowHelper, weatherOpticalHelpers, weatherPuddleRippleShader, weatherWetFilmHelper, weatherWindBendHelper } from 'three-rattle/weather-fx';

// Value-level equivalence in both directions, independent of erased interfaces.
const entries: [typeof T, typeof GPU, typeof GL, typeof Graph] = [GPU, GL, Graph, T];
const revision: '169' = entries[0].REVISION;
import { WebGL2Renderer, WebGLRenderTarget, releaseSharedResources } from 'three-rattle/webgl2';

export async function orbitalExample(params?: Float32Array) {
  const engine = await initRattleEngine(undefined, { required: true });
  if (!engine.test_atmosphere_clouds_sky()) throw new Error('Orbital engine self-test failed');
  const sky = generateAtmosphereLuts({ planetId: 2, params, muSW: 8, nuSlices: 4 });
  const scattering: Data3DTexture<Uint16Array> = sky.scattering;
  const halves: Uint16Array = sky.raw.transmittance;
  const clouds = generateCloudVolumes({ shapeSize: 32, seed: 42, coverageBias: -0.2 });
  const weather: DataTexture<Uint8Array> = clouds.weather;
  weather.type = UnsignedByteType;
  const mask = new DataTexture(float32ToFloat16Array(new Float32Array(4)), 2, 2, R16FFormat, HalfFloatType);
  const volume = new Data3DTexture(new Float32Array(32), 2, 2, 2, RGBA32FFormat, FloatType);
  volume.wrapR = clouds.detail.clone().wrapR;
  const stars: Float32Array = generateStarCatalog(128, 42);
  const { vertices, indices, vertexCount, indexCount } = buildCurvedTerrainGrid(17, 600, 1000, 20);
  const geometry = new BufferGeometry().setIndex(new BufferAttribute(indices, 1));
  return { sky, scattering, halves, clouds, mask, volume, stars, geometry, vertices, vertexCount, indexCount };
}

export async function start(canvas: HTMLCanvasElement, model: URL) {
  const engine = await initRattleEngine(undefined, { required: true });
  const scratch = engine.rattle_alloc(64);
  if (scratch) engine.rattle_free(scratch, 64);
  const composerOptions: ComposerOptions = {
    shadows: true, ssao: true, fxaa: false, pmrem: true, bloom: true, bloomStrength: 0.45,
    bloomThreshold: 1, toneMapping: ACESFilmicToneMapping, exposure: 1,
  };
  const options: RendererOptions = { canvas, composer: composerOptions, antialias: true };
  const scene = new Scene();
  const camera = new PerspectiveCamera(48, 16 / 9, 0.1, 500);
  camera.position.set(0, 4, 10);
  camera.lookAt(new Vector3());
  const sun = new DirectionalLight(0xffeedd, 3);
  sun.position.set(6, 8, 4);
  sun.castShadow = true;
  scene.add(sun, new AmbientLight(0xffffff, 0.2), new HemisphereLight(0xcceeff, 0x332222, 0.6),
    new PointLight(0xff8844, 2, 8), new SpotLight(0x4488ff, 3, 25, 0.6, 0.2),
    new RectAreaLight(0xffffff, 0.3, 4, 2));

  const { levels, lut, size } = new PMREMGenerator().generate(32);
  const faces = levels[0].faces.map(data => ({ data, width: size, height: size }));
  const cube = new CubeTexture(faces);
  const lookup = new DataTexture(lut, size, size);
  await encodePNG(lookup.image.data, size, size);
  const material = new MeshPhysicalMaterial({ ...hullTextures(64), color: '#b0d8ff',
    metalness: 0.7, roughness: 0.3, clearcoat: 0.7, normalScale: new Vector2(1, 1), side: DoubleSide });
  const fleet = new InstancedMesh(new BoxGeometry(0.4, 0.4, 0.8), material, 8);
  const ramp = new ColorRamp([[0, '#44bbff'], [1, new Color(0xff8800)]]);
  for (let i = 0; i < fleet.count; ++i) {
    const t = i / (fleet.count - 1);
    fleet.setMatrixAt(i, new Matrix4().compose(new Vector3(i - 4, 2, 0),
      new Quaternion().setFromAxisAngle(camera.up, t), new Vector3().setScalar(1)));
    fleet.setColorAt(i, ramp.sample(Easing.sineInOut(t)));
  }
  const floor = new Mesh(new PlaneGeometry(16, 16), new MeshLambertMaterial({ color: 0x303040 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  const walker = createWalker(material);
  const group = new Group().add(walker, fleet);
  const asset: GLTF = await new GLTFLoader().loadAsync(model);
  scene.add(floor, group, asset.scene);
  const renderer = await createAutoRenderer(options);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const composer = new EffectComposer(renderer, composerOptions);
  composer.addPass('shadows').insertPass({ name: 'bloom', enabled: true }, 1);
  composer.setSize(960, 540);
  renderer.setComposerOptions({ toneMapping: AgXToneMapping });
  const controls = new OrbitControls(camera, canvas);
  const lost = renderer.onContextLost(reason => console.warn('Paused', reason));
  const restored = renderer.onContextRestored(() => composer.render(scene, camera));
  const mixer = new AnimationMixer(asset.scene);
  if (asset.animations[0]) mixer.clipAction(asset.animations[0]).play();
  let frame: number, previous = performance.now();
  function draw(ms: number) {
    if (renderer.isDisposed) return;
    walker.animate(ms / 1000);
    mixer.update((ms - previous) / 1000);
    previous = ms;
    controls.update();
    composer.render(scene, camera);
    frame = requestAnimationFrame(draw);
  }
  frame = requestAnimationFrame(draw);
  return () => {
    cancelAnimationFrame(frame);
    lost(); restored(); controls.dispose(); composer.dispose(); scene.dispose(); cube.dispose(); lookup.dispose();
  };
}

export async function coreExample(canvas: HTMLCanvasElement, meshopt: unknown) {
  const scene: Scene = new Core.Scene(), camera = new Core.PerspectiveCamera(50, 2, .1, 100);
  const mesh = new Core.InstancedMesh(new Core.BoxGeometry(), new Core.MeshStandardMaterial({ roughness: .3 }), 4);
  scene.add(mesh, new Core.DirectionalLight(0xffffff, 3));
  const options: Core.RendererOptions<HTMLCanvasElement> = { canvas, reversedDepthBuffer: true, computeBloom: true };
  const renderer = await new Core.WebGPURenderer(options).init();
  const reversed: boolean = renderer.reversedDepthBuffer;
  const composer = new Core.EffectComposer(renderer, {
    toneMapping: Core.AgXToneMapping, computeBloom: { streak: true, mode: 2, cutoff: 1 },
  });
  const inspector: SceneInspector = mountInspector(renderer, scene, camera, { composer, headless: true });
  const snapshot: InspectorSnapshot = collectInspectorSnapshot(renderer, scene, camera);
  const tree = collectSceneTree(scene);
  const culler = new GPUCuller(renderer.device);
  const attach: Core.GpuCullerAttachOptions = { instanceCount: mesh.count, minPixelRadius: .5 };
  const detach: () => void = renderer.attachGpuCuller(culler, mesh, attach);
  const stage: T.ComputeHookStage = 'postOpaque';
  const hook = (context: Core.ComputeHookContext) => {
    const { encoder, depthView, width, height, samples, camera } = context;
    if (depthView) renderer.hiz?.build(encoder, depthView, width, height, samples, camera);
  };
  renderer.addComputeHook(stage, hook);
  const graph = new Core.FrameGraph<typeof renderer>().declareTarget('lit', { width: 64, height: 64, depth: true, samples: 4 });
  const draw: Core.FrameGraphPass<typeof renderer> = {
    name: 'draw', outputs: ['lit'], target: 'lit', execute(r) { r.render(scene, camera); },
  };
  graph.beginFrame(renderer);
  try {
    graph.addPass(draw).addPass({ inputs: ['lit'], target: null, execute() {
      const target: RenderTarget | null = graph.getTarget('lit');
      if (target) console.log(target.width);
    } }).run();
  } finally {
    graph.dispose(); renderer.removeComputeHook(hook); detach(); culler.dispose(); inspector.dispose(); composer.dispose(); scene.dispose();
  }
  const loader: T.GLTFLoaderV2 = new T.GLTFLoaderV2().setMeshoptDecoder(meshopt);
  const compat: GLTFLoader = new GLTFLoader().setMeshoptDecoder(meshopt);
  return { snapshot, tree, reversed, loader, compat };
}

export async function rendererExamples(a: HTMLCanvasElement, b: HTMLCanvasElement, c: HTMLCanvasElement) {
  const scene = new Scene(), camera = new OrthographicCamera(-2, 2, 2, -2);
  const gpu = await new WebGPURenderer({ canvas: a, dpr: 1, reversedDepthBuffer: true, composer: { computeBloom: true } }).init();
  if (gpu.backend === 'webgpu') {
    gpu.clusteredLighting = new ClusteredForwardSystem(gpu.device);
    gpu.hiz = new HiZOcclusionSystem(gpu.device);
    gpu.lightingCompute = new Lighting.WebGpuLightingCompute(gpu.device);
    gpu.csm = CascadedShadowSystem.enable(gpu, { cascades: 4, pcss: true });
    gpu.oit = WebGpuOitSystem.enable(gpu);
    gpu.taa = WebGpuTaaSystem.enable(gpu, { renderScale: .67 });
    gpu.setComposerOptions({ applyIndirectGi: true, indirectGiStrength: .7, ssrStrength: .9 });
    const resident = new GpuDrivenScene(gpu.device, { capacity: 100000 });
    resident.registerArchetype(0, { indexCount: 36 });
    const mesh = { geometry: new BoxGeometry(), material: new MeshStandardMaterial() };
    const detach = gpu.attachGpuDrivenScene(resident, [{ archetypeId: 0, mesh }], { hiz: gpu.hiz });
    gpu.render(scene, camera);
    detach(); resident.dispose(); mesh.geometry.dispose(); mesh.material.dispose();
    gpu.volumetricFog = new Fog.WebGpuVolumetricFog(gpu.device);
    const hook: T.ComputeHook = ({ frame, scene }) => console.log(frame, scene.children.length);
    gpu.addComputeHook('preOpaque', hook).addComputeHook('postComposite', hook).removeComputeHook(hook);
  }
  gpu.setSize(320, 240, false);
  await gpu.renderAsync(scene, camera);
  const gl: WebGL2Renderer = new WebGLRenderer({ canvas: b });
  gl.setPixelRatio(1);
  gl.getContext().flush();
  const target = new WebGLRenderTarget(32, 32);
  gl.setRenderTarget(target).render(scene, camera);
  const pixel: Uint8Array = gl.readRenderTargetPixels(target, 0, 0, 1, 1, new Uint8Array(4));
  gl.setRenderTarget(null);
  const auto = await createAutoRenderer({ canvas: c });
  if (auto.backend === 'webgpu') {
    const lowLevel = auto.impl;
    lowLevel.setRenderTarget(target).render(scene, camera);
    const pending: Promise<Uint8Array> = lowLevel.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    await pending;
  }
  target.dispose();
  const trackball = new TrackballControls(camera, b);
  const fly = new FlyControls(camera, a);
  fly.update(1 / 60); trackball.update();
  gpu.csm?.dispose(); gpu.oit?.dispose(); gpu.taa?.dispose(); gpu.worldSdf?.dispose();
  gpu.clusteredLighting?.dispose(); gpu.hiz?.dispose(); gpu.lightingCompute?.dispose(); gpu.volumetricFog?.dispose();
  fly.dispose(); trackball.dispose(); gl.dispose(); gpu.dispose(); auto.dispose();
}

export function geometryExamples(obj: string, stl: ArrayBuffer, ply: Uint8Array) {
  const shape = [new Vector2(0, 0), new Vector2(1, 0), new Vector2(0, 1)];
  const path = { getPoint: (t: number) => new Vector3(t, t * t, 0) };
  const geometry = new BufferGeometry().setAttribute('position',
    new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3))
    .setIndex([0, 1, 2]).computeVertexNormals();
  const edges = new EdgesGeometry(geometry, 15);
  console.log('Line segments:', edges.attributes.position.count / 2);
  edges.dispose();
  const meshes = [geometry, new SphereGeometry(), new CapsuleGeometry(), new ConeGeometry(),
    new CircleGeometry(), new TetrahedronGeometry(), new OctahedronGeometry(),
    new CylinderGeometry(), new IcosahedronGeometry(), new TorusGeometry(), new TorusKnotGeometry(),
    new RingGeometry(), new ExtrudeGeometry(shape, { depth: 0.5 }), new LatheGeometry(shape),
    new TubeGeometry(path), new STLLoader().parse(stl), new PLYLoader().parse(ply)]
    .map(g => new Mesh(g, new MeshStandardMaterial()));
  const bone = new Bone();
  const skinGeometry = new BufferGeometry().setAttribute('position', geometry.attributes.position)
    .setAttribute('skinIndex', new BufferAttribute(new Uint16Array(12), 4))
    .setAttribute('skinWeight', new BufferAttribute(new Float32Array([1,0,0,0, 1,0,0,0, 1,0,0,0]), 4));
  const skin = new SkinnedMesh(skinGeometry, new MeshBasicMaterial()).add(bone).bind(new Skeleton([bone]));
  const clip = new AnimationClip('turn', 1, [{ times: [0, 1], sample(t) { bone.rotation.y = t; } }]);
  clip.sample(0.25);
  return new Group().add(new OBJLoader().parse(obj), skin, ...meshes);
}

export async function programmable(canvas: OffscreenCanvas, bytes: ArrayBuffer, bones: Bone[]) {
  const engine = await initRattleEngine(undefined, { required: true });
  const model: ALOModel = new ALOLoader().parse(bytes);
  const atlas = new InstancedSkinAtlas(Math.max(1, model.submeshes.length));
  model.submeshes.forEach(({ geometry, boneMap, skinIndices, skinWeights, shaderName }, i) => {
    const palette = new CompactSkinPalette(boneMap);
    atlas.updateRow(i, palette.update(bones));
    console.log(shaderName, geometry.index?.count, skinIndices.length, skinWeights.length);
  });
  console.log(model.boneCount, engine.rattle_alo_submesh_count(), atlas.consumeDirtyRanges(0));
  const block = new Uint8Array(16);
  const rg: Uint8Array = decodeCompressedBlock(BC5Format, block, 4, 4);
  const bc = new CompressedTexture([{ data: block }], 4, 4, BC5Format);
  const array = new CompressedArrayTexture([block], 4, 4, 2, BC1Format).addLayerUpdate(1);
  const pixels = new DataArrayTexture(new Uint8Array(128), 4, 4, 2);
  pixels.data[0] = rg[0];
  pixels.addLayerUpdate(0).addUpdateRange(0, 4).needsUpdate = true;
  const image = new CanvasTexture(canvas);
  const renderer = await createAutoRenderer({ canvas, alpha: true, preserveDrawingBuffer: true, stencil: true });
  const surface: OffscreenCanvas = renderer.domElement;
  const target = new RenderTarget({ width: 64, height: 64, samples: 4, depthTexture: new DepthTexture() });
  const history = new PingPongTarget(target);
  const scene = new Scene(), camera = new OrthographicCamera();
  camera.position.z = 2;
  const family = simple({
    name: 'tint',
    vert: 'void main(){gl_Position=vec4(position,1.0);}',
    frag: 'uniform vec4 tint; void main(){gl_FragColor=tint;}',
    wgsl: `@group(0) @binding(0) var<uniform> tint: vec4f;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position,1); }
      @fragment fn fs() -> @location(0) vec4f { return tint; }`,
  });
  const registry: ShaderFamilyRegistry = renderer.shaderFamilies;
  renderer.registerShaderFamily(family);
  const material = new ShaderMaterial({
    uniforms: { tint: { value: new Vector4() }, atlas: { value: atlas } },
    userData: { shaderFamily: family.name }, vertexLayout: [{ name: 'position', location: 0 }],
  });
  material.uniforms.tint.value.set(1, 0.5, 0, 1);
  const raw = new RawShaderMaterial({ uniforms: { normal: { value: new Matrix3() } } });
  raw.uniforms.normal.value.getNormalMatrix(camera.matrixWorld);
  const g = new InstancedBufferGeometry().setAttribute('position', new PlaneGeometry().attributes.position)
    .setAttribute('offset', new InstancedBufferAttribute(new Float32Array(6), 3)).setIndex([0, 1, 2]);
  g.addGroup(0, 3).setDrawRange(0, 3);
  const mesh = new Mesh(g, [material, raw]);
  mesh.onBeforeRender = (r, _scene, _camera, _geometry, _material, group) => {
    console.log(r.info.render.frame, group?.materialIndex, registry.match(material)?.name);
  };
  scene.add(mesh, new Points(g, new PointsMaterial({ size: 1 })), new Line(g, new LineBasicMaterial()),
    new LineSegments(new EdgesGeometry(g)), new Sprite(new SpriteMaterial({ rotation: 0.2 })));
  camera.updateWorldMatrix(true, false);
  const frustum = new Frustum().setFromProjectionMatrix(
    new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), camera.depthClip);
  const box = new Box3().setFromObject(scene);
  const caster = new Raycaster().setFromCamera(new Vector2(), camera);
  caster.layers.enable(1);
  if (frustum.intersectsBox(box)) console.log(caster.intersectObject(scene)[0]?.face?.normal);

  if (renderer.backend === 'webgpu') {
    const storage = renderer.createStorageBuffer(16);
    const pass: ComputePass = {
      wgsl: `@group(0) @binding(0) var<storage,read_write> data: vec4u;
        @compute @workgroup_size(1) fn main() { data.x += 1u; }`,
      bindings: [{ binding: 0, resource: { buffer: storage } }], workgroups: [1, 1, 1],
    };
    renderer.beginFrame();
    try {
      renderer.writeBuffer(storage, new Uint32Array(4));
      renderer.dispatchCompute(pass);
    } finally { renderer.endFrame(); }
    await renderer.device.queue.onSubmittedWorkDone();
  }
  const graph = new FrameGraph().beginFrame(renderer);
  try {
    graph.addPass({ name: 'draw', target: history.write, clearColor: [0, 0, 0, 0], clearDepth: 1,
      execute(r, pass) { if (r.getRenderTarget() === pass.target) r.render(scene, camera); } }).run();
  } finally { graph.endFrame(); }
  history.swap();
  const pixel: Uint8Array = await renderer.readRenderTargetPixelsAsync(history.read, 0, 0, 1, 1, new Uint8Array(4));
  renderer.setClearColor(0, 0).clear().clearDepth();
  console.log(surface.width, renderer.info.render.calls, renderer.capabilities.compressedTextures.includes(BC5Format));
  const copy = scene.clone();
  releaseSharedResources(renderer, [scene, history.read, history.write, bc, array, pixels, image]);
  scene.dispose({ shared: true });
  copy.dispose({ recursive: true });
  for (const resource of [history, bc, array, pixels, image, renderer]) resource.dispose();
  return pixel;
}

// v0.4: shape tessellation, attributes, helper geometry, math and the RGBE ABI.
export function geometryParity(engine: T.EngineExports, camera: T.PerspectiveCamera) {
  const shape = new Graph.Shape().moveTo(0, 0).lineTo(2, 0).lineTo(0, 2).lineTo(0, 0);
  const faces = T.ShapeUtils.triangulateShape(shape.getPoints(), []);
  const curve = new T.CubicBezierCurve3(new Vector3(), new Vector3(0, 1), new Vector3(2, 1), new Vector3(2));
  const frames: Vector3[] = curve.computeFrenetFrames(8).normals;
  const g = new T.ExtrudeGeometry(shape, { depth: 2, bevelEnabled: true, bevelSegments: 3 });
  const position = new T.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3);
  position.setUsage(T.DynamicDrawUsage).setZ(0, 1);
  const tri = new T.Triangle().setFromAttributeAndIndices(position, 0, 1, 2);
  const rgb = new T.InterleavedBuffer(new Uint8Array(12), 4);
  const colors = new T.InterleavedBufferAttribute(rgb, 3, 0, true).setXYZ(0, 1, 1, 1);
  const packed: Uint8Array = colors.clone().array;
  const group = new T.LOD().addLevel(new Mesh(g), 0).addLevel(new Mesh(new T.ShapeGeometry(shape)), 50);
  const helpers = new Group().add(new T.AxesHelper(), new T.CameraHelper(camera), new T.BoxHelper(group),
    new T.LineLoop(new T.WireframeGeometry(g), new T.LineDashedMaterial({ dashSize: 2 })));
  const probe = new T.LightProbe(new T.SphericalHarmonics3().zero());
  const dir = new T.Spherical().setFromVector3(tri.getNormal()).makeSafe();
  const uv = new T.Box2().setFromPoints(shape.getPoints()).getCenter();
  const coeff = T.ColorManagement.getLuminanceCoefficients(new Vector3());
  const opacity = new T.Uniform(T.MathUtils.clamp(dir.radius, 0, 1));
  const uniforms = new T.UniformsGroup().add(opacity).setName('surface');
  const tint = T.UniformsUtils.clone({ opacity }).opacity.clone().value;
  if (engine.test_v04_parity() !== 1) throw new Error('Parity self-test failed');
  const image = new Float32Array(engine.memory.buffer, engine.rattle_rgbe_data_ptr(), engine.rattle_rgbe_data_len()).slice();
  engine.rattle_rgbe_clear();
  return { revision, faces, frames, tri, packed, helpers, probe, uv, coeff, uniforms, tint, image };
}

// v0.5: material families, batched transforms, cube and multiple render targets.
export function surfaces(renderer: T.Renderer, scene: T.Scene) {
  const map = new T.FramebufferTexture(8, 8);
  const glass = new T.MeshPhysicalMaterial({ transmission: .8, transmissionMap: map, ior: 1.4, thickness: .05,
    thicknessMap: map, attenuationColor: new Color(0x80ddff), attenuationDistance: 2, dispersion: .01,
    iridescence: .25, iridescenceIOR: 1.3, iridescenceThicknessRange: [100, 400], iridescenceMap: map,
    sheen: .3, sheenColor: new Color(), sheenRoughness: .4, sheenRoughnessMap: map, clearcoat: .5,
    clearcoatNormalScale: new Vector2(1, 1), clearcoatNormalMap: map, anisotropy: .1, anisotropyMap: map });
  scene.fog = new T.FogExp2(0xaaccff, .1);
  const batch = new T.BatchedMesh(8, 1024, 4096, glass);
  const id = batch.addInstance(batch.addGeometry(new BoxGeometry()));
  batch.setVisibleAt(id, true).setMatrixAt(id, new Matrix4()).setColorAt(id, new Color());
  scene.add(batch, new Mesh(new T.DodecahedronGeometry(), new T.MeshPhongMaterial({ specular: 0xffffff, shininess: 15 })),
    new Mesh(new PlaneGeometry(), new T.ShadowMaterial({ opacity: .2 })));
  const mrt = new GL.WebGLMultipleRenderTargets(16, 16, 2);
  renderer.setRenderTarget(mrt).clearColor().clearDepth().clearStencil().setRenderTarget(null);
  const cube = new GL.WebGLCubeRenderTarget(32);
  new T.CubeCamera(.1, 100, cube).update(renderer, scene);
  const volume = new T.WebGL3DRenderTarget(8, 8, 8);
  const layers = new T.WebGLArrayRenderTarget(8, 8, 3);
  return { color: mrt.texture[0], depth: volume.texture.depth, layers, cube, batch, map };
}

// v0.6: weighted property bindings, animation events and asynchronous asset paths.
export async function animationAndAssets(root: Group, bytes: ArrayBuffer, draco: T.DRACODecoder, ktx2: T.KTX2Decoder) {
  const track = new T.VectorKeyframeTrack('.position', [0, 1], [0, 0, 0, 0, 1, 0], T.InterpolateLinear);
  const value: Float32Array = track.createInterpolant().evaluate(.5);
  const clip = new T.AnimationClip('rise', -1, [track]).resetDuration().optimize();
  const mixer = new T.AnimationMixer(root);
  const action: T.AnimationAction = mixer.clipAction(clip).setLoop(T.LoopPingPong, 4).fadeIn(.3).play();
  mixer.addEventListener('finished', event => console.log(event.action.getClip().name, event.direction));
  const section = T.AnimationUtils.subclip(clip, 'first', 0, 16);
  action.crossFadeTo(mixer.clipAction(section).play(), .25, true);
  mixer.setTime(.5).update(1 / 60);
  const binding = T.PropertyBinding.create(new T.AnimationObjectGroup(root), '.position');
  new T.PropertyMixer(binding, 'vector', 3).saveOriginalState();
  const parsed = new T.AnimationLoader().parse([clip.toJSON()]);
  const manager = new T.LoadingManager().setURLModifier(url => url);
  const response: ArrayBuffer = await new T.FileLoader(manager).setResponseType('arraybuffer').loadAsync('sky.hdr');
  const material = new T.MaterialLoader(manager).parse({ type: 'MeshPhongMaterial', shininess: 30 });
  const object = await new T.ObjectLoader(manager).parseAsync({ object: { type: 'Group' } });
  const asset = await new T.GLTFLoaderV2(manager).setDRACOLoader(draco).setKTX2Loader(ktx2).parseAsync(bytes);
  const jsonModel = await new GLTFLoader().parse({ asset: { version: '2.0' }, nodes: [] });
  const geometry = T.BufferGeometryUtils.mergeVertices(new BoxGeometry());
  const mirror = new T.Reflector(geometry, { textureWidth: 128, clipBias: .01 });
  const hdr: Float32Array = new T.RGBELoader().setDataType(T.FloatType).parse(response).data;
  const exr: Uint16Array = (await new T.EXRLoader().parse(await new T.FileLoader().setResponseType('arraybuffer').loadAsync('sky.exr'))).data;
  return { value, parsed, material, object, cameras: asset.cameras, jsonModel, mirror, hdr, exr };
}

// v0.7–1.0: host audio, interactive controls, XR and the renderer settings shared by both backends.
export function hostAPIs(renderer: WebGLRenderer | WebGPURenderer, scene: Scene, camera: PerspectiveCamera,
  canvas: HTMLCanvasElement, buffer: AudioBuffer) {
  const listener = new T.AudioListener().setMasterVolume(.5);
  const sound = new T.PositionalAudio(listener).setBuffer(buffer).setRefDistance(2);
  sound.setLoop(true);
  const analyser = new T.AudioAnalyser(sound, 256);
  const controls = new T.MapControls(camera, canvas);
  const pointer = new T.PointerLockControls(camera, canvas);
  const transform = new T.TransformControls(camera, canvas).attach(sound).setMode('rotate').setRotationSnap(.1);
  const drag = new T.DragControls([sound], camera, canvas);
  drag.addEventListener('drag', e => console.log(e.object.position));
  const xr: T.WebXRManager = renderer.xr;
  xr.enabled = true;
  scene.add(transform.getHelper(), xr.getController(0), xr.getHand(1), sound);
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.setViewport(0, 0, 320, 200).setScissor(new Vector4(0, 0, 320, 200)).setScissorTest(true);
  renderer.setClearColor(0x112233).setClearAlpha(.75);
  const color: Color = renderer.getClearColor();
  const size = renderer.getSize(), pixels = renderer.getDrawingBufferSize(), ratio = renderer.getPixelRatio();
  renderer.compile(scene, camera);
  void renderer.compileAsync(scene, camera);
  renderer.setAnimationLoop((time, frame) => { if (frame) xr.updateCamera(camera, frame); controls.update(); });
  return { controls, pointer, transform, drag, analyser, color, size, pixels, ratio, alpha: renderer.getClearAlpha() };
}

export function methodParity(scene: Scene, camera: PerspectiveCamera, renderer: T.Renderer) {
  const rotation = new T.Euler(.2, .4, .6, 'YXZ');
  const matrix = new Matrix4().makeRotationFromEuler(rotation).scale(new Vector3(1, 2, 3));
  const q = new Quaternion().setFromRotationMatrix(matrix).slerp(new Quaternion(), .25);
  for (const order of ['XYZ', 'XZY', 'YZX', 'YXZ', 'ZXY', 'ZYX'] as const) rotation.setFromQuaternion(q, order);
  const normal = new Matrix3().getNormalMatrix(matrix).transpose().invert();
  const point = new Vector3().setZ(1).applyNormalMatrix(normal).applyEuler(rotation).project(camera).unproject(camera);
  matrix.decompose(point, q, new Vector3());
  const xy = new Vector2(1, 2).addScaledVector(new Vector2(), 3).normalize();
  const clip = new Vector4().fromArray([xy.x, xy.y, 0, 1]).applyMatrix4(matrix).divideScalar(2);
  const tint = new Color().setHSL(.3, .4, .8).lerp(new Color(0), .25).convertSRGBToLinear();
  const attribute = new BufferAttribute(new Float32Array(9), 3).setXYZ(0, 1, 2, 3).applyMatrix4(matrix);
  const box = new Box3().setFromBufferAttribute(attribute).expandByScalar(.5);
  const plane = new T.Plane().setFromNormalAndCoplanarPoint(point, point).applyMatrix4(matrix, normal);
  const hit: Vector3 | null = new T.Ray().lookAt(point).recast(.1).intersectPlane(plane);
  const visible = new Frustum().setFromProjectionMatrix(matrix, T.WebGPUCoordinateSystem).containsPoint(point);
  const geo = new BoxGeometry(1, 2, 3, 2, 3, 4).center().rotateX(.3).scale(2, 2, 2);
  geo.computeBoundingBox(); geo.computeBoundingSphere(); geo.computeTangents();
  const expanded: BufferGeometry = geo.toNonIndexed();
  const mesh = new InstancedMesh(geo, new MeshBasicMaterial({ color: tint }), 3);
  mesh.setColorAt(1, tint); mesh.getColorAt(1, new Color()); mesh.computeBoundingSphere();
  scene.add(mesh).rotateOnWorldAxis(point, .1).translateZ(4);
  scene.getObjectById(mesh.id)?.getWorldQuaternion();
  const bound = new SkinnedMesh(geo).bind(new Skeleton());
  const skin = bound.bindMatrixInverse.clone();
  const parts = [new SphereGeometry(1, 8, 6, 0, Math.PI, 0, 1), new CylinderGeometry(1, 2, 3, 8, 2, true, 0, 4),
    new ConeGeometry(1, 3, 8, 2, false, 0, 5)];
  const depth = new DepthTexture(32, 32, T.UnsignedIntType, T.UVMapping, T.ClampToEdgeWrapping,
    T.ClampToEdgeWrapping, T.NearestFilter, T.NearestFilter, 1, T.DepthFormat);
  const target = new RenderTarget(32, 32, { samples: 0, depthTexture: depth, resolveDepthBuffer: true });
  target.viewport.copy(clip); target.scissorTest = true; target.texture.offset.copy(xy); target.texture.updateMatrix();
  const shader: T.Material = new ShaderMaterial({ uniformsNeedUpdate: true }).clone();
  shader.addEventListener('dispose', event => event.target.customProgramCacheKey());
  const pmrem = new PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  pmrem.fromScene(scene, 0, .1, 100).dispose(); pmrem.fromEquirectangular(target.texture).dispose(); pmrem.dispose();
  return { parts, skin, expanded, visible, hit, box, target };
}

export async function jsmExamples(fontJson: string, svg: string, bytes: ArrayBuffer, scene: Scene, camera: PerspectiveCamera) {
  const font: T.Font = new T.FontLoader().parse(fontJson);
  const label = new T.TextGeometry('rt', { font, size: 1, depth: .2, bevelEnabled: true });
  const drawing = new T.SVGLoader().parse(svg);
  const shapes: T.Shape[] = drawing.paths.flatMap(path => T.SVGLoader.createShapes(path));
  const stroke = T.SVGLoader.pointsToStroke(shapes[0].getPoints(), T.SVGLoader.getStrokeStyle(2));
  const model: Group = new T.FBXLoader().parse(bytes);
  const exporter = new T.GLTFExporter();
  const binary: ArrayBuffer = await exporter.parseAsync(model, { binary: true, animations: model.animations });
  const json: T.GLTFDocument = await exporter.parseAsync([scene, model]);
  const tag = new T.CSS2DObject(), panel = new T.CSS3DObject(), sprite = new T.CSS3DSprite();
  tag.center.set(.5, 1); sprite.rotation2D = .4; scene.add(tag, panel, sprite);
  for (const view of [new T.CSS2DRenderer(), new T.CSS3DRenderer()]) { view.setSize(320, 200); view.render(scene, camera); }
  return { label, stroke, binary, json };
}

export function nodeMaterials(map: T.Texture) {
  const gain = uniform(.5); gain.value = .75;
  const ramp = Fn(([v]) => v.sin().mul(gain).add(.5).saturate());
  const pixel: ShaderNode = If(TSL.frontFacing, () => TSL.texture(map, uv()).rgb).Else(() => vec3(0));
  const material = new MeshPhysicalNodeMaterial({ colorNode: pixel.mul(ramp(TSL.time)), roughnessNode: uv().x });
  material.clearcoatNode = T.fresnel(3); material.positionNode = T.positionLocal.add(T.normalLocal.mul(gain));
  const shader: string = compileNodeMaterial(material).wgsl;
  const variants: T.NodeMaterial[] = [new T.MeshBasicNodeMaterial(), new T.MeshStandardNodeMaterial(),
    new T.PointsNodeMaterial({ sizeNode: T.float(2) }), new T.SpriteNodeMaterial({ colorNode: T.vertexColor.rgb })];
  return { shader, variants };
}

export function engineModules(engine: T.EngineExports, bytes: Uint8Array, camera: PerspectiveCamera, geometry: BufferGeometry) {
  if (!engine.test_crates_a() || !engine.test_crates_b()) throw new Error('Engine crate self-test failed');
  const data = parseSplatPLY(bytes), sorter = new SplatSorter(engine);
  const indices: Uint32Array = sorter.sort(data.centers, [0, 0, 1, 0], .1, 100).slice();
  const cloud: T.GaussianSplatCloud = new GaussianSplatCloud(data, { sorter }).sort(camera);
  const hierarchy = MeshletBuilder.build(geometry, { maxVertices: 48, engine });
  const clusters = new MeshletMesh(hierarchy).update(camera, 720, 1.5);
  const nav = NavMeshBuilder.fromGeometry(geometry, { engine }), crowd = new NavCrowd(nav);
  const agent = crowd.addAgent(new Vector3(), { radius: .25 });
  crowd.setAgentTarget(agent, [1, 0, 2]); crowd.update(1 / 60); nav.dispose();
  const graph = new AnimStateMachine<{ speed: number }>().addState('idle').addState('run')
    .addTransition('idle', 'run', { condition: p => p.speed > 0, duration: .2 }).setFloat('speed', 3).update(.1);
  const position = new Spring(new Vector3()).step(camera.position, .01);
  const timeline = new Timeline().add(new Tween(position).to({ y: 2 }, 1).easing('quadInOut')).start().update(.1);
  const weights = new BlendSpace2D([[0, 0], [1, 1]]).weights(.3, .2);
  const rig = new CameraRig(camera).shake(.1).followPath(t => new Vector3(t, 0, 1)).update(.1);
  const root = new Bone(), mid = new Bone(), end = new Bone(); root.add(mid); mid.add(end);
  const hinge = new TwoBoneIK(root, mid, end).solve(position).hingeAngle;
  const reached: boolean = new FabrikIK([root, mid, end]).solve(position);
  const vfx = new VfxGraph({ emitter: new SphereEmitter({ speed: [1, 2] }), modules: [new GravityModule()] })
    .add(new DragModule(.1)).add(new ColorOverLifeModule());
  const particles: T.ParticleSystem = new ParticleSystem({ graph: vfx, capacity: 64 }).burst(4).step(.1);
  const hf = { heights: new Float32Array(16), cols: 4, rows: 4, originX: 0, originZ: 0, cellSize: 1 };
  const decalPool = new TerrainDecalPool(16);
  decalPool.spawnOnHeightfield(hf, 1, 1, { size: 1, lifetime: 2 });
  const decalMesh = decalPool.buildMesh(hf);
  const decalBuilt = buildTerrainDecalsMesh([{ position: [1, 0, 1], size: 1, lifetime: 1 }], hf);
  const trail = new RibbonTrail3D({ capacity: 16, lifetime: 1 });
  trail.pushPoint([0, 0, 0], { width: 0.4 });
  trail.pushPoint([1, 0, 0], { width: 0.4 });
  const ribbonMesh = trail.buildMesh([0, 2, 5]);
  const ribbonBuilt = buildRibbon3DMesh([{ position: [0, 0, 0] }, { position: [1, 0, 0] }], [0, 2, 5]);
  const body = SoftBodyLattice.buildTetBox(2, 2, 2, .25, { iterations: 4, engine });
  const solver: XpbdSolver = body.pin(body.index(0, 1, 0)).step(.01).syncGeometry();
  const soa = new T.RattleSoaScene({ capacity: 4, engine });
  const unitId = soa.spawn({ meshId: 0, materialId: 0, radius: 1 });
  soa.setMeshes([{ indexCount: 3 }]).setTransform(unitId, 0, 0, -5).setMeta(unitId, { visible: true, radius: 1 });
  soa.applyDeltas([{ index: unitId, px: 0, py: 0, pz: -4, hasRot: false }]);
  const dirtyUpdated: number = soa.updateDirtyTransforms();
  const lastUpd: number = soa.lastUpdatedNodes;
  void decalMesh; void decalBuilt; void ribbonMesh; void ribbonBuilt; void dirtyUpdated; void lastUpd;
  const frustum = new Frustum().setFromProjectionMatrix(
    new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), camera.depthClip);
  const soaVis: number = soa.updateAndCull(frustum, 1);
  const qbvhCount: number = soa.buildQbvh();
  const rayHit: T.SoaRaycastHit | null = soa.raycast([0, 0, 0], [0, 0, -1]);
  const batchHits: T.SoaRaycastBatchResult = soa.raycastBatch(new Float32Array([0, 0, 0, 0, 0, -1]));
  const boxHits: Uint32Array = soa.queryBox(new Box3(new Vector3(-5, -5, -10), new Vector3(5, 5, 0)));
  const culler = new T.RattleSphereCuller(engine);
  const culled: T.SphereCullResult = culler.cull(frustum, new Float32Array([0, 0, -5, 1]));
  const batchCulled = T.cullSpheresBatch(frustum, new Float32Array([0, 0, -5, 1]), undefined, null);
  const skinRig = new T.RattleRig(new Int32Array([-1, 0]), { engine });
  skinRig.setTRS(new Float32Array([0, 1, 0, 0, 0, 0, 1, 1, 1, 1]), 1, 1).update();
  const rigPalette: Float32Array = skinRig.packPalette([0, 1]);
  const skinAtlas = new InstancedSkinAtlas(2);
  skinRig.writeAtlasRow(skinAtlas, 0, [0, 1]);
  const evalOut: Float32Array = T.evalSkinBatch(skinRig.worldMatricesView(), [new Matrix4(), new Matrix4()], { boneMap: [0, 1], engine });
  soa.dispose(); culler.dispose(); skinRig.dispose(); skinAtlas.dispose();
  const bloodModPromise: Promise<WebAssembly.Module | null> = ensureCompiledBloodModule();
  const bloodOn: boolean = isBloodReady();
  const halfFast: Uint16Array = float32ToFloat16Fast(new Float32Array([1, 2, 3, 4]));
  const trsMats: Float32Array = packTrsMatrices(new Float32Array(10), 1);
  const sortedOrder: Uint32Array = radixSortU32(new Uint32Array([9, 2, 5, 1]));
  const mulMats: Float32Array = mulMat4Batch(new Float32Array(16), new Float32Array(16), 1);
  const pStep = stepParticlesSoA(
    new Float32Array(4), new Float32Array(4), new Float32Array(4),
    new Float32Array(4), new Float32Array(4), new Float32Array(4),
    new Float32Array(4), new Float32Array([1, 1, 1, 1]), 4, 0.016, 0.99, 0, -9.8, 0,
  );
  const cullPlanes: Float32Array = extractFrustumPlanes(camera);
  const cullHit: boolean = cullSphereCPU(cullPlanes, 0, 0, -5, 1);
  const gpuCuller = new GPUCuller(null); gpuCuller.dispose();
  const hizDims = computeHiZMipDims(1280, 720);
  const hiz = new HiZOcclusionSystem(null); hiz.dispose();
  const decal = makeProjectedDecal({ x: 0, y: 0, z: 0, radius: 4 });
  const clustered = new ClusteredForwardSystem(null); clustered.dispose();
  const sdf = bakeWorldSdf({ width: 4, height: 4, heights: new Float32Array(16) }, [{ kind: 'sphere', x: 10, y: 10, z: 5, r: 4 }]);
  patchWorldSdfCrater(sdf, 10, 10, 0, 5);
  const sdfSample: number = sampleWorldSdfCPU(sdf, 10, 10, 5);
  const sdfSys = new WorldSdfLighting(null); sdfSys.dispose();
  const smokeShaders = buildSmokeShaders({ nx: 16, ny: 16, nz: 16 });
  const smokePlume = new NavierStokesSmokePlume(null); smokePlume.dispose();
  const meshletBuilt = buildMeshletClusters(new BoxGeometry());
  const meshletMeta: Float32Array = packClusterMetaBuffer(meshletBuilt.clusters);
  const meshletGpu = new VgmMeshletEngine(null); meshletGpu.dispose();
  const hdrProbe = new GpuHdrProbeSystem(null); hdrProbe.dispose();
  const skinBlender = new GpuSkinBlender(null); skinBlender.dispose();
  const gpuParticles = new GpuComputeParticles(null); gpuParticles.dispose();
  const weatherPts: Float32Array = createSeededWeatherParticles(64, 100, 100, 50);
  const weatherField = new GPUWeatherField(null); weatherField.dispose();
  const bloomComp = new WebGpuBloomCompute(null); bloomComp.dispose();
  const moltenWgsl: string = moltenLavaShader(true);
  const spomCfg = spomConfigForTier('ultra');
  const spomWgsl: string = spomSurfaceReliefShader(true);
  const waterWgsl: string = physicalWaterShader(true);
  const weatherHelpers: string[] = [
    weatherOpticalHelpers(true),
    weatherPuddleRippleShader(true),
    weatherCloudShadowHelper(true),
    weatherWindBendHelper(true),
    weatherWetFilmHelper(true),
  ];
  const easuWgsl: string = spatialShader('wgsl', 'easu');
  const rcasFrag: string = spatialFragment('rcas');
  const gridMap = new GridNavMap(8, { cellSize: 2 }).setBlocked(4, 4, true);
  const jpsPts = findPathJPS(gridMap.passable, 8, 0, 0, 7, 7);
  const thetaPts = findPathLazyTheta(gridMap.passable, 8, 0, 0, 7, 7);
  const edt = computeDistanceField2D(gridMap.blocked, 8, 2);
  const crowd2 = new Crowd2D();
  const orcaOut = stepOrcaBatch([{ x: 0, y: 0, vx: 1, vy: 0 }]);
  const sfOut = stepSocialForceBatch([{ x: 0, y: 0 }]);
  const fusedOut = stepFusedCrowdBatch([{ x: 0, y: 0 }]);
  const pibtOut = stepPibtBatch(gridMap.passable, 8, [{ cx: 0, cy: 0, gx: 1, gy: 0 }]);
  const packed = encodeBpack([['hello/world.txt', 'ok']]);
  const arc = BpackArchive.fromBytes(packed.bytes);
  const hash64: bigint = fnv1a64Path('hello/world.txt');
  const txt: string | null = arc.readText('HELLO\\WORLD.TXT');
  arc.dispose();
  return { indices, cloud, clusters, crowd, graph, timeline, weights, rig, rigPalette, hinge, reached, particles,
    volume: solver.volume, soaVis, qbvhCount, rayHit, batchHits, boxHits, culled, batchCulled, evalOut,
    bloodModPromise, bloodOn, halfFast, trsMats, sortedOrder, mulMats, pStep, cullHit, hizDims, decal, sdfSample,
    smokeShaders, meshletMeta, weatherPts, easuWgsl, rcasFrag, jpsPts, thetaPts, edt, crowd2, orcaOut, sfOut,
    fusedOut, pibtOut, hash64, txt, moltenWgsl, spomCfg, spomWgsl, waterWgsl, weatherHelpers };
}

export async function engineModes(exports: WebAssembly.Exports) {
  const blood: BloodEngineExports = await initBloodEngine(exports, { required: true });
  const strict: T.BloodEngineExports = await initRattleEngine(blood, { required: true, bloodOnly: true });
  const ptr = strict.blood_alloc(64, 16);
  strict.blood_free(ptr, 64);
  const primary = await initRattleEngine(undefined, { mode: 'blood', blood, required: true });
  const compat = await initRattleEngine(undefined, { mode: 'compat', required: true });
  const auto = await initRattleEngine(compat, { mode: 'auto', blood, required: true });
  return [primary.blood_f32_to_f16(0, 0, 0, 0), auto.test_crates_a()];
}

export function lightingExamples(device: T.WebGPUDevice | null, encoder: unknown, depth: unknown, colorView: unknown) {
  const sunColor = ColorScience.agxEvalCpu(...Sky.blackbodyStarRgb(0.55));
  const ibl = new Ibl.WebGpuIblSystem(device, { lutSize: Ibl.IBL_BRDF_LUT_SIZE, skyFaceSize: 32 });
  ibl.ensureBrdfLut(encoder);
  const skyReady: boolean = ibl.updateProceduralSky(encoder, { sunColor, wetFactor: .2, cloudCover: .6 });
  ibl.prefilterStrip(encoder, colorView, ibl.skyAtlasView, 32, Ibl.IBL_PMREM_SAMPLES);
  const vp = new Matrix4().elements;
  const lighting = new Lighting.WebGpuLightingCompute(device);
  lighting.resetHistory();
  const lit: boolean = lighting.dispatch(encoder, depth, colorView, 1280, 720, 4, {
    invViewProj: vp, viewProj: vp, quality: 'balanced', ssr: true, autoExposure: true,
  });
  const blast = Energy.buildEnergyLightSpec(0, 1, 2, 4, ...sunColor, 1.5, { id: 42 });
  const fog = new Fog.WebGpuVolumetricFog(device, { ...Fog.VOLUMETRIC_DEFAULTS, depth: 16 });
  fog.setCsmView(depth);
  fog.setWorldSdf(null);
  const injected: boolean = fog.dispatch(encoder, vp, vp, [0, 1, 2], {
    sunColor, blasts: [blast], csmEnabled: true, csmMatrices: [vp, vp, vp], checkerboard: true,
  });
  const shaders: string[] = [
    ColorScience.agxTonemapGLSL(), ColorScience.agxTonemapWGSL({ punchy: false }), ColorScience.PBR_IBL_WGSL,
    Ibl.BRDF_LUT_WGSL, Ibl.PROCEDURAL_SKY_PMREM_WGSL, Ibl.PMREM_PREFILTER_WGSL,
    Lighting.gtaoSsgiWGSL(1), Lighting.gtaoDenoiseWGSL(4), Lighting.ssrComputeWGSL(4),
    Lighting.AUTO_EXPOSURE_HIST_WGSL, Lighting.AUTO_EXPOSURE_ADAPT_WGSL,
    Fog.VOLUMETRIC_INJECT_WGSL, Fog.VOLUMETRIC_INTEGRATE_WGSL, Sky.spaceSkyHelpersGLSL(), Sky.spaceSkyHelpersWGSL(),
    Energy.energyPlasmaBoltShader(true), Energy.energyIonPlumeShader(false), Energy.energyShieldArcShader(true),
    Energy.anamorphicStreakFragment(false), Nebula.volumetricNebulaShader(true), Nebula.photorealPlanetGLSL(),
  ];
  ibl.dispose(); lighting.dispose(); fog.dispose();
  return { skyReady, lit, injected, shaders, lightId: blast.id, bytes: Lighting.LIGHTING_UNIFORM_BYTES + Fog.VOLUMETRIC_UNIFORM_BYTES };
}

export function rigExample(device: T.WebGPUDevice | null, encoder: unknown, bone: Bone) {
  const dt = 1 / 60;
  const power = new Rig.SecondOrderDynamics().impulse(1).step(dt, 0);
  const foot: Vector3 = new Rig.SecondOrderVec3().step(dt, 0, 1, 0, new Vector3());
  const pose = Float32Array.of(0, 0, 0, 0, 0, 0, 1);
  const vel: Float32Array = Rig.computePoseVelocity(pose, pose, dt);
  const blend = new Rig.PoseInertializer(1);
  blend.transition(pose, vel, pose, .2);
  blend.advance(dt); blend.applyToBones([bone]); blend.applyToPoseArray(pose);
  const ik = {};
  if (Rig.solveTwoBoneIKAnalytic(0, 2, 0, 0, 1, 0, 0, 0, 0, foot.x, foot.y, foot.z, 1, 0, 0, ik)) {
    foot.set(ik.ankleX, ik.ankleY, ik.ankleZ);
  }
  const walker = new Rig.WalkerDynamicsRig({ heavy: true });
  walker.onShot(power);
  const impacts = walker.step(dt, [{ x: 0, y: 0, z: 0, height: foot.y, side: 1 }]).events.map(e => e.impact);
  const vehicle = new Rig.VehicleSuspensionRig('tracked').reset().step(dt, { turretTarget: .5 });
  const ship = new Rig.SpaceShipKinematics('FRIGATE', 1).step(dt, { turnRate: vehicle.turretYaw });
  const gpu = new Rig.WebGpuAnimCompute(device, { maxBones: Rig.WEBGPU_ANIM_MAX_BONES });
  gpu.uploadSkeleton(Int32Array.of(-1), new Float32Array(16));
  const ok: boolean = gpu.dispatch(encoder, { instanceCount: 1, boneCount: 1,
    poseAF32: new Float32Array(8), poseBF32: new Float32Array(8), layersF32: new Float32Array(12) });
  gpu.dispose();
  return { ok, impacts, bank: ship.bank, mass: Rig.SPACE_PROFILES.FRIGATE.mass,
    damping: Rig.SUSPENSION_PROFILES.tracked.pz, shader: Rig.WEBGPU_ANIM_COMPUTE_WGSL };
}

export function phase5ReplayAndImageDiffExample() {
  const rec = new InputRecorder(1234n);
  const f = ReplayFrame.zero(1 / 60).setKey(4, true).setMouseButton(0, true).setGamepadButton(0, true);
  f.flags = REPLAY_FLAG_GP_CONNECTED | REPLAY_FLAG_GP_POST_DZ | REPLAY_FLAG_CLOSE;
  rec.recordFrame(f);
  const raw: Uint8Array = encodeReplay(rec);
  const hash: bigint = replayChecksum64(raw);
  const decoded: InputReplay = decodeReplay(raw);
  const tried: ReplayDecodeResult = tryDecodeReplay(raw);
  const diff: ImageDiffResult = imageDiff(new Uint8Array(16), new Uint8Array(16), 2, 2, {
    channelTolerance: 1, maxMismatchRatio: 0, minPsnrDb: 40, writeDiff: true,
  });
  const err = new ReplayDecodeError(ReplayErrorCode.TRUNCATED);
  return {
    magic: REPLAY_MAGIC, version: REPLAY_VERSION, hdr: REPLAY_HEADER_BYTES,
    frameBytes: REPLAY_FRAME_BYTES, frameWords: REPLAY_FRAME_WORDS, maxFrames: MAX_REPLAY_FRAMES,
    hash, decoded, tried, diff, errCode: err.code,
  };
}

export async function physicsSubpathExample(mesh: Mesh) {
  await initPhysicsEngine();
  const ready: boolean = isPhysicsReady();
  const mod: WebAssembly.Module | null = getCompiledPhysicsModule() ?? await ensureCompiledPhysicsModule();
  const w3 = new PhysicsWorld3D({ gravity: new Vector3(0, -9.81, 0), sleepEnabled: true });
  const floor = w3.addBox({ position: [0, -0.5, 0], halfExtents: [8, 0.5, 8], kind: BodyKind.STATIC });
  const hullSlot: number = w3.registerConvexHull(new Float32Array([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]));
  const body = w3.addConvexHull(hullSlot, { position: [0, 2, 0], mass: 1, bullet: true, angularDofLock: DofLock.NONE });
  w3.step(1 / 60, 8);
  w3.syncObject3Ds([body], [mesh]);
  const hit = w3.raycast([0, 5, 0], [0, -1, 0], 20);
  const hitKind: number = hit ? hit.kind : HitKind.NONE;
  const ch3: CharacterState3D = w3.createCharacter({ position: [0, 1, 0] });
  ch3.step({ moveX: 1, moveZ: 0, jump: true }, 1 / 60);
  const rag: Ragdoll3D = w3.spawnHumanoidRagdoll({ position: [0, 3, 0] });
  rag.readLimbTransforms();
  const cloth: Cloth3D = w3.createClothGrid({ pinMode: ClothPinMode.TOP_ROW });
  cloth.step(1 / 60, { wind: [0, 0, 2] });
  const snap3: Uint8Array = w3.captureSnapshot();
  const sum3: bigint = w3.stateChecksum();
  const restored3: boolean = w3.restoreSnapshot(snap3);
  ch3.dispose(); rag.dispose(); cloth.dispose(); w3.dispose();
  const c3 = new CollisionWorld3D();
  c3.traceHull({ kind: SweepShapeKind.SPHERE, radius: 0.5 }, [0, 3, 0], [0, -3, 0]);
  c3.dispose();
  const w2 = new PhysicsWorld2D({ gravity: [0, -9.81] });
  const b2 = w2.addCircle({ position: [0, 2], radius: 0.5, mass: 1 });
  const ch2: CharacterState2D = w2.createCharacter({ position: [2, 1] });
  ch2.step({ moveX: 1, jump: false }, 1 / 60);
  const snap2: Uint8Array = w2.captureSnapshot();
  w2.restoreSnapshot(snap2);
  ch2.dispose(); w2.dispose();
  const c2 = new CollisionWorld2D();
  c2.traceRay([0, 2], [0, -1], 10);
  c2.dispose();
  return { ready, mod, floor, hitKind, sum3, restored3, b2 };
}

export async function phase2AnimAndMeshToolsExample() {
  const turret = new Bone();
  const aim = new AimIK(turret, { maxAngle: Math.PI / 2 });
  const deltaQ: Quaternion = aim.solve(new Vector3(0, 0, -5));
  const poseBlend = blendSkeletonPoses(
    { translations: new Float32Array(3), rotations: new Float32Array([0, 0, 0, 1]), scales: new Float32Array([1, 1, 1]) },
    { translations: new Float32Array([1, 0, 0]), rotations: new Float32Array([0, 0, 0, 1]), scales: new Float32Array([1, 1, 1]) },
    { boneWeights: [0.5], weight: 1 },
  );
  const morphed = blendMorphTargets(new Float32Array(3), [{ posDeltas: [0, 1, 0] }], [0.5]);
  const skinned = skinMeshCofactor(new Float32Array(3), new Float32Array([0, 1, 0]), new Uint16Array(4), new Float32Array([1, 0, 0, 0]), new Float32Array(16));

  await initMeshTools(undefined, { required: true });
  const ready: boolean = isMeshToolsReady();
  const mod: WebAssembly.Module | null = getCompiledMeshToolsModule() ?? await ensureCompiledMeshToolsModule();
  const sphere = new SphereGeometry(1, 12, 8);
  const lodGeo: SphereGeometry = simplifyGeometry(sphere, { ratio: 0.5 });
  const simple: SimplifiedMesh = simplifyMesh(sphere.attributes.position.array, sphere.index!.array, { targetTriangles: 24 });
  const chain: LodChainResult = generateLodChain(sphere.attributes.position.array, sphere.index!.array, { ratios: [0.5, 0.25] });
  const lodIdx: number = chain.selectLod([0, 0, 5], [0, 0, 0], 45, 0);
  const frac: number = lodProjectedFraction([0, 0, 5], [0, 0, 0], 1, 45);
  const sel: number = selectLodLevel([0.3, 0.1, 0], 1, 0.08, [0, 0, 5], [0, 0, 0], 45, 0);
  const encV: Uint8Array = encodeMeshoptVertexBuffer(4, 12, new Uint8Array(48));
  const decV: Uint8Array = decodeMeshoptVertexBuffer(4, 12, encV);
  const encI: Uint8Array = encodeMeshoptIndexBuffer(new Uint32Array([0, 1, 2]));
  const decI: Uint8Array = decodeMeshoptIndexBuffer(3, 2, encI);
  const decBv: Uint8Array = decodeMeshoptBufferView(MeshoptMode.ATTRIBUTES, MeshoptFilter.NONE, 4, 12, encV);
  decodeMeshoptFilter(new Uint8Array(8), 2, 4, MeshoptFilter.OCTAHEDRAL);
  const decoder: BloodMeshoptDecoder = createMeshoptDecoder();
  new GLTFLoader().setMeshoptDecoder(decoder);
  const ktxBytes: Uint8Array = encodeKtx2(4, 4, Ktx2Format.RGBA8_SRGB, new Uint8Array(64), { zstd: true, orientationYUp: true });
  const valid = validateKtx2(ktxBytes);
  const parsed: ParsedKtx2 = parseKtx2(ktxBytes, { flipY: true, decodeRgba: true });
  const bc3: Uint8Array = decodeBc3Rgba(4, 4, new Uint8Array(16));
  const bc7: Uint8Array = decodeBc7Rgba(4, 4, new Uint8Array(16));
  const seqFn = decodeMeshoptIndexSequence;
  const fmtNames = Ktx2FormatName;
  return { deltaQ, poseBlend, morphed, skinned, ready, mod, lodGeo, simple, chain, lodIdx, frac, sel, decV, decI, decBv, valid, parsed, bc3, bc7, seqFn, fmtNames };
}

export async function phase3AudioExamples(wavBytes: Uint8Array) {
  await initAudioEngine(undefined, { required: true });
  const ready: boolean = isAudioReady();
  const mod: WebAssembly.Module | null = getCompiledAudioModule() ?? await ensureCompiledAudioModule();
  const caps: AudioCapabilities = getAudioCapabilities();
  const mixer = new AudioMixer(48000);
  const clip = mixer.loadWav(wavBytes);
  const sfx = mixer.loadSfxPreset(AudioSfxPreset.LASER);
  const custom = mixer.loadSfxCustom({ wave: AudioWaveKind.SAWTOOTH, freqStart: 440, freqEnd: 220 });
  mixer.setListener3D(new AudioListener3D({ position: [0, 0, 0] }));
  const v2d: number = mixer.playSoundPriority(sfx, 2, { bus: AudioBus.SFX, volume: 0.8 });
  const v3d: number = mixer.playSound3DPriority(clip, new AudioSource3D({ position: [5, 0, -2], attenuation: AudioAttenuation.INVERSE }), 3);
  mixer.setBusDucking(AudioBus.MUSIC, AudioDuckMode.AUTO_ON_SFX, 0.25, 0.02, 0.2);
  mixer.setMasterEffect(0, AudioEffect.reverb(0.75, 0.4, 0.3));
  mixer.setBusEffect(AudioBus.AMBIENCE, 0, { type: 'softClip', drive: 1.5 });
  const stemA = mixer.loadMusicWav(wavBytes);
  const stemB = mixer.loadMusicQoa(encodeQoaStereo(48000, new Float32Array(256)));
  const synced: number = mixer.playMusicSync([stemA, stemB]);
  mixer.crossfadeMusic(stemA, stemB, 0.25);
  const interleaved: Float32Array = mixer.renderInterleaved(256);
  const planar: AudioPlanarResult = mixer.renderPlanar(256);
  const split: AudioPlanarResult = deinterleaveStereo(interleaved);
  const meter: AudioPeakRms = measurePeakRms(interleaved);
  const accumFrames: number = mixGainAccumulate(interleaved, interleaved, 0.5, 128);
  const ring = new AudioWorkletRingBuffer(AUDIO_WORKLET_RING_FRAMES, AUDIO_WORKLET_LOW_WATER_FRAMES);
  const streamer: AudioWorkletStreamer = await createAudioWorkletStreamer(mixer, { offline: true });
  streamer.dispose();
  mixer.dispose();
  return {
    ready, mod, caps, custom, v2d, v3d, synced, planar, split, meter, accumFrames, ring,
    kind: AudioEffectKind.REVERB, name: AUDIO_WORKLET_PROCESSOR_NAME, srcLen: AUDIO_WORKLET_PROCESSOR_SOURCE.length,
  };
}

// Negative checks prevent accidentally widening the public contracts to untyped objects.
function rejectInvalidInputs(gl: WebGL2Renderer, blood: BloodEngineExports) {
  // @ts-expect-error Blood does not expose the Rattle allocator.
  blood.rattle_alloc(64);
  // @ts-expect-error Blood does not expose the Rattle deallocator.
  blood.rattle_free(0, 64);
  // @ts-expect-error The Blood conversion has two pointer/length pairs, no count argument.
  blood.blood_f32_to_f16(0, 0, 0, 0, 0);
  // @ts-expect-error No other engine modes are supported.
  initRattleEngine(undefined, { mode: 'gpu' });
  // @ts-expect-error The core renderer cannot fall back to WebGL2.
  new Core.WebGPURenderer({ backend: 'webgl2' });
  // @ts-expect-error No XR manager in the WebGPU-only entry.
  new Core.WebGPURenderer().xr;
  // @ts-expect-error The core entry has no asset loaders.
  new Core.GLTFLoader();
  // @ts-expect-error Hooks can only be recorded at supported stages.
  new WebGPURenderer().addComputeHook('postBloom', () => {});
  // @ts-expect-error FrameGraph depth is a boolean, not an array layer count.
  new FrameGraph().declareTarget('depth', { depth: 2 });
  // @ts-expect-error TSL does not export Scene.
  type TslScene = typeof import('three-rattle/tsl').Scene;
  // @ts-expect-error Splats do not export Scene.
  type SplatsScene = typeof import('three-rattle/splats').Scene;
  // @ts-expect-error Meshlets do not export Scene.
  type MeshletScene = typeof import('three-rattle/meshlet').Scene;
  // @ts-expect-error Navigation does not export Scene.
  type NavScene = typeof import('three-rattle/nav').Scene;
  // @ts-expect-error Animation graphs do not export Scene.
  type AnimScene = typeof import('three-rattle/animgraph').Scene;
  // @ts-expect-error VFX does not export Scene.
  type VfxScene = typeof import('three-rattle/vfx').Scene;
  // @ts-expect-error Soft bodies do not export Scene.
  type SoftBodyScene = typeof import('three-rattle/softbody').Scene;
  // @ts-expect-error Physics does not export Scene.
  type PhysicsScene = typeof import('three-rattle/physics').Scene;
  // @ts-expect-error Mesh tools do not export Scene.
  type MeshToolsScene = typeof import('three-rattle/mesh-tools').Scene;
  // @ts-expect-error Audio does not export Scene.
  type AudioScene = typeof import('three-rattle/audio').Scene;
  // @ts-expect-error Replay does not export Scene.
  type ReplayScene = typeof import('three-rattle/replay').Scene;
  // @ts-expect-error Unsupported rotation order.
  new T.Euler(0, 0, 0, 'XXZ');
  // @ts-expect-error A typed uniform retains the value kind.
  uniform(1).value = 'red';
  // @ts-expect-error Meshlets are built from geometry, not materials.
  MeshletBuilder.build(new MeshBasicMaterial());
  // @ts-expect-error Typed tracks reject mismatched keyframe data.
  new T.BooleanKeyframeTrack('.visible', [0], [1]);
  // @ts-expect-error HDR output is only float or half-float.
  new T.RGBELoader().setDataType(T.UnsignedByteType);
  // @ts-expect-error A map is a texture, not a color.
  new MeshPhysicalMaterial({ transmissionMap: new Color() });
  // @ts-expect-error Only WebGPU exposes compute on its low-level backend.
  gl.dispatchCompute({ wgsl: '' });
  // @ts-expect-error Targets support one or four samples.
  new RenderTarget({ samples: 2 });
  // @ts-expect-error BC7 requires a hardware upload, not a WASM decoder.
  decodeCompressedBlock(7, new Uint8Array(16), 4, 4);
  // @ts-expect-error Shader uniforms preserve their inferred value types.
  new ShaderMaterial({ uniforms: { tint: { value: new Vector4() } } }).uniforms.tint.value = 'red';
}
