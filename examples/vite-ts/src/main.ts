import {
  BoxGeometry, HemisphereLight, Mesh, MeshStandardMaterial, PerspectiveCamera,
  Scene, createAutoRenderer, initRattleEngine,
} from 'three-rattle';
import bloodUrl from 'three-rattle/blood-wasm?url';

const canvas = document.querySelector('canvas')!;
const status = document.querySelector('output')!;

async function start() {
  await initRattleEngine(undefined, { mode: 'blood', blood: bloodUrl, required: true });
  const renderer = await createAutoRenderer({ canvas, antialias: true });
  const scene = new Scene();
  const camera = new PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.z = 4;
  const cube = new Mesh(new BoxGeometry(), new MeshStandardMaterial({ color: 0x38f5d7 }));
  scene.add(cube, new HemisphereLight(0xffffff, 0x496c90, 2));

  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    status.value = `three.rt · ${renderer.backend} · Blood WASM`;
  }
  resize();
  window.addEventListener('resize', resize);
  const unsubscribe = renderer.onContextRestored(resize);
  renderer.setAnimationLoop(time => {
    cube.rotation.set(time * 0.0004, time * 0.0007, 0);
    renderer.render(scene, camera);
  });
  return () => {
    renderer.setAnimationLoop(null);
    window.removeEventListener('resize', resize);
    unsubscribe();
    scene.dispose();
    renderer.dispose();
  };
}

const started = start();
started.catch(error => { status.value = `Startup failed: ${error.message}`; });
import.meta.hot?.dispose(() => started.then(dispose => dispose(), () => {}));
