import {once} from 'node:events';
import {createReadStream} from 'node:fs';
import {realpath,stat} from 'node:fs/promises';
import {createServer} from 'node:http';
import path from 'node:path';
import {pipeline} from 'node:stream/promises';
import {parseArgs} from 'node:util';

const here = import.meta.dirname;
const modules = new Set(["addon_animgraph.mjs", "addon_audio.mjs", "addon_bpack.mjs", "addon_crowd2d.mjs", "addon_grid_nav.mjs", "addon_inspector.mjs", "addon_mesh_tools.mjs", "addon_meshlet.mjs", "addon_nav.mjs", "addon_physics.mjs", "addon_replay.mjs", "addon_softbody.mjs", "addon_splats.mjs", "addon_vfx.mjs", "atmosphere_worker.mjs", "blood_runtime.mjs", "controls.mjs", "core_entry.mjs", "engine_abi.mjs", "fallback_geometry.mjs", "gltf_rig.mjs", "ibl.mjs", "math_ext.mjs", "mesh_formats.mjs", "orbital_wasm.mjs", "programmable_common.mjs", "rattle_runtime.mjs", "render_resources.mjs", "render_targets.mjs", "renderer_common.mjs", "scene.impl.mjs", "scene.mjs", "shader_materials.mjs", "spatial_upscale.mjs", "sweep_geometry.mjs", "three_animation.mjs", "three_audio.mjs", "three_constants.mjs", "three_controls_ext.mjs", "three_core_utils.mjs", "three_curves.mjs", "three_extras.mjs", "three_geometry_ext.mjs", "three_helpers.mjs", "three_jsm_extras.mjs", "three_loaders.mjs", "three_materials_ext.mjs", "three_rattle_webgl2.impl.mjs", "three_rattle_webgl2.mjs", "three_rattle_webgpu.impl.mjs", "three_rattle_webgpu.mjs", "three_tsl.mjs", "three_xr.mjs", "threejs_shim.impl.mjs", "threejs_shim.mjs", "webgl_post.mjs", "webgl_programmable.mjs", "webgl_stream.mjs", "webgpu_anim_rig.mjs", "webgpu_bindings.mjs", "webgpu_bloom_compute.mjs", "webgpu_clustered_lighting.mjs", "webgpu_color_science.mjs", "webgpu_csm.mjs", "webgpu_cull.mjs", "webgpu_forward_pbr.mjs", "webgpu_gpu_driven.mjs", "webgpu_offscreen.mjs", "webgpu_oit.mjs", "webgpu_taa.mjs", "webgpu_energy_fx.mjs", "webgpu_hdr_probe.mjs", "webgpu_hiz.mjs", "webgpu_ibl.mjs", "webgpu_lighting_compute.mjs", "webgpu_meshlet_engine.mjs", "webgpu_molten_fx.mjs", "webgpu_nebula_fx.mjs", "webgpu_programmable.mjs", "webgpu_skin_particles.mjs", "webgpu_smoke_ns.mjs", "webgpu_space_sky.mjs", "webgpu_spom_fx.mjs", "webgpu_ssao.mjs", "webgpu_targets.mjs", "webgpu_volumetrics.mjs", "webgpu_water_fx.mjs", "webgpu_weather_fx.mjs", "webgpu_weather_gpu.mjs", "webgpu_world_sdf.mjs"]);
async function local(root,name) {
  try {
    const dir = await realpath(root), file = await realpath(path.join(dir,name));
    if (path.dirname(file) !== dir) return null;
    const info = await stat(file);
    if (info.isFile()) return {file,size:info.size};
  } catch (error) { if (error.code !== 'ENOENT') throw error; }
  return null;
}
async function find(url) {
  if (url === '/') url = '/standalone_demo.html';
  if (url === '/standalone_demo.html' || url === '/standalone_demo.mjs') return local(here, url.slice(1));
  if (url.startsWith('/src/') && modules.has(url.slice(5))) return local(path.resolve(here, '../../src'), url.slice(5));
  if (url === '/wasm/threert_engine.wasm') return local(path.resolve(here, '../../wasm'), 'threert_engine.wasm');
  if (url === '/wasm/threert_blood.wasm') return local(path.resolve(here, '../../wasm'), 'threert_blood.wasm');
  if (url === '/wasm/threert_physics.wasm') return local(path.resolve(here, '../../wasm'), 'threert_physics.wasm');
  if (url === '/wasm/threert_mesh.wasm') return local(path.resolve(here, '../../wasm'), 'threert_mesh.wasm');
  if (url === '/wasm/threert_audio.wasm') return local(path.resolve(here, '../../wasm'), 'threert_audio.wasm');
  return null;
}
async function serve(req,res) {
  const fail = status => res.writeHead(status).end();
  if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/i.test(req.headers.host ?? '')) return fail(403);
  if (req.method !== 'GET' && req.method !== 'HEAD') { res.setHeader('Allow','GET, HEAD'); return fail(405); }
  try {
    const result = await find(req.url.split('?',1)[0]);
    if (!result) return fail(404);
    const {file,size} = result;
    const type = {'.wasm':'application/wasm','.html':'text/html; charset=utf-8','.mjs':'text/javascript; charset=utf-8'}[path.extname(file)];
    res.writeHead(200,{'Content-Type':type,'Content-Length':size,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
      'Cross-Origin-Resource-Policy':'same-origin','Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'});
    if (req.method === 'HEAD') return res.end();
    await pipeline(createReadStream(file),res);
  } catch { if (!res.headersSent) fail(500); }
}
export async function startServer(port = 0) {
  if (!Number.isInteger(port) || port<0 || port>65535) throw new RangeError('Expected --port 0..65535');
  const server = createServer(serve);
  server.listen(port,'127.0.0.1'); await once(server,'listening');
  const url = `http://127.0.0.1:${server.address().port}/`;
  return {server,url};
}
if (process.argv[1] && path.resolve(process.argv[1])===import.meta.filename) {
  const {values} = parseArgs({options:{port:{type:'string',default:'0'}}});
  const {url} = await startServer(Number(values.port));
  console.log(`READY ${url}`);
}
