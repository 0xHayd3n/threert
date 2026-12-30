import { initBloodEngine } from './engine_abi.mjs';
import { generateAtmosphereLuts } from './orbital_wasm.mjs';

self.onmessage = async ({ data: { module, inputs } }) => {
  try {
    await initBloodEngine(module, { required: true });
    const { raw } = generateAtmosphereLuts(inputs);
    self.postMessage({ raw }, Object.values(raw).map(table => table.buffer));
  } catch (error) {
    self.postMessage({ error });
  }
};
