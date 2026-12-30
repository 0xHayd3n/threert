// Keep the original import surface without introducing a scene ↔ resource cycle.
export * from './render_resources.mjs';
export { CubeCamera, WebGLCubeRenderTarget } from './scene.impl.mjs';
