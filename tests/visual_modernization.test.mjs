import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildEnergyLightSpec,
  energyPlasmaBoltShader,
  energyIonPlumeShader,
  energyShieldArcShader,
  anamorphicStreakFragment
} from '../src/webgpu_energy_fx.mjs';
import { volumetricNebulaShader, photorealPlanetGLSL } from '../src/webgpu_nebula_fx.mjs';
import { weatherOpticalHelpers, weatherPuddleRippleShader } from '../src/webgpu_weather_fx.mjs';
import { physicalWaterShader } from '../src/webgpu_water_fx.mjs';
import { spaceSkyHelpersGLSL, spaceSkyHelpersWGSL } from '../src/webgpu_space_sky.mjs';
import { PBR_IBL_WGSL } from '../src/webgpu_color_science.mjs';

test('Wave 1 webgpu_energy_fx exports WGSL/GLSL parity shaders and zero-alloc light helper', () => {
  const out = {};
  const light = buildEnergyLightSpec(10, 20, 30, 80, 1.0, 0.2, 0.1, 1.4, out);
  assert.equal(light, out);
  assert.equal(light.radius, 80);
  assert.equal(light.intensity, 1.4);

  for (const wg of [true, false]) {
    const bolt = energyPlasmaBoltShader(wg);
    assert.ok(bolt.includes('rtEvalPlasmaBolt'));
    const plume = energyIonPlumeShader(wg);
    assert.ok(plume.includes('rtEvalIonPlume') && plume.includes('machDiamonds'));
    const shield = energyShieldArcShader(wg);
    assert.ok(shield.includes('rtShieldArcDetail') && shield.includes('rtShieldIridescence'));
    const streak = anamorphicStreakFragment(wg);
    assert.ok(streak.includes('rtAnamorphicTap'));
  }
});

test('Wave 2 webgpu_nebula_fx and webgpu_space_sky export volumetric nebula, planet, and diffraction stars', () => {
  assert.ok(volumetricNebulaShader(true).includes('fn rtEvalVolumetricNebula'));
  assert.ok(volumetricNebulaShader(false).includes('vec3 rtEvalVolumetricNebula'));
  assert.ok(photorealPlanetGLSL().includes('vec3 rtEvalPhotorealPlanet'));
  assert.ok(photorealPlanetGLSL().includes('cityCluster'));
  assert.ok(spaceSkyHelpersGLSL().includes('spike'));
  assert.ok(spaceSkyHelpersWGSL().includes('spike'));
});

test('Wave 3 webgpu_weather_fx and webgpu_water_fx export optical rain, puddle ripples, and Gerstner/Beer-Lambert water', () => {
  assert.ok(weatherOpticalHelpers(true).includes('fn rtRainWidth') && weatherOpticalHelpers(true).includes('fn rtEvalRainFragment'));
  assert.ok(weatherOpticalHelpers(false).includes('float rtRainWidth') && weatherOpticalHelpers(false).includes('float rtEvalRainFragment'));
  assert.ok(weatherPuddleRippleShader(true).includes('fn rtEvalPuddleRipples'));
  assert.ok(weatherPuddleRippleShader(false).includes('vec2 rtEvalPuddleRipples'));
  assert.ok(physicalWaterShader(true).includes('fn rtGerstnerWaveSlope') && physicalWaterShader(true).includes('fn rtWaterBeerLambert') && physicalWaterShader(true).includes('fn rtWaterBlastWave'));
  assert.ok(physicalWaterShader(false).includes('vec2 rtGerstnerWaveSlope') && physicalWaterShader(false).includes('vec3 rtWaterBeerLambert') && physicalWaterShader(false).includes('vec3 rtWaterBlastWave'));
});

test('Wave 4 webgpu_color_science exports upgraded hull/rock/terrain micro-PBR and 3D interior parallax windows', () => {
  assert.ok(PBR_IBL_WGSL.includes('fn evalHullMicroDetail'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalRockMicroDetail'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalTerrainMicroGrit'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalInteriorParallaxWindow'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalFoliageTranslucency'));
});
