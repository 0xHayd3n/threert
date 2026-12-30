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
import {
  weatherOpticalHelpers,
  weatherPuddleRippleShader,
  weatherCloudShadowHelper,
  weatherWindBendHelper,
  weatherWetFilmHelper,
} from '../src/webgpu_weather_fx.mjs';
import { physicalWaterShader } from '../src/webgpu_water_fx.mjs';
import { moltenLavaShader } from '../src/webgpu_molten_fx.mjs';
import { spomConfigForTier, spomSurfaceReliefShader } from '../src/webgpu_spom_fx.mjs';
import { spaceSkyHelpersGLSL, spaceSkyHelpersWGSL } from '../src/webgpu_space_sky.mjs';
import { PBR_IBL_WGSL } from '../src/webgpu_color_science.mjs';
import { IcosahedronGeometry } from '../src/threejs_shim.mjs';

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

test('Wave 3 webgpu_weather_fx and webgpu_water_fx export optical rain, cloud shadows, wind-bend, wet film, shoaling, caustics & polar ice', () => {
  assert.ok(weatherOpticalHelpers(true).includes('fn rtRainWidth') && weatherOpticalHelpers(true).includes('fn rtEvalRainFragment'));
  assert.ok(weatherOpticalHelpers(false).includes('float rtRainWidth') && weatherOpticalHelpers(false).includes('float rtEvalRainFragment'));
  assert.ok(weatherPuddleRippleShader(true).includes('fn rtEvalPuddleRipples'));
  assert.ok(weatherPuddleRippleShader(false).includes('vec2 rtEvalPuddleRipples'));
  assert.ok(weatherCloudShadowHelper(true).includes('fn rtEvalCloudShadow'));
  assert.ok(weatherCloudShadowHelper(false).includes('float rtEvalCloudShadow'));
  assert.ok(weatherWindBendHelper(true).includes('fn rtEvalWindBend'));
  assert.ok(weatherWindBendHelper(false).includes('vec2 rtEvalWindBend'));
  assert.ok(weatherWetFilmHelper(true).includes('fn rtEvalWetSurface'));
  assert.ok(weatherWetFilmHelper(false).includes('vec4 rtEvalWetSurface'));

  for (const wg of [true, false]) {
    const water = physicalWaterShader(wg);
    assert.ok(water.includes('rtGerstnerWaveSlope'));
    assert.ok(water.includes('rtWaterBeerLambert'));
    assert.ok(water.includes('rtWaterShoreShoaling'));
    assert.ok(water.includes('rtWaterObstacleFoam'));
    assert.ok(water.includes('rtWaterSnellCaustics'));
    assert.ok(water.includes('rtWaterPolarIceCrust'));
    assert.ok(water.includes('rtWaterBlastWave'));
  }
});

test('Wave 5 webgpu_molten_fx and webgpu_spom_fx export WGSL/GLSL volcanic, fire & SPOM relief shaders', () => {
  for (const wg of [true, false]) {
    const molten = moltenLavaShader(wg);
    assert.ok(molten.includes('rtMoltenBlackbody'));
    assert.ok(molten.includes('rtMoltenCrustTear'));
    assert.ok(molten.includes('rtMoltenFissureCycle'));
    assert.ok(molten.includes('rtPyroclasticAshCurtain'));
    assert.ok(molten.includes('rtSpreadingFireFront'));

    const spom = spomSurfaceReliefShader(wg);
    assert.ok(spom.includes('rtSpomHeightField'));
    assert.ok(spom.includes('rtSpomTrace'));
    assert.ok(spom.includes('rtSpomSelfShadow'));
    assert.ok(spom.includes('rtSpomFacadeRelief'));
  }
  assert.deepEqual(spomConfigForTier('ultra'), { enabled: true, steps: 8, scale: 0.045, selfShadow: true });
  assert.deepEqual(spomConfigForTier('high'), { enabled: true, steps: 4, scale: 0.028, selfShadow: true });
  assert.deepEqual(spomConfigForTier('medium'), { enabled: false, steps: 0, scale: 0.0, selfShadow: false });
});

test('IcosahedronGeometry fallback supports multi-level subdivision with spherical UVs', () => {
  const g0 = new IcosahedronGeometry(2, 0);
  const g1 = new IcosahedronGeometry(2, 1);
  const g2 = new IcosahedronGeometry(2, 2);
  assert.equal(g0.index.count, 60);
  assert.equal(g1.index.count, 240);
  assert.equal(g2.index.count, 960);
  assert.equal(g2.attributes.position.count, 162);
  assert.equal(g2.attributes.uv.count, 162);
  for (let i = 0; i < g2.attributes.position.count; i++) {
    const x = g2.attributes.position.array[i * 3];
    const y = g2.attributes.position.array[i * 3 + 1];
    const z = g2.attributes.position.array[i * 3 + 2];
    assert.ok(Math.abs(Math.hypot(x, y, z) - 2) < 1e-4);
  }
});

test('Wave 4 webgpu_color_science exports upgraded hull/rock/terrain micro-PBR and 3D interior parallax windows', () => {
  assert.ok(PBR_IBL_WGSL.includes('fn evalHullMicroDetail'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalRockMicroDetail'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalTerrainMicroGrit'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalInteriorParallaxWindow'));
  assert.ok(PBR_IBL_WGSL.includes('fn evalFoliageTranslucency'));
});
