export interface EnergyLightSpec {
  x: number; y: number; z: number; radius: number;
  r: number; g: number; b: number; intensity: number;
}
/** Fills and returns the supplied object, or allocates one if omitted. */
export function buildEnergyLightSpec<T extends object = object>(
  x: number, y: number, z: number, radius: number, r: number, g: number, b: number,
  intensity?: number, out?: T | null,
): T & EnergyLightSpec;
export function energyPlasmaBoltShader(wg: boolean): string;
export function energyIonPlumeShader(wg: boolean): string;
export function energyShieldArcShader(wg: boolean): string;
export function anamorphicStreakFragment(wg: boolean): string;
