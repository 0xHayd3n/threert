//! The Rust float methods for these operations require std. Use their system
//! math ABI directly instead, keeping threers_math genuinely no_std. Rust/LLVM
//! lowers positive native square roots to sqrtss/sqrtsd under -O3. All functions
//! below accept every bit pattern and have no pointer or other preconditions.

#[cfg_attr(not(target_arch = "wasm32"), link(name = "m"))]
#[cfg_attr(target_arch = "wasm32", link(wasm_import_module = "Math"))]
unsafe extern "C" {
    #[cfg(not(target_arch = "wasm32"))]
    pub safe fn sqrtf(x: f32) -> f32;
    #[cfg(not(target_arch = "wasm32"))]
    pub safe fn sqrt(x: f64) -> f64;
    pub safe fn sin(x: f64) -> f64;
    pub safe fn cos(x: f64) -> f64;
    pub safe fn tan(x: f64) -> f64;
    pub safe fn atan(x: f64) -> f64;
    pub safe fn atan2(y: f64, x: f64) -> f64;
    pub safe fn asin(x: f64) -> f64;
    pub safe fn acos(x: f64) -> f64;
    pub safe fn log(x: f64) -> f64;
    pub safe fn exp(x: f64) -> f64;
    #[cfg_attr(target_arch = "wasm32", link_name = "pow")]
    pub safe fn powf(base: f32, exp: f32) -> f32;
}

#[cfg(target_arch = "wasm32")]
pub fn sqrtf(x: f32) -> f32 {
    use core::arch::wasm32::*;
    f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
}

#[cfg(target_arch = "wasm32")]
pub fn sqrt(x: f64) -> f64 {
    use core::arch::wasm32::*;
    f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
}
