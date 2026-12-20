//! Native integration checks against the emitted libraries (see test_rt2rs.py).
use core::mem::size_of;
use threers_core::{BufferAttribute, BufferGeometry, GpuCameraUniforms, GpuDrawUniforms, GpuVertex};
use threers_math::scalar::*;
use wasm_exports::{rt2rs_frame_free, rt2rs_frame_new};

#[test]
fn scalar_edges() {
    assert!(sqrt_f32(f32::NAN).is_nan());
    assert_eq!(sqrt_f32(-1.0), 0.0);
    assert_eq!(sqrt_f64(-0.0).to_bits(), 0);
    assert_eq!(inv_sqrt_f32(f32::NAN), 0.0);
    assert_eq!(inv_sqrt_f32(-1.0), 0.0);
    assert_eq!(asin_f32(2.0), FRAC_PI_2);
    assert_eq!(acos_f32(-2.0), PI);
    assert_eq!(atan2_f32(-0.0, -1.0), PI);
    assert_eq!(atan2_f32(0.0, 0.0), 0.0);
    assert_eq!(atan2_f32(1.0, f32::NAN), FRAC_PI_2);
    assert_eq!(soft_ln_f64(f64::NAN), 0.0);
    assert_eq!(soft_exp_f64(-709.0), 0.0);
    assert_eq!(soft_exp_f64(710.0), f64::INFINITY);
    assert_eq!(powf_f32(-1.0, 2.0), 0.0);
    assert_eq!(powf_f32(2.0, f32::NAN), 0.0);
    assert_eq!(u24_to_f32(u32::MAX), 16777215.0);
    for x in [f32::NAN, f32::NEG_INFINITY, -1.0, 0.0, 1.75, 42.0, 254.9, 255.0, f32::INFINITY] {
        assert_eq!(f32_to_u8_clamped(x), x as u8);
        assert_eq!(f32_to_usize_clamped(x, 42), (x as usize).min(42));
    }
}

#[test]
fn move_on_insert_and_replace() {
    let mut geo = BufferGeometry::new();
    let start = geo.geometry_version;
    for value in [1.0, 2.0] {
        geo.set_attribute("extra", BufferAttribute::new(vec![value], 1));
        assert_eq!(geo.extra_attributes.len(), 1);
        assert_eq!(geo.get_attribute("extra").unwrap().array, [value]);
    }
    assert_eq!(geo.geometry_version, start + 2);
}

#[test]
fn webgpu_frame_lifetime() {
    assert_eq!(size_of::<GpuVertex>(), 48);
    assert_eq!(size_of::<GpuCameraUniforms>(), 208);
    assert_eq!(size_of::<GpuDrawUniforms>(), 144);
    for _ in 0..3 {
        let frame = rt2rs_frame_new();
        // SAFETY: access only slices of the freshly created live frame.
        unsafe {
            assert!(!frame.is_null());
            assert!((*frame).draw_count > 0);
            let draws = core::slice::from_raw_parts((*frame).draws, (*frame).draw_count as usize);
            for d in draws {
                assert!(d.vertex_count > 0 && d.index_count > 0);
                assert!(!d.vertices.is_null() && !d.uniforms.is_null());
                let indices = core::slice::from_raw_parts(d.indices, d.index_count as usize);
                assert!(indices.iter().all(|&i| i < d.vertex_count));
            }
            rt2rs_frame_free(frame);
        }
    }
}
