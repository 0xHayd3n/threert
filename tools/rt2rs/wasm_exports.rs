//! Read-only WebGPU upload views. In wasm32 pointers are byte offsets into
//! `memory.buffer`. Acquire a frame, upload its data, then release it once.
//! No Rust collection layout or host-owned pointer crosses the ABI.
#![no_std]

extern crate alloc;

use alloc::{boxed::Box, vec::Vec};
use threers_core::*;
use threers_math::{scalar::*, *};

// Extracted by rt2rs from demo_scene/src/main.rt, not a second scene.
include!("demo_builder.rs");

/// wasm32: 24 bytes. Vertex stride 48, index stride 4, draw uniforms 144 bytes.
#[repr(C)]
pub struct DrawView {
    pub vertices: *const GpuVertex,
    pub vertex_count: u32,
    pub indices: *const u32,
    pub index_count: u32,
    pub uniforms: *const GpuDrawUniforms,
    pub transparent: u32,
}

/// wasm32: camera at 0 (208 bytes), clear RGBA at 208, draws at 224, count at 228.
#[repr(C)]
pub struct FrameView {
    pub camera: GpuCameraUniforms,
    pub clear_color: [f32; 4],
    pub draws: *const DrawView,
    pub draw_count: u32,
}

// The view is the first field. Its backing vectors stay alive and unmodified
// until release; only the repr(C) prefix is part of the public wire format.
#[repr(C)]
struct Frame {
    view: FrameView,
    views: Vec<DrawView>,
    packet: FramePacket,
}

#[no_mangle]
pub extern "C" fn rt2rs_frame_new() -> *const FrameView {
    let (scene, camera) = build_demo_scene();
    let packet = build_frame_packet(&scene, &camera);
    let views: Vec<_> = packet.draws.iter().map(|d| DrawView {
        vertices: d.vertices.as_ptr(),
        vertex_count: d.vertices.len() as u32,
        indices: d.indices.as_ptr(),
        index_count: d.indices.len() as u32,
        uniforms: &d.uniforms,
        transparent: u32::from(d.transparent),
    }).collect();
    let view = FrameView {
        camera: packet.camera,
        clear_color: packet.clear_color,
        draws: views.as_ptr(),
        draw_count: views.len() as u32,
    };
    Box::into_raw(Box::new(Frame { view, views, packet })).cast()
}

/// # Safety
/// `frame` must be null or the unmodified result of `rt2rs_frame_new` from
/// this instance. All borrowed views expire here; do not release twice.
#[no_mangle]
pub unsafe extern "C" fn rt2rs_frame_free(frame: *const FrameView) {
    if !frame.is_null() {
        // SAFETY: repr(C) places the view at offset zero, and the caller
        // transfers back ownership of the original Box allocation.
        unsafe { drop(Box::from_raw(frame.cast_mut().cast::<Frame>())) };
    }
}

// A bounded, single-threaded arena for the example cdylib. Reclaim the entire
// arena once its last allocation dies. Free each frame before building another.
// Native rlib consumers instead provide the usual process allocator and panic hook.
#[cfg(target_arch = "wasm32")]
mod runtime {
    use core::alloc::{GlobalAlloc, Layout};
    use core::ptr::{addr_of_mut, null_mut};

    #[cfg(target_feature = "atomics")]
    compile_error!("the frame arena requires single-threaded wasm32");

    const CAPACITY: usize = 4 * 1024 * 1024;
    static mut MEMORY: [u8; CAPACITY] = [0; CAPACITY];
    static mut USED: usize = 0;
    static mut LIVE: usize = 0;

    struct FrameArena;
    #[global_allocator]
    static ARENA: FrameArena = FrameArena;

    // SAFETY: no threads or callbacks during allocation. Each allocation gets
    // a disjoint, aligned subrange, and reset happens only at zero live blocks.
    unsafe impl GlobalAlloc for FrameArena {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let base = addr_of_mut!(MEMORY).cast::<u8>();
            let cursor = base.add(USED);
            let padding = cursor.align_offset(layout.align());
            if padding > CAPACITY - USED || layout.size() > CAPACITY - USED - padding {
                return null_mut();
            }
            USED += padding + layout.size();
            LIVE += 1;
            cursor.add(padding)
        }

        unsafe fn dealloc(&self, _: *mut u8, _: Layout) {
            LIVE -= 1;
            if LIVE == 0 {
                USED = 0;
            }
        }
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        core::arch::wasm32::unreachable()
    }
}
