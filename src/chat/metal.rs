//! The Metal substrate's Rust FFI (2.1.0 Wave 2 ⑤/⑥): the thin extern "C"
//! surface over cheetah_metal.h — macOS-only, behind the `metal` feature.
//! The parity tests run the first REAL Metal compute (the f32/bf16 matmul,
//! the gemv family, the quantized matmuls and the shared-ops catalog)
//! against the CPU references on the runner's Apple silicon.

#![allow(non_camel_case_types)]

/// The .metal shader sources (the repo files are the source of truth;
/// include_str! embeds them — the runtime makeLibrary compiles what the
/// Rust side passes; the .mm carries no MSL text).
pub const MATMUL_SOURCE: &str = include_str!("../substrate/metal/shaders/matmul.metal");
pub const GEMV_SOURCE: &str = include_str!("../substrate/metal/shaders/gemv.metal");
pub const QUANTIZED_SOURCE: &str =
    include_str!("../substrate/metal/shaders/quantized_matmul.metal");
pub const SHARED_OPS_SOURCE: &str =
    include_str!("../substrate/metal/shaders/shared_ops.metal");

#[cfg(all(target_os = "macos", feature = "metal"))]
mod ffi {
    use std::os::raw::{c_int, c_void};

    extern "C" {
        pub fn init_metal_device() -> c_int;
        pub fn shutdown_metal_device();
        pub fn mt_ready() -> c_int;
        /// os_proc_available_memory: the bytes this process may allocate
        /// before the system pressure — the Ant-UMA budget hook's macOS
        /// source (the pressure-response legs consult it).
        pub fn mt_os_available_memory() -> u64;
        pub fn mt_load_library(source: *const std::os::raw::c_char) -> c_int;
        pub fn mt_matmul_checked(a: *const f32, b: *const f32, c: *mut f32,
                                 m: c_int, k: c_int, n: c_int) -> c_int;
        pub fn mt_matmul_bf16_checked(a: *const f32, b: *const u16, c: *mut f32,
                                      m: c_int, k: c_int, n: c_int) -> c_int;
        pub fn mt_gemv_checked(a: *const f32, b: *const c_void, c: *mut f32,
                               k: c_int, n: c_int, b_bytes: usize,
                               kernel_name: *const std::os::raw::c_char) -> c_int;
        pub fn mt_matmul_quant_checked(a: *const f32, b: *const c_void, c: *mut f32,
                                       m: c_int, k: c_int, n: c_int, b_bytes: usize,
                                       kernel_name: *const std::os::raw::c_char) -> c_int;
        /// The shared-ops catalog dispatch (the mirror of the Vulkan
        /// run_op_raw): `params[0]` = op code, `params[1..8]` = p1..p7, the
        /// 5-slot binding (a slot may be both source and destination — the
        /// recurrent state), and the total invocation count.
        pub fn mt_shared_op_checked(params: *const u32,
                                    sources: *const *const c_void,
                                    destinations: *const *mut c_void,
                                    byte_sizes: *const usize,
                                    threads: usize) -> c_int;
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(test)]
mod parity {
    use super::ffi::*;
    use super::{GEMV_SOURCE, MATMUL_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE};
    use crate::chat::ops::{
        native_op_for, ACT_GELU_ERF, ACT_GELU_TANH, ACT_LEAKY_RELU, ACT_RELU, ACT_SIGMOID,
        ACT_SILU, ACT_SOFTPLUS, ACT_TANH, BIN_ADD, BIN_DIV, BIN_MAX, BIN_MIN, BIN_MUL, BIN_SUB,
        NativeOp, OP_ACTIVATION, OP_BIAS_ADD, OP_BINARY, OP_CONV1D_STEP, OP_EMBEDDING_GATHER,
        OP_ELEMENTWISE_ADD, OP_ELEMENTWISE_GELU_ERF_RHS, OP_ELEMENTWISE_GELU_TANH_RHS,
        OP_ELEMENTWISE_SILU_RHS, OP_GATED_DELTA_STEP, OP_GROUP_NORM, OP_L2_NORM, OP_LAYER_NORM,
        OP_REDUCE, OP_RMS_NORM, OP_RMS_NORM_OFFSET, OP_ROTARY, OP_SOFTMAX, RED_ARGMAX, RED_MAX,
        RED_MEAN, RED_SUM,
    };
    use crate::chat::native::ops::{scaled_freqs, RopeScaling};
    use crate::chat::precision::PrecisionBuffer;
    use std::os::raw::{c_int, c_void};
    use std::sync::{Arc, Mutex};

    /// The .mm substrate's device + libraries are process globals: the
    /// tests serialize on this lock so one test's shutdown cannot tear the
    /// device down under another test's dispatch.
    static METAL_LOCK: Mutex<()> = Mutex::new(());

    /// One test's Metal session under the lock: the device init + all four
    /// library loads (the same list every test carries — the redundant
    /// loads are the established structure). Returns false when no device
    /// is present, so the tests skip like the vulkan parity ones.
    fn load_session() -> bool {
        if unsafe { init_metal_device() } != 0 {
            eprintln!("SKIP: no usable Metal device; the metal parity tests skip");
            return false;
        }
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        true
    }

    /// Element-wise tolerance gate (the parity `cmp` of the vulkan tests).
    fn cmp(label: &str, native: &[f32], metal: &[f32], tol: f32) {
        assert_eq!(
            native.len(),
            metal.len(),
            "{label}: length mismatch native={} metal={}",
            native.len(),
            metal.len()
        );
        for (i, (a, b)) in native.iter().zip(metal).enumerate() {
            let diff = (a - b).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: native={a} metal={b} diff={diff} tol={tol}"
            );
        }
    }

    /// The Metal mirror of vulkan::ops::run_vulkan_op: one shared-ops
    /// dispatch over the 5-slot binding. A slot may be both source and
    /// destination (the recurrent state rides it; its host contents are
    /// preserved across the round trip, same as run_op_raw). `x` = b0,
    /// `weight` = b1, `out` = b2 (filled in place), `state` = b3 (source +
    /// destination), `aux` = b4; an empty slice leaves its slot unbound.
    /// `threads` is the total invocation count — the same per-op math the
    /// Vulkan dispatcher runs.
    fn run_shared_op(
        params: [u32; 8],
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        state: Option<&mut [f32]>,
        aux: &[f32],
        threads: usize,
    ) -> Result<(), String> {
        let mut sources: [*const c_void; 5] = [std::ptr::null(); 5];
        let mut destinations: [*mut c_void; 5] = [std::ptr::null_mut(); 5];
        let mut sizes: [usize; 5] = [0; 5];
        sources[0] = x.as_ptr() as *const c_void;
        sizes[0] = x.len() * 4;
        sources[1] = weight.as_ptr() as *const c_void;
        sizes[1] = weight.len() * 4;
        destinations[2] = out.as_mut_ptr() as *mut c_void;
        sizes[2] = out.len() * 4;
        if let Some(state) = state {
            sources[3] = state.as_ptr() as *const c_void;
            destinations[3] = state.as_mut_ptr() as *mut c_void;
            sizes[3] = state.len() * 4;
        }
        sources[4] = aux.as_ptr() as *const c_void;
        sizes[4] = aux.len() * 4;
        let status = unsafe {
            mt_shared_op_checked(
                params.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                sizes.as_ptr(),
                threads,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!("the shared op {} dispatch failed", params[0]))
        }
    }

    /// The first REAL Metal compute: the f32 matmul vs the CPU reference
    /// (the runner's Apple silicon executes the MSL kernel end to end).
    #[test]
    fn metal_matmul_f32_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        assert_eq!(unsafe { init_metal_device() }, 0, "the Metal device init");
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        assert_eq!(unsafe { mt_ready() }, 1);
        let (m, k, n) = (4usize, 8usize, 4usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut got = vec![0f32; m * n];
        let status = unsafe {
            mt_matmul_checked(a.as_ptr(), b.as_ptr(), got.as_mut_ptr(),
                              m as std::os::raw::c_int, k as std::os::raw::c_int, n as std::os::raw::c_int)
        };
        assert_eq!(status, 0, "the Metal matmul dispatch");
        for row in 0..m {
            for col in 0..n {
                let expected: f32 = (0..k).map(|i| a[row * k + i] * b[i * n + col]).sum();
                assert!(
                    (got[row * n + col] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "row {row} col {col}: {} vs {}",
                    got[row * n + col], expected
                );
            }
        }
        unsafe { shutdown_metal_device() };
    }

    /// The bf16 variant: the packed-lanes B side, the same tolerance gate
    /// (the bf16 values are exact f32 supersets — the tolerance covers the
    /// kernel's f32 accumulation order only).
    #[test]
    fn metal_matmul_bf16_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        assert_eq!(unsafe { init_metal_device() }, 0);
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        let (m, k, n) = (4usize, 8usize, 4usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        // The bf16 B side: the f32 values round-tripped through bf16 (the
        // same values the kernel's bit-cast decode produces).
        let b_f32: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let b: Vec<u16> = b_f32.iter()
            .map(|value| (value.to_bits() >> 16) as u16)
            .collect();
        let dequant: Vec<f32> = b.iter()
            .map(|bits| f32::from_bits((*bits as u32) << 16))
            .collect();
        let mut got = vec![0f32; m * n];
        let status = unsafe {
            mt_matmul_bf16_checked(a.as_ptr(), b.as_ptr(), got.as_mut_ptr(),
                                   m as std::os::raw::c_int, k as std::os::raw::c_int, n as std::os::raw::c_int)
        };
        assert_eq!(status, 0, "the Metal bf16 matmul dispatch");
        for row in 0..m {
            for col in 0..n {
                let expected: f32 = (0..k).map(|i| a[row * k + i] * dequant[i * n + col]).sum();
                assert!(
                    (got[row * n + col] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "row {row} col {col}: {} vs {}",
                    got[row * n + col], expected
                );
            }
        }
        unsafe { shutdown_metal_device() };
    }

    /// The GEMV (the decode path's m == 1): the three main precisions vs
    /// the CPU reference — the kernel-name-routed entry covering the five
    /// variants.
    #[test]
    fn metal_gemv_matches_cpu_for_the_main_precisions() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        assert_eq!(unsafe { init_metal_device() }, 0);
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        let (k, n) = (8usize, 4usize);
        let a: Vec<f32> = (0..k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b_f32: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut got = vec![0f32; n];
        let cases: Vec<(&str, Vec<u8>, usize, Vec<f32>)> = vec![
            ("gemv_f32_msl", {
                let mut bytes = Vec::new();
                for value in &b_f32 {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                (bytes, k * n * 4, b_f32.clone())
            }),
            ("gemv_bf16_msl", {
                let mut bytes = Vec::new();
                for value in &b_f32 {
                    bytes.extend_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes());
                }
                let dequant: Vec<f32> = bytes.as_chunks::<2>().0.iter()
                    .map(|pair| half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
                    .collect();
                (bytes, k * n * 2, dequant)
            }),
        ];
        for (kernel, bytes, b_bytes, dequant) in cases {
            let status = unsafe {
                mt_gemv_checked(a.as_ptr(), bytes.as_ptr() as *const c_void, got.as_mut_ptr(),
                                k as std::os::raw::c_int, n as std::os::raw::c_int,
                                b_bytes,
                                format!("{}\0", kernel).as_ptr() as *const std::os::raw::c_char)
            };
            assert_eq!(status, 0, "the {kernel} gemv dispatch");
            for col in 0..n {
                let expected: f32 = (0..k).map(|i| a[i] * dequant[i * n + col]).sum();
                assert!(
                    (got[col] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "{kernel} col {col}: {} vs {}", got[col], expected
                );
            }
        }
        unsafe { shutdown_metal_device() };
    }

    /// The quantized GEMV (the segment-2 leftover): q4/q6/q8 weight rows
    /// packed by the registered quantize operators (the scale head plus the
    /// padded payload rows — the same layout the native CPU gemv and the
    /// Vulkan shaders read), dispatched through the kernel-name-routed
    /// entry, and verified against the buffers' own dequantization.
    #[test]
    fn metal_gemv_quantized_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (k, n) = (8usize, 4usize);
        let a: Vec<f32> = (0..k).map(|i| (i % 7) as f32 - 3.0).collect();
        let w: Vec<f32> = (0..n * k).map(|i| (i % 11) as f32 - 5.0).collect();
        let quantizers: [(&str, fn(&[f32], usize, usize) -> Result<Arc<dyn PrecisionBuffer>, String>);
            3] = [
            ("gemv_q4_msl", crate::chat::precision::q4::quantize),
            ("gemv_q6_msl", crate::chat::precision::q6::quantize),
            ("gemv_q8_msl", crate::chat::precision::q8::quantize),
        ];
        for (kernel, quantize) in quantizers {
            // The quantized rows are indexed [n, k]: one row per output
            // channel, `k` codes each — dequant_value(row = col, col = i).
            let buffer = quantize(&w, n, k).expect("the quantized buffer");
            let bytes = buffer.buffer();
            let mut got = vec![0f32; n];
            let status = unsafe {
                mt_gemv_checked(a.as_ptr(), bytes.as_ptr() as *const c_void,
                                got.as_mut_ptr(), k as c_int, n as c_int, bytes.len(),
                                format!("{}\0", kernel).as_ptr() as *const std::os::raw::c_char)
            };
            assert_eq!(status, 0, "the {kernel} gemv dispatch");
            for col in 0..n {
                let expected: f32 = (0..k).map(|i| a[i] * buffer.dequant_value(col, i)).sum();
                assert!(
                    (got[col] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "{kernel} col {col}: {} vs {}", got[col], expected
                );
            }
        }
        unsafe { shutdown_metal_device() };
    }

    /// The quantized matmul family (the M>1 prefill path, wired with the
    /// kernel-name-routed entry): q8/q4/q6 weight rows vs the dequantized
    /// CPU reference.
    #[test]
    fn metal_matmul_quantized_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (m, k, n) = (4usize, 8usize, 4usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let w: Vec<f32> = (0..n * k).map(|i| (i % 11) as f32 - 5.0).collect();
        let quantizers: [(&str, fn(&[f32], usize, usize) -> Result<Arc<dyn PrecisionBuffer>, String>);
            3] = [
            ("matmul_q8_msl", crate::chat::precision::q8::quantize),
            ("matmul_q4_msl", crate::chat::precision::q4::quantize),
            ("matmul_q6_msl", crate::chat::precision::q6::quantize),
        ];
        for (kernel, quantize) in quantizers {
            let buffer = quantize(&w, n, k).expect("the quantized buffer");
            let bytes = buffer.buffer();
            let mut got = vec![0f32; m * n];
            let status = unsafe {
                mt_matmul_quant_checked(a.as_ptr(), bytes.as_ptr() as *const c_void,
                                        got.as_mut_ptr(), m as c_int, k as c_int, n as c_int,
                                        bytes.len(),
                                        format!("{}\0", kernel).as_ptr() as *const std::os::raw::c_char)
            };
            assert_eq!(status, 0, "the {kernel} dispatch");
            for row in 0..m {
                for col in 0..n {
                    let expected: f32 =
                        (0..k).map(|i| a[row * k + i] * buffer.dequant_value(col, i)).sum();
                    assert!(
                        (got[row * n + col] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                        "{kernel} row {row} col {col}: {} vs {}",
                        got[row * n + col], expected
                    );
                }
            }
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 0 + op 12: rms_norm and the gemma-style (1 + weight) offset
    /// variant vs the native norm operators. op 0 dispatches one thread per
    /// row, op 12 one per element — the invocation counts differ (the
    /// vulkan dispatcher's same split).
    #[test]
    fn metal_shared_rms_norm_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (rows, width) = (3usize, 6usize);
        let x: Vec<f32> = (0..rows * width).map(|i| (i % 7) as f32 - 3.0).collect();
        let weight: Vec<f32> = (0..width).map(|i| 0.5 + i as f32 * 0.05).collect();
        let eps = 1e-5f32;
        {
            let id = "norm.rmsnorm";
            let mut native = x.clone();
            match native_op_for(id).expect(id) {
                NativeOp::Norm(f) => f(&mut native, &weight, &[], eps, 0, 0),
                other => panic!("{id} should be Norm, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_RMS_NORM, rows as u32, width as u32, eps.to_bits(), 0, 0, 0, 0],
                &x, &weight, &mut out, None, &[], rows,
            )
            .expect("the rms_norm dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        {
            let id = "norm.rmsnorm_offset";
            let mut native = x.clone();
            match native_op_for(id).expect(id) {
                NativeOp::Norm(f) => f(&mut native, &weight, &[], eps, 0, 0),
                other => panic!("{id} should be Norm, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_RMS_NORM_OFFSET, rows as u32, width as u32, eps.to_bits(), 0, 0, 0, 0],
                &x, &weight, &mut out, None, &[], rows * width,
            )
            .expect("the rms_norm_offset dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 7 + op 13: layer_norm (one thread per row, bias rides b4) and
    /// group_norm (one thread per element, `groups` rides p5, the bias
    /// zeros bound when empty — the vulkan dispatcher's same binding).
    #[test]
    fn metal_shared_layer_and_group_norm_match_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (rows, width) = (2usize, 6usize);
        let x: Vec<f32> = (0..rows * width).map(|i| (i % 7) as f32 - 3.0).collect();
        let weight: Vec<f32> = (0..width).map(|i| 0.5 + i as f32 * 0.05).collect();
        let bias: Vec<f32> = [0.1f32, -0.2, 0.3, 0.0, 0.5, -0.1].to_vec();
        let eps = 1e-5f32;
        {
            let id = "norm.layernorm";
            let mut native = x.clone();
            match native_op_for(id).expect(id) {
                NativeOp::Norm(f) => f(&mut native, &weight, &bias, eps, 0, 0),
                other => panic!("{id} should be Norm, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_LAYER_NORM, rows as u32, width as u32, eps.to_bits(), 0, 0, 0, 0],
                &x, &weight, &mut out, None, &bias, rows,
            )
            .expect("the layer_norm dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        {
            let id = "norm.groupnorm";
            let groups = 2u32; // width 6 → group_size 3
            let mut native = x.clone();
            match native_op_for(id).expect(id) {
                NativeOp::Norm(f) => f(&mut native, &weight, &bias, eps, groups, width as u32),
                other => panic!("{id} should be Norm, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_GROUP_NORM, rows as u32, width as u32, eps.to_bits(), 0, groups, 0, 0],
                &x, &weight, &mut out, None, &bias, rows * width,
            )
            .expect("the group_norm dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 14 + op 15: the per-head L2 norm and the row-wise softmax.
    #[test]
    fn metal_shared_l2_norm_and_softmax_match_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        {
            let id = "norm.l2norm";
            let x = [1.0f32, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, -1.5];
            let (heads, head_dim) = (2u32, 4u32);
            let mut native = x.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::NormL2(f) => f(&mut native, heads, head_dim),
                other => panic!("{id} should be NormL2, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_L2_NORM, heads, head_dim, 0, 0, 0, 0, 0],
                &x, &[], &mut out, None, &[], heads * head_dim,
            )
            .expect("the l2_norm dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        {
            let id = "norm.softmax";
            let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0];
            let (rows, width) = (2u32, 4u32);
            let mut native = x.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::Softmax(f) => f(&mut native, width),
                other => panic!("{id} should be Softmax, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_SOFTMAX, rows, width, 0, 0, 0, 0, 0],
                &x, &[], &mut out, None, &[], rows * width,
            )
            .expect("the softmax dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        unsafe { shutdown_metal_device() };
    }

    /// ops 1/2/5/6: the elementwise family — plain add, silu ⊙ rhs
    /// (act.swiglu's silu_multiply), gelu_erf ⊙ rhs (the portable
    /// activations.rs formula), gelu_tanh ⊙ rhs (act.geglu's
    /// gelu_multiply).
    #[test]
    fn metal_shared_elementwise_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let lhs = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let rhs = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let count = lhs.len() as u32;
        {
            let id = "elementwise_add";
            let mut native = lhs.to_vec();
            for (a, b) in native.iter_mut().zip(rhs) {
                *a += b;
            }
            let mut out = vec![0f32; lhs.len()];
            run_shared_op(
                [OP_ELEMENTWISE_ADD, count, 0, 0, 0, 0, 0, 0],
                &lhs, &rhs, &mut out, None, &[], count as usize,
            )
            .expect("the elementwise_add dispatch");
            cmp(id, &native, &out, 1e-6);
        }
        {
            let id = "act.swiglu";
            let mut native = lhs.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::InPlaceBinop(f) => f(&mut native, &rhs),
                other => panic!("{id} should be InPlaceBinop, got {other:?}"),
            }
            let mut out = vec![0f32; lhs.len()];
            run_shared_op(
                [OP_ELEMENTWISE_SILU_RHS, count, 0, 0, 0, 0, 0, 0],
                &lhs, &rhs, &mut out, None, &[], count as usize,
            )
            .expect("the silu_rhs dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        {
            let id = "gelu_erf_rhs";
            // The portable erf-gelu formula (ops/activations.rs), applied
            // to the gate before the rhs multiply.
            let native: Vec<f32> = lhs
                .iter()
                .zip(rhs)
                .map(|(value, up)| {
                    let sign = if *value < 0.0 { -1.0 } else { 1.0 };
                    let ax = value.abs() / core::f32::consts::SQRT_2;
                    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
                    let erf = 1.0
                        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t
                            - 0.284_496_736)
                            * t
                            + 0.254_829_592)
                            * t
                            * (-ax * ax).exp();
                    0.5 * value * (1.0 + sign * erf) * up
                })
                .collect();
            let mut out = vec![0f32; lhs.len()];
            run_shared_op(
                [OP_ELEMENTWISE_GELU_ERF_RHS, count, 0, 0, 0, 0, 0, 0],
                &lhs, &rhs, &mut out, None, &[], count as usize,
            )
            .expect("the gelu_erf_rhs dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        {
            let id = "act.geglu";
            let mut native = lhs.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::InPlaceBinop(f) => f(&mut native, &rhs),
                other => panic!("{id} should be InPlaceBinop, got {other:?}"),
            }
            let mut out = vec![0f32; lhs.len()];
            run_shared_op(
                [OP_ELEMENTWISE_GELU_TANH_RHS, count, 0, 0, 0, 0, 0, 0],
                &lhs, &rhs, &mut out, None, &[], count as usize,
            )
            .expect("the gelu_tanh_rhs dispatch");
            cmp(id, &native, &out, 1e-5);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 3: rotary embedding over one query span — the host-resolved
    /// frequency table rides b4 (the same scaled_freqs the vulkan dispatch
    /// binds), the native rope_heads reference rotates against it.
    #[test]
    fn metal_shared_rotary_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let id = "pos.rope";
        let x = [
            0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7,
            -0.8,
        ];
        let (heads, head_dim, rotary_dim, position, theta) =
            (2usize, 8usize, 4usize, 3usize, 10000.0f32);
        let mut native = x.to_vec();
        match native_op_for(id).expect(id) {
            NativeOp::Rope(f) => f(
                &mut native,
                heads as u32,
                head_dim as u32,
                rotary_dim as u32,
                position as u32,
                theta,
            ),
            other => panic!("{id} should be Rope, got {other:?}"),
        }
        let freqs = scaled_freqs(theta, rotary_dim, &RopeScaling::None);
        let mut out = vec![0f32; x.len()];
        run_shared_op(
            [
                OP_ROTARY,
                1, // sequence = 1
                position as u32,
                heads as u32,
                0, // kv_heads = 0 (query-only span)
                head_dim as u32,
                theta.to_bits(),
                rotary_dim as u32,
            ],
            &x, &[], &mut out, None, &freqs, heads * head_dim,
        )
        .expect("the rotary dispatch");
        cmp(id, &native, &out, 1e-4);
        unsafe { shutdown_metal_device() };
    }

    /// op 8 + op 9: the embedding gather (the token id rides b0 as a raw
    /// u32 word — the f32 slot carries its bit pattern) and the broadcast
    /// bias add.
    #[test]
    fn metal_shared_embedding_and_bias_add_match_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        {
            let id = "embedding.gather";
            let table = [
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ];
            let (row, width) = (1usize, 4usize);
            let mut native = vec![0.0f32; width];
            match native_op_for(id).expect(id) {
                NativeOp::Embedding(f) => f(&table, row, width, &mut native),
                other => panic!("{id} should be Embedding, got {other:?}"),
            }
            let tokens = [f32::from_bits(row as u32)];
            let mut out = vec![0f32; width];
            run_shared_op(
                [OP_EMBEDDING_GATHER, width as u32, 1, 0, 0, 0, 0, 0],
                &tokens, &table, &mut out, None, &[], width,
            )
            .expect("the embedding dispatch");
            cmp(id, &native, &out, 1e-6);
        }
        {
            let id = "bias.add";
            let x = [1.0f32, 2.0, 3.0, 4.0];
            let bias = [10.0f32, 20.0];
            let mut native = x.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::InPlaceBinop(f) => f(&mut native, &bias),
                other => panic!("{id} should be InPlaceBinop, got {other:?}"),
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(
                [OP_BIAS_ADD, x.len() as u32, bias.len() as u32, 0, 0, 0, 0, 0],
                &x, &bias, &mut out, None, &[], x.len(),
            )
            .expect("the bias_add dispatch");
            cmp(id, &native, &out, 1e-6);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 10: the full unary activation catalog through the sub-op
    /// selector (p2), alpha through p3's f32 bits for the leaky variant.
    #[test]
    fn metal_shared_activation_sub_ops_match_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let x: [f32; 5] = [-2.0, -0.5, 0.0, 0.5, 2.0];
        let cases: &[(&str, u32, f32, f32)] = &[
            ("act.relu", ACT_RELU, 0.0, 1e-6),
            ("act.leaky_relu", ACT_LEAKY_RELU, 0.01, 1e-6),
            ("act.tanh", ACT_TANH, 0.0, 1e-5),
            ("act.sigmoid", ACT_SIGMOID, 0.0, 1e-5),
            ("act.silu", ACT_SILU, 0.0, 1e-5),
            ("act.gelu_tanh", ACT_GELU_TANH, 0.0, 1e-5),
            ("act.gelu_erf", ACT_GELU_ERF, 0.0, 1e-5),
            ("act.softplus", ACT_SOFTPLUS, 0.0, 1e-5),
        ];
        for (id, sub, param, tol) in cases {
            let mut native = x.to_vec();
            match native_op_for(id).expect(id) {
                NativeOp::Unary(f) => f(&mut native, *param),
                other => panic!("{id} should be Unary, got {other:?}"),
            }
            let mut params = [OP_ACTIVATION, x.len() as u32, *sub, 0, 0, 0, 0, 0];
            if *sub == ACT_LEAKY_RELU {
                params[3] = param.to_bits();
            }
            let mut out = vec![0f32; x.len()];
            run_shared_op(params, &x, &[], &mut out, None, &[], x.len()).expect(id);
            cmp(id, &native, &out, *tol);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 11: the binary elementwise catalog through the sub-op selector,
    /// with the rhs broadcast over the period (p2).
    #[test]
    fn metal_shared_binary_sub_ops_match_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let lhs = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let rhs = [10.0f32, 20.0];
        let cases: &[(&str, u32)] = &[
            ("ew.add", BIN_ADD),
            ("ew.sub", BIN_SUB),
            ("ew.mul", BIN_MUL),
            ("ew.div", BIN_DIV),
            ("ew.max", BIN_MAX),
            ("ew.min", BIN_MIN),
        ];
        for (id, sub) in cases {
            let mut native = vec![0.0f32; lhs.len()];
            match native_op_for(id).expect(id) {
                NativeOp::Binary(f) => f(&lhs, &rhs, &mut native, 0),
                other => panic!("{id} should be Binary, got {other:?}"),
            }
            let mut out = vec![0f32; lhs.len()];
            // period 0 ⇒ the dispatcher passes rhs.len() (the vulkan mirror).
            run_shared_op(
                [OP_BINARY, lhs.len() as u32, rhs.len() as u32, *sub, 0, 0, 0, 0],
                &lhs, &rhs, &mut out, None, &[], lhs.len(),
            )
            .expect(id);
            cmp(id, &native, &out, 1e-6);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 16: the causal conv1d step — a multi-token sequence whose state
    /// rides slot 3 as both source and destination (the round trip the
    /// .mm's upload/copy-back preserves).
    #[test]
    fn metal_shared_conv1d_step_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let id = "conv.causal1d_step";
        let (channels, kernel) = (4usize, 2usize);
        let weight = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]; // channels*kernel
        let inputs: [&[f32]; 3] = [
            &[1.0, 2.0, 3.0, 4.0],
            &[0.5, -1.0, 2.0, 0.0],
            &[-2.0, 1.5, 0.0, 3.0],
        ];
        let native = native_op_for(id).expect(id);
        let mut state_n = vec![0.0f32; channels * (kernel - 1)];
        let mut state_m = vec![0.0f32; channels * (kernel - 1)];
        for (step, input) in inputs.iter().enumerate() {
            let mut out_n = vec![0.0f32; channels];
            match native {
                NativeOp::Conv1dStep(f) => {
                    f(input, &weight, kernel as u32, &mut state_n, &mut out_n)
                }
                other => panic!("{id} should be Conv1dStep, got {other:?}"),
            }
            let mut out_m = vec![0f32; channels];
            run_shared_op(
                [OP_CONV1D_STEP, channels as u32, kernel as u32, 0, 0, 0, 0, 0],
                input, &weight, &mut out_m, Some(&mut state_m), &[], channels,
            )
            .expect("the conv1d_step dispatch");
            cmp(&format!("{id} out step {step}"), &out_n, &out_m, 1e-5);
            cmp(&format!("{id} state step {step}"), &state_n, &state_m, 1e-5);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 17: the gated-delta-rule step — the [value | gate | beta] packing
    /// rides b4, the recurrent state slot 3 (both source and destination),
    /// three steps against the native reference.
    #[test]
    fn metal_shared_gated_delta_step_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let id = "attn.gated_delta_step";
        let (num_k, num_v, k_dim, v_dim) = (1usize, 1usize, 4usize, 3usize);
        let state_len = num_v * k_dim * v_dim;
        let native = native_op_for(id).expect(id);
        let mut state_n = vec![0.0f32; state_len];
        let mut state_m = vec![0.0f32; state_len];
        // (query, key, value, gate, beta) per step
        let steps: [(&[f32], &[f32], &[f32], f32, f32); 3] = [
            (
                &[0.1, 0.2, -0.1, 0.3],
                &[0.2, -0.1, 0.4, 0.0],
                &[1.0, 2.0, 3.0],
                -0.5,
                0.9,
            ),
            (
                &[0.3, -0.2, 0.1, 0.5],
                &[0.0, 0.5, -0.3, 0.2],
                &[0.5, -1.0, 2.0],
                -0.3,
                0.7,
            ),
            (
                &[-0.2, 0.4, 0.6, -0.1],
                &[0.1, 0.1, 0.1, 0.1],
                &[2.0, 0.0, 1.0],
                -0.8,
                1.0,
            ),
        ];
        for (step, (query, key, value, gate, beta)) in steps.iter().enumerate() {
            let gate = [*gate];
            let beta = [*beta];
            let mut out_n = vec![0.0f32; num_v * v_dim];
            match native {
                NativeOp::GatedDeltaStep(f) => f(
                    query,
                    key,
                    value,
                    &gate,
                    &beta,
                    &mut state_n,
                    &mut out_n,
                    num_k as u32,
                    num_v as u32,
                    k_dim as u32,
                    v_dim as u32,
                ),
                other => panic!("{id} should be GatedDeltaStep, got {other:?}"),
            }
            let mut packed = value.to_vec();
            packed.extend_from_slice(&gate);
            packed.extend_from_slice(&beta);
            let mut out_m = vec![0f32; num_v * v_dim];
            run_shared_op(
                [
                    OP_GATED_DELTA_STEP,
                    num_k as u32,
                    num_v as u32,
                    k_dim as u32,
                    v_dim as u32,
                    0,
                    0,
                    0,
                ],
                query, key, &mut out_m, Some(&mut state_m), &packed, num_v,
            )
            .expect("the gated_delta_step dispatch");
            cmp(&format!("{id} out step {step}"), &out_n, &out_m, 1e-4);
            cmp(&format!("{id} state step {step}"), &state_n, &state_m, 1e-4);
        }
        unsafe { shutdown_metal_device() };
    }

    /// op 18: the reduction catalog (sum / mean / max / argmax) over both
    /// axes of a 5×130 buffer — a width that is not a multiple of the
    /// 64-wide workgroup exercises the shader's tail (the vulkan parity
    /// shape; the argmax outputs are exact indices).
    #[test]
    fn metal_shared_reduce_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (rows, width) = (5usize, 130usize);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0
        };
        let x: Vec<f32> = (0..rows * width).map(|_| next()).collect();
        let cases: &[(&str, u32, f32)] = &[
            ("reduce.sum", RED_SUM, 1e-4),
            ("reduce.mean", RED_MEAN, 1e-4),
            ("reduce.max", RED_MAX, 1e-4),
            ("reduce.argmax", RED_ARGMAX, 1e-4),
        ];
        for (id, sub, tol) in cases {
            for axis in [0u32, 1] {
                let out_len = if axis == 0 { rows } else { width };
                let mut native = vec![f32::NAN; out_len];
                match native_op_for(id).expect(id) {
                    NativeOp::Reduce(f) => f(&x, rows as u32, width as u32, axis, &mut native),
                    other => panic!("{id} should be Reduce, got {other:?}"),
                }
                let mut out = vec![0f32; out_len];
                run_shared_op(
                    [OP_REDUCE, rows as u32, width as u32, *sub, axis, 0, 0, 0],
                    &x, &[], &mut out, None, &[], out_len,
                )
                .expect(id);
                cmp(&format!("{id} axis {axis}"), &native, &out, *tol);
            }
        }
        unsafe { shutdown_metal_device() };
    }
}
