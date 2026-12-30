//! The Metal substrate's Rust FFI (2.1.0 Wave 2 ⑤/⑥): the thin extern "C"
//! surface over cheetah_metal.h — macOS-only, behind the `metal` feature.
//! The parity tests run the first REAL Metal compute (the f32/bf16 matmul,
//! the gemv family, the quantized matmuls and the shared-ops catalog)
//! against the CPU references on the runner's Apple silicon.

#![allow(non_camel_case_types)]

/// The .metal shader sources (the repo files are the source of truth;
/// include_str! embeds them — the runtime makeLibrary compiles what the
/// Rust side passes; the .mm carries no MSL text). The readers are the
/// Metal parity tests only (`mod parity` is `cfg(test)`), so a non-test
/// build embeds strings it never reads — the same test-consumed standing
/// as the ops catalog's lookup functions.
#[allow(dead_code)]
pub const MATMUL_SOURCE: &str = include_str!("../../substrate/metal/shaders/matmul.metal");
#[allow(dead_code)]
pub const GEMV_SOURCE: &str = include_str!("../../substrate/metal/shaders/gemv.metal");
#[allow(dead_code)]
pub const QUANTIZED_SOURCE: &str =
    include_str!("../../substrate/metal/shaders/quantized_matmul.metal");
#[allow(dead_code)]
pub const SHARED_OPS_SOURCE: &str =
    include_str!("../../substrate/metal/shaders/shared_ops.metal");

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
        /// The custom-op dispatch: loads ONE MSL source through the same
        /// library path, resolves the entry by kernel name (the custom MSL's
        /// entry carries the shader's stem), then marshals exactly like
        /// mt_shared_op_checked.
        pub fn mt_custom_op_checked(source: *const std::os::raw::c_char,
                                    kernel_name: *const std::os::raw::c_char,
                                    params: *const u32,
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
        CUSTOM_OP_BASE, NativeOp, OP_ACTIVATION, OP_BIAS_ADD, OP_BINARY, OP_CONV1D_STEP,
        OP_EMBEDDING_GATHER, OP_ELEMENTWISE_ADD, OP_ELEMENTWISE_GELU_ERF_RHS,
        OP_ELEMENTWISE_GELU_TANH_RHS, OP_ELEMENTWISE_SILU_RHS, OP_GATED_DELTA_STEP,
        OP_GROUP_NORM, OP_L2_NORM, OP_LAYER_NORM, OP_POOL_LAST, OP_REDUCE, OP_RMS_NORM,
        OP_RMS_NORM_OFFSET, OP_ROTARY, OP_SOFTMAX, RED_ARGMAX, RED_MAX, RED_MEAN, RED_SUM,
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

    /// The byte-level shared-ops dispatch (the layer the attention/KV tests
    /// ride): every slot is a raw byte span — the int8 code buffers (op 20's
    /// keys/values, op 21's codes) bind directly, and the f32 slots ride the
    /// same 4-byte-word ABI as their byte views. b0..b4 in slot order; an
    /// empty source or destination slice leaves that side of the slot
    /// unbound. `threads` is the total invocation count.
    fn run_shared_op_bytes(
        params: [u32; 8],
        sources: [&[u8]; 5],
        destinations: [&mut [u8]; 5],
        threads: usize,
    ) -> Result<(), String> {
        let mut sources_ffi: [*const c_void; 5] = [std::ptr::null(); 5];
        let mut destinations_ffi: [*mut c_void; 5] = [std::ptr::null_mut(); 5];
        let mut sizes: [usize; 5] = [0; 5];
        for slot in 0..5 {
            if !sources[slot].is_empty() {
                sources_ffi[slot] = sources[slot].as_ptr() as *const c_void;
                sizes[slot] = sources[slot].len();
            }
            if !destinations[slot].is_empty() {
                destinations_ffi[slot] = destinations[slot].as_mut_ptr() as *mut c_void;
                sizes[slot] = destinations[slot].len();
            }
        }
        let status = unsafe {
            mt_shared_op_checked(
                params.as_ptr(),
                sources_ffi.as_ptr(),
                destinations_ffi.as_ptr(),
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

    /// f32 slices through the byte ABI (native endian — the same convention
    /// the f32 slots' direct binds ride on the little-endian devices).
    fn to_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|value| value.to_ne_bytes()).collect()
    }

    fn from_bytes(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
            .collect()
    }

    /// The minimal mmap-store fixture behind the native KV-attention
    /// reference (ops 4/20): one fabricated unit in a temp-dir model
    /// directory — the attention path reads no weights, the store only has
    /// to open. `kv_q8` pins the caches' storage precision (f32 for the op 4
    /// reference, Q8 for the op 20 reference). The `Drop` removes the
    /// directory (the decoder tests' Fixture pattern).
    struct AttentionFixture {
        dir: std::path::PathBuf,
        toolbox: crate::chat::native::ops::OpsToolbox,
    }

    impl AttentionFixture {
        fn new(kv_q8: bool) -> Self {
            use crate::chat::native::decoder::{DecoderConfig, DenseFeatures, MoEExpertLayout};
            use crate::chat::native::store::MmapWeightStore;
            use std::sync::Arc;

            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "cheetah_metal_attention_{}_{}",
                std::process::id(),
                nonce
            ));
            std::fs::create_dir_all(dir.join(".cheetah/weights")).unwrap();
            // The shard: an 8-byte safetensors-style header length (0) then
            // one 64-f32 payload — the store skips the header and indexes
            // the unit's bytes; nothing reads them on the attention path.
            let mut shard = 0u64.to_le_bytes().to_vec();
            for index in 0..64u32 {
                shard.extend_from_slice((index as f32).to_le_bytes().as_slice());
            }
            std::fs::write(dir.join(".cheetah/weights/fixture.safetensors"), &shard).unwrap();
            let manifest = serde_json::json!([{
                "unit_id": "fixture.unit.weight",
                "name": "fixture",
                "dtype": "F32",
                "shape": [64],
                "bytes": 256u64,
                "source_file": "fixture.safetensors",
                "source_offset": 0u64,
                "shard": "fixture.safetensors",
                "layer_id": 0,
            }]);
            std::fs::write(
                dir.join(crate::ant::CHEETAH_UNITS_FILENAME),
                manifest.to_string(),
            )
            .unwrap();
            let store = Arc::new(MmapWeightStore::open(&dir).unwrap());
            let cfg = DecoderConfig {
                hidden_size: 8,
                num_layers: 1,
                q_heads: 2,
                kv_heads: 1,
                head_dim: 4,
                rotary_dim: 4,
                intermediate_size: 12,
                vocab_size: 32,
                rms_eps: 1e-5,
                rope_theta: 10_000.0,
                rope_scaling: RopeScaling::None,
                tie_word_embeddings: true,
                sliding_window: 0,
                sliding_window_pattern: 0,
                layer_types: None,
                num_local_experts: 0,
                num_experts_per_tok: 0,
                moe_layout: MoEExpertLayout::MIXTRAL,
                features: DenseFeatures::default(),
            };
            Self {
                dir,
                toolbox: crate::chat::native::ops::OpsToolbox::with_store_kv_q8(cfg, store, kv_q8),
            }
        }
    }

    impl Drop for AttentionFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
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

    /// op 22: pool.last — the final-row gather out of a 5×8 buffer vs the
    /// native pooling operator. One thread per output element (width).
    #[test]
    fn metal_shared_pool_last_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let id = "pool.last";
        let (rows, width) = (5usize, 8usize);
        let x: Vec<f32> = (0..rows * width).map(|i| (i % 11) as f32 - 5.0).collect();
        let mut native = vec![0f32; width];
        match native_op_for(id).expect(id) {
            NativeOp::PoolLast(f) => f(&x, rows as u32, width as u32, &mut native),
            other => panic!("{id} should be PoolLast, got {other:?}"),
        }
        let mut out = vec![0f32; width];
        run_shared_op(
            [OP_POOL_LAST, rows as u32, width as u32, 0, 0, 0, 0, 0],
            &x, &[], &mut out, None, &[], width,
        )
        .expect("the pool_last dispatch");
        cmp(id, &native, &out, 1e-6);
        unsafe { shutdown_metal_device() };
    }

    /// op 4: GQA attention over the f32 KV cache — sequence 2, offset 0,
    /// cache_len 3 (the third row exists but no query's causal bound reaches
    /// it), query_heads 2, kv_heads 1, head_dim 4, window 0. The buffers
    /// follow the .comp's layout: b0 = query [seq, q_heads, head_dim],
    /// b1 = keys / b4 = values [cache_len, kv_heads, head_dim], b3 = output.
    /// The native reference is the real KV-attention implementation
    /// (OpsToolbox::attention over a fixture store — the online-block kernel
    /// the decode path rides), called once per sequence position.
    #[test]
    fn metal_shared_attention_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (sequence, cache_len, query_heads, kv_heads, head_dim) = (2usize, 3usize, 2usize, 1usize, 4usize);
        let keys_rows: [[f32; 4]; 3] = [
            [0.5, -1.2, 0.3, 0.8],
            [1.1, 0.2, -0.7, 0.4],
            [-0.3, 0.9, 0.6, -1.0],
        ];
        let values_rows: [[f32; 4]; 3] = [
            [2.0, -0.5, 1.0, 0.25],
            [-1.5, 0.75, 0.125, -0.875],
            [0.6, 1.4, -2.2, 0.9],
        ];
        // One row per position: [q_heads * head_dim], heads packed consecutively.
        let q_rows: [[f32; 8]; 2] = [
            [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
            [-0.15, 0.25, -0.35, 0.45, -0.55, 0.65, -0.75, 0.85],
        ];
        let mut fixture = AttentionFixture::new(false);
        for row in 0..cache_len {
            fixture.toolbox.cache_append(0, &keys_rows[row], &values_rows[row]);
        }
        let mut native = vec![0f32; sequence * query_heads * head_dim];
        for position in 0..sequence {
            let span = position * query_heads * head_dim;
            fixture.toolbox.attention(
                0,
                position,
                &q_rows[position],
                &mut native[span..span + query_heads * head_dim],
            );
        }
        let q = q_rows.concat();
        let keys = keys_rows.concat();
        let values = values_rows.concat();
        let query_count = sequence * query_heads;
        let mut out_bytes = vec![0u8; query_count * head_dim * 4];
        run_shared_op_bytes(
            [
                4, // the shared-op attention code (the KV-cache GQA op)
                sequence as u32,
                0, // offset
                cache_len as u32,
                query_heads as u32,
                kv_heads as u32,
                head_dim as u32,
                0, // window: the whole cache
            ],
            [&to_bytes(&q), &to_bytes(&keys), &[], &[], &to_bytes(&values)],
            [&mut [], &mut [], &mut [], &mut out_bytes, &mut []],
            query_count,
        )
        .expect("the attention dispatch");
        let metal = from_bytes(&out_bytes);
        cmp("op4.attention", &native, &metal, 1e-5);
        unsafe { shutdown_metal_device() };
    }

    /// op 20: the Q8 counterpart — the same shape, with the K/V rows
    /// symmetric-int8 packed per the .comp's byte layout: codes
    /// `[position * kv_heads * head_dim + head * head_dim + dim]` as bytes,
    /// one interleaved scale buffer
    /// `scale[position * 2 * kv_heads + direction * kv_heads + head]`.
    /// The test packs the codes/scales with the documented quantize scheme
    /// (scale = max|value|/127, zero rows use 1.0 — the same formula the
    /// native cache quantizer runs, so the toolbox's internal codes are
    /// bit-identical to the test's) and asserts against the native Q8
    /// attention. Tolerance 1e-4: both sides dequant the same codes, the
    /// gap is accumulation order + the GPU exp — far inside the q8-vs-f32
    /// envelope the native KV tests pin (3e-2), tight enough to catch a
    /// scale misbind.
    #[test]
    fn metal_shared_attention_q8_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (sequence, cache_len, query_heads, kv_heads, head_dim) = (2usize, 3usize, 2usize, 1usize, 4usize);
        let keys_rows: [[f32; 4]; 3] = [
            [0.5, -1.2, 0.3, 0.8],
            [1.1, 0.2, -0.7, 0.4],
            [-0.3, 0.9, 0.6, -1.0],
        ];
        let values_rows: [[f32; 4]; 3] = [
            [2.0, -0.5, 1.0, 0.25],
            [-1.5, 0.75, 0.125, -0.875],
            [0.6, 1.4, -2.2, 0.9],
        ];
        let q_rows: [[f32; 8]; 2] = [
            [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
            [-0.15, 0.25, -0.35, 0.45, -0.55, 0.65, -0.75, 0.85],
        ];
        // The .comp's quantize scheme (transcribed — the native fn is
        // private to the toolbox; the formula is the same).
        let quantize = |values: &[f32]| -> (Vec<u8>, f32) {
            let max_abs = values.iter().fold(0f32, |acc, value| acc.max(value.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let codes = values
                .iter()
                .map(|value| ((value / scale).round().clamp(-127.0, 127.0) as i8) as u8)
                .collect();
            (codes, scale)
        };
        let mut key_codes = Vec::new();
        let mut value_codes = Vec::new();
        let mut scales = vec![0f32; cache_len * 2 * kv_heads];
        for row in 0..cache_len {
            let (codes, scale) = quantize(&keys_rows[row]);
            key_codes.extend(codes);
            scales[row * 2 * kv_heads] = scale;
            let (codes, scale) = quantize(&values_rows[row]);
            value_codes.extend(codes);
            scales[row * 2 * kv_heads + kv_heads] = scale;
        }
        let mut fixture = AttentionFixture::new(true);
        for row in 0..cache_len {
            fixture.toolbox.cache_append(0, &keys_rows[row], &values_rows[row]);
        }
        let mut native = vec![0f32; sequence * query_heads * head_dim];
        for position in 0..sequence {
            let span = position * query_heads * head_dim;
            fixture.toolbox.attention(
                0,
                position,
                &q_rows[position],
                &mut native[span..span + query_heads * head_dim],
            );
        }
        let q = q_rows.concat();
        let query_count = sequence * query_heads;
        let mut out_bytes = vec![0u8; query_count * head_dim * 4];
        run_shared_op_bytes(
            [
                20, // the shared-op Q8 attention code
                sequence as u32,
                0, // offset
                cache_len as u32,
                query_heads as u32,
                kv_heads as u32,
                head_dim as u32,
                0, // window: the whole cache
            ],
            [
                &to_bytes(&q),
                &key_codes,
                &to_bytes(&scales),
                &[],
                &value_codes,
            ],
            [&mut [], &mut [], &mut [], &mut out_bytes, &mut []],
            query_count,
        )
        .expect("the attention_q8 dispatch");
        let metal = from_bytes(&out_bytes);
        cmp("op20.attention_q8", &native, &metal, 1e-4);
        unsafe { shutdown_metal_device() };
    }

    /// op 21: quantize-append — the appended int8 codes and interleaved
    /// scales must match the .comp's packing bit-for-bit. The expected
    /// values are transcribed from run_quantize_append (the .comp IS the
    /// spec — the native KV quantizer it mirrors is private to the
    /// toolbox): per (row, head), scale = max|value|/127 (zero rows use
    /// 1.0), code = round(clamp(value/scale, ±127)) packed little-endian,
    /// four codes per uint word (head_dim must be a multiple of 4). The two
    /// direction dispatches mirror the batch path: each writes DISJOINT
    /// words of ONE interleaved scale block
    /// (`scale[row * 2 * kv_heads + direction * kv_heads + head]`).
    #[test]
    fn metal_shared_quantize_append_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let (rows, kv_heads, head_dim) = (2usize, 1usize, 4usize);
        // Row 1 of the keys is all-zero — the scale-1.0 / all-zero-codes
        // branch.
        let direction_rows: [[f32; 8]; 2] = [
            [0.3, -1.7, 2.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.5, -0.5, 2.2, -0.1, -3.4, 0.7, 0.0, 1.1],
        ];
        let quantize = |values: &[f32]| -> (f32, [u8; 4]) {
            let max_abs = values.iter().fold(0f32, |acc, value| acc.max(value.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut bytes = [0u8; 4];
            for (lane, value) in values.iter().enumerate() {
                bytes[lane] = ((value / scale).round().clamp(-127.0, 127.0) as i8) as u8;
            }
            (scale, bytes)
        };
        // One dispatch per direction; the scale span is the WHOLE interleaved
        // block (each dispatch writes only its direction's words — the .mm's
        // zero-init covers the rest for the read-back).
        let mut codes: [Vec<u8>; 2] = [vec![0u8; rows * kv_heads * head_dim]; 2];
        let mut scales = vec![0f32; rows * 2 * kv_heads];
        for (direction, rows_f32) in direction_rows.iter().enumerate() {
            let input_bytes = to_bytes(rows_f32);
            let mut scales_out = vec![0u8; rows * 2 * kv_heads * 4];
            run_shared_op_bytes(
                [
                    21, // the shared-op quantize-append code
                    rows as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    direction as u32, // 0 = keys, 1 = values
                    0,
                    0,
                    0,
                ],
                [&input_bytes, &[], &[], &[], &[]],
                [&mut [], &mut [], &mut codes[direction], &mut scales_out, &mut []],
                rows * kv_heads,
            )
            .expect("the quantize_append dispatch");
            for row in 0..rows {
                let index = row * 2 * kv_heads + direction * kv_heads;
                scales[index] = f32::from_ne_bytes(
                    scales_out[index * 4..index * 4 + 4].try_into().unwrap(),
                );
            }
        }
        // Codes and scales: bit-exact against the transcribed packing (the
        // same IEEE divide / round / clamp on both sides).
        for row in 0..rows {
            for (direction, rows_f32) in direction_rows.iter().enumerate() {
                let (scale, bytes) = quantize(&rows_f32[row * head_dim..(row + 1) * head_dim]);
                assert_eq!(
                    &codes[direction][row * head_dim..(row + 1) * head_dim],
                    &bytes[..],
                    "codes row {row} direction {direction}"
                );
                let index = row * 2 * kv_heads + direction * kv_heads;
                assert_eq!(
                    scales[index].to_bits(),
                    scale.to_bits(),
                    "scale row {row} direction {direction}: {} vs {scale}",
                    scales[index]
                );
            }
        }
        // The merged layout [k0, v0, k1, v1] — the block the op 20 read
        // path consumes (keys at +0, values at +kv_heads per position).
        for row in 0..rows {
            let (key_scale, _) = quantize(&direction_rows[0][row * head_dim..(row + 1) * head_dim]);
            let (value_scale, _) =
                quantize(&direction_rows[1][row * head_dim..(row + 1) * head_dim]);
            assert_eq!(scales[row * 2].to_bits(), key_scale.to_bits());
            assert_eq!(scales[row * 2 + 1].to_bits(), value_scale.to_bits());
        }
        unsafe { shutdown_metal_device() };
    }

    /// act.mish — the custom-shader Metal lane: the mish.metal mirror loads
    /// through mt_custom_op_checked (the same 5-buffer/8-push-word ABI as
    /// the shared ops) and must match the native act.mish reference at
    /// 1e-5. The MSL source resolves like the runtime dispatch does — the
    /// CHEETAH_MISH_OPS_MSL override first (the MetalCustomShader.env
    /// escape hatch), then build.rs's published path — and the test skips
    /// when neither is available (a failed custom-shader publication is a
    /// build warning, not an error; the vulkan lane's same skip rule).
    #[test]
    fn metal_custom_mish_matches_cpu() {
        let _guard = METAL_LOCK.lock().expect("the metal parity lock");
        if !load_session() {
            return;
        }
        let source_path = std::env::var_os("CHEETAH_MISH_OPS_MSL")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                crate::chat::ops::custom_op_shader_metal_default("mish")
                    .map(std::path::PathBuf::from)
            });
        let Some(source_path) = source_path else {
            eprintln!(
                "SKIP act.mish metal: custom shader not published and no CHEETAH_MISH_OPS_MSL"
            );
            unsafe { shutdown_metal_device() };
            return;
        };
        // NUL-terminated: the .mm hands the source to NSString's
        // stringWithUTF8String (a C string).
        let source = format!(
            "{}\0",
            std::fs::read_to_string(&source_path).unwrap_or_else(|error| panic!(
                "the mish MSL source {}: {error}",
                source_path.display()
            ))
        );
        let id = "act.mish";
        let x = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let mut native = x.to_vec();
        match native_op_for(id).expect(id) {
            NativeOp::Unary(f) => f(&mut native, 0.0),
            other => panic!("{id} should be Unary, got {other:?}"),
        }
        let count = x.len();
        let input_bytes = to_bytes(&x);
        let mut out_bytes = vec![0u8; count * 4];
        let mut sources: [*const c_void; 5] = [std::ptr::null(); 5];
        let mut destinations: [*mut c_void; 5] = [std::ptr::null_mut(); 5];
        let mut sizes: [usize; 5] = [0; 5];
        sources[0] = input_bytes.as_ptr() as *const c_void;
        sizes[0] = input_bytes.len();
        destinations[2] = out_bytes.as_mut_ptr() as *mut c_void;
        sizes[2] = out_bytes.len();
        let params = [CUSTOM_OP_BASE, count as u32, 0, 0, 0, 0, 0, 0];
        let kernel_name = format!("mish\0");
        let status = unsafe {
            mt_custom_op_checked(
                source.as_ptr() as *const std::os::raw::c_char,
                kernel_name.as_ptr() as *const std::os::raw::c_char,
                params.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                sizes.as_ptr(),
                count,
            )
        };
        assert_eq!(status, 0, "the mish custom-op dispatch");
        let metal = from_bytes(&out_bytes);
        cmp(id, &native, &metal, 1e-5);
        unsafe { shutdown_metal_device() };
    }
}
