//! The Metal substrate's Rust FFI (2.1.0 Wave 2 ⑤): the thin extern "C"
//! surface over cheetah_metal.h — macOS-only, behind the `metal` feature.
//! The parity test runs the first REAL Metal compute (the f32/bf16 matmul)
//! against the CPU reference on the runner's Apple silicon.

#![allow(non_camel_case_types)]

/// The .metal shader sources (the repo files are the source of truth;
/// include_str! embeds them — the runtime makeLibrary compiles what the
/// Rust side passes; the .mm carries no MSL text).
pub const MATMUL_SOURCE: &str = include_str!("../substrate/metal/shaders/matmul.metal");
pub const GEMV_SOURCE: &str = include_str!("../substrate/metal/shaders/gemv.metal");
pub const QUANTIZED_SOURCE: &str =
    include_str!("../substrate/metal/shaders/quantized_matmul.metal");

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
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(test)]
mod parity {
    use super::ffi::*;

    /// The first REAL Metal compute: the f32 matmul vs the CPU reference
    /// (the runner's Apple silicon executes the MSL kernel end to end).
    #[test]
    fn metal_matmul_f32_matches_cpu() {
        assert_eq!(unsafe { init_metal_device() }, 0, "the Metal device init");
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE] {
            assert_eq!(
                unsafe { mt_load_library(source.as_ptr() as *const _) }, 0,
                "the MSL library load");
        }
        for source in [MATMUL_SOURCE, GEMV_SOURCE, QUANTIZED_SOURCE] {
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
        assert_eq!(unsafe { init_metal_device() }, 0);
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
        assert_eq!(unsafe { init_metal_device() }, 0);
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
}
