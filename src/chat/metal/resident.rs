
    use super::ffi::*;
    use super::{GEMV_SOURCE, MATMUL_SOURCE, QUANTIZED_SOURCE, SHARED_OPS_SOURCE};
    use std::os::raw::c_void;

    /// The substrate session the executor owns at load: the device init
    /// (idempotent) plus the four MSL library loads — the same list every
    /// parity test carries (the redundant loads are the established
    /// structure). The dispatcher only asserts readiness; the session setup
    /// lives here so a load either comes up complete or errors.
    pub(crate) fn load_session() -> Result<(), String> {
        if unsafe { init_metal_device() } != 0 {
            return Err("no usable Metal device (the substrate refused the device init)".into());
        }
        for source in [
            MATMUL_SOURCE,
            GEMV_SOURCE,
            QUANTIZED_SOURCE,
            SHARED_OPS_SOURCE,
        ] {
            if unsafe { mt_load_library(source.as_ptr() as *const _, source.len()) } != 0 {
                return Err("the MSL library load failed".into());
            }
        }
        Ok(())
    }

    /// Allocates one shared-mode MTLBuffer of `bytes` (the retained vram
    /// handle); a null return is a clean error (the device or pool is down).
    pub(crate) fn alloc_vram(bytes: usize) -> Result<*mut c_void, String> {
        let pointer = unsafe { mt_alloc_vram(bytes) };
        if pointer.is_null() {
            return Err(format!("the Metal vram allocation of {bytes} bytes failed"));
        }
        Ok(pointer)
    }

    /// Writes the weight bytes THROUGH the handle (the .mm bridges to the
    /// MTLBuffer's contents — the object pointer itself is the ObjC header,
    /// never a destination). The upload's only legal write path.
    pub(crate) fn write_vram(pointer: *mut c_void, bytes: &[u8]) -> Result<(), String> {
        unsafe { mt_vram_write(pointer, bytes.as_ptr() as *const c_void, bytes.len()) }
        Ok(())
    }

    /// Releases one retained vram handle (the weight table's Drop).
    pub(crate) fn free_vram(pointer: *mut c_void) {
        unsafe { mt_free_vram(pointer) };
    }

    /// Tears the session down (the tests' symmetric end — the device,
    /// queue, pool and library set are process globals; the next session
    /// re-inits idempotently). Live vram handles keep their ARC lifetime —
    /// the callers drop their weight tables first.
    #[allow(dead_code)] // the readers are the Metal parity tests only (the
    // engine leaves the device up for the process lifetime)
    pub(crate) fn shutdown_session() {
        unsafe { shutdown_metal_device() };
    }

    /// The resident GEMV (m == 1, the decode path): `weight` binds in place
    /// (no per-call host copy), `a`/`c` ride the transient buffers.
    /// `row_bytes` is the quantized payload's padded per-row stride (0 for
    /// the plain precisions); `kernel_name` routes the precision variant
    /// (`gemv_f32_msl` / `gemv_bf16_msl` / `gemv_q8_msl` / `gemv_q4_msl` /
    /// `gemv_q6_msl`).
    pub(crate) fn gemv_resident(
        weight: *mut c_void,
        a: &[f32],
        c: &mut [f32],
        k: usize,
        n: usize,
        row_bytes: u32,
        kernel_name: &str,
    ) -> Result<(), String> {
        let kernel = std::ffi::CString::new(kernel_name)
            .map_err(|_| "the gemv kernel name carries an interior NUL".to_string())?;
        let status = unsafe {
            mt_gemv_resident_checked(
                weight,
                a.as_ptr(),
                c.as_mut_ptr(),
                k as i32,
                n as i32,
                row_bytes,
                kernel.as_ptr(),
            )
        };
        if status != 0 {
            return Err(format!(
                "the resident {kernel_name} gemv dispatch failed (status {status})"
            ));
        }
        Ok(())
    }
