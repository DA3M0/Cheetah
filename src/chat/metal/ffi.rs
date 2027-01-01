
    use std::os::raw::{c_int, c_void};

    unsafe extern "C" {
        pub fn init_metal_device() -> c_int;
        pub fn shutdown_metal_device();
        pub fn mt_ready() -> c_int;
        /// os_proc_available_memory: the bytes this process may allocate
        /// before the system pressure — the Ant-UMA budget hook's macOS
        /// source (the pressure-response legs consult it).
        pub fn mt_os_available_memory() -> u64;
        pub fn mt_load_library(source: *const std::os::raw::c_char,
                               length: usize) -> c_int;
        /// The resident-weight allocations (the Ant residency's Metal lane):
        /// a retained shared-mode MTLBuffer the dispatches bind in place —
        /// no per-call host copy. A null return is the failure (the device
        /// or pool is down); the caller owns the handle and releases it
        /// through mt_free_vram.
        pub fn mt_alloc_vram(size: usize) -> *mut c_void;
        pub fn mt_vram_write(pointer: *mut c_void, bytes: *const c_void, length: usize);
        pub fn mt_free_vram(pointer: *mut c_void);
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
                                    source_length: usize,
                                    kernel_name: *const std::os::raw::c_char,
                                    params: *const u32,
                                    sources: *const *const c_void,
                                    destinations: *const *mut c_void,
                                    byte_sizes: *const usize,
                                    threads: usize) -> c_int;
        /// The resident-weight dispatch (the Ant residency's Metal lane): the
        /// weight is an mt_alloc_vram buffer bound in place — no per-call
        /// host copy; only the activations and the output ride the transient
        /// buffers. The caller owns the handle (mt_free_vram on eviction).
        pub fn mt_gemv_resident_checked(weight: *const c_void, a: *const f32,
                                        c: *mut f32, k: c_int, n: c_int,
                                        row_bytes: u32,
                                        kernel_name: *const std::os::raw::c_char) -> c_int;
        pub fn mt_matmul_resident_checked(weight: *const c_void, a: *const f32,
                                          c: *mut f32, m: c_int, k: c_int, n: c_int,
                                          word4: u32,
                                          kernel_name: *const std::os::raw::c_char) -> c_int;
    }
