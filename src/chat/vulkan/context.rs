//! Family-free forward machinery for the Vulkan model executors: the
//! routing-aware expert-residency state machine, the GPU-slot paging
//! primitives, and the per-layer KV cache container.
//!
//! This is the Vulkan analogue of the native backend's `OpsToolbox`: the
//! substrate-facing machinery every executor composes, carrying no family
//! semantics. The decode graphs (the per-family layer stacking) live in the
//! registration files; this module is what they drive.

use std::collections::HashMap;

use super::weights::{Linear, upload_slot};

/// The gate·up activation a feed-forward applies, as resolved from the
/// model config's `hidden_act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    Silu,
    Gelu,
    NewGelu,
}

/// Applies the configured activation (silu / gelu / tanh-gelu) to the
/// gate·up pair as one shader call.
pub(crate) fn apply_activation(
    activation: Activation,
    gate: &[f32],
    up: &[f32],
) -> Result<Vec<f32>, String> {
    match activation {
        Activation::Silu => cheetah::native::vulkan::silu_mul(gate, up),
        Activation::Gelu => cheetah::native::vulkan::gelu_mul(gate, up, false),
        Activation::NewGelu => cheetah::native::vulkan::gelu_mul(gate, up, true),
    }
}

/// Sequence-level input validation shared by every transformer executor:
/// non-empty ids, vocabulary bounds, position limits, and cache/offset
/// consistency (`cached_elements` is the per-layer KV element count). The
/// error strings are part of the surface — keep them identical when touching.
pub(crate) fn validate_sequence(
    tokens: &[u32],
    offset: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    kv_heads: usize,
    head_dim: usize,
    cached_elements: usize,
) -> Result<usize, String> {
    let sequence = tokens.len();
    if sequence == 0 {
        return Err("Vulkan transformer requires a non-empty token sequence.".into());
    }
    let last_position = offset
        .checked_add(sequence)
        .ok_or_else(|| "Vulkan transformer sequence position overflow.".to_string())?;
    if last_position > max_position_embeddings {
        return Err("Vulkan transformer input exceeds max_position_embeddings.".into());
    }
    let expected_cache = offset
        .checked_mul(kv_heads)
        .and_then(|count| count.checked_mul(head_dim))
        .ok_or_else(|| "Vulkan transformer cache size overflow.".to_string())?;
    if cached_elements != expected_cache {
        return Err("Vulkan transformer KV cache position does not match the input offset.".into());
    }
    for token_id in tokens {
        let token = *token_id as usize;
        if token >= vocab_size {
            return Err(format!("Token ID {token} exceeds the model vocabulary."));
        }
    }
    Ok(sequence)
}

/// Ant bucketing for one weight tensor: page it between the GPU bucket
/// (persistent upload) and the host-streaming bucket. The host copy in
/// `WeightData` is always authoritative, so eviction only releases the
/// device allocation and a page-in re-uploads from it.
pub(crate) fn page_linear(linear: &mut Linear, resident: bool) {
    match (resident, &mut linear.slot) {
        (true, slot @ None) => {
            let row_bytes = (linear.input_size + 3) / 4 * 4;
            *slot = upload_slot(&linear.name, &linear.weight, row_bytes);
        }
        (false, slot @ Some(_)) => {
            if let Some(slot) = slot.take() {
                cheetah::native::vulkan::weight_release(slot.handle);
            }
        }
        _ => {}
    }
}

/// One sparse feed-forward expert: the three projections that page together
/// between the resident GPU bucket and the host-streaming bucket.
#[derive(Clone)]
pub(crate) struct Expert {
    pub(crate) gate: Linear,
    pub(crate) up: Linear,
    pub(crate) down: Linear,
}

impl Expert {
    /// Page all three projections of this expert together.
    pub(crate) fn page(&mut self, resident: bool) {
        page_linear(&mut self.gate, resident);
        page_linear(&mut self.up, resident);
        page_linear(&mut self.down, resident);
    }
}

/// Routing-aware per-expert residency and the substrate paging primitives.
/// The map is keyed `(layer_index, expert_index)` so it holds across
/// positions and generation steps; transitions act on real device
/// allocations (upload into the resident bucket / release it), never on the
/// authoritative host copies.
#[derive(Clone, Default)]
pub(crate) struct VulkanForwardContext {
    /// RC2-B: per-expert residency, kept in sync with the MoE router's
    /// expert selections while a generation walks the layers.
    expert_residency: HashMap<(usize, usize), bool>,
}

impl VulkanForwardContext {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// RC2-B: routing-aware per-expert residency for one layer's experts.
    /// Experts the current router selection no longer picks are evicted
    /// (release the resident GPU bucket); freshly picked experts are paged
    /// in (upload into the resident bucket). `resident` reports, per expert
    /// index, whether the router selection needs it resident.
    pub(crate) fn sync_expert_residency(
        &mut self,
        layer_index: usize,
        experts: &mut [Expert],
        resident: &[bool],
    ) {
        for (expert_index, expert) in experts.iter_mut().enumerate() {
            let resident = resident.get(expert_index).copied().unwrap_or(false);
            let key = (layer_index, expert_index);
            let was_resident = self.expert_residency.get(&key).copied().unwrap_or(false);
            if was_resident != resident {
                expert.page(resident);
                self.expert_residency.insert(key, resident);
            }
        }
    }
}

/// One layer's KV cache: the appended keys/values rows the attention shader
/// reads. Two storage modes (1.4):
///
/// - `Host` — the legacy host `Vec<f32>` mirror the eager attention path
///   uploads per step; also the fallback when device residency is disabled
///   (`CHEETAH_VK_DEVICE_KV=0`) or the pool cannot serve the first block.
/// - `Device` — persistent pool buffers per direction, grown in position
///   blocks; the host never mirrors them. This is the authoritative store:
///   both the batched path (`GpuKvCache::batch_append`) and the eager path
///   (`GpuKvCache::attention_eager` through `attention_device`) read/write
///   it in place, so a layer's cache never round-trips through host memory.
///
/// Device rows additionally pick a format (W1): symmetric int8 codes plus
/// per-(position, kv_head) scales by default — halving the attention read
/// traffic and the device residency — or f32 values under the
/// `CHEETAH_VK_DEVICE_KV_F32=1` parity opt-out. The format is transparent to
/// callers: appends quantize, readbacks dequantize, and attention dispatches
/// to the Q8 shader.
pub(crate) struct GpuKvCache {
    kv_dim: usize,
    /// Per-head geometry, remembered from promotion for the Q8 device paths
    /// (quantize-append dispatch parameters, scale addressing, dequantized
    /// readback); the host paths receive geometry per call and leave these 0.
    kv_heads: usize,
    head_dim: usize,
    len_positions: usize,
    storage: KvStorage,
}

/// A pool pointer wrapped so executor structs keep `Send` (the substrate
/// dispatch lock serializes every use; executors never migrate threads).
#[derive(Clone, Copy)]
struct DevicePointer(*mut std::os::raw::c_void);

// SAFETY: the Vulkan substrate lock serializes every dispatch that touches
// these buffers, and an executor never migrates between threads while a
// forward runs — the pointer is effectively thread-confined.
unsafe impl Send for DevicePointer {}

enum KvStorage {
    Host {
        keys: Vec<f32>,
        values: Vec<f32>,
    },
    Device {
        keys: DevicePointer,
        values: DevicePointer,
        /// Q8 only: interleaved per-(position, kv_head, direction) f32 scales
        /// — `position * 2 * kv_heads + head` for keys, `+ kv_heads` for
        /// values. Null in the f32 residency mode.
        scales: DevicePointer,
        capacity_positions: usize,
        /// Whether the rows store symmetric int8 codes (the default) or f32
        /// values (the parity opt-out).
        q8: bool,
    },
}

/// Positions per growth block of a device-resident KV buffer. Growing is
/// O(log context) allocations + one mapped-memory copy per doubling.
const KV_GROWTH_BLOCK: usize = 1024;

impl Default for GpuKvCache {
    fn default() -> Self {
        Self::host()
    }
}

impl Clone for GpuKvCache {
    /// A clone starts empty: the device buffers are owned handles, and
    /// executors are never cloned mid-generation in practice.
    fn clone(&self) -> Self {
        Self::host_with_dim(self.kv_dim)
    }
}

impl GpuKvCache {
    /// Legacy host-side container (pre-residency behavior).
    pub(crate) fn host() -> Self {
        Self::host_with_dim(0)
    }

    fn host_with_dim(kv_dim: usize) -> Self {
        Self {
            kv_dim,
            kv_heads: 0,
            head_dim: 0,
            len_positions: 0,
            storage: KvStorage::Host {
                keys: Vec::new(),
                values: Vec::new(),
            },
        }
    }

    /// Whether device residency is enabled (`CHEETAH_VK_DEVICE_KV=0` opts out
    /// and keeps the legacy host-mirror path).
    pub(crate) fn device_enabled() -> bool {
        !std::env::var("CHEETAH_VK_DEVICE_KV").is_ok_and(|value| value == "0")
    }

    /// Whether promoted device rows store symmetric int8 codes (the default)
    /// or f32 values. `CHEETAH_VK_DEVICE_KV_F32=1` opts out for bit-parity
    /// with the host-mirror path; the format also falls back to f32 when
    /// `head_dim` is not a multiple of four (the quantize-append shader
    /// writes whole words per code run).
    fn device_q8(head_dim: usize) -> bool {
        !std::env::var("CHEETAH_VK_DEVICE_KV_F32").is_ok_and(|value| value == "1")
            && head_dim % 4 == 0
    }

    /// Attempts to promote this layer's cache to device storage. The caller
    /// knows the model geometry (`kv_heads × head_dim` per position);
    /// promotion allocates the first growth block from the Vulkan pool and
    /// returns whether it succeeded. On failure the host path stays active.
    /// Q8 promotion allocates one code buffer per direction plus the shared
    /// interleaved scale buffer.
    pub(crate) fn enable_device_storage(&mut self, kv_heads: usize, head_dim: usize) -> bool {
        let kv_dim = kv_heads * head_dim;
        self.kv_dim = kv_dim;
        if !Self::device_enabled() || kv_heads == 0 || head_dim == 0 {
            return false;
        }
        let q8 = Self::device_q8(head_dim);
        let row_bytes = if q8 { kv_dim } else { kv_dim * 4 };
        let keys = match cheetah::native::vulkan::pool_alloc(KV_GROWTH_BLOCK * row_bytes) {
            Ok(pointer) => DevicePointer(pointer),
            Err(_) => return false,
        };
        let values = match cheetah::native::vulkan::pool_alloc(KV_GROWTH_BLOCK * row_bytes) {
            Ok(pointer) => DevicePointer(pointer),
            Err(_) => {
                cheetah::native::vulkan::pool_free(keys.0);
                return false;
            }
        };
        let scales = if q8 {
            match cheetah::native::vulkan::pool_alloc(KV_GROWTH_BLOCK * kv_heads * 8) {
                Ok(pointer) => DevicePointer(pointer),
                Err(_) => {
                    cheetah::native::vulkan::pool_free(keys.0);
                    cheetah::native::vulkan::pool_free(values.0);
                    return false;
                }
            }
        } else {
            DevicePointer(std::ptr::null_mut())
        };
        // Zero the first block: attention workgroups may run threads past the
        // live rows (idle lanes), and uninitialized pool memory would make
        // results depend on where the allocator placed the buffer.
        unsafe {
            std::ptr::write_bytes(keys.0.cast::<u8>(), 0, KV_GROWTH_BLOCK * row_bytes);
            std::ptr::write_bytes(values.0.cast::<u8>(), 0, KV_GROWTH_BLOCK * row_bytes);
            if q8 {
                std::ptr::write_bytes(scales.0.cast::<u8>(), 0, KV_GROWTH_BLOCK * kv_heads * 8);
            }
        }
        self.kv_heads = kv_heads;
        self.head_dim = head_dim;
        self.len_positions = 0;
        self.storage = KvStorage::Device {
            keys,
            values,
            scales,
            capacity_positions: KV_GROWTH_BLOCK,
            q8,
        };
        true
    }

    /// Cached positions so far (the snapshot's positions source). Test-only
    /// for now: the executor-level `kv_snapshot` wiring on Vulkan is pending
    /// (the trait default returns None), so nothing in the non-test build
    /// reads this yet.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len_positions
    }

    /// Cached elements (positions × kv_dim) — the `cached_elements` the
    /// sequence validation compares against.
    pub(crate) fn elements(&self) -> usize {
        self.len_positions * self.kv_dim.max(self.host_kv_dim())
    }

    fn host_kv_dim(&self) -> usize {
        match &self.storage {
            KvStorage::Host { keys, .. } => {
                if keys.is_empty() || self.len_positions == 0 {
                    0
                } else {
                    keys.len() / self.len_positions
                }
            }
            KvStorage::Device { .. } => 0,
        }
    }

    /// Whether the rows live in device memory.
    pub(crate) fn is_device(&self) -> bool {
        matches!(self.storage, KvStorage::Device { .. })
    }

    /// The device pointers of the two buffers (device storage only).
    pub(crate) fn device_pointers(
        &self,
    ) -> Option<(*mut std::os::raw::c_void, *mut std::os::raw::c_void)> {
        match &self.storage {
            KvStorage::Device { keys, values, .. } => Some((keys.0, values.0)),
            KvStorage::Host { .. } => None,
        }
    }

    /// Host key/value rows (host storage only; empty for device storage).
    /// Unused until the Vulkan executors adopt prefix caching.
    #[allow(dead_code)]
    pub(crate) fn host_rows(&self) -> (&[f32], &[f32]) {
        match &self.storage {
            KvStorage::Host { keys, values } => (keys, values),
            KvStorage::Device { .. } => (&[], &[]),
        }
    }

    /// Grows the device buffers so they hold at least `positions` rows.
    fn grow_device(&mut self, positions: usize) -> Result<(), String> {
        let KvStorage::Device {
            keys,
            values,
            scales,
            capacity_positions,
            q8,
        } = &mut self.storage
        else {
            return Ok(());
        };
        if positions <= *capacity_positions {
            return Ok(());
        }
        let mut new_capacity = *capacity_positions;
        while new_capacity < positions {
            new_capacity = if new_capacity >= KV_GROWTH_BLOCK {
                new_capacity * 2
            } else {
                KV_GROWTH_BLOCK
            };
        }
        let code_row_bytes = if *q8 { self.kv_dim } else { self.kv_dim * 4 };
        let scale_row_bytes = if *q8 { self.kv_heads * 8 } else { 0 };
        let new_keys = cheetah::native::vulkan::pool_alloc(new_capacity * code_row_bytes)?;
        let new_values = match cheetah::native::vulkan::pool_alloc(new_capacity * code_row_bytes) {
            Ok(pointer) => pointer,
            Err(error) => {
                cheetah::native::vulkan::pool_free(new_keys);
                return Err(error);
            }
        };
        let new_scales = if *q8 {
            match cheetah::native::vulkan::pool_alloc(new_capacity * scale_row_bytes) {
                Ok(pointer) => pointer,
                Err(error) => {
                    cheetah::native::vulkan::pool_free(new_keys);
                    cheetah::native::vulkan::pool_free(new_values);
                    return Err(error);
                }
            }
        } else {
            std::ptr::null_mut()
        };
        // Zero the grown buffers first (see the first-block note in
        // enable_device_storage: idle attention lanes read past the live
        // rows), then copy the live rows through the mapped pool memory;
        // the buffers are host-visible and no GPU work is in flight (growth
        // runs at forward boundaries, never inside a batch).
        unsafe {
            std::ptr::write_bytes(new_keys.cast::<u8>(), 0, new_capacity * code_row_bytes);
            std::ptr::write_bytes(new_values.cast::<u8>(), 0, new_capacity * code_row_bytes);
            if *q8 {
                std::ptr::write_bytes(new_scales.cast::<u8>(), 0, new_capacity * scale_row_bytes);
            }
        }
        let live_code_bytes = self.len_positions * code_row_bytes;
        let live_scale_bytes = self.len_positions * scale_row_bytes;
        if live_code_bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    keys.0.cast::<u8>(),
                    new_keys.cast::<u8>(),
                    live_code_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    values.0.cast::<u8>(),
                    new_values.cast::<u8>(),
                    live_code_bytes,
                );
            }
        }
        if *q8 && live_scale_bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    scales.0.cast::<u8>(),
                    new_scales.cast::<u8>(),
                    live_scale_bytes,
                );
            }
        }
        cheetah::native::vulkan::pool_free(keys.0);
        cheetah::native::vulkan::pool_free(values.0);
        if *q8 {
            cheetah::native::vulkan::pool_free(scales.0);
        }
        keys.0 = new_keys;
        values.0 = new_values;
        scales.0 = new_scales;
        *capacity_positions = new_capacity;
        Ok(())
    }

    /// Appends one step's key/value rows from host (the eager path and the
    /// fallback). On device storage this is a mapped-memory copy into the
    /// persistent buffer at the current position offset — no GPU dispatch
    /// and no full-cache upload.
    pub(crate) fn append_rows(&mut self, keys: &[f32], values: &[f32]) {
        if self.is_device() {
            match self.append_device_from_host(keys, values) {
                Ok(()) => return,
                Err(error) => {
                    eprintln!(
                        "{}",
                        crate::color::stderr(
                            &format!(
                                "cheetah: device KV append failed ({error}); falling back to host rows."
                            ),
                            crate::color::Color::Yellow
                        )
                    );
                    // Drop the unusable device rows and continue on the host
                    // path so the layer stays usable.
                    self.discard_device_storage();
                }
            }
        }
        if let KvStorage::Host {
            keys: host_keys,
            values: host_values,
        } = &mut self.storage
        {
            host_keys.extend_from_slice(keys);
            host_values.extend_from_slice(values);
            let rows = keys.len() / self.kv_dim.max(1);
            self.len_positions += rows.max(1);
        }
    }

    fn discard_device_storage(&mut self) {
        if let KvStorage::Device {
            keys,
            values,
            scales,
            ..
        } = &self.storage
        {
            cheetah::native::vulkan::pool_free(keys.0);
            cheetah::native::vulkan::pool_free(values.0);
            if !scales.0.is_null() {
                cheetah::native::vulkan::pool_free(scales.0);
            }
        }
        self.storage = KvStorage::Host {
            keys: Vec::new(),
            values: Vec::new(),
        };
        self.len_positions = 0;
    }

    /// The Q8 device pointers: key codes, value codes, and the interleaved
    /// scale buffer (Q8 device storage only).
    fn device_q8_pointers(
        &self,
    ) -> Option<(
        *mut std::os::raw::c_void,
        *mut std::os::raw::c_void,
        *mut std::os::raw::c_void,
    )> {
        match &self.storage {
            KvStorage::Device {
                keys,
                values,
                scales,
                q8: true,
                ..
            } => Some((keys.0, values.0, scales.0)),
            _ => None,
        }
    }

    fn append_device_from_host(&mut self, keys: &[f32], values: &[f32]) -> Result<(), String> {
        let rows = keys.len() / self.kv_dim.max(1);
        if keys.len() != rows * self.kv_dim || values.len() != rows * self.kv_dim {
            return Err(format!(
                "KV rows ({} + {} elements) do not match the layer's kv_dim {}.",
                keys.len(),
                values.len(),
                self.kv_dim
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let q8 = matches!(&self.storage, KvStorage::Device { q8: true, .. });
        let code_row_bytes = if q8 { self.kv_dim } else { self.kv_dim * 4 };
        let scale_row_bytes = self.kv_heads * 8;
        self.grow_device(self.len_positions + rows)?;
        // Q8 quantizes on the host (one symmetric int8 scale per
        // (position, head), the native quantizer's exact scheme) and uploads
        // codes plus interleaved scales; f32 uploads the raw rows.
        let (keys_ptr, values_ptr) = self
            .device_pointers()
            .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
        let code_offset = self.len_positions * code_row_bytes;
        let code_bytes = rows * code_row_bytes;
        let scale_offset = self.len_positions * scale_row_bytes;
        if q8 {
            let (key_codes, value_codes, scales) =
                quantize_kv_q8(keys, values, rows, self.kv_heads, self.head_dim);
            let (.., scales_ptr) = self
                .device_q8_pointers()
                .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    key_codes.as_ptr(),
                    keys_ptr.cast::<u8>().add(code_offset),
                    code_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    value_codes.as_ptr(),
                    values_ptr.cast::<u8>().add(code_offset),
                    code_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    scales.as_ptr().cast::<u8>(),
                    scales_ptr.cast::<u8>().add(scale_offset),
                    scales.len() * 4,
                );
            }
        } else {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    keys.as_ptr().cast::<u8>(),
                    keys_ptr.cast::<u8>().add(code_offset),
                    code_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    values_ptr.cast::<u8>().add(code_offset),
                    code_bytes,
                );
            }
        }
        self.len_positions += rows;
        Ok(())
    }

    /// Records one step's keys/values spans into the layer's device buffer
    /// inside `batch` (1.4 batched decode path: the rows never touch host).
    /// Q8 storage routes through the op 21 quantize-append (codes and scales
    /// quantize in transients, then transfer into the persistent buffers).
    pub(crate) fn batch_append(
        &mut self,
        batch: &mut super::batch::Batch,
        keys: &super::batch::Span,
        values: &super::batch::Span,
    ) -> Result<(), String> {
        let q8 = matches!(&self.storage, KvStorage::Device { q8: true, .. });
        let row_bytes = if q8 { self.kv_dim } else { self.kv_dim * 4 };
        let rows = (keys.bytes() / 4) / self.kv_dim.max(1);
        if keys.bytes() != rows * self.kv_dim * 4
            || values.bytes() != rows * self.kv_dim * 4
            || rows == 0
        {
            return Err(format!(
                "Batch KV spans ({} + {} bytes) do not match the layer's kv_dim {}.",
                keys.bytes(),
                values.bytes(),
                self.kv_dim
            ));
        }
        self.grow_device(self.len_positions + rows)?;
        let (keys_ptr, values_ptr) = self
            .device_pointers()
            .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
        let code_offset = self.len_positions * row_bytes;
        if q8 {
            let (.., scales_ptr) = self
                .device_q8_pointers()
                .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
            // The two op 21 dispatches quantize into transients — one code
            // buffer per direction plus the SHARED interleaved scale block —
            // then three transfer copies land them. The scales copy is one
            // contiguous block because the dispatches wrote the per-position
            // [keys | values] halves in place.
            let (key_codes, value_codes, scales) =
                batch.kv_quant_transients(keys, values, rows, self.kv_heads, self.head_dim)?;
            batch.kv_append(keys_ptr, code_offset, &key_codes)?;
            batch.kv_append(values_ptr, code_offset, &value_codes)?;
            batch.kv_append(scales_ptr, self.len_positions * self.kv_heads * 8, &scales)?;
        } else {
            batch.kv_append(keys_ptr, code_offset, keys)?;
            batch.kv_append(values_ptr, code_offset, values)?;
        }
        self.len_positions += rows;
        Ok(())
    }

    /// Attention over this layer's cache: the device-resident path binds the
    /// persistent buffers in place (Q8 storage dispatches the op 20 code/scale
    /// read path); the host path uploads the mirror (the legacy behavior).
    /// Both return the attention output for the query.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_eager(
        &self,
        query: &[f32],
        sequence: usize,
        offset: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<Vec<f32>, String> {
        match &self.storage {
            KvStorage::Device { q8: true, .. } => {
                let (key_codes, value_codes, kv_scales) = self
                    .device_q8_pointers()
                    .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
                cheetah::native::vulkan::attention_device_q8(
                    query,
                    key_codes,
                    value_codes,
                    kv_scales,
                    sequence,
                    offset,
                    self.len_positions,
                    query_heads,
                    kv_heads,
                    head_dim,
                    sliding_window,
                )
            }
            KvStorage::Device { .. } => {
                let (keys, values) = self
                    .device_pointers()
                    .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
                cheetah::native::vulkan::attention_device(
                    query,
                    keys,
                    values,
                    sequence,
                    offset,
                    self.len_positions,
                    query_heads,
                    kv_heads,
                    head_dim,
                    sliding_window,
                )
            }
            KvStorage::Host { keys, values } => cheetah::native::vulkan::attention(
                query,
                keys,
                values,
                sequence,
                offset,
                self.len_positions,
                query_heads,
                kv_heads,
                head_dim,
                sliding_window,
            ),
        }
    }

    /// Attention over this layer's device-resident cache inside a recorded
    /// batch: the persistent buffers bind as device-source spans (no
    /// per-step upload). Q8 storage binds the code buffers plus the
    /// interleaved scales and dispatches the op 20 read path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batch_attention(
        &self,
        batch: &mut super::batch::Batch,
        query: &super::batch::Span,
        sequence: usize,
        offset: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<super::batch::Span, String> {
        let (keys, values) = self
            .device_pointers()
            .ok_or_else(|| "batched device attention requires device-resident KV.".to_string())?;
        if matches!(&self.storage, KvStorage::Device { q8: true, .. }) {
            let (.., scales) = self
                .device_q8_pointers()
                .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
            let code_bytes = self.len_positions * self.kv_dim;
            let keys_span = super::batch::Span::resident_device(keys, code_bytes);
            let values_span = super::batch::Span::resident_device(values, code_bytes);
            let scales_span =
                super::batch::Span::resident_device(scales, self.len_positions * self.kv_heads * 8);
            batch.attention_device_q8(
                query,
                &keys_span,
                &values_span,
                &scales_span,
                sequence,
                offset,
                self.len_positions,
                query_heads,
                kv_heads,
                head_dim,
                sliding_window,
            )
        } else {
            let kv_rows = self.len_positions * self.kv_dim * 4;
            let keys_span = super::batch::Span::resident_device(keys, kv_rows);
            let values_span = super::batch::Span::resident_device(values, kv_rows);
            batch.attention_device(
                query,
                &keys_span,
                &values_span,
                sequence,
                offset,
                self.len_positions,
                query_heads,
                kv_heads,
                head_dim,
                sliding_window,
            )
        }
    }

    /// Snapshot readback (prefix cache): the device rows copy to host once,
    /// at a generation boundary — never per token. Q8 device rows dequantize
    /// on the way out (the caller always sees f32 rows; one quantization step
    /// of error per element). The Vulkan executors' `kv_snapshot` rides this
    /// (the #6 wiring). Test-only for now — the executor-level snapshot
    /// wiring on Vulkan is pending (the trait default returns None).
    #[cfg(test)]
    pub(crate) fn readback_rows(&self) -> (Vec<f32>, Vec<f32>) {
        match &self.storage {
            KvStorage::Host { keys, values } => (keys.clone(), values.clone()),
            KvStorage::Device { q8: true, .. } => {
                let total = self.len_positions * self.kv_dim;
                let keys = vec![0.0f32; total];
                let values = vec![0.0f32; total];
                if total == 0 {
                    return (keys, values);
                }
                let Some((key_codes, value_codes, kv_scales)) = self.device_q8_pointers() else {
                    return (keys, values);
                };
                let mut key_code_bytes = vec![0u8; total];
                let mut value_code_bytes = vec![0u8; total];
                let mut scales = vec![0.0f32; self.len_positions * self.kv_heads * 2];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        key_codes.cast::<u8>(),
                        key_code_bytes.as_mut_ptr(),
                        total,
                    );
                    std::ptr::copy_nonoverlapping(
                        value_codes.cast::<u8>(),
                        value_code_bytes.as_mut_ptr(),
                        total,
                    );
                    std::ptr::copy_nonoverlapping(
                        kv_scales.cast::<u8>(),
                        scales.as_mut_ptr().cast::<u8>(),
                        scales.len() * 4,
                    );
                }
                let (readback_keys, readback_values) = dequantize_kv_q8(
                    &key_code_bytes,
                    &value_code_bytes,
                    &scales,
                    self.len_positions,
                    self.kv_heads,
                    self.head_dim,
                );
                (readback_keys, readback_values)
            }
            KvStorage::Device { .. } => {
                let total = self.len_positions * self.kv_dim;
                let mut keys = vec![0.0f32; total];
                let mut values = vec![0.0f32; total];
                if let Some((keys_ptr, values_ptr)) = self.device_pointers()
                    && total > 0
                {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            keys_ptr.cast::<u8>(),
                            keys.as_mut_ptr().cast::<u8>(),
                            total * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            values_ptr.cast::<u8>(),
                            values.as_mut_ptr().cast::<u8>(),
                            total * 4,
                        );
                    }
                }
                (keys, values)
            }
        }
    }

    /// Restores a captured prefix into a freshly cleared cache (prefix
    /// cache): device storage gains a growth block and the rows copy in —
    /// quantized back to the storage format on Q8 device caches; host
    /// storage replaces its mirrors. The Vulkan executors'
    /// `restore_kv_prefix` rides this (the #6 wiring). Test-only for now —
    /// the executor-level restore wiring on Vulkan is pending.
    #[cfg(test)]
    pub(crate) fn restore_rows(&mut self, keys: &[f32], values: &[f32]) {
        match &mut self.storage {
            KvStorage::Host {
                keys: host_keys,
                values: host_values,
            } => {
                *host_keys = keys.to_vec();
                *host_values = values.to_vec();
                self.len_positions = if self.kv_dim > 0 {
                    keys.len() / self.kv_dim
                } else {
                    0
                };
            }
            KvStorage::Device { q8: true, .. } => {
                let positions = keys.len() / self.kv_dim.max(1);
                if positions > 0 && self.grow_device(positions).is_ok() {
                    if let Some((keys_ptr, values_ptr)) = self.device_pointers() {
                        let (key_codes, value_codes, scales) =
                            quantize_kv_q8(keys, values, positions, self.kv_heads, self.head_dim);
                        if let Some((.., scales_ptr)) = self.device_q8_pointers() {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    key_codes.as_ptr(),
                                    keys_ptr.cast::<u8>(),
                                    positions * self.kv_dim,
                                );
                                std::ptr::copy_nonoverlapping(
                                    value_codes.as_ptr(),
                                    values_ptr.cast::<u8>(),
                                    positions * self.kv_dim,
                                );
                                std::ptr::copy_nonoverlapping(
                                    scales.as_ptr().cast::<u8>(),
                                    scales_ptr.cast::<u8>(),
                                    scales.len() * 4,
                                );
                            }
                        }
                    }
                    self.len_positions = positions;
                }
            }
            KvStorage::Device { .. } => {
                let positions = keys.len() / self.kv_dim.max(1);
                if positions > 0 && self.grow_device(positions).is_ok() {
                    if let Some((keys_ptr, values_ptr)) = self.device_pointers() {
                        let bytes = positions * self.kv_dim * 4;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                keys.as_ptr().cast::<u8>(),
                                keys_ptr.cast::<u8>(),
                                bytes,
                            );
                            std::ptr::copy_nonoverlapping(
                                values.as_ptr().cast::<u8>(),
                                values_ptr.cast::<u8>(),
                                bytes,
                            );
                        }
                    }
                    self.len_positions = positions;
                }
            }
        }
    }

    /// Drop the cached rows between generations. Device storage keeps its
    /// buffers for the next generation.
    pub(crate) fn clear(&mut self) {
        self.len_positions = 0;
        if let KvStorage::Host { keys, values } = &mut self.storage {
            keys.clear();
            values.clear();
        }
    }
}

/// Quantizes `row_count` fresh K/V rows for the Q8 device cache: symmetric
/// int8 per (position, kv_head) — scale = max|value| / 127, zero rows use
/// scale 1.0 — mirroring the native KV quantizer and the op 21 shader
/// exactly. Returns the flat code rows per direction plus the interleaved
/// scale rows (`position * 2 * kv_heads + head` for keys, `+ kv_heads` for
/// values).
fn quantize_kv_q8(
    keys: &[f32],
    values: &[f32],
    row_count: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let kv_dim = kv_heads * head_dim;
    let mut key_codes = vec![0u8; row_count * kv_dim];
    let mut value_codes = vec![0u8; row_count * kv_dim];
    let mut scales = vec![0.0f32; row_count * 2 * kv_heads];
    for row in 0..row_count {
        let scale_base = row * 2 * kv_heads;
        for head in 0..kv_heads {
            let base = row * kv_dim + head * head_dim;
            let key_end = base + head_dim;
            scales[scale_base + head] =
                quantize_head(&mut key_codes[base..key_end], &keys[base..key_end]);
            scales[scale_base + kv_heads + head] =
                quantize_head(&mut value_codes[base..key_end], &values[base..key_end]);
        }
    }
    (key_codes, value_codes, scales)
}

/// Quantizes one head's run in place, returning the head's scale.
fn quantize_head(codes: &mut [u8], values: &[f32]) -> f32 {
    let max_abs = values.iter().fold(0f32, |acc, value| acc.max(value.abs()));
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    for (code, value) in codes.iter_mut().zip(values) {
        *code = ((value / scale).round().clamp(-127.0, 127.0) as i8) as u8;
    }
    scale
}

/// Dequantizes Q8 code/scale rows back to f32 (the readback's transparent
/// view; one quantization step of error per element). Test-only — it serves
/// the gated `readback_rows` pending the executor-level snapshot wiring.
#[cfg(test)]
fn dequantize_kv_q8(
    key_codes: &[u8],
    value_codes: &[u8],
    scales: &[f32],
    row_count: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let kv_dim = kv_heads * head_dim;
    let mut keys = vec![0.0f32; row_count * kv_dim];
    let mut values = vec![0.0f32; row_count * kv_dim];
    for row in 0..row_count {
        let scale_base = row * 2 * kv_heads;
        for head in 0..kv_heads {
            let base = row * kv_dim + head * head_dim;
            let key_scale = scales[scale_base + head];
            let value_scale = scales[scale_base + kv_heads + head];
            for offset in base..base + head_dim {
                keys[offset] = key_codes[offset] as i8 as f32 * key_scale;
                values[offset] = value_codes[offset] as i8 as f32 * value_scale;
            }
        }
    }
    (keys, values)
}

#[cfg(test)]
mod kv_prefix_tests {
    use super::*;

    fn sample_rows(row_count: usize, kv_dim: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
        (0..row_count)
            .map(|r| {
                (
                    (0..kv_dim)
                        .map(|i| ((r * 7 + i) as f32 * 0.11 - 0.3).sin())
                        .collect(),
                    (0..kv_dim)
                        .map(|i| ((r * 5 + i) as f32 * 0.23 + 0.7).cos())
                        .collect(),
                )
            })
            .collect()
    }

    /// One head's quantization step (scale) for the original row values —
    /// the test's independent bound, mirroring the quantizer's
    /// `scale = max|value| / 127` scheme.
    fn head_scale(row: &[f32], head: usize, head_dim: usize) -> f32 {
        let values = &row[head * head_dim..(head + 1) * head_dim];
        let max_abs = values.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 }
    }

    /// The device-side restore contract (#6), pinned to the f32 residency
    /// format (`CHEETAH_VK_DEVICE_KV_F32=1`): append 6 rows, readback, clear,
    /// restore the 6, append the last 2 — the continued cache must be
    /// bit-exact with a full 8-row append path (the prefix cache's
    /// correctness on the DEVICE storage, both the readback and the
    /// re-upload exercised).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn readback_restore_continuation_matches_full_appends_bit_exact() {
        let _guard = super::super::batch::device_test_guard();
        // SAFETY: test-scoped process env mutation; device tests run
        // single-threaded (CI pins --test-threads=1) and the guard
        // serializes the rest.
        unsafe { std::env::set_var("CHEETAH_VK_DEVICE_KV_F32", "1") };
        crate::native::vulkan::initialize().unwrap();
        crate::native::vulkan::prepare().unwrap();
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let kv_dim = kv_heads * head_dim; // 8
        let rows = sample_rows(8, kv_dim);

        // The snapshot path: append 6, readback, clear, restore, continue.
        let mut cache = GpuKvCache::default();
        assert!(cache.enable_device_storage(kv_heads, head_dim));
        assert!(!matches!(cache.storage, KvStorage::Device { q8: true, .. }));
        for (k, v) in &rows[..6] {
            cache.append_rows(k, v);
        }
        let (snap_k, snap_v) = cache.readback_rows();
        cache.clear();
        cache.restore_rows(&snap_k, &snap_v);
        for (k, v) in &rows[6..] {
            cache.append_rows(k, v);
        }
        let (continued_k, continued_v) = cache.readback_rows();

        // The full-append reference.
        let mut full = GpuKvCache::default();
        full.enable_device_storage(kv_heads, head_dim);
        for (k, v) in &rows {
            full.append_rows(k, v);
        }
        let (full_k, full_v) = full.readback_rows();

        assert_eq!(continued_k, full_k, "the continued K must be bit-exact");
        assert_eq!(continued_v, full_v, "the continued V must be bit-exact");
        crate::native::vulkan::shutdown().unwrap();
        unsafe { std::env::remove_var("CHEETAH_VK_DEVICE_KV_F32") };
    }

    /// The Q8 device-storage contract (W1): appends quantize, readbacks
    /// dequantize (within one quantization step per element), and the
    /// restore continuation matches a full-append reference (within two
    /// steps — the restored rows pass through a second quantization).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn q8_device_storage_round_trips_within_one_step() {
        crate::native::vulkan::initialize().unwrap();
        crate::native::vulkan::prepare().unwrap();
        let kv_heads = 2usize;
        let head_dim = 8usize; // multiple of 4 — the q8 promotion requirement
        let kv_dim = kv_heads * head_dim;
        assert!(GpuKvCache::device_q8(head_dim));
        let rows = sample_rows(8, kv_dim);

        let mut cache = GpuKvCache::default();
        assert!(cache.enable_device_storage(kv_heads, head_dim));
        assert!(matches!(cache.storage, KvStorage::Device { q8: true, .. }));
        for (k, v) in &rows {
            cache.append_rows(k, v);
        }
        assert_eq!(cache.len(), rows.len());
        assert_eq!(cache.elements(), rows.len() * kv_dim);
        let (readback_k, readback_v) = cache.readback_rows();
        for (row_index, (original_k, original_v)) in rows.iter().enumerate() {
            for head in 0..kv_heads {
                let step = head_scale(original_k, head, head_dim);
                let v_step = head_scale(original_v, head, head_dim);
                for dim in 0..head_dim {
                    let flat = row_index * kv_dim + head * head_dim + dim;
                    let in_row = head * head_dim + dim;
                    assert!(
                        (readback_k[flat] - original_k[in_row]).abs() <= step,
                        "K readback[{flat}] {} vs {} exceeds one step {step}",
                        readback_k[flat],
                        original_k[in_row]
                    );
                    assert!(
                        (readback_v[flat] - original_v[in_row]).abs() <= v_step,
                        "V readback[{flat}] {} vs {} exceeds one step {v_step}",
                        readback_v[flat],
                        original_v[in_row]
                    );
                }
            }
        }

        // The restore continuation: snapshot 6, clear, restore, append 2.
        let (snap_k, snap_v) = {
            let (k, v) = cache.readback_rows();
            cache.clear();
            cache.restore_rows(&k[..6 * kv_dim], &v[..6 * kv_dim]);
            for (k, v) in &rows[6..] {
                cache.append_rows(k, v);
            }
            cache.readback_rows()
        };
        let mut full = GpuKvCache::default();
        assert!(full.enable_device_storage(kv_heads, head_dim));
        for (k, v) in &rows {
            full.append_rows(k, v);
        }
        let (full_k, full_v) = full.readback_rows();
        for (row_index, (original_k, original_v)) in rows.iter().enumerate() {
            for head in 0..kv_heads {
                let step = 2.0 * head_scale(original_k, head, head_dim);
                let v_step = 2.0 * head_scale(original_v, head, head_dim);
                for dim in 0..head_dim {
                    let flat = row_index * kv_dim + head * head_dim + dim;
                    assert!(
                        (snap_k[flat] - full_k[flat]).abs() <= step,
                        "continued K[{flat}] {} vs full {} exceeds two steps",
                        snap_k[flat],
                        full_k[flat]
                    );
                    assert!(
                        (snap_v[flat] - full_v[flat]).abs() <= v_step,
                        "continued V[{flat}] {} vs full {} exceeds two steps",
                        snap_v[flat],
                        full_v[flat]
                    );
                }
            }
        }
        crate::native::vulkan::shutdown().unwrap();
    }

    /// The op 20 Q8 attention entry: pool-resident codes plus the
    /// interleaved scales produce the same attention as a scalar reference
    /// over the dequantized rows (the shader's math is the f32 pipeline with
    /// code/scale loads, so the agreement is tight up to f32 rounding).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn q8_device_attention_matches_dequantized_reference() {
        crate::native::vulkan::initialize().unwrap();
        crate::native::vulkan::prepare().unwrap();
        let query_heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 4usize;
        let kv_dim = kv_heads * head_dim;
        let positions = 3usize;
        let sampled = sample_rows(positions, kv_dim);
        let keys: Vec<f32> = sampled
            .iter()
            .flat_map(|(k, _)| k.iter().copied())
            .collect();
        let values: Vec<f32> = sampled
            .iter()
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        let (key_codes, value_codes, scales) =
            quantize_kv_q8(&keys, &values, positions, kv_heads, head_dim);

        let key_buffer = crate::native::vulkan::pool_alloc(positions * kv_dim).unwrap();
        let value_buffer = crate::native::vulkan::pool_alloc(positions * kv_dim).unwrap();
        let scale_buffer = crate::native::vulkan::pool_alloc(positions * 2 * kv_heads * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                key_codes.as_ptr(),
                key_buffer.cast::<u8>(),
                key_codes.len(),
            );
            std::ptr::copy_nonoverlapping(
                value_codes.as_ptr(),
                value_buffer.cast::<u8>(),
                value_codes.len(),
            );
            std::ptr::copy_nonoverlapping(
                scales.as_ptr().cast::<u8>(),
                scale_buffer.cast::<u8>(),
                scales.len() * 4,
            );
        }

        // One sequence position, two query heads over one kv head.
        let query: Vec<f32> = (0..query_heads * head_dim)
            .map(|i| ((i * 13 + 5) as f32 * 0.19 - 0.6).sin())
            .collect();
        let output = crate::native::vulkan::attention_device_q8(
            &query,
            key_buffer,
            value_buffer,
            scale_buffer,
            1,
            positions - 1, // one fresh token at the last absolute position
            positions,
            query_heads,
            kv_heads,
            head_dim,
            0,
        )
        .unwrap();
        assert_eq!(output.len(), query_heads * head_dim);

        // Scalar reference over the dequantized rows (softmax over all
        // positions; scale pulled out of the dot product, as the shader does).
        for head in 0..query_heads {
            let kv_head = head / (query_heads / kv_heads);
            let query_start = head * head_dim;
            let mut scores = Vec::new();
            for position in 0..positions {
                let base = position * kv_dim + kv_head * head_dim;
                let mut sum = 0.0;
                for dim in 0..head_dim {
                    sum += query[query_start + dim]
                        * (key_codes[base + dim] as i8 as f32
                            * scales[position * 2 * kv_heads + kv_head]);
                }
                scores.push(sum * (head_dim as f32).sqrt().recip());
            }
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let denominator: f32 = scores.iter().map(|s| (s - max_score).exp()).sum();
            for dim in 0..head_dim {
                let mut expected = 0.0;
                for position in 0..positions {
                    let base = position * kv_dim + kv_head * head_dim;
                    let probability = (scores[position] - max_score).exp() / denominator;
                    expected += probability
                        * (value_codes[base + dim] as i8 as f32
                            * scales[position * 2 * kv_heads + kv_heads + kv_head]);
                }
                let actual = output[query_start + dim];
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "head {head} dim {dim}: {actual} vs {expected}"
                );
            }
        }

        crate::native::vulkan::pool_free(key_buffer);
        crate::native::vulkan::pool_free(value_buffer);
        crate::native::vulkan::pool_free(scale_buffer);
        crate::native::vulkan::shutdown().unwrap();
    }

    /// The batched append's op 21 quantize-append must land the codes and
    /// scales BIT-EXACT with the eager host-quantize path for the same rows
    /// (the batched decode graph rides this parity; the regression this
    /// locks: the direction's scale block copying the whole transient once
    /// zeroed the keys' scales with the values' transfer).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn batch_append_matches_host_quantize_bit_exact() {
        crate::native::vulkan::initialize().unwrap();
        crate::native::vulkan::prepare().unwrap();
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let kv_dim = kv_heads * head_dim;
        let row = |seed: usize| -> (Vec<f32>, Vec<f32>) {
            (
                (0..kv_dim)
                    .map(|i| ((seed * 7 + i) as f32 * 0.11 - 0.3).sin())
                    .collect(),
                (0..kv_dim)
                    .map(|i| ((seed * 5 + i) as f32 * 0.23 + 0.7).cos())
                    .collect(),
            )
        };
        let mut eager = GpuKvCache::default();
        assert!(eager.enable_device_storage(kv_heads, head_dim));
        let mut batched = GpuKvCache::default();
        assert!(batched.enable_device_storage(kv_heads, head_dim));

        // An identical eager prefix, then the same new rows through each
        // path: one decode row (rows = 1) and one chunked span (rows = 3,
        // the prefill shape).
        for seed in 0..3 {
            let (k, v) = row(seed);
            eager.append_rows(&k, &v);
            batched.append_rows(&k, &v);
        }
        let decode_row = row(3);
        eager.append_rows(&decode_row.0, &decode_row.1);
        {
            let mut batch = super::super::batch::Batch::begin(8).unwrap();
            let keys_span = batch.source_from_host(&decode_row.0).unwrap();
            let values_span = batch.source_from_host(&decode_row.1).unwrap();
            batched
                .batch_append(&mut batch, &keys_span, &values_span)
                .unwrap();
            batch.end().unwrap();
        }
        let chunked_keys: Vec<f32> = (4..7).flat_map(|seed| row(seed).0).collect();
        let chunked_values: Vec<f32> = (4..7).flat_map(|seed| row(seed).1).collect();
        eager.append_rows(&chunked_keys, &chunked_values);
        {
            let mut batch = super::super::batch::Batch::begin(8).unwrap();
            let keys_span = batch.source_from_host(&chunked_keys).unwrap();
            let values_span = batch.source_from_host(&chunked_values).unwrap();
            batched
                .batch_append(&mut batch, &keys_span, &values_span)
                .unwrap();
            batch.end().unwrap();
        }

        assert_eq!(eager.len(), batched.len());
        let (eager_keys, eager_values) = eager.readback_rows();
        let (batched_keys, batched_values) = batched.readback_rows();
        assert_eq!(eager_keys, batched_keys, "K codes must be bit-exact");
        assert_eq!(eager_values, batched_values, "V codes must be bit-exact");
        crate::native::vulkan::shutdown().unwrap();
    }
}
