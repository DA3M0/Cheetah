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
        return Err(
            "Vulkan transformer KV cache position does not match the input offset.".into(),
        );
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
pub(crate) struct GpuKvCache {
    kv_dim: usize,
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
        capacity_positions: usize,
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

    /// Attempts to promote this layer's cache to device storage. The caller
    /// knows the model geometry (`kv_dim` = kv_heads × head_dim per position);
    /// promotion allocates the first growth block from the Vulkan pool and
    /// returns whether it succeeded. On failure the host path stays active.
    pub(crate) fn enable_device_storage(&mut self, kv_dim: usize) -> bool {
        self.kv_dim = kv_dim;
        if !Self::device_enabled() || kv_dim == 0 {
            return false;
        }
        let row_bytes = kv_dim * 4;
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
        // Zero the first block: attention workgroups may run threads past the
        // live rows (idle lanes), and uninitialized pool memory would make
        // results depend on where the allocator placed the buffer.
        unsafe {
            std::ptr::write_bytes(keys.0.cast::<u8>(), 0, KV_GROWTH_BLOCK * row_bytes);
            std::ptr::write_bytes(values.0.cast::<u8>(), 0, KV_GROWTH_BLOCK * row_bytes);
        }
        self.kv_dim = kv_dim;
        self.len_positions = 0;
        self.storage = KvStorage::Device {
            keys,
            values,
            capacity_positions: KV_GROWTH_BLOCK,
        };
        true
    }

    /// Cached positions so far (the snapshot's positions source).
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
    pub(crate) fn device_pointers(&self) -> Option<(*mut std::os::raw::c_void, *mut std::os::raw::c_void)> {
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
            capacity_positions,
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
        let row_bytes = self.kv_dim * 4;
        let old_keys = keys.0;
        let old_values = values.0;
        let new_keys = cheetah::native::vulkan::pool_alloc(new_capacity * row_bytes)?;
        let new_values = match cheetah::native::vulkan::pool_alloc(new_capacity * row_bytes) {
            Ok(pointer) => pointer,
            Err(error) => {
                cheetah::native::vulkan::pool_free(new_keys);
                return Err(error);
            }
        };
        // Zero the grown buffers first (see the first-block note in
        // enable_device_storage: idle attention lanes read past the live
        // rows), then copy the live rows through the mapped pool memory;
        // the buffers are host-visible and no GPU work is in flight (growth
        // runs at forward boundaries, never inside a batch).
        unsafe {
            std::ptr::write_bytes(
                new_keys.cast::<u8>(),
                0,
                new_capacity * row_bytes,
            );
            std::ptr::write_bytes(
                new_values.cast::<u8>(),
                0,
                new_capacity * row_bytes,
            );
        }
        let live_bytes = self.len_positions * row_bytes;
        if live_bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    old_keys.cast::<u8>(),
                    new_keys.cast::<u8>(),
                    live_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    old_values.cast::<u8>(),
                    new_values.cast::<u8>(),
                    live_bytes,
                );
            }
        }
        cheetah::native::vulkan::pool_free(old_keys);
        cheetah::native::vulkan::pool_free(old_values);
        keys.0 = new_keys;
        values.0 = new_values;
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
        if let KvStorage::Device { keys, values, .. } = &self.storage {
            cheetah::native::vulkan::pool_free(keys.0);
            cheetah::native::vulkan::pool_free(values.0);
        }
        self.storage = KvStorage::Host {
            keys: Vec::new(),
            values: Vec::new(),
        };
        self.len_positions = 0;
    }

    fn append_device_from_host(&mut self, keys: &[f32], values: &[f32]) -> Result<(), String> {
        let row_bytes = self.kv_dim * 4;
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
        self.grow_device(self.len_positions + rows)?;
        let (keys_ptr, values_ptr) = self
            .device_pointers()
            .ok_or_else(|| "device KV pointers unavailable.".to_string())?;
        let offset = self.len_positions * row_bytes;
        let bytes = rows * row_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(
                keys.as_ptr().cast::<u8>(),
                keys_ptr.cast::<u8>().add(offset),
                bytes,
            );
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                values_ptr.cast::<u8>().add(offset),
                bytes,
            );
        }
        self.len_positions += rows;
        Ok(())
    }

    /// Records one step's keys/values spans into the layer's device buffer
    /// inside `batch` (1.4 batched decode path: the rows never touch host).
    pub(crate) fn batch_append(
        &mut self,
        batch: &mut super::batch::Batch,
        keys: &super::batch::Span,
        values: &super::batch::Span,
    ) -> Result<(), String> {
        let row_bytes = self.kv_dim * 4;
        let rows = (keys.bytes() / 4) / self.kv_dim.max(1);
        if keys.bytes() != rows * row_bytes || values.bytes() != rows * row_bytes || rows == 0 {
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
        let offset = self.len_positions * row_bytes;
        batch.kv_append(keys_ptr, offset, keys)?;
        batch.kv_append(values_ptr, offset, values)?;
        self.len_positions += rows;
        Ok(())
    }

    /// Attention over this layer's cache: the device-resident path binds the
    /// persistent buffers in place; the host path uploads the mirror (the
    /// legacy behavior). Both return the attention output for the query.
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
    /// per-step upload).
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

    /// Snapshot readback (prefix cache): the device rows copy to host once,
    /// at a generation boundary — never per token. The Vulkan executors'
    /// `kv_snapshot` rides this (the #6 wiring).
    pub(crate) fn readback_rows(&self) -> (Vec<f32>, Vec<f32>) {
        match &self.storage {
            KvStorage::Host { keys, values } => (keys.clone(), values.clone()),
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
    /// cache): device storage gains a growth block and the rows copy in;
    /// host storage replaces its mirrors. The Vulkan executors'
    /// `restore_kv_prefix` rides this (the #6 wiring).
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

#[cfg(test)]
mod kv_prefix_tests {
    use super::*;

    /// The device-side restore contract (#6): append 6 rows, readback,
    /// clear, restore the 6, append the last 2 — the continued cache must
    /// be bit-exact with a full 8-row append path (the prefix cache's
    /// correctness on the DEVICE storage, both the readback and the
    /// re-upload exercised).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn readback_restore_continuation_matches_full_appends_bit_exact() {
        crate::native::vulkan::initialize().unwrap();
        crate::native::vulkan::prepare().unwrap();
        let kv_dim = 8usize; // 2 kv-heads × 4
        let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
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
            .collect();

        // The snapshot path: append 6, readback, clear, restore, continue.
        let mut cache = GpuKvCache::default();
        cache.enable_device_storage(kv_dim);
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
        full.enable_device_storage(kv_dim);
        for (k, v) in &rows {
            full.append_rows(k, v);
        }
        let (full_k, full_v) = full.readback_rows();

        assert_eq!(continued_k, full_k, "the continued K must be bit-exact");
        assert_eq!(continued_v, full_v, "the continued V must be bit-exact");
        let _ = (snap_k, snap_v);
        crate::native::vulkan::shutdown().unwrap();
    }
}
