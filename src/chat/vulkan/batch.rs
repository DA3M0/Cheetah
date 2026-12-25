//! Batched submission for the Vulkan executors (issue #3): the safe wrapper
//! over the C backend's batch API. A batch records many operator dispatches
//! into one primary command buffer and pays a single submit + fence wait —
//! the eager paths' per-operator submit/wait is the dispatch-limited decode
//! floor this module removes.
//!
//! Soundness contract (mirrors cheetah_vulkan.c):
//! - A source span's host pointer is read once, at record time; a source
//!   without a host pointer reads the device content an earlier op in this
//!   batch produced.
//! - A destination span's host pointer is written after the batch fence; the
//!   host mirror is stale until [`Batch::end`] returns.
//! - Spans allocated through the batch are freed at batch end.
//! - The substrate dispatch lock is held for the whole batch, so eager
//!   operators (which take the same lock) must never be called between
//!   [`Batch::begin`] and [`Batch::end`] — the batched executor paths route
//!   every operator through this module.

#![cfg(feature = "vulkan")]

use std::os::raw::c_void;
use std::sync::MutexGuard;

/// Serializes device-gated tests that mutate process-global environment
/// (CHEETAH_VK_BATCH / CHEETAH_QUANT_Q8) or create models sharing one
/// substrate: cargo test otherwise runs them on parallel threads, and the
/// env toggling then races. Tests take the guard for their whole body.
#[cfg(test)]
pub(crate) fn device_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

use super::weights::{Linear, WeightData};
use crate::chat::precision;
use crate::native::vulkan as vk;

/// Pipeline codes for [`Batch::dispatch`] (mirror cheetah_vulkan.h).
#[allow(dead_code)] // the f32 code rides along for parity with the C header
const PIPELINE_MATMUL_F32: u32 = 1;
const PIPELINE_QWEN: u32 = 0;
const PIPELINE_MATMUL_BF16: u32 = 2;
const PIPELINE_MATMUL_QUANT_BASE: u32 = 4;

/// Qwen/shared_ops weight-format codes (0 = f32, 2 = f16, 3 = bf16; the
/// quantized codes come from the precision registry, q8 = 4, q4 = 5).
#[allow(dead_code)] // kept for parity with the C header's format table
const WEIGHT_FORMAT_F16: u32 = 2;
const WEIGHT_FORMAT_F32: u32 = 0;
const WEIGHT_FORMAT_BF16: u32 = 3;

/// Elementwise operation codes (shared_ops.comp): add, silu·mul, gelu·mul.
const ELEMENTWISE_ADD: u32 = 1;
const ELEMENTWISE_SILU_MUL: u32 = 2;
const ELEMENTWISE_GELU_MUL: u32 = 5;
const ELEMENTWISE_GELU_MUL_APPROX: u32 = 6;

/// One operator slot: a device range plus optional host mirror and resident
/// weight handle. See the module docs for the lifetime rules.
#[derive(Clone, Copy)]
pub(crate) struct Span {
    device: *mut c_void,
    handle: u64,
    host: *mut c_void,
    bytes: usize,
}

impl Span {
    fn empty() -> Self {
        Self {
            device: std::ptr::null_mut(),
            handle: 0,
            host: std::ptr::null_mut(),
            bytes: 0,
        }
    }

    /// A resident weight binding (matmul slot 1 / the gather table).
    pub(crate) fn resident(handle: u64) -> Self {
        Self {
            device: std::ptr::null_mut(),
            handle,
            host: std::ptr::null_mut(),
            bytes: 0,
        }
    }

    /// A caller-owned persistent device span bound in place (the
    /// device-resident KV buffers): no upload, no copy-back — the GPU reads
    /// or writes the range where it lives.
    pub(crate) fn resident_device(device: *mut c_void, bytes: usize) -> Self {
        Self {
            device,
            handle: 0,
            host: std::ptr::null_mut(),
            bytes,
        }
    }

    /// A host-upload source without caller-provided device memory: the batch
    /// allocates the transient and copies at record time (norm weights, bias
    /// vectors, frequency tables, the KV cache).
    pub(crate) fn uploaded(host: *const c_void, bytes: usize) -> Self {
        Self {
            device: std::ptr::null_mut(),
            handle: 0,
            host: host as *mut c_void,
            bytes,
        }
    }

    fn ffi(&self) -> vk::BatchSpanFFI {
        vk::BatchSpanFFI {
            device: self.device,
            handle: self.handle,
            host: self.host,
            bytes: self.bytes,
        }
    }

    /// The byte length of the span's device range.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

fn ceil_div(numerator: usize, denominator: usize) -> u32 {
    (numerator.div_ceil(denominator))
        .try_into()
        .unwrap_or(u32::MAX)
}

/// A recording batch. Dropping it without [`Batch::end`] discards the
/// recorded work and releases the dispatch lock.
pub(crate) struct Batch {
    _guard: MutexGuard<'static, ()>,
}

impl Drop for Batch {
    fn drop(&mut self) {
        vk::batch_abort();
    }
}

impl Batch {
    /// Starts recording a batch of at most `max_ops` dispatches.
    pub(crate) fn begin(max_ops: usize) -> Result<Self, String> {
        let guard = vk::lock_guard()?;
        vk::batch_begin(max_ops)?;
        Ok(Self { _guard: guard })
    }

    /// Allocates a zero-initialized transient device span (freed at batch
    /// end); `f32_elements` is the span's float capacity.
    pub(crate) fn alloc_f32(&mut self, f32_elements: usize) -> Result<Span, String> {
        let bytes = f32_elements
            .checked_mul(4)
            .ok_or_else(|| "Batch span size overflows.".to_string())?;
        let device = vk::batch_alloc(bytes)?;
        Ok(Span {
            device,
            handle: 0,
            host: std::ptr::null_mut(),
            bytes,
        })
    }

    /// Allocates a transient span whose content uploads from `host` when the
    /// span is bound as a source: the record-time host upload that carries
    /// activations across a batch boundary.
    pub(crate) fn source_from_host(&mut self, host: &[f32]) -> Result<Span, String> {
        let span = self.alloc_f32(host.len())?;
        Ok(Span {
            host: host.as_ptr().cast::<c_void>().cast_mut(),
            ..span
        })
    }

    /// Submits the batch, waits once, performs the recorded copy-backs, frees
    /// the transient allocations, and releases the dispatch lock.
    pub(crate) fn end(self) -> Result<(), String> {
        vk::batch_end()
    }

    /// Registers a post-fence device -> host copy of `source`.
    pub(crate) fn readback(&mut self, source: &Span, host: &mut [f32]) -> Result<(), String> {
        if host.len() * 4 != source.bytes {
            return Err(format!(
                "Batch readback length mismatch: span {} bytes, host {} bytes.",
                source.bytes,
                host.len() * 4
            ));
        }
        vk::batch_readback(source.device, host.as_mut_ptr().cast(), source.bytes)
    }

    /// Records one step's keys/values rows into the layer's persistent KV
    /// buffer at `offset` bytes (device-resident KV path: the rows never
    /// touch host memory).
    pub(crate) fn kv_append(
        &mut self,
        destination: *mut c_void,
        offset: usize,
        keys: &Span,
    ) -> Result<(), String> {
        vk::batch_kv_append(destination, offset, keys.device, keys.bytes)
    }

    /// Quantize-append for the Q8 device-resident KV cache (shared op 21):
    /// both directions' fresh f32 rows quantize into batch transients — one
    /// code transient per direction plus ONE shared interleaved scale
    /// transient the two dispatches write disjoint words of (keys at
    /// `row * 2 * kv_heads + head`, values `+ kv_heads`) — and the caller
    /// lands all three with transfer copies at the persistent offsets. The
    /// returned spans live until batch end. Nothing in the persistent cache
    /// ever moves.
    pub(crate) fn kv_quant_transients(
        &mut self,
        keys: &Span,
        values: &Span,
        row_count: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<(Span, Span, Span), String> {
        let kv_dim = kv_heads * head_dim;
        let code_bytes = row_count
            .checked_mul(kv_dim)
            .ok_or_else(|| "Q8 KV append size overflows.".to_string())?;
        let scale_bytes = row_count
            .checked_mul(2 * kv_heads * 4)
            .ok_or_else(|| "Q8 KV append size overflows.".to_string())?;
        if keys.bytes != code_bytes * 4 || values.bytes != code_bytes * 4 || code_bytes % 4 != 0 {
            return Err(format!(
                "Q8 KV append rows ({} + {} bytes) do not match {} rows × kv_dim {}.",
                keys.bytes, values.bytes, row_count, kv_dim
            ));
        }
        let key_codes = self.alloc_f32(code_bytes / 4)?;
        let value_codes = self.alloc_f32(code_bytes / 4)?;
        let scales = self.alloc_f32(scale_bytes / 4)?;
        for (direction, rows, codes) in [(0u32, keys, &key_codes), (1u32, values, &value_codes)] {
            let parameters = [
                21u32,
                row_count.try_into().unwrap_or(u32::MAX),
                kv_heads.try_into().unwrap_or(u32::MAX),
                head_dim.try_into().unwrap_or(u32::MAX),
                direction,
                0,
                0,
                0,
            ];
            self.dispatch(
                PIPELINE_QWEN,
                &parameters,
                [
                    rows.clone(),
                    Span::empty(),
                    Span::empty(),
                    Span::empty(),
                    Span::empty(),
                ],
                [
                    Span::empty(),
                    Span::empty(),
                    codes.clone(),
                    scales.clone(),
                    Span::empty(),
                ],
                ceil_div(row_count * kv_heads, 64),
                1,
            )?;
        }
        Ok((key_codes, value_codes, scales))
    }

    /// Device-to-device copy inside the pool (the residual clone).
    pub(crate) fn copy(&mut self, destination: &Span, source: &Span) -> Result<(), String> {
        if destination.bytes != source.bytes {
            return Err(format!(
                "Batch copy length mismatch: {} vs {} bytes.",
                destination.bytes, source.bytes
            ));
        }
        vk::batch_copy(destination.device, source.device, destination.bytes)
    }

    fn dispatch(
        &mut self,
        pipeline: u32,
        parameters: &[u32],
        sources: [Span; 5],
        destinations: [Span; 5],
        group_count_x: u32,
        group_count_y: u32,
    ) -> Result<(), String> {
        let sources_ffi: [vk::BatchSpanFFI; 5] = std::array::from_fn(|index| {
            sources
                .get(index)
                .map(Span::ffi)
                .unwrap_or_else(|| Span::empty().ffi())
        });
        let destinations_ffi: [vk::BatchSpanFFI; 5] = std::array::from_fn(|index| {
            destinations
                .get(index)
                .map(Span::ffi)
                .unwrap_or_else(|| Span::empty().ffi())
        });
        vk::batch_dispatch(
            pipeline,
            parameters,
            &sources_ffi,
            &destinations_ffi,
            group_count_x,
            group_count_y,
        )
    }

    /// RMSNorm shader over the stored weight format. Norms stay in their
    /// original precision (a quantized norm weight is an error, matching the
    /// eager path).
    pub(crate) fn rms_norm(
        &mut self,
        weight: &WeightData,
        input: &Span,
        rows: usize,
        width: usize,
        epsilon: f32,
    ) -> Result<Span, String> {
        let (weight_ptr, weight_format, weight_elements) = weight.ffi_parts();
        if weight_elements != width {
            return Err("Batch RMSNorm weight length does not match the width.".into());
        }
        let output = self.alloc_f32(rows * width)?;
        let epsilon_bits = epsilon.to_bits();
        if weight_format > WEIGHT_FORMAT_BF16 {
            return Err(
                "Batch RMSNorm weights stay in their original precision; quantized norms are unsupported."
                    .into(),
            );
        }
        let parameters = [
            0u32,
            rows.try_into().unwrap_or(u32::MAX),
            width.try_into().unwrap_or(u32::MAX),
            epsilon_bits,
            weight_format,
            0,
            0,
            0,
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                input.clone(),
                Span {
                    device: std::ptr::null_mut(),
                    handle: 0,
                    host: weight_ptr.cast_mut(),
                    bytes: width
                        * if weight_format == WEIGHT_FORMAT_F32 {
                            4
                        } else {
                            2
                        },
                },
                Span::empty(),
                Span::empty(),
                Span::empty(),
            ],
            [
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
                Span::empty(),
            ],
            ceil_div(rows, 64),
            1,
        )?;
        Ok(output)
    }

    /// LayerNorm shader (weight + bias, dtypes must match) for the phi
    /// executor.
    #[allow(dead_code)] // phi's batched path arrives with its graph rewrite
    pub(crate) fn layer_norm(
        &mut self,
        weight: &WeightData,
        bias: &WeightData,
        input: &Span,
        rows: usize,
        width: usize,
        epsilon: f32,
    ) -> Result<Span, String> {
        let (weight_ptr, weight_format, weight_elements) = weight.ffi_parts();
        let (bias_ptr, bias_format, bias_elements) = bias.ffi_parts();
        if weight_elements != width || bias_elements != width || weight_format != bias_format {
            return Err("Batch LayerNorm weight/bias shapes or dtypes do not match.".into());
        }
        let element_size = if weight_format == WEIGHT_FORMAT_F32 {
            4
        } else {
            2
        };
        let output = self.alloc_f32(rows * width)?;
        let epsilon_bits = epsilon.to_bits();
        let parameters = [
            7u32,
            rows.try_into().unwrap_or(u32::MAX),
            width.try_into().unwrap_or(u32::MAX),
            epsilon_bits,
            weight_format,
            0,
            0,
            0,
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                input.clone(),
                Span {
                    device: std::ptr::null_mut(),
                    handle: 0,
                    host: weight_ptr.cast_mut(),
                    bytes: width * element_size,
                },
                Span::empty(),
                Span::empty(),
                Span {
                    device: std::ptr::null_mut(),
                    handle: 0,
                    host: bias_ptr.cast_mut(),
                    bytes: width * element_size,
                },
            ],
            [
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
                Span::empty(),
            ],
            ceil_div(rows, 64),
            1,
        )?;
        Ok(output)
    }

    /// Two-operand elementwise shader behind add / silu_mul / gelu_mul.
    fn elementwise(&mut self, operation: u32, a: &Span, b: &Span) -> Result<Span, String> {
        if a.bytes != b.bytes || a.bytes % 4 != 0 {
            return Err("Batch elementwise operands must have equal float lengths.".into());
        }
        let output = self.alloc_f32(a.bytes / 4)?;
        let parameters = [
            operation,
            (a.bytes / 4).try_into().unwrap_or(u32::MAX),
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                a.clone(),
                b.clone(),
                Span::empty(),
                Span::empty(),
                Span::empty(),
            ],
            [
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
                Span::empty(),
            ],
            ceil_div(a.bytes / 4, 64),
            1,
        )?;
        Ok(output)
    }

    /// Residual add on the device.
    pub(crate) fn add(&mut self, a: &Span, b: &Span) -> Result<Span, String> {
        self.elementwise(ELEMENTWISE_ADD, a, b)
    }

    /// SwiGLU elementwise shader: silu(gate) ⊙ up.
    pub(crate) fn silu_mul(&mut self, gate: &Span, up: &Span) -> Result<Span, String> {
        self.elementwise(ELEMENTWISE_SILU_MUL, gate, up)
    }

    /// GELU elementwise shader; `approximate` selects the tanh approximation.
    pub(crate) fn gelu_mul(
        &mut self,
        gate: &Span,
        up: &Span,
        approximate: bool,
    ) -> Result<Span, String> {
        self.elementwise(
            if approximate {
                ELEMENTWISE_GELU_MUL_APPROX
            } else {
                ELEMENTWISE_GELU_MUL
            },
            gate,
            up,
        )
    }

    /// NeoX rotate-half rotary over the leading rotary dim of each head.
    /// Returns fresh (query, keys) output spans.
    pub(crate) fn rotary(
        &mut self,
        query: &Span,
        keys: &Span,
        sequence: usize,
        offset: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        freqs: &[f32],
    ) -> Result<(Span, Span), String> {
        if freqs.len() != rotary_dim / 2 {
            return Err(format!(
                "Batch rotary frequency table must carry rotary_dim/2 = {} entries.",
                rotary_dim / 2
            ));
        }
        let query_count = sequence * query_heads * head_dim;
        let key_count = sequence * kv_heads * head_dim;
        if query.bytes != query_count * 4 || keys.bytes != key_count * 4 {
            return Err("Batch rotary input spans do not match the head geometry.".into());
        }
        let query_output = self.alloc_f32(query_count)?;
        let key_output = self.alloc_f32(key_count)?;
        let parameters = [
            3u32,
            sequence.try_into().unwrap_or(u32::MAX),
            offset.try_into().unwrap_or(u32::MAX),
            query_heads.try_into().unwrap_or(u32::MAX),
            kv_heads.try_into().unwrap_or(u32::MAX),
            head_dim.try_into().unwrap_or(u32::MAX),
            0,
            rotary_dim.try_into().unwrap_or(u32::MAX),
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                query.clone(),
                keys.clone(),
                Span::empty(),
                Span::empty(),
                Span {
                    device: std::ptr::null_mut(),
                    handle: 0,
                    host: freqs.as_ptr().cast::<c_void>().cast_mut(),
                    bytes: freqs.len() * 4,
                },
            ],
            [
                Span::empty(),
                Span::empty(),
                query_output.clone(),
                key_output.clone(),
                Span::empty(),
            ],
            ceil_div(query_count + key_count, 64),
            1,
        )?;
        Ok((query_output, key_output))
    }

    /// GQA attention over the device-resident KV cache inside a batch: the
    /// persistent KV buffers bind as device-source spans (no per-step upload
    /// — the traffic that made long-context Vulkan decode bandwidth-bound).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_device(
        &mut self,
        query: &Span,
        keys: &Span,
        values: &Span,
        sequence: usize,
        offset: usize,
        cache_len: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<Span, String> {
        let query_count = sequence * query_heads * head_dim;
        if query.bytes != query_count * 4 {
            return Err("Batch device attention query span does not match the geometry.".into());
        }
        let output = self.alloc_f32(query_count)?;
        let parameters = [
            4u32,
            sequence.try_into().unwrap_or(u32::MAX),
            offset.try_into().unwrap_or(u32::MAX),
            cache_len.try_into().unwrap_or(u32::MAX),
            query_heads.try_into().unwrap_or(u32::MAX),
            kv_heads.try_into().unwrap_or(u32::MAX),
            head_dim.try_into().unwrap_or(u32::MAX),
            sliding_window.try_into().unwrap_or(u32::MAX),
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                query.clone(),
                keys.clone(),
                Span::empty(),
                Span::empty(),
                values.clone(),
            ],
            [
                Span::empty(),
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
            ],
            ceil_div(sequence * query_heads, 64),
            1,
        )?;
        Ok(output)
    }

    /// The Q8 counterpart of [`Batch::attention_device`] (shared op 20): the
    /// int8 code buffers bind as the keys/values sources and the interleaved
    /// (position, kv_head, direction) scale buffer as source slot 2.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_device_q8(
        &mut self,
        query: &Span,
        key_codes: &Span,
        value_codes: &Span,
        kv_scales: &Span,
        sequence: usize,
        offset: usize,
        cache_len: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
    ) -> Result<Span, String> {
        let query_count = sequence * query_heads * head_dim;
        if query.bytes != query_count * 4 {
            return Err("Batch Q8 device attention query span does not match the geometry.".into());
        }
        let output = self.alloc_f32(query_count)?;
        let parameters = [
            20u32,
            sequence.try_into().unwrap_or(u32::MAX),
            offset.try_into().unwrap_or(u32::MAX),
            cache_len.try_into().unwrap_or(u32::MAX),
            query_heads.try_into().unwrap_or(u32::MAX),
            kv_heads.try_into().unwrap_or(u32::MAX),
            head_dim.try_into().unwrap_or(u32::MAX),
            sliding_window.try_into().unwrap_or(u32::MAX),
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                query.clone(),
                key_codes.clone(),
                kv_scales.clone(),
                Span::empty(),
                value_codes.clone(),
            ],
            [
                Span::empty(),
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
            ],
            ceil_div(sequence * query_heads, 64),
            1,
        )?;
        Ok(output)
    }

    /// Embedding gather: one row per token id, optional sqrt(hidden) scale.
    /// The table uploads from host at record time unless a resident handle is
    /// given (the batched decode path keeps it resident).
    pub(crate) fn gather(
        &mut self,
        token_ids: &[u32],
        table: &Span,
        weight_format: u32,
        hidden_size: usize,
        scale: bool,
    ) -> Result<Span, String> {
        let token_count = token_ids.len();
        if token_count == 0
            || hidden_size == 0
            || (table.handle == 0 && (table.device.is_null() || table.bytes == 0))
        {
            return Err("Batch gather requires tokens and an embedding table.".into());
        }
        let total = token_count
            .checked_mul(hidden_size)
            .ok_or_else(|| "Batch gather size overflow.".to_string())?;
        let output = self.alloc_f32(total)?;
        // The ids upload from host at record time (u32 words, one f32 slot
        // per token).
        let ids_span = self.alloc_f32(token_count)?;
        let ids_span = Span {
            device: ids_span.device,
            handle: 0,
            host: token_ids.as_ptr().cast::<c_void>().cast_mut(),
            bytes: token_count * 4,
        };
        let parameters = [
            8u32,
            hidden_size.try_into().unwrap_or(u32::MAX),
            token_count.try_into().unwrap_or(u32::MAX),
            weight_format,
            u32::from(scale),
            0,
            0,
            0,
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                ids_span,
                table.clone(),
                Span::empty(),
                Span::empty(),
                Span::empty(),
            ],
            [
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
                Span::empty(),
            ],
            ceil_div(total, 64),
            1,
        )?;
        Ok(output)
    }

    /// Broadcast bias add over a matmul output.
    pub(crate) fn bias_add(
        &mut self,
        values: &Span,
        bias: &WeightData,
        total_count: usize,
        period: usize,
    ) -> Result<Span, String> {
        let (bias_ptr, bias_format, bias_elements) = bias.ffi_parts();
        if bias_elements != period {
            return Err("Batch bias length does not match the period.".into());
        }
        let element_size = if bias_format == WEIGHT_FORMAT_F32 {
            4
        } else {
            2
        };
        let output = self.alloc_f32(total_count)?;
        let parameters = [
            9u32,
            total_count.try_into().unwrap_or(u32::MAX),
            period.try_into().unwrap_or(u32::MAX),
            bias_format,
            0,
            0,
            0,
            0,
        ];
        self.dispatch(
            PIPELINE_QWEN,
            &parameters,
            [
                values.clone(),
                Span {
                    device: std::ptr::null_mut(),
                    handle: 0,
                    host: bias_ptr.cast_mut(),
                    bytes: period * element_size,
                },
                Span::empty(),
                Span::empty(),
                Span::empty(),
            ],
            [
                Span::empty(),
                Span::empty(),
                output.clone(),
                Span::empty(),
                Span::empty(),
            ],
            ceil_div(total_count, 64),
            1,
        )?;
        Ok(output)
    }

    /// The resident linear projection through the batch matmul pipelines.
    /// Requires the weight to live in the Ant resident bucket — the batched
    /// decode path falls back to the eager executor when any linear streams
    /// (a streaming weight would need per-column host stitching a batch
    /// cannot express). Rows above the eager path's 64-row tile are an error:
    /// the batched path serves decode and small chunks.
    pub(crate) fn linear_resident(
        &mut self,
        linear: &Linear,
        input: &Span,
        rows: usize,
    ) -> Result<Span, String> {
        let slot = linear.slot.as_ref().ok_or_else(|| {
            format!(
                "Batched linear '{}' requires a resident weight (Ant VRAM bucket).",
                linear.name
            )
        })?;
        if rows == 0 || rows > 64 {
            return Err(format!(
                "Batched linear '{}' supports 1..=64 rows; received {rows}.",
                linear.name
            ));
        }
        let m = rows;
        let k = linear.input_size;
        let n = linear.output_size;
        let output = self.alloc_f32(m * n)?;
        let groups_x = ceil_div(n, 16);
        let groups_y = ceil_div(m, 16);
        let input_span = input.clone();
        let output_span = output.clone();
        let weight_span = Span {
            device: std::ptr::null_mut(),
            handle: slot.handle,
            host: std::ptr::null_mut(),
            bytes: 0,
        };
        match &linear.weight {
            WeightData::BF16(_) => {
                let parameters = [m as u32, k as u32, n as u32, 1u32];
                self.dispatch(
                    PIPELINE_MATMUL_BF16,
                    &parameters,
                    [
                        input_span,
                        weight_span,
                        Span::empty(),
                        Span::empty(),
                        Span::empty(),
                    ],
                    [
                        Span::empty(),
                        Span::empty(),
                        output_span,
                        Span::empty(),
                        Span::empty(),
                    ],
                    groups_x,
                    groups_y,
                )?;
            }
            WeightData::Quantized(buffer) => {
                let ops = precision::vulkan_ops_for_buffer(buffer.as_ref()).ok_or_else(|| {
                    format!(
                        "Quantization format '{}' has no Vulkan operator table.",
                        buffer.format_id()
                    )
                })?;
                let parameters = [
                    m as u32,
                    k as u32,
                    n as u32,
                    buffer.row_bytes().try_into().unwrap_or(u32::MAX),
                ];
                self.dispatch(
                    PIPELINE_MATMUL_QUANT_BASE + ops.weight_format,
                    &parameters,
                    [
                        input_span,
                        weight_span,
                        Span::empty(),
                        Span::empty(),
                        Span::empty(),
                    ],
                    [
                        Span::empty(),
                        Span::empty(),
                        output_span,
                        Span::empty(),
                        Span::empty(),
                    ],
                    groups_x,
                    groups_y,
                )?;
            }
            _ => {
                return Err(format!(
                    "Batched linear '{}' supports resident BF16 or quantized weights only.",
                    linear.name
                ));
            }
        }
        Ok(output)
    }

    /// Adds `bias` per `period` lanes to a matmul output when the linear
    /// carries one; otherwise returns the input span unchanged.
    pub(crate) fn linear_bias(
        &mut self,
        linear: &Linear,
        values: &Span,
        rows: usize,
    ) -> Result<Span, String> {
        match &linear.bias {
            Some(bias) => {
                self.bias_add(values, bias, rows * linear.output_size, linear.output_size)
            }
            None => Ok(values.clone()),
        }
    }
}
