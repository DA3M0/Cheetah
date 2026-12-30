//! Q6 row-wise int6 quantization operators (the registered `q6` format).
//!
//! Buffer layout (shared by the streaming and resident paths and the CPU
//! gemv): a head of `rows` f32 row scales (raw bits) followed by the
//! row-major int6 payloads, each row packing 8 codes into 6 bytes
//! (48 bits = 8 × 6) and padded to a multiple of 6 bytes so code groups
//! never straddle rows.
//!
//! ```text
//! offset  0                head: rows × 4 B — f32 scale per OUTPUT row
//!                          (little-endian f32 bits, one word per row)
//! offset  rows*4           payloads: rows rows of `row_bytes` bytes each,
//!                          row_bytes = (cols + 7) / 8 * 6 padded to a
//!                          multiple of four bytes — eight 6-bit codes per
//!                          6-byte group, little-endian bit order (code i of
//!                          a group: bits [i*6, i*6+6) of the group's
//!                          48-bit little-endian value), the tail group
//!                          zero-padded; the 4-byte row alignment keeps
//!                          every u32 word index inside one row (the vulkan
//!                          shader contract)
//! ```
//!
//! Numerics: per-row symmetric quantization — `scale = max|w| / 31`, codes
//! clamped to ±31 (reserving -32 so the two's-complement sign extension is
//! uniform), dequant `scale * code`. The error is bounded by half a code
//! (±scale/2 = ±max|w|/62) — half the q8 error at 75% of the q8 footprint
//! (6/8 bytes per weight). A zero row keeps `scale = 1.0` (codes all zero,
//! dequant exactly 0) instead of dividing by zero.
//!
//! Compute contract: operators work from the quantized representation —
//! codes are unpacked as int6, sign-extended, and multiplied by the row
//! scale; the weights are never bulk-dequantized into another storage
//! width.

use super::PrecisionBuffer;
use std::sync::Arc;

pub(crate) struct Q6Matrix {
    rows: usize,
    cols: usize,
    buffer: Arc<[u8]>,
}

impl Q6Matrix {
    /// Unpacks one 6-bit code from the payload: the code `index` of a group
    /// lives at the bit offset `index * 6` of the group's 6 little-endian
    /// bytes — assembled from the two bytes that span it, then
    /// sign-extended from 6 bits.
    fn code(&self, row: usize, col: usize) -> i32 {
        let group = col / 8;
        let lane = col % 8;
        let bit = lane * 6;
        let base = self.rows * 4 + row * self.row_bytes() + group * 6;
        // Assemble the 16-bit window spanning this code (at most 2 bytes).
        let shift = bit % 8;
        let lo = self.buffer[base + bit / 8] as u32;
        // The 6-bit code spans into the next byte only when the intra-byte
        // shift exceeds 2; reading the high byte unconditionally walks past
        // the group for the last lanes.
        let hi = if shift > 2 {
            self.buffer[base + bit / 8 + 1] as u32
        } else {
            0
        };
        let value = ((lo | (hi << 8)) >> shift) & 0x3f;
        // Sign-extend from 6 bits (the codes are -31..31; 32..63 are the
        // two's-complement negatives).
        if value & 0x20 != 0 {
            value as i32 - 64
        } else {
            value as i32
        }
    }
}

impl PrecisionBuffer for Q6Matrix {
    /// The registered format id: always `"q6"` for this buffer type.
    fn format_id(&self) -> &'static str {
        "q6"
    }

    /// Matmul output features (`n`): one quantized row per output channel.
    fn rows(&self) -> usize {
        self.rows
    }

    /// Matmul reduction width (`k`): elements per quantized row.
    fn cols(&self) -> usize {
        self.cols
    }

    /// The complete buffer: f32 scale head + packed int6 payloads.
    fn buffer(&self) -> &[u8] {
        &self.buffer
    }

    /// Padded per-row byte stride of the packed payloads (padded to a
    /// multiple of four bytes — the alignment the vulkan shader's u32 word
    /// reads and the C `row_bytes` validation require).
    fn row_bytes(&self) -> usize {
        row_stride(self.cols)
    }

    /// Dequantized element value: `row_scale * code` (tests and diagnostics).
    fn dequant_value(&self, row: usize, col: usize) -> f32 {
        let scale = f32::from_le_bytes([
            self.buffer[row * 4],
            self.buffer[row * 4 + 1],
            self.buffer[row * 4 + 2],
            self.buffer[row * 4 + 3],
        ]);
        scale * self.code(row, col) as f32
    }
}

/// The padded per-row payload stride: 8 codes per 6-byte group, padded to a
/// multiple of four bytes — the alignment the vulkan shader's u32 word reads
/// (and the C `row_bytes` validation) require.
pub(crate) fn row_stride(cols: usize) -> usize {
    ((cols + 7) / 8 * 6 + 3) / 4 * 4
}

/// Row-wise symmetric int6 quantization: scale = max|w| / 31 per row.
///
/// The input is the row-major weight matrix in f32 — the executor flattens
/// whatever storage precision the checkpoint carries through
/// `WeightData::value` before calling (the quantize step itself is the only
/// place precision is intentionally lost). Steps per row:
/// 1. scan the row for `max|w|`;
/// 2. `scale = max|w| / 31` (or 1.0 for an all-zero row) — one code step
///    equals `scale`, so the quantized range covers exactly ±max|w|;
/// 3. write the scale's f32 bits into the head at `row * 4`;
/// 4. round every value to a code: `(w / scale).round()` clamped to ±31,
///    packed 8 codes per 6-byte group in little-endian bit order.
///
/// The padding bytes stay zero from the `vec!` initialization — the gemv
/// reads only `cols` codes, so the tail group is never fully interpreted.
pub(crate) fn quantize(
    values: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Arc<dyn PrecisionBuffer>, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or("Q6 quantization size overflow")?;
    if values.len() != expected {
        return Err(format!(
            "Q6 quantization expected {expected} elements, found {}.",
            values.len()
        ));
    }
    let row_bytes = row_stride(cols);
    let mut buffer = vec![0u8; rows * 4 + rows * row_bytes];
    for row in 0..rows {
        let start = row * cols;
        let max_abs = values[start..start + cols]
            .iter()
            .fold(0f32, |acc, value| acc.max(value.abs()));
        let scale = if max_abs > 0.0 { max_abs / 31.0 } else { 1.0 };
        let scale_base = row * 4;
        buffer[scale_base..scale_base + 4].copy_from_slice(&scale.to_le_bytes());
        for (col, value) in values[start..start + cols].iter().enumerate() {
            let quantized = (value / scale).round().clamp(-31.0, 31.0) as i32 & 0x3f;
            let group = col / 8;
            let lane = col % 8;
            let bit = lane * 6;
            let base = rows * 4 + row * row_bytes + group * 6;
            // Read-modify-write the two bytes that span this code: the
            // low byte carries (8 - shift) bits, the high byte the rest.
            let shift = (bit % 8) as u32;
            let low_bits = (8 - shift).min(6);
            let low_mask = ((1u32 << low_bits) - 1) << shift;
            let low_value = ((quantized as u32) & ((1u32 << low_bits) - 1)) << shift;
            let lo_byte = &mut buffer[base + bit / 8];
            *lo_byte = (*lo_byte & !low_mask as u8) | (low_value as u8);
            let high_bits = 6 - low_bits;
            if high_bits > 0 {
                let high_mask = (1u32 << high_bits) - 1;
                let high_value = ((quantized as u32) >> low_bits) & high_mask;
                let hi_byte = &mut buffer[base + bit / 8 + 1];
                *hi_byte = (*hi_byte & !high_mask as u8) | (high_value as u8);
            }
        }
    }
    Ok(Arc::new(Q6Matrix {
        rows,
        cols,
        buffer: buffer.into(),
    }))
}

/// Upload the quantized buffer into the Ant resident bucket; `None` keeps the
/// per-step streaming path (e.g. an oversized upload). `row_bytes` is the
/// padded per-row stride the resident matmul validates against.
///
/// Same contract as `q4::upload`; the C side records format code q6 = 6 in
/// the resident record and the resident matmul dispatches the q6 pipeline
/// through the format table.
#[cfg(feature = "vulkan")]
pub(crate) fn upload(buffer: &[u8], row_bytes: usize) -> Option<u64> {
    cheetah::native::vulkan::weight_upload_q6(buffer, row_bytes as u32)
}

/// Host-streaming q6 matmul: the whole quantized buffer (scale head + packed
/// rows) stages in one pass — 75% of the q8 footprint at half its error.
///
/// `k` is the reduction width (input features), `n` the output features;
/// the expected buffer length is `n * 4` scale bytes plus `n * row_stride(k)`
/// payload bytes — validated here and inside the C entry point. The row
/// stride is derived from `k` on both sides (`row_stride`), so a Rust/C
/// drift fails loudly at the length check instead of corrupting reads.
#[cfg(feature = "vulkan")]
pub(crate) fn matmul_streaming(
    input: &[f32],
    buffer: &[u8],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    let row_bytes = row_stride(k);
    let expected = n * 4 + n * row_bytes;
    if buffer.len() != expected {
        return Err(format!(
            "Vulkan q6 matmul expected {expected} weight bytes, received {}.",
            buffer.len()
        ));
    }
    cheetah::native::vulkan::matmul_q6_transposed(input, buffer, n, k, m, k, n)
}

/// Ant resident q6 matmul: the quantized weight buffer stays bound on the
/// GPU behind `handle` (from `upload`); only activations and outputs pass
/// through the pool.
#[cfg(feature = "vulkan")]
pub(crate) fn matmul_resident(
    handle: u64,
    input: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    cheetah::native::vulkan::matmul_q6_transposed_resident(handle, input, m, k, n)
}

/// `y = W·x` over the quantized buffer: int6 codes × per-row scale, f32
/// accumulate — the same math the q6 shader will perform.
///
/// The unpack: 8 codes per 6-byte group, little-endian bit order — per
/// code, assemble the 16-bit window spanning its 6 bits from the two
/// covering bytes, shift, mask, sign-extend.
pub(crate) fn gemv(weight: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    let row_bytes = row_stride(cols);
    for (row, y_row) in y.iter_mut().enumerate() {
        let scale = f32::from_le_bytes([
            weight[row * 4],
            weight[row * 4 + 1],
            weight[row * 4 + 2],
            weight[row * 4 + 3],
        ]);
        let payload = &weight[rows * 4 + row * row_bytes..];
        let mut acc = 0.0f32;
        for (col, x_value) in x.iter().enumerate() {
            let group = col / 8;
            let lane = col % 8;
            let bit = lane * 6;
            let shift = (bit % 8) as u32;
            let lo = payload[group * 6 + bit / 8] as u32;
            let hi = if shift > 2 {
                payload[group * 6 + bit / 8 + 1] as u32
            } else {
                0
            };
            let value = ((lo | (hi << 8)) >> shift) & 0x3f;
            let code = if value & 0x20 != 0 {
                value as i32 - 64
            } else {
                value as i32
            };
            acc += code as f32 * x_value;
        }
        *y_row = acc * scale;
    }
}

/// Multi-token batched matmul over the quantized buffer (the prefill path):
/// per token, the gemv over the same packed rows.
pub(crate) fn gemm(weight: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) {
    for token in 0..n {
        let input = &x[token * cols..(token + 1) * cols];
        let out = &mut y[token * rows..(token + 1) * rows];
        gemv(weight, rows, cols, input, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quantized buffer length must match the layout contract (n f32
    /// scales plus n packed rows, 6-byte aligned per row).
    #[test]
    fn buffer_layout_matches_contract() {
        for (rows, cols) in [(3usize, 5usize), (8, 64), (2, 16), (4, 17)] {
            let values: Vec<f32> = (0..rows * cols)
                .map(|index| (index % 17) as f32 - 8.0)
                .collect();
            let buffer = quantize(&values, rows, cols).unwrap();
            let row_bytes = row_stride(cols);
            assert_eq!(buffer.buffer().len(), rows * 4 + rows * row_bytes);
            assert_eq!(buffer.rows(), rows);
            assert_eq!(buffer.cols(), cols);
            assert_eq!(buffer.element_count(), rows * cols);
            assert_eq!(buffer.row_bytes(), row_bytes);
        }
    }

    /// The row stride is 4-byte aligned for every width — the shader's u32
    /// word reads index rows by whole words, and the C `row_bytes` formula
    /// must agree bit for bit.
    #[test]
    fn row_stride_is_word_aligned() {
        for cols in [1usize, 5, 8, 9, 12, 16, 17, 31, 64, 96, 128] {
            let stride = row_stride(cols);
            assert_eq!(stride % 4, 0, "cols {cols}: stride {stride}");
            assert!(stride >= (cols + 7) / 8 * 6, "cols {cols}");
        }
    }

    /// Quantize/dequantize round-trip: each value lands within half a code
    /// step (scale/2) of its row, and the max-abs row drives the scale.
    #[test]
    fn quantize_round_trip_within_one_step() {
        let rows = 2usize;
        let cols = 9usize; // 9 codes: 2 groups (8 + 1) — the tail group covered
        let mut values = vec![0.25f32; rows * cols];
        values[cols] = -40.0; // row 1 max abs
        let buffer = quantize(&values, rows, cols).unwrap();
        let scale = |row: usize| {
            let base = row * 4;
            f32::from_le_bytes([
                buffer.buffer()[base],
                buffer.buffer()[base + 1],
                buffer.buffer()[base + 2],
                buffer.buffer()[base + 3],
            ])
        };
        assert!((scale(0) - 0.25 / 31.0).abs() < 1e-9);
        assert!((scale(1) - 40.0 / 31.0).abs() < 1e-9);
        for (index, value) in values.iter().enumerate() {
            let row = index / cols;
            let col = index % cols;
            let restored = buffer.dequant_value(row, col);
            let half_code = scale(row) / 2.0;
            assert!(
                (restored - value).abs() <= half_code + 1e-6,
                "value[{index}] {value} restored {restored} half-code {half_code}"
            );
        }
    }

    /// The group-boundary packing: codes 7/8 straddle the 6-byte group —
    /// the round-trip must survive the crossing.
    #[test]
    fn group_boundary_codes_round_trip() {
        let cols = 16usize; // 2 full groups
        let values: Vec<f32> = (0..cols)
            .map(|i| if i % 2 == 0 { 31.0 } else { -31.0 })
            .collect();
        let buffer = quantize(&values, 1, cols).unwrap();
        for col in 0..cols {
            let restored = buffer.dequant_value(0, col);
            assert!(
                (restored - values[col]).abs() < 1e-4,
                "col {col}: {restored} vs {}",
                values[col]
            );
        }
    }

    /// An element count mismatch is rejected before any buffer is built.
    #[test]
    fn quantize_rejects_size_mismatch() {
        let error = match quantize(&[0.0; 10], 3, 5) {
            Err(error) => error,
            Ok(_) => panic!("a size mismatch must be rejected"),
        };
        assert!(error.contains("expected 15 elements"), "{error}");
    }

    /// The gemv over the packed buffer equals the per-row dot of the
    /// dequantized weights (the unpack is the contract).
    #[test]
    fn gemv_matches_dequantized_dot() {
        let rows = 3usize;
        let cols = 11usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7 + 3) % 23) as f32 / 11.0 - 1.0)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 5) % 13) as f32 / 7.0 - 0.9)
            .collect();
        let buffer = quantize(&weights, rows, cols).unwrap();
        let mut y = vec![0.0f32; rows];
        gemv(buffer.buffer(), rows, cols, &x, &mut y);
        for row in 0..rows {
            let mut expected = 0.0f32;
            for col in 0..cols {
                expected += buffer.dequant_value(row, col) * x[col];
            }
            assert!(
                (y[row] - expected).abs() < 1e-5,
                "row {row}: {} vs {}",
                y[row],
                expected
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Declarative registration — this format's entry in the generated REGISTRY
// (build.rs scans src/chat/precision/ and splices every file there as a
// `<name>` module; adding a weight precision is adding one such file).
// ---------------------------------------------------------------------------

use super::{PrecisionBackend, PrecisionKind, PrecisionRegistration};

pub(crate) const REGISTRATION: PrecisionRegistration = PrecisionRegistration {
    id: "q6",
    label: "Q6 (row-wise int6)",
    kind: PrecisionKind::Quantized,
    // `CHEETAH_QUANT_Q6=1` quantizes linear projections to row-wise int6 at
    // load time — half the q8 error at 75% of the q8 footprint. Norms,
    // biases and the embedding stay in original precision.
    selector_env: Some("CHEETAH_QUANT_Q6"),
    backends: precision_backends(),
};

/// Backends registered for this format: the native CPU operators
/// (load-time quantize + int6×scale gemv) and the vulkan arm — the same
/// streaming/resident matmul + upload contract q8 and q4 carry (the Q6-KV
/// storage is a separate item behind its coherence gate).
// The Metal operator table (2.1.0): the kernel names this format's
// decode/prefill dispatch routes to (the shaders under
// substrate/metal/shaders/).
#[cfg(feature = "metal")]
const METAL: (&str, PrecisionBackend) = (
    "metal",
    PrecisionBackend::Metal(super::MetalOps {
        gemv: "gemv_q6_msl",
        matmul: "matmul_q6_msl",
    }),
);

const fn precision_backends() -> &'static [(&'static str, PrecisionBackend)] {
    #[cfg(all(feature = "vulkan", feature = "metal"))]
    {
        &[
            (
                "native",
                PrecisionBackend::Native(super::NativeOps {
                    quantize: Some(quantize),
                    gemv: gemv,
                    gemm: Some(gemm),
                }),
            ),
            (
                "vulkan",
                PrecisionBackend::Vulkan(super::VulkanOps {
                    quantize: Some(quantize),
                    matmul_streaming: matmul_streaming,
                    upload: Some(upload),
                    matmul_resident: Some(matmul_resident),
                    weight_format: 6,
                    shader_env: "CHEETAH_MATMUL_Q6_SPV",
                }),
            ),
            METAL,
        ]
    }
    #[cfg(all(feature = "vulkan", not(feature = "metal")))]
    {
        &[
            (
                "native",
                PrecisionBackend::Native(super::NativeOps {
                    quantize: Some(quantize),
                    gemv: gemv,
                    gemm: Some(gemm),
                }),
            ),
            (
                "vulkan",
                PrecisionBackend::Vulkan(super::VulkanOps {
                    quantize: Some(quantize),
                    matmul_streaming: matmul_streaming,
                    upload: Some(upload),
                    matmul_resident: Some(matmul_resident),
                    weight_format: 6,
                    shader_env: "CHEETAH_MATMUL_Q6_SPV",
                }),
            ),
        ]
    }
    #[cfg(all(not(feature = "vulkan"), feature = "metal"))]
    {
        &[
            (
                "native",
                PrecisionBackend::Native(super::NativeOps {
                    quantize: Some(quantize),
                    gemv: gemv,
                    gemm: Some(gemm),
                }),
            ),
            METAL,
        ]
    }
    #[cfg(all(not(feature = "vulkan"), not(feature = "metal")))]
    {
        &[
            (
                "native",
                PrecisionBackend::Native(super::NativeOps {
                    quantize: Some(quantize),
                    gemv: gemv,
                    gemm: Some(gemm),
                }),
            ),
        ]
    }
}
