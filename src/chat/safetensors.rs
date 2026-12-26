//! The standalone Safetensors reader for the ecosystem artifacts (LoRA
//! adapters, draft-head checkpoints) — a plain safetensors: 8-byte LE
//! header length + JSON name → {dtype, shape, data_offsets}. The
//! prepared-layout store has its own parser; the ecosystem files are
//! standalone artifacts, so this reader stays standalone too.

use crate::chat::native::store::WeightDType;
use serde_json::Value;

pub(crate) type Tensor = (WeightDType, Vec<usize>, Vec<u8>);

pub(crate) fn parse_safetensors(data: &[u8]) -> Result<Vec<(String, Tensor)>, String> {
    if data.len() < 8 {
        return Err("the safetensors file is shorter than its header prefix.".into());
    }
    let header_len = usize::try_from(u64::from_le_bytes(data[..8].try_into().unwrap()))
        .map_err(|_| "the safetensors header exceeds the addressable size.".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .filter(|end| *end <= data.len())
        .ok_or_else(|| "the safetensors header extends beyond the file.".to_string())?;
    let header: Value = serde_json::from_slice(&data[8..header_end])
        .map_err(|error| format!("invalid safetensors header: {error}"))?;
    let header = header
        .as_object()
        .ok_or_else(|| "the safetensors header is not an object.".to_string())?;
    let mut tensors = Vec::new();
    for (name, entry) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tensor `{name}` has no dtype."))?;
        let dtype = match dtype_str {
            "F32" => WeightDType::F32,
            "F16" => WeightDType::F16,
            "BF16" => WeightDType::Bf16,
            other => {
                return Err(format!(
                    "tensor `{name}` has unsupported dtype `{other}` (F32/F16/BF16 only)."
                ));
            }
        };
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("tensor `{name}` has no shape."))?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize).unwrap_or_default())
            .collect();
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .ok_or_else(|| format!("tensor `{name}` has no data_offsets."))?;
        let (start, end) = match (offsets.first(), offsets.get(1)) {
            (Some(start), Some(end)) => (
                usize::try_from(*start).unwrap_or(usize::MAX),
                usize::try_from(*end).unwrap_or(usize::MAX),
            ),
            _ => return Err(format!("tensor `{name}` has malformed data_offsets.")),
        };
        if end < start || 8 + header_len + end > data.len() {
            return Err(format!("tensor `{name}` data_offsets exceed the file."));
        }
        tensors.push((
            name.clone(),
            (
                dtype,
                shape,
                data[8 + header_len + start..8 + header_len + end].to_vec(),
            ),
        ));
    }
    Ok(tensors)
}
