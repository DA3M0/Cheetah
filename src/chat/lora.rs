//! LoRA adapter loading and the runtime low-rank branch.
//!
//! A LoRA adapter is a pair of small matrices per adapted projection:
//! `y = base(x) + scale · B·(A·x)` — the base weight stays untouched
//! (lossless: no re-quantization, no merge), the low-rank branch computes
//! in f32 and adds to the output. The branch costs ~1% of decode (two
//! small GEMVs per adapted projection against the full base GEMV) and a
//! few MB of resident f32.
//!
//! The format is the ecosystem's: a PEFT adapter directory —
//! `adapter_config.json` (`r`, `lora_alpha`, `target_modules`) plus
//! `adapter_model.safetensors` whose keys follow the PEFT convention
//! `base_model.model.<unit path>.lora_{A,B}.weight`. The loader maps
//! those keys to cheetah's unit ids by stripping the PEFT prefix and the
//! `.lora_{A,B}.weight` suffix, so an adapter applies wherever the
//! toolbox's linear dispatch hits the same unit name — name-driven and
//! family-free (the adapter's `target_modules` only filters which keys
//! load).
//!
//! Configuration: `CHEETAH_LORA=<adapter directory>` (the engine's
//! documented env configuration axis, like the quant selectors). The
//! adapter set loads once into a process-wide slot when the first
//! toolbox opens — the quantized-buffer table's sharing precedent. The
//! per-tenant binding arrives with the multi-model serve work.

use crate::chat::native::ops::dequant_values;
use crate::chat::native::store::WeightDType;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// One adapted projection: `y += scale · B·(A·x)` with the low-rank
/// branch held in f32 regardless of the adapter file's stored dtype.
#[derive(Clone, Debug)]
pub(crate) struct AdapterBranch {
    /// The down projection, row-major `[r, in_dim]`.
    pub(crate) a: Vec<f32>,
    /// The up projection, row-major `[out_dim, r]`.
    pub(crate) b: Vec<f32>,
    pub(crate) r: usize,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    /// `lora_alpha / r` — the PEFT scaling convention.
    pub(crate) scale: f32,
}

/// The loaded adapter set, keyed by the base unit id the branch applies
/// to (the cheetah unit name including the `.weight` suffix, byte-for-byte
/// the id the toolbox's linear dispatch receives).
#[derive(Clone, Debug, Default)]
pub(crate) struct AdapterSet {
    branches: HashMap<String, AdapterBranch>,
}

impl AdapterSet {
    pub(crate) fn get(&self, unit: &str) -> Option<&AdapterBranch> {
        self.branches.get(unit)
    }

    pub(crate) fn len(&self) -> usize {
        self.branches.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }

    /// Test constructor: hand-built branches keyed by unit id.
    #[cfg(test)]
    pub(crate) fn from_branches(branches: Vec<(String, AdapterBranch)>) -> Self {
        Self {
            branches: branches.into_iter().collect(),
        }
    }

    /// Load a PEFT adapter directory: `adapter_config.json` for the rank,
    /// alpha and target modules, `adapter_model.safetensors` for the A/B
    /// pairs. Fails loudly on a missing file, an unparseable config, an
    /// unpaired A/B matrix or a rank inconsistency.
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let config_path = dir.join("adapter_config.json");
        let config_text = std::fs::read_to_string(&config_path)
            .map_err(|error| format!("LoRA: cannot read {}: {error}", config_path.display()))?;
        let config: Value = serde_json::from_str(&config_text)
            .map_err(|error| format!("LoRA: invalid {}: {error}", config_path.display()))?;
        let r = config.get("r").and_then(Value::as_u64).ok_or_else(|| {
            "LoRA: adapter_config.json is missing the integer field `r`.".to_string()
        })? as usize;
        if r == 0 {
            return Err("LoRA: adapter rank `r` must be positive.".into());
        }
        let alpha = config
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                "LoRA: adapter_config.json is missing the numeric field `lora_alpha`.".to_string()
            })? as f32;
        let scale = alpha / r as f32;
        let target_modules: Option<Vec<String>> = config
            .get("target_modules")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            });

        let weights_path = dir.join("adapter_model.safetensors");
        let data = std::fs::read(&weights_path)
            .map_err(|error| format!("LoRA: cannot read {}: {error}", weights_path.display()))?;
        let tensors = parse_safetensors(&data)?;

        // Group the PEFT keys by base unit. A key looks like
        // `[base_model.model.]<unit path without .weight>.lora_{A,B}.weight`.
        struct Pair {
            a: Option<Vec<f32>>,
            b: Option<Vec<f32>>,
        }
        let mut pairs: HashMap<String, Pair> = HashMap::new();
        for (key, (dtype, shape, values)) in &tensors {
            let Some(rest) = key.strip_prefix("base_model.model.") else {
                return Err(format!(
                    "LoRA: unexpected key `{key}` — PEFT adapter keys must start with `base_model.model.`."
                ));
            };
            let suffix = if rest.ends_with(".lora_A.weight") {
                "A"
            } else if rest.ends_with(".lora_B.weight") {
                "B"
            } else {
                return Err(format!(
                    "LoRA: unexpected key `{key}` — expected a `.lora_A.weight` or `.lora_B.weight` tensor."
                ));
            };
            let base_unit = rest
                .strip_suffix(&format!(".lora_{suffix}.weight"))
                .expect("suffix just checked");
            let module = base_unit.rsplit('.').next().unwrap_or_default().to_owned();
            if let Some(targets) = &target_modules {
                if !targets.iter().any(|t| t == &module) {
                    continue; // declared outside target_modules — skip silently
                }
            }
            let values = dequant_values(values, *dtype, values.len() / dtype.element_size());
            let pair = pairs
                .entry(base_unit.to_owned())
                .or_insert(Pair { a: None, b: None });
            match suffix {
                "A" => pair.a = Some(values),
                _ => pair.b = Some(values),
            }
        }

        let mut branches = HashMap::new();
        for (base_unit, pair) in pairs {
            let (Some(a), Some(b)) = (pair.a, pair.b) else {
                return Err(format!(
                    "LoRA: unit `{base_unit}` has an unpaired lora_A/lora_B matrix."
                ));
            };
            // PEFT convention: lora_A is `[r, in]`, lora_B is `[out, r]` —
            // both flat, so the dims derive by division and must divide
            // evenly; the rank cannot exceed either dimension.
            let in_dim = a.len() / r;
            let out_dim = b.len() / r;
            if a.len() != r * in_dim || b.len() != r * out_dim || r > in_dim || r > out_dim {
                return Err(format!(
                    "LoRA: unit `{base_unit}` shapes are inconsistent with rank {r}."
                ));
            }
            branches.insert(
                format!("{base_unit}.weight"),
                AdapterBranch {
                    a,
                    b,
                    r,
                    in_dim,
                    out_dim,
                    scale,
                },
            );
        }
        if branches.is_empty() {
            return Err(
                "LoRA: the adapter carries no matrices for its declared target modules.".into(),
            );
        }
        Ok(Self { branches })
    }
}

/// Add the low-rank branch in place: `y += scale · B·(A·x)`. The branch
/// computes in f32 regardless of the base weight's storage precision, so
/// a quantized base + the adapter stays lossless on the adapter side.
pub(crate) fn apply(branch: &AdapterBranch, x: &[f32], y: &mut [f32]) -> Result<(), String> {
    if x.len() != branch.in_dim || y.len() != branch.out_dim {
        return Err(format!(
            "LoRA: adapter shape {}x{} does not match the linear's {}x{}.",
            branch.out_dim,
            branch.in_dim,
            y.len(),
            x.len()
        ));
    }
    let dot = crate::chat::native::ops::dot_f32;
    // ax = A·x — r small dots.
    let ax: Vec<f32> = (0..branch.r)
        .map(|i| dot(&branch.a[i * branch.in_dim..(i + 1) * branch.in_dim], x))
        .collect();
    // y += scale · B·ax — out_dim small dots against the r-vector.
    for (i, y_i) in y.iter_mut().enumerate() {
        *y_i += branch.scale * dot(&branch.b[i * branch.r..(i + 1) * branch.r], &ax);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The configuration axis: `CHEETAH_LORA=<adapter directory>` — the same
// documented env mechanism as the quant selectors and the KV mode.
// ---------------------------------------------------------------------------

/// Read `CHEETAH_LORA` and load the adapter set; `None` when the variable
/// is absent. Called once per toolbox open — the set is a few MB and the
/// load is one file read. A configured adapter that fails to load is a
/// fatal configuration error (the C substrate's fatal-init class): the
/// engine must not silently run without an explicitly requested adapter.
pub(crate) fn from_env() -> Option<AdapterSet> {
    let dir = std::env::var("CHEETAH_LORA").ok()?;
    match AdapterSet::open(Path::new(&dir)) {
        Ok(set) => {
            eprintln!(
                "cheetah: LoRA adapter loaded from `{dir}` ({} adapted units)",
                set.len()
            );
            Some(set)
        }
        Err(error) => {
            eprintln!("cheetah: CHEETAH_LORA `{dir}` failed to load: {error}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// The minimal Safetensors reader for the adapter file (a plain
// safetensors: 8-byte LE header length + JSON name → {dtype, shape,
// data_offsets}). The prepared-layout store has its own parser; the
// adapter file is a standalone ecosystem artifact, so this reader stays
// standalone too.
// ---------------------------------------------------------------------------

type Tensor = (WeightDType, Vec<usize>, Vec<u8>);

fn parse_safetensors(data: &[u8]) -> Result<Vec<(String, Tensor)>, String> {
    if data.len() < 8 {
        return Err("LoRA: the safetensors file is shorter than its header prefix.".into());
    }
    let header_len = usize::try_from(u64::from_le_bytes(data[..8].try_into().unwrap()))
        .map_err(|_| "LoRA: the safetensors header exceeds the addressable size.".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .filter(|end| *end <= data.len())
        .ok_or_else(|| "LoRA: the safetensors header extends beyond the file.".to_string())?;
    let header: Value = serde_json::from_slice(&data[8..header_end])
        .map_err(|error| format!("LoRA: invalid safetensors header: {error}"))?;
    let header = header
        .as_object()
        .ok_or_else(|| "LoRA: the safetensors header is not an object.".to_string())?;
    let mut tensors = Vec::new();
    for (name, entry) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("LoRA: tensor `{name}` has no dtype."))?;
        let dtype = match dtype_str {
            "F32" => WeightDType::F32,
            "F16" => WeightDType::F16,
            "BF16" => WeightDType::Bf16,
            other => {
                return Err(format!(
                    "LoRA: tensor `{name}` has unsupported dtype `{other}` (F32/F16/BF16 only)."
                ));
            }
        };
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("LoRA: tensor `{name}` has no shape."))?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize).unwrap_or_default())
            .collect();
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .ok_or_else(|| format!("LoRA: tensor `{name}` has no data_offsets."))?;
        let (start, end) = match (offsets.first(), offsets.get(1)) {
            (Some(start), Some(end)) => (
                usize::try_from(*start).unwrap_or(usize::MAX),
                usize::try_from(*end).unwrap_or(usize::MAX),
            ),
            _ => return Err(format!("LoRA: tensor `{name}` has malformed data_offsets.")),
        };
        if end < start || 8 + header_len + end > data.len() {
            return Err(format!(
                "LoRA: tensor `{name}` data_offsets exceed the file."
            ));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a f32 safetensors in memory: name → (shape, values).
    fn write_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut entries = String::from("{");
        let mut payload = Vec::new();
        for (index, (name, shape, values)) in tensors.iter().enumerate() {
            let start = payload.len();
            payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            if index > 0 {
                entries.push(',');
            }
            let shape_json: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            entries.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                shape_json.join(","),
                start,
                payload.len()
            ));
        }
        entries.push('}');
        let header = entries.as_bytes();
        let mut out = Vec::new();
        out.extend((header.len() as u64).to_le_bytes());
        out.extend(header);
        out.extend(payload);
        out
    }

    fn peft_key(path: &str, half: &str) -> String {
        format!("base_model.model.{path}.lora_{half}.weight")
    }

    fn sample_set() -> AdapterSet {
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("cheetah-lora-test-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = serde_json::json!({
            "r": 4,
            "lora_alpha": 8.0,
            "target_modules": ["q_proj"],
        });
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        // A is [r, in] = [4, 6], B is [out, r] = [6, 4].
        let a: Vec<f32> = (0..24).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..24).map(|i| (i % 5) as f32 - 2.0).collect();
        let data = write_safetensors(&[
            (
                &peft_key("model.layers.0.self_attn.q_proj", "A"),
                &[4, 6],
                &a,
            ),
            (
                &peft_key("model.layers.0.self_attn.q_proj", "B"),
                &[6, 4],
                &b,
            ),
        ]);
        std::fs::write(dir.join("adapter_model.safetensors"), data).unwrap();
        AdapterSet::open(&dir).unwrap()
    }

    /// The PEFT keys map to cheetah unit ids: the `base_model.model.`
    /// prefix strips, the `.lora_{A,B}.weight` suffix becomes `.weight`,
    /// and `target_modules` filters non-declared modules away.
    #[test]
    fn peft_keys_map_to_cheetah_unit_ids() {
        let set = sample_set();
        assert_eq!(set.len(), 1);
        assert!(set.get("model.layers.0.self_attn.q_proj.weight").is_some());
        assert!(set.get("model.layers.0.self_attn.k_proj.weight").is_none());
    }

    /// The low-rank branch equals the scalar reference `y + (alpha/r) ·
    /// B·(A·x)` element for element.
    #[test]
    fn low_rank_branch_matches_scalar_reference() {
        let set = sample_set();
        let branch = set.get("model.layers.0.self_attn.q_proj.weight").unwrap();
        let x: Vec<f32> = (0..6).map(|i| (i as f32 * 0.5 - 1.0).sin()).collect();
        let mut y: Vec<f32> = (0..6).map(|i| i as f32 * 0.25).collect();
        let base = y.clone();
        apply(branch, &x, &mut y).unwrap();
        // The scalar reference: ax = A·x (the r-vector), then
        // delta_i = B[i]·ax.
        let ax: Vec<f32> = (0..4)
            .map(|k| (0..6).map(|j| branch.a[k * 6 + j] * x[j]).sum())
            .collect();
        for i in 0..6 {
            let delta: f32 = (0..4).map(|j| branch.b[i * 4 + j] * ax[j]).sum();
            let expected = base[i] + branch.scale * delta;
            assert!(
                (y[i] - expected).abs() < 1e-5,
                "row {i}: {} vs {expected}",
                y[i]
            );
        }
    }

    /// A zero A-matrix is the lossless identity: the output equals the
    /// base linear bit for bit.
    #[test]
    fn zero_adapter_is_lossless() {
        let mut branch = sample_set()
            .get("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .clone();
        branch.a.iter_mut().for_each(|v| *v = 0.0);
        let x = [0.5f32; 6];
        let mut y = [1.25f32; 6];
        let base = y;
        apply(&branch, &x, &mut y).unwrap();
        assert_eq!(y, base);
    }

    /// A shape mismatch between the adapter and the linear fails loudly.
    #[test]
    fn mismatched_dims_fail_loudly() {
        let set = sample_set();
        let branch = set.get("model.layers.0.self_attn.q_proj.weight").unwrap();
        let error = apply(branch, &[0.0; 5], &mut [0.0; 6]).unwrap_err();
        assert!(error.contains("does not match"), "{error}");
    }

    /// The scale is exactly `lora_alpha / r`.
    #[test]
    fn scale_is_alpha_over_r() {
        let set = sample_set();
        let branch = set.get("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert!((branch.scale - 2.0).abs() < 1e-6);
    }

    /// An unpaired matrix (lora_B without lora_A) fails loudly.
    #[test]
    fn unpaired_matrices_fail_loudly() {
        let dir =
            std::env::temp_dir().join(format!("cheetah-lora-unpaired-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("adapter_config.json"),
            r#"{"r": 4, "lora_alpha": 8.0}"#,
        )
        .unwrap();
        let b: Vec<f32> = vec![0.0; 24];
        let data = write_safetensors(&[(
            &peft_key("model.layers.0.self_attn.q_proj", "B"),
            &[6, 4],
            &b,
        )]);
        std::fs::write(dir.join("adapter_model.safetensors"), data).unwrap();
        let error = AdapterSet::open(&dir).unwrap_err();
        assert!(error.contains("unpaired"), "{error}");
    }
}
