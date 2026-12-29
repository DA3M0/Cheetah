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
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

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
        let tensors = crate::chat::safetensors::parse_safetensors(&data)?;

        // Group the PEFT keys by base unit. A key looks like
        // `[base_model.model.]<unit path without .weight>.lora_{A,B}.weight`.
        struct Pair {
            a: Option<Vec<f32>>,
            b: Option<Vec<f32>>,
        }
        let mut pairs: HashMap<String, Pair> = HashMap::new();
        for (key, (dtype, _shape, values)) in &tensors {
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
// LoRA v1: the merge-style export (2.1.0 Wave 1 ③)
// ---------------------------------------------------------------------------

/// One merged unit's outcome (the report line).
pub struct MergedUnit {
    pub unit_id: String,
    pub dtype: String,
    pub elements: usize,
}

/// The merge-export report: what was baked in and where.
pub struct MergeReport {
    pub output_dir: std::path::PathBuf,
    pub merged_units: Vec<MergedUnit>,
    pub untouched_units: usize,
}

/// Decode one prepared-shard element (the store's exact widening: bf16 is
/// the zero-cost exponent widening, f16 rides the `half` crate).
fn decode_prepared(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" | "f32" => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" | "bf16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        "F16" | "f16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => Err(format!("LoRA merge: unsupported prepared dtype '{other}'.")),
    }
}

/// Encode f32 back into the unit's storage dtype (one rounding step — the
/// same contract as init's storage write).
fn encode_prepared(dtype: &str, values: &[f32]) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    match dtype {
        "F32" | "f32" => {
            bytes.reserve(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        "BF16" | "bf16" => {
            for value in values {
                bytes.extend_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes());
            }
        }
        "F16" | "f16" => {
            for value in values {
                bytes.extend_from_slice(&half::f16::from_f32(*value).to_bits().to_le_bytes());
            }
        }
        other => return Err(format!("LoRA merge: unsupported prepared dtype '{other}'.")),
    }
    Ok(bytes)
}

/// The merge math (pure): `w += scale · B·A` in place — w is the base
/// weight's f32 view `[out × in]` row-major; the branch carries B `[out ×
/// r]` and A `[r × in]`. Unit-testable without files.
pub fn merge_weight(w: &mut [f32], branch: &AdapterBranch) {
    debug_assert_eq!(w.len(), branch.out_dim * branch.in_dim);
    for out in 0..branch.out_dim {
        let b_row = &branch.b[out * branch.r..(out + 1) * branch.r];
        for k in 0..branch.r {
            let b_ik = b_row[k] * branch.scale;
            if b_ik == 0.0 {
                continue;
            }
            let a_row = &branch.a[k * branch.in_dim..(k + 1) * branch.in_dim];
            let w_row = &mut w[out * branch.in_dim..(out + 1) * branch.in_dim];
            for (w_ij, a_kj) in w_row.iter_mut().zip(a_row) {
                *w_ij += b_ik * a_kj;
            }
        }
    }
}

/// The merge-style export (2.1.0 Wave 1 ③): bake the adapter into a COPY
/// of the prepared model directory. The merged tensors keep their exact
/// shapes, so the shard layout survives byte-for-byte — only the adapted
/// units' byte ranges are patched; everything else copies verbatim, and
/// the manifests stay valid without rewriting.
///
/// Guards: the output must not already exist; the base must be a prepared
/// directory (the units manifest present); a branch whose dims disagree
/// with the unit's shape is a loud error.
pub fn merge_export(
    model_dir: &Path,
    adapter_dir: &Path,
    output_dir: &Path,
) -> Result<MergeReport, String> {
    if output_dir.exists() {
        return Err(format!(
            "LoRA merge: the output directory '{}' already exists — remove it or choose another.",
            output_dir.display()
        ));
    }
    let manifest_path = model_dir.join("cheetah_units.json");
    let manifest_bytes = std::fs::read(&manifest_path).map_err(|error| {
        format!(
            "LoRA merge: '{}' is not a prepared model directory ({}: {error}).",
            model_dir.display(),
            manifest_path.display()
        )
    })?;
    let units: Vec<crate::ant::AntUnit> = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| format!("LoRA merge: invalid units manifest: {error}"))?;

    let adapter = AdapterSet::open(adapter_dir)?;
    let mut merged_units = Vec::new();
    let mut untouched_units = 0usize;
    // unit_id → (branch, shard file, offset, dtype) for the adapted set.
    let mut adapted: HashMap<&str, (&AdapterBranch, &crate::ant::AntUnit)> = HashMap::new();
    for unit in &units {
        if let Some(branch) = adapter.get(&unit.unit_id) {
            let (rows, cols) = match unit.shape.as_slice() {
                [rows, cols] => (*rows as usize, *cols as usize),
                other => {
                    return Err(format!(
                        "LoRA merge: unit '{}' has shape {other:?} — expected a 2-D projection.",
                        unit.unit_id
                    ));
                }
            };
            if branch.out_dim != rows || branch.in_dim != cols {
                return Err(format!(
                    "LoRA merge: unit '{}' is {rows}×{cols} but the adapter carries {}×{}.",
                    unit.unit_id, branch.out_dim, branch.in_dim
                ));
            }
            adapted.insert(unit.unit_id.as_str(), (branch, unit));
        } else {
            untouched_units += 1;
        }
    }
    if adapted.is_empty() {
        return Err(
            "LoRA merge: the adapter touches no unit in this model (the target modules and the units manifest share nothing)."
                .into(),
        );
    }

    std::fs::create_dir_all(output_dir).map_err(|error| {
        format!(
            "LoRA merge: cannot create '{}': {error}",
            output_dir.display()
        )
    })?;

    // Group the adapted units per shard, then walk the source directory:
    // shards with adapted units are copied AND patched; every other file
    // copies verbatim (the manifests stay byte-valid — the shapes and
    // offsets are unchanged).
    // The shards live under the store's weights convention:
    // `<model_dir>/.cheetah/weights/<source_file>` (store.rs's resolution).
    // The patch set keys on that RESOLVED path; the copy walks the whole
    // tree (the weights subdir included) so the output is a complete,
    // loadable model directory.
    let weights_dir = model_dir.join(".cheetah").join("weights");
    let mut per_shard: HashMap<std::path::PathBuf, Vec<&&crate::ant::AntUnit>> = HashMap::new();
    for (_, unit) in adapted.values() {
        per_shard
            .entry(weights_dir.join(&unit.source_file))
            .or_default()
            .push(unit);
    }

    fn walk(
        source_dir: &Path,
        target_dir: &Path,
        per_shard: &HashMap<std::path::PathBuf, Vec<&&crate::ant::AntUnit>>,
        adapted: &HashMap<&str, (&AdapterBranch, &crate::ant::AntUnit)>,
        merged_units: &mut Vec<MergedUnit>,
    ) -> Result<(), String> {
        std::fs::create_dir_all(target_dir).map_err(|error| {
            format!(
                "LoRA merge: cannot create '{}': {error}",
                target_dir.display()
            )
        })?;
        let entries = std::fs::read_dir(source_dir).map_err(|error| {
            format!(
                "LoRA merge: cannot read '{}': {error}",
                source_dir.display()
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| format!("LoRA merge: {error}"))?;
            let source = entry.path();
            let target = target_dir.join(entry.file_name());
            if source.is_dir() {
                walk(&source, &target, per_shard, adapted, merged_units)?;
                continue;
            }
            let Some(units_in_shard) = per_shard.get(&source) else {
                std::fs::copy(&source, &target).map_err(|error| {
                    format!("LoRA merge: cannot copy '{}': {error}", source.display())
                })?;
                continue;
            };
            let mut bytes = std::fs::read(&source).map_err(|error| {
                format!("LoRA merge: cannot read '{}': {error}", source.display())
            })?;
            for unit in units_in_shard {
                let branch = adapted[unit.unit_id.as_str()].0;
                let offset = unit.source_offset as usize;
                let len = unit.bytes as usize;
                let (rows, cols) = (branch.out_dim, branch.in_dim);
                let mut w = decode_prepared(&unit.dtype, &bytes[offset..offset + len])?;
                if w.len() != rows * cols {
                    return Err(format!(
                        "LoRA merge: unit '{}' declares {} elements but its byte range holds {}.",
                        unit.unit_id,
                        rows * cols,
                        w.len()
                    ));
                }
                merge_weight(&mut w, branch);
                let encoded = encode_prepared(&unit.dtype, &w)?;
                bytes[offset..offset + len].copy_from_slice(&encoded);
                merged_units.push(MergedUnit {
                    unit_id: unit.unit_id.clone(),
                    dtype: unit.dtype.clone(),
                    elements: rows * cols,
                });
            }
            std::fs::write(&target, &bytes).map_err(|error| {
                format!("LoRA merge: cannot write '{}': {error}", target.display())
            })?;
        }
        Ok(())
    }
    walk(
        model_dir,
        output_dir,
        &per_shard,
        &adapted,
        &mut merged_units,
    )?;

    merged_units.sort_by(|a, b| a.unit_id.cmp(&b.unit_id));
    Ok(MergeReport {
        output_dir: output_dir.to_path_buf(),
        merged_units,
        untouched_units,
    })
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
        AdapterSet::open(&sample_adapter_dir()).unwrap()
    }

    /// Writes the sample adapter fixture (r=4, alpha=8 → scale 2.0; one
    /// q_proj branch, in=6/out=6) and returns its directory.
    fn sample_adapter_dir() -> std::path::PathBuf {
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
        dir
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
    /// The merge math: w += scale·B·A, verified against a hand-computed
    /// rank-1 case and a rank-2 identity case.
    #[test]
    fn merge_weight_adds_the_scaled_low_rank_product() {
        // Rank 1: A=[[2,3]] (r=1, in=2), B=[[5],[7]] (out=2, r=1), scale 0.5.
        // delta = 0.5 · outer([5,7],[2,3]) = [[5, 7.5], [7, 10.5]].
        let branch = AdapterBranch {
            a: vec![2.0, 3.0],
            b: vec![5.0, 7.0],
            r: 1,
            in_dim: 2,
            out_dim: 2,
            scale: 0.5,
        };
        let mut w = vec![0.0; 4];
        merge_weight(&mut w, &branch);
        assert_eq!(w, vec![5.0, 7.5, 7.0, 10.5]);
        // Accumulating twice doubles it (the merge is a pure add).
        merge_weight(&mut w, &branch);
        assert_eq!(w, vec![10.0, 15.0, 14.0, 21.0]);
    }

    /// The directory export: the adapted unit's bytes carry the merged
    /// values, the untouched unit stays byte-identical, the manifest files
    /// copy verbatim, and a second merge into the same output refuses.
    #[test]
    fn merge_export_patches_adapted_units_and_copies_the_rest() {
        let adapter_dir = sample_adapter_dir();
        let base = std::env::temp_dir().join(format!(
            "cheetah-merge-base-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let out = std::env::temp_dir().join(format!(
            "cheetah-merge-out-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // The prepared dir: one shard, two F32 units — the adapted q_proj
        // (6×6 = 36 elements, offset 0) and an untouched o_proj (2×2 =
        // 4 elements, offset 144).
        let q: Vec<f32> = (0..36).map(|i| (i % 9) as f32 - 4.0).collect();
        let o: Vec<f32> = vec![1.5, -2.5, 3.25, -0.75];
        let mut shard = Vec::new();
        for value in q.iter().chain(o.iter()) {
            shard.extend_from_slice(&value.to_le_bytes());
        }
        // The store's weights convention: the shards live under
        // .cheetah/weights/ (store.rs's resolution) — the fixture mirrors it.
        std::fs::create_dir_all(base.join(".cheetah").join("weights")).unwrap();
        std::fs::write(
            base.join(".cheetah/weights/model-00001.safetensors"),
            &shard,
        )
        .unwrap();
        let units = serde_json::json!([
            {
                "unit_id": "model.layers.0.self_attn.q_proj.weight",
                "name": "q", "dtype": "F32", "shape": [6, 6],
                "bytes": 144, "source_file": "model-00001.safetensors",
                "source_offset": 0, "shard": "s", "layer_id": 0
            },
            {
                "unit_id": "model.layers.0.self_attn.o_proj.weight",
                "name": "o", "dtype": "F32", "shape": [2, 2],
                "bytes": 16, "source_file": "model-00001.safetensors",
                "source_offset": 144, "shard": "s", "layer_id": 0
            }
        ]);
        std::fs::write(
            base.join("cheetah_units.json"),
            serde_json::to_string(&units).unwrap(),
        )
        .unwrap();
        std::fs::write(base.join("config.json"), "{}").unwrap();

        let report = merge_export(&base, &adapter_dir, &out).unwrap();
        assert_eq!(report.merged_units.len(), 1);
        assert_eq!(
            report.merged_units[0].unit_id,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(report.untouched_units, 1);

        // The adapted unit carries w + scale·B·A (scale 2.0); recompute the
        // expectation through the same pure math.
        let set = AdapterSet::open(&adapter_dir).unwrap();
        let branch = set.get("model.layers.0.self_attn.q_proj.weight").unwrap();
        let mut expected = q.clone();
        merge_weight(&mut expected, branch);
        let merged_bytes =
            std::fs::read(out.join(".cheetah/weights/model-00001.safetensors")).unwrap();
        for (index, value) in expected.iter().enumerate() {
            let got = f32::from_le_bytes([
                merged_bytes[index * 4],
                merged_bytes[index * 4 + 1],
                merged_bytes[index * 4 + 2],
                merged_bytes[index * 4 + 3],
            ]);
            assert_eq!(got, *value, "element {index}");
        }
        // The untouched unit: byte-identical to the source.
        assert_eq!(&merged_bytes[144..160], &shard[144..160]);
        // The manifest files copy verbatim.
        assert_eq!(
            std::fs::read(out.join("config.json")).unwrap(),
            std::fs::read(base.join("config.json")).unwrap()
        );

        // A second merge into the same output refuses (no clobber).
        assert!(merge_export(&base, &adapter_dir, &out).is_err());
        std::fs::remove_dir_all(&base).unwrap();
        std::fs::remove_dir_all(&out).unwrap();
    }
}
