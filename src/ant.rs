//! Ant: extremely fine-grained model memory optimization for Cheetah.
//!
//! Ant treats every weight tensor ("atomic unit") as an independently
//! placeable page and assigns each one a residency tier:
//!
//! - `vram` — lives in the Vulkan/CUDA VRAM pool (fastest matmuls);
//! - `ram`  — lives in host memory, paged in on demand;
//! - `disk` — released pages, re-read from the prepared shards on demand.
//!
//! This module owns the *planning* side of that system:
//!
//! 1. [`AntSettings`] — the persisted per-model configuration
//!    (`cheetah_ant_settings.json`, user-managed, editable by the
//!    `--setup` wizard);
//! 2. [`Ant::plan_residency`] — the layer-ordered greedy fill that decides
//!    each unit's tier up front (init) and seeds the engine's runtime
//!    bookkeeping;
//! 3. [`ant_swap_fit`] — the pure swap decision reused by the engine's
//!    budget-checked swap (`ant_swap_in_unit`): every swap re-checks the
//!    budget before each eviction (see docs/CODEBASE.md §6 invariant 4);
//! 4. [`AntLayerResidency`] / [`Ant::layer_residency_summary`] — per-layer
//!    breakdown used by the startup banner, making partial layers an
//!    observable fact.
//!
//! The *execution* side (real `madvise`/page-in of mapped weight memory)
//! lives in the native backend (`chat/native/{store,ops}.rs`)
//! and the C manager (`cheetah_memory.c`), wrapped here by thin FFI calls
//! on [`Ant`].

use cheetah::native::{self, AntFfiSettings};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::path::Path;

/// Name of the atomic-units manifest written by `cheetah init`
/// (one entry per weight tensor, with source file/offset for paging).
pub const CHEETAH_UNITS_FILENAME: &str = "cheetah_units.json";
/// Name of the user-managed Ant preset stored inside the model directory.
pub const CHEETAH_ANT_SETTINGS_FILENAME: &str = "cheetah_ant_settings.json";

/// A memory affinity: where a unit's bytes CAN live. The name is a place,
/// not a tier order — the order is the topology's ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Affinity {
    /// The discrete GPU's own pool (the C manager's `vram` tier).
    GpuLocal,
    /// Unified memory — GPU and CPU share ONE physical pool (Apple Silicon /
    /// NPU hosts). Physically the host RAM; the two affinities collapse.
    Unified,
    /// An NPU's own pool (reserved; no executor).
    Npu,
    /// The host's mmap-backed pages (the C manager's `ram` tier).
    Host,
    /// Evicted pages, re-faulted on demand (the last ladder rung).
    Disk,
}

/// The memory topology: the ordered affinity ladder, fastest first.
///
/// Ant v2's seam: a unit's memory property stops being "one rung of a fixed
/// ladder" and becomes an affinity set parameterized by the topology. The
/// discrete-GPU ladder is the first special case and the only LIVE instance;
/// the unified ladder is the SIMPLEST (two rungs — GPU/CPU affinity collapse
/// into one pool) and lands with the Metal substrate (2.2.0); the NPU ladder
/// is reserved by the settings schema with no executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryTopology {
    /// {GpuLocal, Host, Disk} — today's ladder, unchanged.
    #[default]
    DiscreteGpu,
    /// {Unified, Disk} — declared-but-unexecuted until Metal (2.2.0).
    Unified,
    /// {Npu, Unified, Disk} — reserved; no executor.
    Npu,
}

impl MemoryTopology {
    /// The affinity ladder, fastest first; the last entry is always Disk.
    pub fn ladder(&self) -> &'static [Affinity] {
        match self {
            Self::DiscreteGpu => &[Affinity::GpuLocal, Affinity::Host, Affinity::Disk],
            Self::Unified => &[Affinity::Unified, Affinity::Disk],
            Self::Npu => &[Affinity::Npu, Affinity::Unified, Affinity::Disk],
        }
    }

    /// The plan-string (and C-tier vocabulary) of an affinity on this
    /// topology. The discrete names are the historical wire format
    /// (`vram`/`ram`/`disk`) and never change.
    pub fn tier_name(&self, affinity: Affinity) -> &'static str {
        match affinity {
            Affinity::GpuLocal => "vram",
            Affinity::Unified => "unified",
            Affinity::Npu => "npu",
            Affinity::Host => "ram",
            Affinity::Disk => "disk",
        }
    }

    /// The byte budget of one affinity on this topology, read from the
    /// settings. Disk is unbounded (the ladder's last resort).
    pub fn budget_for(&self, settings: &AntSettings, affinity: Affinity) -> u64 {
        match (self, affinity) {
            (Self::DiscreteGpu, Affinity::GpuLocal) => settings.vram_pool_bytes,
            (Self::DiscreteGpu, Affinity::Host) => settings.ram_budget_bytes,
            (Self::Unified, Affinity::Unified) => settings.ram_budget_bytes,
            (Self::Npu, Affinity::Npu) => settings.vram_pool_bytes,
            (Self::Npu, Affinity::Unified) => settings.ram_budget_bytes,
            (_, Affinity::Disk) => u64::MAX,
            // A named affinity outside its own topology never occurs (the
            // planner walks only the topology's ladder).
            _ => 0,
        }
    }

    /// Parses the preset-file `topology` value.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "discrete_gpu" | "discrete" | "gpu" => Ok(Self::DiscreteGpu),
            "unified" | "apple_silicon" => Ok(Self::Unified),
            "npu" => Ok(Self::Npu),
            other => Err(format!(
                "Unknown Ant memory topology '{other}' (expected discrete_gpu / unified / npu)."
            )),
        }
    }

    /// The preset-file spelling.
    pub fn as_config_name(&self) -> &'static str {
        match self {
            Self::DiscreteGpu => "discrete_gpu",
            Self::Unified => "unified",
            Self::Npu => "npu",
        }
    }

    /// Whether this topology's EXECUTOR exists in THIS build. The discrete
    /// ladder executes everywhere (the C manager's tier codes); the unified
    /// ladder executes when the Ant-UMA capability is compiled (the native
    /// backend on a unified-memory Mac: the host RAM IS the GPU-accessible
    /// pool — the store's Resident tier maps the unified affinity). The
    /// error names the missing capability precisely.
    pub fn executable(&self) -> bool {
        match self {
            Self::DiscreteGpu => true,
            Self::Unified => cfg!(feature = "ant-uma"),
            Self::Npu => false,
        }
    }

    /// The precise refusal message for a non-executable topology (the
    /// capability-naming convention from the schema v2). Derives from
    /// [`Self::executable`] — the refusal and the executability can never
    /// disagree (the test pins it).
    pub fn refusal(&self) -> String {
        if self.executable() {
            return String::new();
        }
        match self {
            Self::Unified => {
                "the Ant-UMA capability is not compiled in (--features ant-uma)".into()
            }
            Self::Npu => "the NPU topology has no executor (the re-entry condition: a real NPU device in the test fleet)".into(),
            _ => format!("the '{}' topology has no executor in this build", self.as_config_name()),
        }
    }
}

/// The lifetime trichotomy (Ant v2, 2026-12-28): the LIFETIME dimension on
/// top of the affinity set. An affinity says where bytes CAN live; a
/// lifetime says how long they DESERVE to. The speculative loop's drafts
/// made the class necessary: the draft-span KV rows, the pre-verify logits
/// scratch and the LoRA hot-swap staging are BORN SHORT-LIVED — an evictor
/// or a tiering budget that earnestly manages them is spending policy on
/// data meant to be thrown away.
///
/// The invariant (pinned by the predicates below, BEFORE any policy exists
/// to violate it): ephemeral memory NEVER enters a budget accounting and
/// NEVER spills — it dies before either question arises. The consumers land
/// with the KV block arena (the tiering budget + the evictor meet the first
/// ephemeral units there); until then the axis is RESERVED, not dead — the
/// same standing as `rmsnorm_gated` was for Qwen3.5: additively kept with a
/// reason, the tests pin the policy invariants ahead of the consumers.
#[allow(dead_code)] // reserved for the KV block arena's tiering budget + evictor (2.1.0 ①)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifetime {
    /// Pinned for the process (or the generation): never evicted, never
    /// spilled. The embeddings/norms class today.
    Resident,
    /// Tiered: moves between affinities under the budget policy. The
    /// decoder-layer weights today.
    Tiered,
    /// Born short-lived: dies within the round that allocated it. Never
    /// budgeted, never spilled — the MADV_FREE pool's future tenants
    /// (draft-span KV rows, pre-verify logits scratch, LoRA staging).
    Ephemeral,
}

impl Lifetime {
    /// Whether this lifetime's bytes count toward a budget (Ant's pool
    /// accounting, the future `CHEETAH_KV_TIER_BYTES`). Ephemeral memory
    /// must NEVER appear in a budget: it would make the budget lie about
    /// what can actually be reclaimed.
    #[allow(dead_code)] // reserved for the arena's tiering budget
    pub fn counts_toward_budgets(&self) -> bool {
        !matches!(self, Self::Ephemeral)
    }

    /// Whether the tiering policy may spill this lifetime to a colder
    /// affinity. Ephemeral data dies before a spill could pay off; resident
    /// data is pinned by definition.
    #[allow(dead_code)] // reserved for the arena's evictor
    pub fn may_spill(&self) -> bool {
        matches!(self, Self::Tiered)
    }
}

/// Resolved Ant configuration for one model directory.
///
/// Layering: built-in defaults → user preset file (`settings_for_model`)
/// → CLI overrides (`apply_ant_overrides`). The result is what every Ant
/// entry point (init/chat/serve) executes with.
#[derive(Debug, Clone, PartialEq)]
pub struct AntSettings {
    /// Master switch; disabled Ant skips all planning (empty plan).
    pub enabled: bool,
    /// The memory topology: the affinity ladder the planner walks. The
    /// discrete-GPU ladder is the only executable one today; `unified` /
    /// `npu` are declared-but-unexecuted (the load refuses them loudly).
    pub topology: MemoryTopology,
    /// Size of the VRAM pool used for `vram`-tier units.
    pub vram_pool_bytes: u64,
    /// Host-memory budget for `ram`-tier units.
    pub ram_budget_bytes: u64,
    /// Optional directory holding disk-tier evicted pages
    /// (`None` = the model directory).
    pub disk_dir: Option<String>,
    /// Unit ids pinned into VRAM regardless of the greedy fill order.
    pub resident_units: Vec<String>,
    /// Eviction policy name (`lru` / `clock` / `clock2`), interpreted by
    /// the C manager.
    pub eviction_policy: String,
    /// How many layers ahead the engine prefetches during generation.
    pub prefetch_stages: i32,
    /// Whether the engine may evict VRAM units to admit a swap-in.
    pub allow_vram_swap: bool,
}

impl Default for AntSettings {
    /// Conservative defaults: 8 GiB VRAM, 16 GiB RAM, LRU eviction,
    /// two prefetch stages, VRAM swap allowed.
    fn default() -> Self {
        Self {
            enabled: true,
            topology: MemoryTopology::default(),
            vram_pool_bytes: 8 * 1024 * 1024 * 1024,
            ram_budget_bytes: 16 * 1024 * 1024 * 1024,
            disk_dir: None,
            resident_units: Vec::new(),
            eviction_policy: "lru".to_string(),
            prefetch_stages: 2,
            allow_vram_swap: true,
        }
    }
}

/// The auto-fit derivation (2.1.0): the automatic plan derives its budgets
/// from the actual machine and the model's footprint instead of the fixed
/// defaults. PURE — the machine's RAM is a parameter, so the derivation is
/// testable without a real machine; the platform read is a thin shell in
/// main.rs (`machine_ram_bytes`). The output keeps the EXISTING schema (the
/// derivation changes the values, never the format), and the hand-tuned
/// presets are never touched (this only fills the absent-preset branch of
/// `resolve_ant_settings`).
///
/// The policy — the engine treats `vram_pool_bytes = 0` as enforcement OFF
/// (`ant_apply_budget`/`enforce_ant_budget` skip a zero pool), which is the
/// full-resident posture's whole point:
/// - the model fits inside 60% of the machine: EVERYTHING resident —
///   `vram_pool_bytes = 0`, `ram_budget_bytes = model × 1.25` (the
///   activations/KV headroom), floored at 256 MiB;
/// - otherwise TIERED: the RAM budget = half the machine minus a quarter
///   of the model, clamped to [256 MiB, 8 GiB]; `vram_pool_bytes` keeps
///   the 8 GiB default (the discrete ladder's VRAM tier stays available
///   when a GPU is actually present — the plan demotes gracefully when
///   it is not).
/// `prefetch_stages` keeps the default (the derivation does not know the
/// unit count; the unit-aware tuning is the follow-up). No signal (a zero
/// operand — the reads failed upstream) returns the conservative defaults:
/// the derivation degrades, it never guesses.
pub(crate) fn auto_fit_settings(model_bytes: u64, machine_ram_bytes: u64) -> AntSettings {
    let mut settings = AntSettings::default();
    if model_bytes == 0 || machine_ram_bytes == 0 {
        return settings;
    }
    const MIB: u64 = 1024 * 1024;
    let model_mib = model_bytes / MIB;
    let ram_mib = machine_ram_bytes / MIB;
    if model_bytes <= machine_ram_bytes * 60 / 100 {
        // The full-resident posture: everything pages in, enforcement off.
        settings.vram_pool_bytes = 0;
        settings.ram_budget_bytes = (model_mib * 5 / 4).max(256) * MIB;
    } else {
        // The tiered posture: the RAM budget = half the machine minus a
        // quarter of the model, clamped; the VRAM pool keeps the default.
        settings.ram_budget_bytes =
            (ram_mib / 2).saturating_sub(model_mib / 4).clamp(256, 8 * 1024) * MIB;
    }
    settings
}

/// One atomic unit from `cheetah_units.json`: a single weight tensor with
/// everything needed to locate its bytes in the prepared shards.
#[derive(Debug, Clone, Deserialize)]
pub struct AntUnit {
    /// Stable unit identifier (the tensor name, e.g.
    /// `model.layers.3.mlp.gate_proj`); the key used in plans and settings.
    pub unit_id: String,
    /// Human-readable tensor name (currently informational only).
    #[allow(dead_code)]
    pub name: String,
    /// Element dtype as written by init (`f32`, `bf16`, ...).
    #[serde(default)]
    pub dtype: String,
    /// Tensor dimensions.
    #[serde(default)]
    pub shape: Vec<u64>,
    /// Size in bytes of the unit's payload.
    #[serde(default)]
    pub bytes: u64,
    /// Prepared shard file holding this unit's bytes.
    pub source_file: String,
    /// Byte offset of the payload within `source_file`.
    pub source_offset: u64,
    /// Original HF shard the tensor came from (informational).
    #[allow(dead_code)]
    pub shard: String,
    /// Decoder layer this unit belongs to (0 for embeddings/norms/head).
    #[serde(default)]
    pub layer_id: i32,
}

impl AntUnit {
    /// Payload size used by the planner and budget checks.
    pub fn byte_size(&self) -> u64 {
        self.bytes
    }
}

/// Phase 2: per-layer residency breakdown derived from an atomic-unit plan.
/// A layer whose units span more than one tier is explicitly tracked as
/// `partial`, so "only part of a layer's weights reside in VRAM" becomes a
/// first-class, observable fact instead of an emergent side effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AntLayerResidency {
    pub layer_id: i32,
    pub vram_units: u64,
    pub vram_bytes: u64,
    pub ram_units: u64,
    pub ram_bytes: u64,
    pub disk_units: u64,
    pub disk_bytes: u64,
}

impl AntLayerResidency {
    /// `full_vram`, `full_ram`, `full_disk`, or `partial` — partial means the
    /// layer's units span more than one tier.
    pub fn state(&self) -> &'static str {
        let in_vram = self.vram_units > 0;
        let in_ram = self.ram_units > 0;
        let on_disk = self.disk_units > 0;
        match (in_vram, in_ram, on_disk) {
            (true, false, false) => "full_vram",
            (false, true, false) => "full_ram",
            (false, false, true) => "full_disk",
            _ => "partial",
        }
    }
}

/// Phase 3: decide whether `unit_bytes` may swap into a pool that already holds
/// `used_bytes` under `budget_bytes`. When `allow_swap` is set, units are
/// evicted from `evictable` (in the given order) until the pool can hold the
/// swap-in; the budget is re-checked before each eviction. Returns:
/// - `Some(evictions)` when the swap may proceed after evicting the listed
///   units (empty when the pool already has room);
/// - `None` when the swap cannot fit (over budget with swapping disallowed, or
///   no eviction of any candidate leaves enough room).
/// Pure swap-admission decision: may `unit_bytes` join a pool holding
/// `used_bytes` under `budget_bytes`?
///
/// When `allow_swap` is set, units are evicted from `evictable` (in the
/// given order, cheapest first by convention) until the pool can hold the
/// swap-in; the budget is re-checked before each eviction. Returns:
/// - `Some(evictions)` when the swap may proceed after evicting the listed
///   units (empty when the pool already has room);
/// - `None` when the swap cannot fit (over budget with swapping
///   disallowed, or no eviction of any candidate leaves enough room).
///
/// This function is the single source of truth for swap admission; the
/// engine's `ant_swap_in_unit` re-derives the same decision immediately
/// before executing it (docs/CODEBASE.md §6 invariant 4).
pub fn ant_swap_fit(
    used_bytes: u64,
    budget_bytes: u64,
    unit_bytes: u64,
    allow_swap: bool,
    evictable: &[(u64, String)],
) -> Option<Vec<String>> {
    if budget_bytes == 0 {
        return None;
    }
    if used_bytes.saturating_add(unit_bytes) <= budget_bytes {
        return Some(Vec::new());
    }
    if !allow_swap {
        return None;
    }
    let mut evictions = Vec::new();
    let mut projected = used_bytes;
    for (bytes, unit_id) in evictable {
        if projected.saturating_add(unit_bytes) <= budget_bytes {
            break;
        }
        projected = projected.saturating_sub(*bytes);
        evictions.push(unit_id.clone());
    }
    if projected.saturating_add(unit_bytes) <= budget_bytes {
        Some(evictions)
    } else {
        None
    }
}

/// Rust handle over the C Ant manager (`cheetah_memory.c`).
///
/// The handle owns no Rust-side state beyond the cached [`AntSettings`];
/// unit indexes and tier bookkeeping live in the C manager. All tier
/// mutations (`page_in`, `evict_unit`, `unit_pin`) go straight through
/// FFI, and `Drop` releases the C-side manager.
pub struct Ant {
    /// Opaque pointer returned by `ant_new`; freed in `Drop`.
    handle: *mut std::os::raw::c_void,
    /// Cached copy of the settings pushed to the C side, used by
    /// `plan_residency` (planning happens in Rust, execution in C).
    settings: AntSettings,
}

impl Ant {
    /// Creates a manager with default settings.
    pub fn new() -> Result<Self, String> {
        let handle = native::ant_new()?;
        Ok(Self {
            handle,
            settings: AntSettings::default(),
        })
    }

    /// Creates a manager and immediately pushes `settings` to the C side.
    pub fn with_settings(settings: &AntSettings) -> Result<Self, String> {
        let mut ant = Self::new()?;
        ant.set_settings(settings)?;
        Ok(ant)
    }

    /// Copies `settings` into the C manager. Byte budgets and scalar
    /// policies are passed by value; string-valued fields (disk dir,
    /// resident units, eviction policy) are read by the C side from the
    /// model directory / units manifest instead, so they are sent as null
    /// pointers here.
    pub fn set_settings(&mut self, settings: &AntSettings) -> Result<(), String> {
        self.settings = settings.clone();
        let ffi = AntFfiSettings {
            enabled: i32::from(settings.enabled),
            vram_pool_bytes: settings.vram_pool_bytes,
            ram_budget_bytes: settings.ram_budget_bytes,
            disk_dir: std::ptr::null(),
            resident_units: std::ptr::null(),
            resident_units_count: 0,
            eviction_policy: std::ptr::null(),
            prefetch_stages: settings.prefetch_stages,
            allow_vram_swap: i32::from(settings.allow_vram_swap),
        };
        native::ant_set_settings(self.handle, &ffi)
    }

    /// Currently active settings (the cached Rust-side copy).
    #[allow(dead_code)]
    pub fn settings(&self) -> &AntSettings {
        &self.settings
    }

    /// Loads a prepared model into the C manager's unit index.
    #[allow(dead_code)]
    pub fn load_model(&self, dst_dir: &Path) -> Result<(), String> {
        native::ant_load_model(self.handle, dst_dir)
    }

    /// Queries the current tier of one unit (0=vram, 1=ram, 2=disk).
    #[allow(dead_code)]
    pub fn unit_tier(&self, dst_dir: &Path, unit_id: &str) -> Result<i32, String> {
        native::ant_unit_tier(self.handle, dst_dir, unit_id)
    }

    /// Pins/unpins a unit, protecting it from eviction.
    #[allow(dead_code)]
    pub fn unit_pin(&self, unit_id: &str, pin: bool) -> Result<(), String> {
        native::ant_unit_pin(self.handle, unit_id, pin)
    }

    /// Evicts a unit down to the disk tier (releases its resident pages).
    pub fn evict_unit(&self, dst_dir: &Path, unit_id: &str) -> Result<(), String> {
        native::ant_evict_unit(self.handle, dst_dir, unit_id)
    }

    /// Moves a unit into the given tier (0=vram, 1=ram, 2=disk).
    pub fn page_in(&self, unit_id: &str, tier: i32) -> Result<(), String> {
        native::ant_page_in(self.handle, unit_id, tier)
    }

    /// True when the directory contains a completed Ant preparation
    /// (manifest + units).
    pub fn model_is_initialized(&self, dst_dir: &Path) -> bool {
        native::ant_model_is_initialized(self.handle, dst_dir)
    }

    /// True when the C manager still needs a model to be loaded.
    #[allow(dead_code)]
    pub fn requires_init(&self) -> bool {
        native::ant_requires_init(self.handle)
    }

    /// Prints the C-side "model not prepared for Ant" advisory.
    pub fn not_initialized_warning(&self, model_id: &str, dst_dir: &Path) {
        native::ant_model_not_initialized_warning(model_id, dst_dir);
    }

    /// Persists `settings` as the model's user-managed preset file
    /// (`cheetah_ant_settings.json`), pretty-printed JSON.
    pub fn write_settings_for_model(
        &self,
        dst_dir: &Path,
        settings: &AntSettings,
    ) -> Result<(), String> {
        let path = dst_dir.join(CHEETAH_ANT_SETTINGS_FILENAME);
        let document = serde_json::json!({
            "enabled": settings.enabled,
            "topology": settings.topology.as_config_name(),
            "vram_pool_bytes": settings.vram_pool_bytes,
            "ram_budget_bytes": settings.ram_budget_bytes,
            "disk_dir": settings.disk_dir,
            "resident_units": settings.resident_units,
            "eviction_policy": settings.eviction_policy,
            "prefetch_stages": settings.prefetch_stages,
            "allow_vram_swap": settings.allow_vram_swap,
        });
        let bytes = serde_json::to_vec_pretty(&document)
            .map_err(|error| format!("Failed to encode Ant settings: {error}"))?;
        std::fs::write(&path, bytes)
            .map_err(|error| format!("Failed to write {}: {error}", path.display()))
    }

    /// Reads the model's user-managed preset file, falling back to
    /// [`AntSettings::default`] per field when a key is missing (partial
    /// presets are legal). Missing file = pure defaults.
    pub fn settings_for_model(&self, dst_dir: &Path) -> Result<AntSettings, String> {
        let path = dst_dir.join(CHEETAH_ANT_SETTINGS_FILENAME);
        let settings = if path.exists() {
            let bytes = std::fs::read(&path)
                .map_err(|error| format!("Failed to read {}: {error}", path.display()))?;
            let value: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|error| format!("Invalid Ant settings: {error}"))?;
            let mut settings = AntSettings::default();
            if let Some(object) = value.as_object() {
                if let Some(enabled) = object.get("enabled").and_then(serde_json::Value::as_bool) {
                    settings.enabled = enabled;
                }
                if let Some(topology) = object.get("topology").and_then(serde_json::Value::as_str) {
                    settings.topology = MemoryTopology::parse(topology)?;
                }
                if let Some(vram) = object
                    .get("vram_pool_bytes")
                    .and_then(serde_json::Value::as_u64)
                {
                    settings.vram_pool_bytes = vram;
                }
                if let Some(ram) = object
                    .get("ram_budget_bytes")
                    .and_then(serde_json::Value::as_u64)
                {
                    settings.ram_budget_bytes = ram;
                }
                if let Some(disk) = object.get("disk_dir").and_then(serde_json::Value::as_str) {
                    settings.disk_dir = Some(disk.to_string());
                }
                if let Some(resident) = object
                    .get("resident_units")
                    .and_then(serde_json::Value::as_array)
                {
                    settings.resident_units = resident
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_string)
                        .collect();
                }
                if let Some(policy) = object
                    .get("eviction_policy")
                    .and_then(serde_json::Value::as_str)
                {
                    settings.eviction_policy = policy.to_string();
                }
                if let Some(prefetch) = object
                    .get("prefetch_stages")
                    .and_then(serde_json::Value::as_i64)
                {
                    settings.prefetch_stages = prefetch as i32;
                }
                if let Some(swap) = object
                    .get("allow_vram_swap")
                    .and_then(serde_json::Value::as_bool)
                {
                    settings.allow_vram_swap = swap;
                }
            }
            settings
        } else {
            AntSettings::default()
        };
        Ok(settings)
    }

    /// Loads and parses `cheetah_units.json` from the model directory.
    ///
    /// Parsing is lenient: entries without a usable `unit_id` are skipped
    /// and absent numeric fields default, so a manifest written by an older
    /// init still loads.
    pub fn units_for_model(&self, dst_dir: &Path) -> Result<Vec<AntUnit>, String> {
        let path = dst_dir.join(CHEETAH_UNITS_FILENAME);
        let bytes = std::fs::read(&path)
            .map_err(|error| format!("Failed to read {}: {error}", path.display()))?;
        let document: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Invalid Ant units manifest: {error}"))?;
        let array = document
            .as_array()
            .ok_or_else(|| "Ant units manifest must be a JSON array.".to_string())?;
        let mut units = Vec::with_capacity(array.len());
        for entry in array {
            let unit_id = entry
                .get("unit_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            if unit_id.is_empty() {
                continue;
            }
            let name = entry
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(&unit_id)
                .to_string();
            let dtype = entry
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("f32")
                .to_string();
            let shape = entry
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .map(|shape| shape.iter().filter_map(serde_json::Value::as_u64).collect())
                .unwrap_or_default();
            let bytes_size = entry
                .get("bytes")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let source_file = entry
                .get("source_file")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let source_offset = entry
                .get("source_offset")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let shard = entry
                .get("shard")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let layer_id = entry
                .get("layer_id")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0) as i32;
            units.push(AntUnit {
                unit_id,
                name,
                dtype,
                shape,
                bytes: bytes_size,
                source_file,
                source_offset,
                shard,
                layer_id,
            });
        }
        Ok(units)
    }

    /// Phase 2: summarize per-layer residency from the atomic-unit plan.
    /// Layers are ordered by layer_id; weights outside decoder layers
    /// (embeddings, norms, head) share layer_id 0 with the first decoder
    /// layer, matching the `cheetah_units.json` manifest.
    pub fn layer_residency_summary(
        units: &[AntUnit],
        plan: &BTreeMap<String, String>,
    ) -> Vec<AntLayerResidency> {
        let mut layers: BTreeMap<i32, AntLayerResidency> = BTreeMap::new();
        for unit in units {
            let tier = plan
                .get(&unit.unit_id)
                .map(String::as_str)
                .unwrap_or("vram");
            let entry = layers.entry(unit.layer_id).or_insert(AntLayerResidency {
                layer_id: unit.layer_id,
                vram_units: 0,
                vram_bytes: 0,
                ram_units: 0,
                ram_bytes: 0,
                disk_units: 0,
                disk_bytes: 0,
            });
            let (count, bytes) = match tier {
                "vram" => (&mut entry.vram_units, &mut entry.vram_bytes),
                "ram" => (&mut entry.ram_units, &mut entry.ram_bytes),
                _ => (&mut entry.disk_units, &mut entry.disk_bytes),
            };
            *count = count.saturating_add(1);
            *bytes = bytes.saturating_add(unit.byte_size());
        }
        layers.into_values().collect()
    }

    /// The residency planner: assigns every unit an affinity on the
    /// settings' topology ladder and returns the plan keyed by unit id.
    ///
    /// Algorithm (layer-ordered greedy fill, topology-generic):
    /// 1. pinned units (`resident_units`) take the ladder's LEAD affinity
    ///    unconditionally;
    /// 2. remaining units are visited layer by layer in numeric `layer_id`
    ///    order (so the lead-affinity boundary falls inside one deterministic
    ///    boundary layer, which becomes a tracked `partial` layer);
    /// 3. each unit takes the first affinity where it still fits under that
    ///    affinity's budget; a unit larger than the LEAD affinity's whole
    ///    budget skips straight to the ladder's last rung (disk).
    ///
    /// On the discrete-GPU topology this is exactly the historical vram →
    /// ram → disk fill (the existing tests pin the bit-equivalence). The
    /// unified topology degenerates to a one-pool fill then disk.
    /// Returns an empty plan when Ant is disabled.
    pub fn plan_residency(&self, units: &[AntUnit]) -> BTreeMap<String, String> {
        let mut plan = BTreeMap::new();
        if !self.settings.enabled {
            return plan;
        }
        let topology = self.settings.topology;
        let ladder = topology.ladder();
        let lead_affinity = ladder[0];
        let lead_budget = topology.budget_for(&self.settings, lead_affinity);
        let last = *ladder.last().expect("a topology ladder is never empty");
        let mut used = vec![0u64; ladder.len()];
        let pinned: Vec<String> = self.settings.resident_units.clone();
        let pinned_set: HashSet<String> = pinned.iter().cloned().collect();
        let mut ordered: Vec<&AntUnit> = units.iter().collect();
        ordered.sort_by(|a, b| {
            let pa = pinned_set.contains(&a.unit_id);
            let pb = pinned_set.contains(&b.unit_id);
            if pa != pb {
                return pb.cmp(&pa);
            }
            // Phase 2: fill tiers layer by layer (in numeric layer order) so
            // the lead-affinity boundary falls inside one layer
            // deterministically; that boundary layer becomes a tracked
            // partial layer.
            a.layer_id
                .cmp(&b.layer_id)
                .then_with(|| a.unit_id.cmp(&b.unit_id))
        });
        for unit in ordered {
            let bytes = unit.byte_size();
            let affinity = if pinned_set.contains(&unit.unit_id) {
                lead_affinity
            } else if bytes > lead_budget {
                last
            } else {
                let mut chosen = last;
                for (index, &candidate) in ladder.iter().enumerate() {
                    let budget = topology.budget_for(&self.settings, candidate);
                    if used[index].saturating_add(bytes) <= budget {
                        used[index] += bytes;
                        chosen = candidate;
                        break;
                    }
                }
                chosen
            };
            plan.insert(
                unit.unit_id.clone(),
                topology.tier_name(affinity).to_string(),
            );
        }
        plan
    }
}

impl Drop for Ant {
    /// Releases the C manager handle exactly once — the FFI ownership contract between [`Ant`] and `cheetah_ant_delete`.
    fn drop(&mut self) {
        native::ant_delete(self.handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The auto-fit's full-resident branch: the model inside 60% of the
    /// machine pages in completely (enforcement off — the zero pool), the
    /// RAM budget carries the 1.25 headroom.
    #[test]
    fn auto_fit_full_resident_when_the_model_fits() {
        let mib = 1024 * 1024u64;
        let settings = auto_fit_settings(2 * 1024 * mib, 8 * 1024 * mib);
        assert_eq!(settings.vram_pool_bytes, 0, "the full-resident posture disables enforcement");
        assert_eq!(settings.ram_budget_bytes, (2 * 1024 + 512) * mib, "model × 1.25");
        assert!(settings.enabled);
    }

    /// The tiered branch: an oversized model derives the RAM budget as
    /// half the machine minus a quarter of the model, clamped, and keeps
    /// the default VRAM pool (the discrete ladder's VRAM tier stays
    /// available when a GPU is present).
    #[test]
    fn auto_fit_tiered_when_the_model_does_not_fit() {
        let mib = 1024 * 1024u64;
        let settings = auto_fit_settings(10 * 1024 * mib, 8 * 1024 * mib);
        // (4096 − 2560) MiB = 1536 MiB — inside the clamp.
        assert_eq!(settings.ram_budget_bytes, 1536 * mib);
        assert_eq!(settings.vram_pool_bytes, 8 * 1024 * 1024 * 1024);
    }

    /// The clamp floor: a huge model on a small machine bottoms the RAM
    /// budget at 256 MiB (the plan still boots, the tiers do the work).
    #[test]
    fn auto_fit_clamps_the_tiered_budget_floor() {
        let mib = 1024 * 1024u64;
        let settings = auto_fit_settings(30 * 1024 * mib, 2 * 1024 * mib);
        // (1024 − 7680) saturates to 0 → the 256 MiB floor.
        assert_eq!(settings.ram_budget_bytes, 256 * mib);
    }

    /// No signal — a zero operand returns the conservative defaults: the
    /// derivation degrades, it never guesses.
    #[test]
    fn auto_fit_degrades_to_the_defaults_without_signal() {
        let settings = auto_fit_settings(0, 8 * 1024 * 1024 * 1024);
        assert_eq!(settings, AntSettings::default());
        let settings = auto_fit_settings(2 * 1024 * 1024 * 1024, 0);
        assert_eq!(settings, AntSettings::default());
    }

    fn unit(unit_id: &str, bytes: u64) -> AntUnit {
        AntUnit {
            unit_id: unit_id.to_string(),
            name: unit_id.to_string(),
            dtype: "F32".to_string(),
            shape: vec![1],
            bytes,
            source_file: String::new(),
            source_offset: 0,
            shard: String::new(),
            layer_id: 0,
        }
    }

    fn layered_unit(unit_id: &str, bytes: u64, layer_id: i32) -> AntUnit {
        AntUnit {
            layer_id,
            ..unit(unit_id, bytes)
        }
    }

    #[test]
    fn plan_residency_assigns_vram_then_ram_then_disk() {
        let ant = Ant::with_settings(&AntSettings::default()).expect("ant manager");
        let units = vec![
            unit("model.layers.0.mlp.gate_proj", 1024),
            unit("model.layers.0.mlp.up_proj", 1024),
        ];
        let plan = ant.plan_residency(&units);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan["model.layers.0.mlp.gate_proj"], "vram");
        assert_eq!(plan["model.layers.0.mlp.up_proj"], "vram");
    }

    #[test]
    fn plan_residency_fills_layers_in_order_and_tracks_partial_layers() {
        // Phase 2: the VRAM pool fills layer by layer in numeric order, so the
        // boundary layer keeps only part of its units in VRAM.
        let mut settings = AntSettings::default();
        settings.vram_pool_bytes = 1800;
        settings.ram_budget_bytes = 10_000;
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let units = vec![
            layered_unit("model.layers.10.mlp.gate_proj", 600, 10),
            layered_unit("model.layers.2.mlp.up_proj", 600, 2),
            layered_unit("model.layers.2.mlp.gate_proj", 600, 2),
            layered_unit("model.layers.10.mlp.up_proj", 600, 10),
            layered_unit("model.layers.1.mlp.up_proj", 600, 1),
        ];
        let plan = ant.plan_residency(&units);
        // Layer 1 first (600), then layer 2 (1200) fills the pool exactly; the
        // numeric ordering must not be confused by lexicographic "10" < "2".
        assert_eq!(plan["model.layers.1.mlp.up_proj"], "vram");
        assert_eq!(plan["model.layers.2.mlp.gate_proj"], "vram");
        assert_eq!(plan["model.layers.2.mlp.up_proj"], "vram");
        assert_eq!(plan["model.layers.10.mlp.gate_proj"], "ram");
        assert_eq!(plan["model.layers.10.mlp.up_proj"], "ram");
        let summary = Ant::layer_residency_summary(&units, &plan);
        let layer = |layer_id: i32| {
            summary
                .iter()
                .find(|entry| entry.layer_id == layer_id)
                .expect("layer summary entry")
                .clone()
        };
        assert_eq!(layer(1).state(), "full_vram");
        assert_eq!(layer(2).state(), "full_vram");
        assert_eq!(layer(10).state(), "full_ram");
        // Now shrink the pool mid-layer: layer 2 must become partial.
        settings.vram_pool_bytes = 1500;
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let plan = ant.plan_residency(&units);
        assert_eq!(plan["model.layers.1.mlp.up_proj"], "vram");
        assert_eq!(plan["model.layers.2.mlp.gate_proj"], "vram");
        assert_eq!(plan["model.layers.2.mlp.up_proj"], "ram");
        let summary = Ant::layer_residency_summary(&units, &plan);
        let layer_2 = summary
            .iter()
            .find(|entry| entry.layer_id == 2)
            .expect("layer summary entry");
        assert_eq!(layer_2.state(), "partial");
        assert_eq!(layer_2.vram_units, 1);
        assert_eq!(layer_2.vram_bytes, 600);
        assert_eq!(layer_2.ram_units, 1);
        assert_eq!(layer_2.ram_bytes, 600);
    }

    #[test]
    fn ant_swap_fit_decision_rules() {
        let evictable = vec![(300u64, "b".to_string()), (500, "a".to_string())];
        // Fits without eviction.
        assert_eq!(
            ant_swap_fit(500, 2000, 300, true, &evictable),
            Some(Vec::new())
        );
        // Over budget with swapping disallowed.
        assert_eq!(ant_swap_fit(500, 1000, 600, false, &evictable), None);
        // Needs one eviction; the budget is re-checked before each pick.
        assert_eq!(
            ant_swap_fit(500, 1000, 600, true, &evictable),
            Some(vec!["b".to_string()])
        );
        // Needs both evictions, cheapest first, until the pool fits.
        assert_eq!(
            ant_swap_fit(500, 1200, 1100, true, &evictable),
            Some(vec!["b".to_string(), "a".to_string()])
        );
        // The unit itself exceeds the budget: no eviction can ever fit.
        assert_eq!(ant_swap_fit(500, 700, 800, true, &evictable), None);
        // Zero budget never admits a swap.
        assert_eq!(ant_swap_fit(0, 0, 1, true, &evictable), None);
    }

    #[test]
    fn lifetime_trichotomy_invariants() {
        // The accounting invariant: ephemeral bytes never enter a budget.
        assert!(Lifetime::Resident.counts_toward_budgets());
        assert!(Lifetime::Tiered.counts_toward_budgets());
        assert!(!Lifetime::Ephemeral.counts_toward_budgets());
        // The spill invariant: only tiered memory moves down the ladder.
        assert!(!Lifetime::Resident.may_spill());
        assert!(Lifetime::Tiered.may_spill());
        assert!(!Lifetime::Ephemeral.may_spill());
    }

    /// The unified topology's execution semantics under Ant-UMA: the
    /// {Unified, Disk} ladder's plan maps onto the native store's tiers —
    /// the unified affinity ≡ the Resident tier (on a unified-memory Mac
    /// the host RAM IS the GPU-accessible pool), the disk tier ≡ Disk.
    /// Gated on the ant-uma capability (the cfg the engine's gate reads).
    #[cfg(feature = "ant-uma")]
    #[test]
    fn unified_topology_executes_on_the_native_store() {
        let mut settings = AntSettings::default();
        settings.topology = MemoryTopology::Unified;
        settings.ram_budget_bytes = 1500;
        assert!(settings.topology.executable(),
            "the ant-uma capability compiles the unified executor");
        assert_eq!(settings.topology.refusal(), "");
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let units = vec![
            layered_unit("model.layers.0.a", 600, 0),
            layered_unit("model.layers.1.b", 100, 1),
        ];
        let plan = ant.plan_residency(&units);
        // The unified affinity ≡ the store's Resident tier.
        let tier = plan["model.layers.0.a"].as_str();
        assert_eq!(tier, "unified");
    }

    /// The refusal text names the capability precisely (the schema v2
    /// convention — the error is the user's setup guide).
    #[test]
    fn unified_refusal_names_the_capability() {
        let mut settings = AntSettings::default();
        settings.topology = MemoryTopology::Unified;
        let refusal = settings.topology.refusal();
        assert!(refusal.contains("--features ant-uma"), "{refusal}");
        assert_eq!(MemoryTopology::Npu.refusal(),
            "the NPU topology has no executor (the re-entry condition: a real NPU device in the test fleet)");
    }

    #[test]
    fn topology_ladders_names_and_budgets() {
        // The discrete ladder is the historical one, byte-for-byte.
        let discrete = MemoryTopology::DiscreteGpu;
        assert_eq!(
            discrete.ladder(),
            &[Affinity::GpuLocal, Affinity::Host, Affinity::Disk]
        );
        assert_eq!(discrete.tier_name(Affinity::GpuLocal), "vram");
        assert_eq!(discrete.tier_name(Affinity::Host), "ram");
        assert_eq!(discrete.tier_name(Affinity::Disk), "disk");
        assert!(discrete.executable());

        // Unified: two rungs — GPU/CPU affinity collapses into one pool.
        let unified = MemoryTopology::Unified;
        assert_eq!(unified.ladder(), &[Affinity::Unified, Affinity::Disk]);
        assert_eq!(unified.tier_name(Affinity::Unified), "unified");
        assert!(!unified.executable(), "declared-but-unexecuted");

        // NPU: three rungs, reserved.
        assert_eq!(
            MemoryTopology::Npu.ladder(),
            &[Affinity::Npu, Affinity::Unified, Affinity::Disk]
        );

        // Budgets route per topology: the discrete GPU pool funds GpuLocal,
        // the RAM budget funds Host — and on unified, the RAM budget funds
        // the single pool (the vram pool number is meaningless there).
        let settings = AntSettings::default();
        assert_eq!(
            discrete.budget_for(&settings, Affinity::GpuLocal),
            settings.vram_pool_bytes
        );
        assert_eq!(
            discrete.budget_for(&settings, Affinity::Host),
            settings.ram_budget_bytes
        );
        assert_eq!(
            unified.budget_for(&settings, Affinity::Unified),
            settings.ram_budget_bytes
        );

        // Preset parsing: the accepted spellings and the loud unknown.
        assert_eq!(
            MemoryTopology::parse("discrete_gpu").unwrap(),
            MemoryTopology::DiscreteGpu
        );
        assert_eq!(
            MemoryTopology::parse("unified").unwrap(),
            MemoryTopology::Unified
        );
        assert!(MemoryTopology::parse("metal_uma").is_err());
    }

    #[test]
    fn plan_residency_unified_topology_fills_one_pool() {
        let mut settings = AntSettings::default();
        settings.topology = MemoryTopology::Unified;
        settings.ram_budget_bytes = 1500;
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let units = vec![
            layered_unit("model.layers.0.a", 600, 0),
            layered_unit("model.layers.0.b", 600, 0),
            layered_unit("model.layers.1.a", 300, 1),
            layered_unit("model.layers.1.b", 100, 1),
        ];
        let plan = ant.plan_residency(&units);
        // One pool of 1500: layer 0 (1200) fits, layer 1's first unit
        // completes it exactly (1500), the tail overflows to disk. No
        // "vram" strings ever appear — the plan speaks the unified
        // ladder's vocabulary.
        assert_eq!(plan["model.layers.0.a"], "unified");
        assert_eq!(plan["model.layers.0.b"], "unified");
        assert_eq!(plan["model.layers.1.a"], "unified");
        assert_eq!(plan["model.layers.1.b"], "disk");
        assert!(plan.values().all(|tier| tier != "vram" && tier != "ram"));
    }

    #[test]
    fn plan_residency_discrete_matches_the_historical_strings() {
        // The zero-change proof at the wire-format level: a discrete plan
        // speaks exactly vram/ram/disk, nothing else.
        let mut settings = AntSettings::default();
        settings.vram_pool_bytes = 700;
        settings.ram_budget_bytes = 700;
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let units = vec![
            layered_unit("model.layers.0.a", 500, 0),
            layered_unit("model.layers.0.b", 500, 0),
            layered_unit("model.layers.1.a", 500, 1),
        ];
        let plan = ant.plan_residency(&units);
        assert_eq!(plan["model.layers.0.a"], "vram");
        assert_eq!(plan["model.layers.0.b"], "ram");
        assert_eq!(plan["model.layers.1.a"], "disk");
        assert!(
            plan.values()
                .all(|tier| matches!(tier.as_str(), "vram" | "ram" | "disk"))
        );
    }

    #[test]
    fn settings_topology_round_trips_through_the_preset() {
        let ant = Ant::with_settings(&AntSettings::default()).expect("ant manager");
        let dir = std::env::temp_dir().join(format!("cheetah-ant-topology-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Write with a unified topology, read back.
        let mut settings = AntSettings::default();
        settings.topology = MemoryTopology::Unified;
        ant.write_settings_for_model(&dir, &settings).unwrap();
        let read = ant.settings_for_model(&dir).unwrap();
        assert_eq!(read.topology, MemoryTopology::Unified);

        // A preset WITHOUT the key falls back to the discrete default
        // (back-compat with every preset written before the field existed).
        let path = dir.join(CHEETAH_ANT_SETTINGS_FILENAME);
        std::fs::write(&path, r#"{"enabled":true}"#).unwrap();
        let read = ant.settings_for_model(&dir).unwrap();
        assert_eq!(read.topology, MemoryTopology::DiscreteGpu);

        // An unknown value is a loud typo guard, not a silent default.
        std::fs::write(&path, r#"{"topology":"metal_uma"}"#).unwrap();
        assert!(ant.settings_for_model(&dir).is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn plan_residency_respects_disabled_ant() {
        let mut settings = AntSettings::default();
        settings.enabled = false;
        let ant = Ant::with_settings(&settings).expect("ant manager");
        let units = vec![unit("model.layers.0.mlp.gate_proj", 1024)];
        let plan = ant.plan_residency(&units);
        assert!(plan.is_empty());
    }

    #[test]
    fn settings_for_model_reads_user_managed_file() {
        let ant = Ant::with_settings(&AntSettings::default()).expect("ant manager");
        let dir = std::env::temp_dir().join(format!("cheetah-ant-settings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(CHEETAH_ANT_SETTINGS_FILENAME);
        std::fs::write(&path, r#"{"enabled":false,"vram_pool_bytes":1024}"#).unwrap();
        let settings = ant.settings_for_model(&dir).expect("settings");
        assert!(!settings.enabled);
        assert_eq!(settings.vram_pool_bytes, 1024);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ant_lifecycle_against_real_prepared_model() {
        let ant = Ant::with_settings(&AntSettings::default()).expect("ant manager");
        let dst = std::path::Path::new("/home/benny/models/qwen-0.5b-prepared");
        if !dst.exists() {
            // The lifecycle test needs a locally prepared model; skip elsewhere.
            eprintln!(
                "skipping ant lifecycle test: {} is not prepared",
                dst.display()
            );
            return;
        }
        assert!(ant.load_model(dst).is_ok());
        assert!(ant.model_is_initialized(dst));
        let units = ant.units_for_model(dst).expect("units");
        assert_eq!(units.len(), 290);
        let plan = ant.plan_residency(&units);
        assert_eq!(plan.len(), 290);
        let tier = ant
            .unit_tier(dst, "model.embed_tokens.weight")
            .expect("tier");
        assert_eq!(tier, 0);
        ant.unit_pin("model.embed_tokens.weight", true)
            .expect("pin");
        assert_eq!(
            ant.unit_tier(dst, "model.embed_tokens.weight")
                .expect("tier"),
            1
        );
        ant.evict_unit(dst, "model.embed_tokens.weight")
            .expect("evict");
        assert_eq!(
            ant.unit_tier(dst, "model.embed_tokens.weight")
                .expect("tier"),
            2
        );
    }
}
