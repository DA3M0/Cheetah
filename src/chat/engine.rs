//! Generation engine for Cheetah's chat and CLI inference path.
//!
//! This module is the orchestration layer between the command-line entry
//! points and the model backends. It owns the logic that is common to every
//! architecture: resolving model files, loading the configuration and
//! tokenizer, selecting a backend, rendering chat prompts, running the
//! prefill and decode loop, sampling tokens, applying stop conditions, and
//! streaming decoded text through a `TextSink`.
//!
//! # Model loading
//!
//! `Engine::load` resolves the model directory (or a single Safetensors
//! shard), reads the Hugging Face-style `config.json`, and falls back to the
//! snapshot stored in `cheetah_manifest.json` when the config was not copied
//! into a prepared directory. Weight shards are discovered from the manifest,
//! from a Safetensors index, or from a lone `model.safetensors`. Actual
//! backend construction is delegated to `chat::registry`: the native,
//! mmap-backed CPU backend is preferred when it is registered and enabled,
//! while non-CPU `CHEETAH_DEVICE` values such as Vulkan route through the
//! accelerator loader. An Ant residency plan is computed during loading and
//! can narrow the set of weight files that the loader maps.
//!
//! # Tokenization and prompt rendering
//!
//! The tokenizer is a Hugging Face `tokenizers` instance loaded from
//! `tokenizer.json`. Chat messages are rendered into a model-specific prompt
//! by a function selected from the architecture family. For Llama 3-style
//! architectures the header-based renderer is used when the vocabulary and
//! manifest stop markers indicate that the special header tokens exist;
//! otherwise the classic instruction renderer is used.
//!
//! # Prefill and decode
//!
//! `Engine::generate_inner` performs one prefill call over the full prompt,
//! then runs an autoregressive decode loop that feeds a single token back into
//! the model together with its absolute position. The backend owns the KV
//! cache between calls; the engine clears that cache before prefill and after
//! generation. Each step samples from the returned logits, checks the
//! end-of-sequence token and textual stop markers, and emits only the newly
//! decoded text so streaming callers observe incremental deltas.
//!
//! # Sampling
//!
//! Sampling supports greedy decoding (temperature zero), temperature scaling,
//! a repetition penalty over recent history, top-k truncation, and nucleus
//! (top-p) filtering. A seeded `StdRng` makes runs reproducible; when the
//! caller does not supply a seed, a wall-clock seed is used instead.
//!
//! # Context handling
//!
//! `Engine::prepare` renders and tokenizes the conversation, then drops the
//! oldest turns until the prompt plus the reserved generation budget fits the
//! effective context limit. That limit is the smallest of the configured
//! context size, the model's `max_position_embeddings`, and the architecture
//! family's cap. The interactive loop keeps a `ContextArchive` of completed
//! turns so conversations can be saved and reloaded.
//!
//! # Streaming callbacks
//!
//! Callers provide a `TextSink`. The engine pushes incremental decoded text
//! into it, polls it for cancellation between tokens, and calls `finish` once
//! at the end. The CLI uses `StdoutSink`; other front ends can implement the
//! trait to forward text to an HTTP stream, a logger, or a user interface.
//!
//! # Ant tiering
//!
//! When Ant is enabled, the engine tracks which atomic weight units are
//! resident in VRAM or RAM, promotes queued RAM units into VRAM, pages evicted
//! units back in before a request, and enforces the configured pool budget.
//! On the native backend these transitions also fault or release the real
//! mmap pages; on host-resident or accelerator backends only the bookkeeping
//! is updated.

// Engine orchestration depends on the chat model registry (backend selection
// and prompt templates), Ant's residency manager, terminal color and progress
// helpers, the context archive used by the interactive loop, and the shared
// chat options.
use super::registry::{Device, KvSnapshot, ModelForward};
use crate::ant::{Ant, AntLayerResidency, AntSettings, AntUnit, ant_swap_fit};
use crate::chat::toolcalls::{self, ResolvedToolChoice, ToolDefinition, ToolResponse};
use crate::color::{self, Color};
use crate::context::{ContextArchive, ContextStore, ConversationTurn};
use crate::mcp::McpRegistry;
use crate::options::ChatOptions;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use rand::SeedableRng;
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::StdRng;
use serde::Deserialize;
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

/// Generic fallback context length when no architecture family declares one
/// (unregistered architectures / missing family metadata).
///
/// This value is only used while synthesizing a configuration from a manifest
/// snapshot. Real loads prefer the model's `max_position_embeddings` and then
/// clamp it against the family cap and the user's `--ctx-size`.
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 4096;

/// One turn of a chat conversation, independent of the wire format used by
/// the CLI, HTTP server, or tool-calling front end.
///
/// The role is a plain string ("system", "user", "assistant", ...) because
/// prompt templates are architecture-specific and may need arbitrary roles.
/// Message content is already flattened to text by the time a renderer sees
/// it; tool-only payloads are converted before reaching this type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Conversation role, such as "system", "user", or "assistant".
    pub role: String,
    /// Textual message body. Multi-part content is concatenated by the caller.
    pub content: String,
}

impl ChatMessage {
    /// Builds a message from any string-like role and content.
    ///
    /// Taking `impl Into<String>` keeps call sites ergonomic for both string
    /// literals and owned strings without requiring an extra allocation when
    /// an owned `String` is already available.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Formats the current wall-clock time as a bracketed seconds-since-epoch
/// timestamp for CLI log lines.
///
/// The fractional part has millisecond precision. If the system clock is set
/// before the Unix epoch, the duration conversion fails and a stable zero is
/// used instead, because logging must never fail the process.
fn log_timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    format!("[{:.3}]", now)
}

/// Creates the progress spinner shown while a model is loading.
///
/// When stdout is not a terminal (for example in tests or when piping output)
/// the draw target is hidden so escape sequences do not pollute redirected
/// output. The steady tick keeps the spinner animated during long weight
/// loads without requiring the caller to drive it manually.
fn create_spinner(message: &'static str) -> ProgressBar {
    let draw_target = if std::io::stdout().is_terminal() {
        ProgressDrawTarget::stdout()
    } else {
        ProgressDrawTarget::hidden()
    };
    let bar = ProgressBar::new_spinner();
    bar.set_draw_target(draw_target);
    bar.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg}").expect("valid spinner style"),
    );
    bar.enable_steady_tick(Duration::from_millis(80));
    bar.set_message(message);
    bar
}

/// Loads an engine while showing CLI progress and a post-load summary.
///
/// This is the CLI-facing wrapper around `Engine::load`. It deliberately keeps
/// user-interface concerns (timestamps, colored output, spinner lifecycle) out
/// of the loading code so tests and other callers can load an engine without
/// touching the terminal. On failure the spinner is abandoned rather than
/// finished, and the original error string is returned unchanged.
/// Loads the speculative draft model's runtime (L6): the same registry path
/// as the main model, without Ant (the draft rides the OS page cache) and
/// with the native CPU backend required — the verification primitives
/// (`forward_verify` + `kv_truncate`) are native-only in this version. The
/// draft must share the target's tokenizer (a same-family checkpoint).
#[cfg(feature = "speculative")]
use crate::chat::draft_head::HeadDrafter;

fn load_draft_runtime(path: &Path) -> Result<Box<dyn ModelForward>, String> {
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = model_dir.join("config.json");
    let config_bytes = fs::read(&config_path).map_err(|error| {
        format!(
            "Failed to read the draft config '{}': {error}",
            config_path.display()
        )
    })?;
    let raw_config: serde_json::Value = serde_json::from_slice(&config_bytes)
        .map_err(|error| format!("Invalid draft model configuration: {error}"))?;
    let config: ModelConfig = serde_json::from_value(raw_config.clone())
        .map_err(|error| format!("Invalid draft model configuration: {error}"))?;
    let architecture = config
        .architectures
        .as_ref()
        .and_then(|architectures| architectures.first())
        .map(String::as_str)
        .unwrap_or(config.model_type.as_str())
        .to_owned();
    match super::registry::backend_loader_for_architecture(&architecture, "native") {
        Some(super::registry::BackendLoader::Native(loader)) => {
            let family =
                super::registry::family_for_architecture(&architecture).ok_or_else(|| {
                    format!(
                        "The draft architecture '{architecture}' registers no family parameters."
                    )
                })?;
            loader(
                model_dir,
                &config_bytes,
                &raw_config,
                &std::collections::BTreeMap::new(),
                family,
            )
            .map_err(|error| format!("Failed to load the draft model: {error}"))
        }
        _ => Err(format!(
            "The draft architecture '{architecture}' has no native backend — the speculative draft rides the CPU verification primitives."
        )),
    }
}

pub(crate) fn load_engine_with_progress(
    path: &Path,
    threads: Option<usize>,
    ctx_size: usize,
    ant: Option<&AntSettings>,
) -> Result<Engine, String> {
    // Announce the path before the long blocking load so the user sees which
    // model is being opened even if loading later fails.
    println!(
        "{} {}",
        log_timestamp(),
        color::stdout(&format!("loading model: {}", path.display()), Color::Cyan,)
    );

    let spinner = create_spinner("loading model");
    let result = Engine::load(path, threads, ctx_size, ant);
    match result {
        Ok(engine) => {
            // Replace the animated spinner with a one-line success message;
            // the detailed device/backend summary follows immediately.
            spinner.finish_with_message(format!("loaded: {}", engine.model_id()));
            print_model_info(&engine);
            Ok(engine)
        }
        Err(error) => {
            // Keep the terminal readable: mark the spinner as failed and let
            // the caller decide how to report the returned error text.
            spinner.abandon_with_message("model load failed");
            Err(error)
        }
    }
}

/// Prints the human-readable load summary: architecture, backends, device,
/// and (when Ant is active) residency and budget information.
///
/// This function is purely diagnostic; failures to lock runtime state are
/// ignored so that printing cannot turn a successful load into an error.
fn print_model_info(engine: &Engine) {
    println!();
    println!(
        "{} {}",
        log_timestamp(),
        color::stdout(&format!("model loaded: {}", engine.model_id()), Color::Cyan,),
    );
    // Architecture is optional for unregistered models, in which case only
    // the device line is printed below.
    if let Some(architecture) = engine.model_architecture() {
        println!("  architecture: {architecture}");
        // Backend names come from the registry rather than from a hard-coded
        // list, so newly registered native/Vulkan backends show up here.
        println!(
            "  backends:     {}",
            super::registry::registered_backends(architecture).join(", ")
        );
    }
    println!("  device:       {}", engine.device_name());
    // Ant-specific lines only make sense when a residency plan was built.
    if !engine.ant_plan.is_empty() {
        println!("  ant plan:     {} resident unit(s)", engine.ant_plan.len());
        println!(
            "  ant resident: {} bytes within budget {}",
            engine.ant_resident_bytes, engine.ant_budget_bytes
        );
        // Layer residency is a coarser, per-layer view derived from the
        // atomic-unit plan; count each state for a compact summary.
        if !engine.ant_layer_summary.is_empty() {
            let state_of = |wanted: &str| {
                engine
                    .ant_layer_summary
                    .iter()
                    .filter(|layer| layer.state() == wanted)
                    .count()
            };
            println!(
                "  ant layers:   {} full-vram, {} partial, {} ram, {} disk",
                state_of("full_vram"),
                state_of("partial"),
                state_of("full_ram"),
                state_of("full_disk")
            );
        }
        // try_lock keeps the summary best-effort: at this point no generation
        // is running, but avoiding a blocking lock guarantees diagnostics
        // can never hang the load path.
        if let Ok(state) = engine.ant_runtime.try_lock() {
            println!(
                "  ant swap:     {} queued for VRAM promotion, {} evicted at load",
                state.promotion_queue.len(),
                state.evicted.len()
            );
        }
        // Surface budget overruns even though they are usually resolved by a
        // later prefetch/promotion pass; this warns operators early.
        if !engine.ant_within_budget() {
            println!(
                "  ant warning:  resident bytes {} exceed vram budget {}",
                engine.ant_resident_bytes, engine.ant_budget_bytes
            );
        }
    }
}

/// Receives streamed generation output and provides cancellation feedback.
///
/// The engine is deliberately sink-agnostic: the CLI writes to stdout, while
/// server front ends may forward chunks over HTTP/SSE or collect them into a
/// buffer. Implementations must be cheap to call once per token because the
/// generation loop is latency-sensitive.
pub trait TextSink {
    /// Receives the next incremental slice of decoded text.
    ///
    /// The slice only contains characters that have not been emitted before.
    /// Returning an error aborts generation and propagates the message to the
    /// caller; implementors should reserve errors for real I/O failures.
    fn push(&mut self, text: &str) -> Result<(), String>;

    /// Called once after the loop ends, whether by EOS, stop marker, length,
    /// or cancellation. The default is a no-op.
    fn finish(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// Whether the engine should accumulate the full answer in
    /// `Generation::text`.
    ///
    /// Streaming callers that discard the final text can return false to
    /// avoid growing a large `String`; the default keeps the text because
    /// most callers need it for history or non-streaming responses.
    fn capture_text(&self) -> bool {
        true
    }

    /// Polled before each decode step to request cooperative cancellation.
    ///
    /// Returning true ends generation with `FinishReason::Stop` after the
    /// previously emitted text has been delivered. The default never
    /// interrupts.
    fn interrupted(&mut self) -> bool {
        false
    }
}

/// Streaming sink for tool rounds: text deltas stream live with hold-back.
///
/// A tool call begins with exactly the markers plain text rarely starts a
/// line with — a `{` (the tool JSON) or a code fence — so everything from the
/// first such marker stays buffered until the round decision: plain answers
/// flush the remainder at round end (brace-bearing prose arrives as one
/// slightly-late delta), tool-call rounds drop it (the calls go to the
/// executor instead and must never leak as content). The wrapper is what
/// makes the agentic loop stream honestly instead of buffering whole rounds.
struct ToolStreamSink<'a> {
    inner: &'a mut dyn TextSink,
    buffer: String,
    emitted: usize,
}

impl<'a> ToolStreamSink<'a> {
    fn new(inner: &'a mut dyn TextSink) -> Self {
        Self {
            inner,
            buffer: String::new(),
            emitted: 0,
        }
    }

    /// Emit everything up to the first hold marker, if any.
    fn stream_safe(&mut self) -> Result<(), String> {
        let rest = &self.buffer[self.emitted..];
        let hold = match (rest.find('{'), rest.find("```")) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let safe_end = self.emitted + hold.unwrap_or(rest.len());
        if safe_end > self.emitted {
            let delta = self.buffer[self.emitted..safe_end].to_owned();
            self.emitted = safe_end;
            self.inner.push(&delta)?;
        }
        Ok(())
    }

    /// Round decided as a tool call: discard the held remainder.
    fn drop_round(&mut self) {
        self.emitted = self.buffer.len();
    }

    /// Round decided as a plain answer: flush everything still held (the
    /// held tail is prose containing braces, not a tool call).
    fn flush_round(&mut self) -> Result<(), String> {
        if self.buffer.len() > self.emitted {
            let delta = self.buffer[self.emitted..].to_owned();
            self.emitted = self.buffer.len();
            self.inner.push(&delta)?;
        }
        Ok(())
    }
}

impl TextSink for ToolStreamSink<'_> {
    fn push(&mut self, text: &str) -> Result<(), String> {
        self.buffer.push_str(text);
        self.stream_safe()
    }

    /// Per-round boundary inside the tool loop — the round decision (flush
    /// vs drop) is made by the loop after parsing, never here.
    fn finish(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// The loop parses `generation.text`, so the transcript must be captured
    /// even though the safe prefix already streamed.
    fn capture_text(&self) -> bool {
        true
    }

    fn interrupted(&mut self) -> bool {
        self.inner.interrupted()
    }
}

/// Why the decode loop stopped producing tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A natural end: an EOS token, a textual stop marker, or cancellation.
    Stop,
    /// The reserved generation budget (`--max-tokens`) was exhausted.
    Length,
}

impl FinishReason {
    /// Returns the API-facing string used in responses and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// Result of one generation request, including text and timing metadata.
#[derive(Debug, Clone)]
pub struct Generation {
    /// Full generated text. Empty when the sink disabled text capture.
    pub text: String,
    /// Number of prompt tokens fed through prefill.
    pub prompt_tokens: usize,
    /// Number of tokens produced by the decode loop.
    pub generated_tokens: usize,
    /// Time spent before the first decode step: Ant hooks, model setup and
    /// the prompt forward pass — the inference-side time-to-first-token
    /// component (queue wait and tokenization happen upstream of this).
    pub prefill_duration: Duration,
    /// Time spent in the decode loop, excluding prefill and cleanup.
    pub decode_duration: Duration,
    /// Why the loop terminated.
    pub finish_reason: FinishReason,
}

impl Generation {
    /// Decode throughput in tokens per second.
    ///
    /// Returns `None` for empty generations or a zero measured duration, so
    /// callers can distinguish "no measurable speed" from a real zero rate.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let seconds = self.decode_duration.as_secs_f64();
        if self.generated_tokens == 0 || seconds == 0.0 {
            return None;
        }
        Some(self.generated_tokens as f64 / seconds)
    }
}

/// Tool-calling policy requested by an OpenAI-compatible API call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice {
    /// Let the model decide whether a tool call is needed.
    Auto,
    /// Forbid tool calls and answer directly.
    None,
    /// Require the model to call one of the provided tools.
    Required,
}

/// Extra per-request parameters attached to an already-tokenized prompt.
///
/// The struct is intentionally JSON-friendly so HTTP handlers can pass
/// template metadata through without depending on engine internals.
#[derive(Debug, Clone, Default)]
pub struct ChatParams {
    /// JSON array of additional stop markers contributed by the chat template.
    pub additional_stops_json: String,
}

impl ChatParams {
    /// Validates and returns the model's raw text output for non-streaming
    /// tool-call responses.
    ///
    /// Tool-call parsing is currently a pass-through: the `_partial` flag is
    /// accepted for API compatibility but does not change behavior.
    pub fn parse(&self, text: &str, _partial: bool) -> Result<String, String> {
        Ok(text.to_owned())
    }
}

/// Owns the dynamically dispatched backend model and records the device it
/// was loaded on.
///
/// The device field is kept for diagnostics and future routing decisions even
/// when the backend itself reports its device name; the attribute suppresses
/// dead-code warnings without affecting layout or behavior.
struct LoadedModel {
    /// Backend model implementation shared behind the engine mutex.
    model: Box<dyn ModelForward>,
    /// Device selected during backend construction.
    #[allow(dead_code)]
    device: Device,
}

/// Opaque per-request inference session placeholder.
///
/// KV-cache state currently lives inside the backend and is cleared by the
/// engine around each generation, so the context carries no fields yet. The
/// type exists to keep the public API stable if per-request state is added.
pub struct InferenceContext;

/// Loaded model plus everything needed to turn chat messages into tokens and
/// tokens back into streamed text.
///
/// The engine is shared (`&self`) by request handlers. The backend model is
/// protected by a mutex because it may contain a mutable KV cache; tokenization
/// and prompt rendering are immutable and can run concurrently with unrelated
/// work. Ant bookkeeping uses a second mutex so residency checks do not
/// contend with the model lock while a request is being prepared.
/// Cross-generation KV prefix reuse store: the engine keeps the most recent
/// post-prefill KV snapshots keyed by their exact prompt tokens, so a request
/// whose history extends a cached prompt (multi-turn chat, agentic tool
/// rounds, identical retries) skips re-prefilling the shared prefix. Newest
/// entries live at the back; eviction is LRU under both an entry-count and a
/// total-byte budget (KV state is O(context) per entry, so unbounded caching
/// would balloon memory).
struct PrefixCache {
    entries: VecDeque<PrefixCacheEntry>,
}

struct PrefixCacheEntry {
    /// The exact prompt tokens the snapshot was captured for.
    tokens: Vec<u32>,
    /// KV state taken right after that prompt's prefill (before decode).
    snapshot: Arc<KvSnapshot>,
    /// Snapshot size in bytes, kept for the eviction budget.
    bytes: usize,
    /// The smallest reuse point the snapshot honors (the pruned window
    /// layers' floor; 0 = any). A partial reuse below it would read rows the
    /// snapshot does not carry, so the hit is suppressed and the prompt
    /// re-prefills — the output stays correct, only slower.
    min_restore_keep: usize,
}

/// At most this many recent prompts are cached.
const PREFIX_CACHE_MAX_ENTRIES: usize = 4;
/// Total snapshot bytes the cache may hold before LRU eviction kicks in.
const PREFIX_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Prompts shorter than this are not cached — too little history to reuse.
const PREFIX_CACHE_MIN_TOKENS: usize = 16;
/// Reuse below this many shared positions costs more than it saves.
const PREFIX_MIN_REUSE_POSITIONS: usize = 8;

impl PrefixCache {
    /// Longest cached prefix of `prompt`: `(positions, snapshot)` where the
    /// entry's tokens match `prompt[..positions]` and at least one prompt
    /// token remains to forward (a full hit has no stored logits to return,
    /// and re-forwarding the final token is cheap). Touches the entry (LRU)
    /// on hit.
    fn longest_prefix(&mut self, prompt: &[u32]) -> Option<(usize, Arc<KvSnapshot>)> {
        // (shared positions, entry index) of the best match so far.
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let shared = entry
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(left, right)| left == right)
                .count()
                .min(prompt.len().saturating_sub(1));
            if shared >= PREFIX_MIN_REUSE_POSITIONS
                && shared >= entry.min_restore_keep
                && best.is_none_or(|(best_shared, _)| shared > best_shared)
            {
                best = Some((shared, index));
            }
        }
        let (shared, index) = best?;
        let entry = self.entries.remove(index)?;
        self.entries.push_back(entry);
        let entry = self.entries.back()?;
        Some((shared, Arc::clone(&entry.snapshot)))
    }

    /// Inserts a post-prefill snapshot for `tokens`, evicting
    /// least-recently-used entries until both budgets hold.
    fn insert(&mut self, tokens: Vec<u32>, snapshot: KvSnapshot) {
        let bytes = snapshot.storage_bytes();
        let min_restore_keep = snapshot.min_restore_keep;
        self.entries.push_back(PrefixCacheEntry {
            tokens,
            snapshot: Arc::new(snapshot),
            bytes,
            min_restore_keep,
        });
        let mut total: usize = self.entries.iter().map(|entry| entry.bytes).sum();
        while self.entries.len() > PREFIX_CACHE_MAX_ENTRIES
            || (total > PREFIX_CACHE_MAX_BYTES && self.entries.len() > 1)
        {
            let evicted = self
                .entries
                .pop_front()
                .map(|entry| entry.bytes)
                .unwrap_or(0);
            total = total.saturating_sub(evicted);
        }
    }
}

pub struct Engine {
    /// Backend model and its selected device, guarded because decoding
    /// mutates the KV cache.
    model: Mutex<LoadedModel>,
    /// The decoded token-text table for the grammar masking (L5): built
    /// lazily on the first JSON-constrained request, cached for the
    /// process lifetime. `None` until needed.
    token_texts: std::sync::Mutex<Option<std::sync::Arc<Vec<String>>>>,
    /// Hugging Face tokenizer used for both prompt encoding and output
    /// decoding.
    tokenizer: Tokenizer,
    /// Human-readable model identifier (usually the directory or file name).
    model_id: String,
    /// Architecture name used for backend and template lookup.
    architecture: Option<String>,
    /// Function that renders `ChatMessage`s into the model's prompt format.
    prompt_renderer: super::registry::PromptRenderer,
    /// Effective context cap: model limit, family cap, and `--ctx-size`
    /// combined.
    max_position_embeddings: usize,
    /// Token ids that terminate generation, including stop-marker tokens
    /// resolved through the vocabulary.
    eos_token_ids: HashSet<u32>,
    /// Textual markers stripped from output when encountered.
    stop_markers: Vec<String>,
    /// Planned residency tier ("vram", "ram", or "disk") per atomic unit.
    ant_plan: std::collections::BTreeMap<String, String>,
    /// Bytes counted as resident immediately after loading.
    ant_resident_bytes: u64,
    /// VRAM pool budget used by Ant decisions.
    ant_budget_bytes: u64,
    /// Original Ant configuration, retained so runtime swaps can re-create a
    /// manager with the same settings.
    ant_settings: Option<AntSettings>,
    /// Atomic weight units discovered for this model.
    ant_units: Vec<AntUnit>,
    /// Model directory, needed by Ant for paging files in and out.
    ant_model_dir: Option<PathBuf>,
    /// Whether the selected device is an accelerator, which gates budget
    /// enforcement behavior.
    ant_device_accelerator: bool,
    /// Per-layer residency summary used for diagnostics.
    ant_layer_summary: Vec<AntLayerResidency>,
    /// Static per-unit metadata resolved at load time.
    ant_unit_index: std::collections::BTreeMap<String, AntUnitRuntime>,
    /// Mutable cross-request Ant bookkeeping.
    ant_runtime: Mutex<AntRuntimeState>,
    /// Cross-generation KV prefix cache (see [`PrefixCache`]); consulted and
    /// refilled by `generate_inner`. Backends without KV snapshot support
    /// simply never hit it.
    prefix_cache: Mutex<PrefixCache>,
    /// The speculative draft model (L6), attached via `load_draft` — a
    /// smaller same-tokenizer checkpoint whose proposals the target verifies
    /// in one batched forward. `None` (the default) rides the plain
    /// single-token decode loop. The whole pair rides the `speculative`
    /// capability (beta); default builds carry neither field.
    #[cfg(feature = "speculative")]
    speculative: Mutex<Option<Box<dyn ModelForward>>>,
    /// The trained draft head (2.0): an MLP-only drafter reading the
    /// target's last hidden states, attached via `load_draft_head`. The
    /// head-drafted loop replaces the sibling-draft loop when attached.
    #[cfg(feature = "speculative")]
    draft_head: Mutex<Option<std::sync::Arc<crate::chat::draft_head::DraftHeadExecutor>>>,
    /// The target's own MTP block as the drafter (2.1.2): auto-attached at
    /// load when the checkpoint ships the `mtp.*` units — zero config.
    #[cfg(feature = "speculative")]
    mtp_draft: Mutex<Option<std::sync::Arc<std::sync::Mutex<crate::chat::draft_head::MtpDraftExecutor>>>>,
    /// The HF model_type ("qwen2") — the draft head's family fingerprint.
    #[cfg(feature = "speculative")]
    model_family: String,
    /// The model's hidden and vocab from the HF config — the draft head's
    /// fingerprint dims. 0 when the config omits them (the check skips).
    #[cfg(feature = "speculative")]
    hidden_size: usize,
    #[cfg(feature = "speculative")]
    vocab_size: usize,
}

/// Deserialized subset of a Hugging Face `config.json` needed by the engine.
#[derive(Debug, Deserialize)]
struct ModelConfig {
    /// Model family identifier, used as the architecture fallback.
    model_type: String,
    /// Explicit architecture class names, when present.
    architectures: Option<Vec<String>>,
    /// EOS token id(s), which may be a single number or an array.
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    /// Maximum trained context length; defaults when the field is absent.
    #[serde(default = "default_context_size")]
    max_position_embeddings: usize,
}

/// Serde default for models whose config omits `max_position_embeddings`.
fn default_context_size() -> usize {
    4096
}

/// Ranks a residency tier for eviction ordering.
///
/// Lower values are more valuable (VRAM before RAM); unknown tiers sort last
/// so they are evicted first. The numeric order is inverted by callers that
/// sort descending when choosing victims.
fn ant_tier_priority(tier: &str) -> u64 {
    match tier {
        "vram" => 0,
        // The unified affinity is the host RAM's priority (on a
        // unified-memory Mac the single pool IS the host memory).
        "ram" | "unified" => 1,
        _ => 2,
    }
}

/// Selects the weight shards that the loader should map for the current Ant
/// plan.
///
/// A shard is kept when at least one atomic unit sourced from it is neither
/// disk-tier nor evicted at load time. Several units normally share a shard,
/// so the result is a de-duplicated set of shard paths derived from the
/// original ordered weight list. Disk-only and evicted units are excluded so
/// the backend does not fault their pages in during loading.
fn ant_resident_weight_paths(
    weight_paths: &[PathBuf],
    units: &[AntUnit],
    plan: &std::collections::BTreeMap<String, String>,
    evicted: &[String],
) -> Vec<PathBuf> {
    // Collect source file names (not full paths) because the manifest stores
    // shard-relative names while the loader receives parent-joined paths.
    let mut keep: std::collections::HashSet<String> = std::collections::HashSet::new();
    for unit in units {
        // Units missing from the plan are treated as VRAM residents, matching
        // the loader's default assumption elsewhere.
        let tier = plan
            .get(&unit.unit_id)
            .map(|tier| tier.as_str())
            .unwrap_or("vram");
        if tier == "disk" || evicted.iter().any(|e| e == &unit.unit_id) {
            continue;
        }
        keep.insert(unit.source_file.clone());
    }
    // Preserve the caller's shard order; only the membership test is
    // name-based. `file_name` guards against a manifest entry that embeds a
    // directory, and non-UTF-8 names simply cannot match a manifest entry.
    let mut paths = weight_paths.to_vec();
    paths.retain(|path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| keep.contains(name))
    });
    paths
}

/// Applies the VRAM budget to the initial residency plan and evicts units that
/// do not fit.
///
/// Only accelerator devices enforce the budget here: on CPU the "VRAM" pool
/// is conceptual and real memory pressure is handled by the OS. Eviction
/// walks the lowest-value tiers first (RAM before VRAM, and higher layer ids
/// before lower ones within a tier). Evictions are best-effort; a failed
/// `evict_unit` leaves the unit resident and keeps counting against the
/// budget. Returns the remaining resident byte count and the successfully
/// evicted unit ids so callers can update their bookkeeping.
fn ant_apply_budget(
    manager: &Ant,
    dst_dir: &Path,
    units: &[AntUnit],
    plan: &std::collections::BTreeMap<String, String>,
    budget_bytes: u64,
    device_is_accelerator: bool,
) -> (u64, Vec<String>) {
    let mut resident_bytes = 0u64;
    let mut evicted: Vec<String> = Vec::new();
    // Tuple layout: (tier priority, byte size, unit id). Priority is kept so
    // the sort can order victims without looking the unit up again.
    let mut resident: Vec<(u64, u64, String)> = Vec::new();
    for unit in units {
        let tier = plan
            .get(&unit.unit_id)
            .map(|tier| tier.as_str())
            .unwrap_or("vram");
        if tier != "disk" {
            // Saturating arithmetic avoids overflow on adversarial manifests
            // with absurdly large declared sizes.
            resident_bytes = resident_bytes.saturating_add(unit.byte_size());
            resident.push((
                ant_tier_priority(tier),
                unit.byte_size(),
                unit.unit_id.clone(),
            ));
        }
    }
    // A zero budget means "unlimited" and skips the eviction pass entirely.
    if device_is_accelerator && budget_bytes > 0 && resident_bytes > budget_bytes {
        // Descending priority evicts RAM-tier units before VRAM-tier ones.
        resident.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, bytes, unit_id) in resident {
            if resident_bytes <= budget_bytes {
                break;
            }
            if manager.evict_unit(dst_dir, &unit_id).is_ok() {
                resident_bytes = resident_bytes.saturating_sub(bytes);
                evicted.push(unit_id);
            }
        }
    }
    (resident_bytes, evicted)
}

/// Runtime residency facts for one atomic unit, resolved once at load time.
///
/// Keeping these values in a map indexed by unit id avoids re-parsing the
/// manifest or re-querying metadata during the hot generation path, while
/// still allowing swaps to update byte accounting cheaply.
#[derive(Debug, Clone)]
struct AntUnitRuntime {
    /// Serialized size of the unit in bytes.
    bytes: u64,
    /// Transformer layer the unit belongs to; -1 typically marks embeddings
    /// or other non-layer tensors.
    layer_id: i32,
    /// Planned tier at load time ("vram", "ram", or "disk").
    tier: String,
    /// Pinned units are exempt from eviction (for example the output head).
    pinned: bool,
}

/// Phase 3: cross-generation Ant bookkeeping. Tracks VRAM/RAM occupancy, the
/// units evicted at runtime, and the in-memory (RAM-tier) units that are next
/// in line for promotion into VRAM, so every swap re-checks the budget before
/// it executes and only swaps in as memory becomes available.
///
/// The state is protected by `Engine::ant_runtime` rather than living inside
/// the model lock, which lets a request plan its residency changes before it
/// needs exclusive access to the backend.
#[derive(Default)]
struct AntRuntimeState {
    /// Bytes currently accounted to the VRAM pool.
    vram_used_bytes: u64,
    /// Bytes currently accounted to the RAM pool.
    ram_used_bytes: u64,
    /// Units that were evicted and are therefore not resident.
    evicted: HashSet<String>,
    /// Disk-tier units paged in at runtime; they are resident although the
    /// plan places them on disk.
    runtime_resident: HashSet<String>,
    /// RAM-tier resident units, in layer order: the in-memory portion next in
    /// line for promotion / swapping into VRAM.
    promotion_queue: Vec<String>,
    /// Number of successful swap-ins since load, for diagnostics.
    swaps_in: u64,
    /// Number of successful swap-outs since load, for diagnostics.
    swaps_out: u64,
    /// Number of swap attempts rejected because the budget did not fit.
    swap_skips: u64,
}

/// Construction, residency management, prompt preparation, and generation for
/// a loaded model.
///
/// Methods that only inspect immutable metadata take `&self`; decoding takes
/// `&self` as well and relies on the model mutex for interior mutability so a
/// single `Engine` can be shared across threads or requests.
impl Engine {
    /// Loads a model directory or Safetensors file and prepares it for chat.
    ///
    /// The method performs the following phases in order: validate thread and
    /// context arguments, read configuration (falling back to the manifest
    /// snapshot), load the tokenizer, resolve weight shards, choose a prompt
    /// renderer, build the Ant residency plan, select and construct the
    /// backend, then derive EOS ids, stop markers, and the effective context
    /// limit. All failures are reported as human-readable strings because
    /// this API is consumed directly by CLI and server error paths.
    pub fn load(
        path: &Path,
        threads: Option<usize>,
        ctx_size: usize,
        ant: Option<&AntSettings>,
    ) -> Result<Self, String> {
        // A zero context cannot hold even an empty prompt, and downstream
        // token budget arithmetic would underflow semantically.
        if ctx_size == 0 {
            return Err("--ctx-size must be greater than 0.".into());
        }
        // Fall back to the number of physical cores for the Rayon pool. The
        // `.max(1)` protects unusual platforms that report zero CPUs.
        let threads = threads.unwrap_or_else(|| num_cpus::get_physical().max(1));
        if threads == 0 {
            return Err("--threads must be greater than 0.".into());
        }
        // Reuse the existing global pool when one is already initialized
        // (e.g. in-process callers such as the test harness). A second
        // `build_global` fails, but that is expected and intentionally ignored
        // so repeated engine loads share one pool instead of panicking.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
        // Both a directory and a direct shard path are accepted; for a file we
        // use its parent as the root for config, tokenizer, and manifest.
        let model_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        let config_path = model_dir.join("config.json");
        let config_bytes = match fs::read(&config_path) {
            Ok(bytes) => bytes,
            Err(read_error) => {
                // Ant: a prepared directory is self-describing — rebuild a
                // minimal config from the manifest snapshot so a missing
                // config.json does not gate loading.
                synth_config_from_manifest(model_dir, &read_error)?
            }
        };
        // Keep both a raw JSON tree (passed to backends that need extra
        // architecture-specific fields) and a typed view for the common fields.
        let raw_config: serde_json::Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| format!("Invalid model configuration: {error}"))?;
        let config: ModelConfig = serde_json::from_value(raw_config.clone())
            .map_err(|error| format!("Invalid model configuration: {error}"))?;
        // The draft head's fingerprint dims (the family/hidden/vocab the
        // checkpoint must match), read before the raw tree moves into a
        // backend loader. 0 when the config omits them (the check skips).
        #[cfg(feature = "speculative")]
        let model_family = config.model_type.clone();
        #[cfg(feature = "speculative")]
        let hf_hidden_size = raw_config
            .get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        #[cfg(feature = "speculative")]
        let hf_vocab_size = raw_config
            .get("vocab_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        // Prefer the first declared architecture class name; fall back to the
        // model_type (for example "llama" or "qwen2") when the list is absent.
        let architecture = config
            .architectures
            .as_ref()
            .and_then(|architectures| architectures.first())
            .map(String::as_str)
            .unwrap_or(config.model_type.as_str())
            .to_owned();
        // Template lookup doubles as the architecture support check: an
        // unregistered architecture cannot be rendered or loaded.
        let template = super::registry::chat_template_for_architecture(&architecture)
            .ok_or_else(|| format!("Unsupported model architecture '{architecture}'."))?;

        // Tokenizer loading is independent of weight loading and fails early
        // with a path-specific message to make setup errors easy to diagnose.
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer_bytes = fs::read(&tokenizer_path).map_err(|error| {
            format!(
                "Failed to read tokenizer '{}': {error}",
                tokenizer_path.display()
            )
        })?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes).map_err(|error| {
            format!(
                "Failed to load tokenizer '{}': {error}",
                tokenizer_path.display()
            )
        })?;
        // Weight discovery also returns manifest-provided stop markers, which
        // are more authoritative than the architecture defaults.
        let (weight_paths, manifest_stop_markers) = resolve_model_files(path)?;
        let vocabulary = tokenizer.get_vocab(true);
        // Llama 3-style header templates must not be used with a tokenizer
        // that lacks the special header tokens, or the model would see literal
        // text instead of control tokens. Manifest markers take precedence;
        // without a manifest we probe the vocabulary directly.
        let use_header_renderer = template.header_renderer.is_some()
            && (manifest_stop_markers
                .as_ref()
                .is_some_and(|markers| markers.iter().any(|marker| marker == "<|eot_id|>"))
                || manifest_stop_markers.is_none()
                    && vocabulary.contains_key("<|start_header_id|>")
                    && vocabulary.contains_key("<|eot_id|>"));
        let prompt_renderer = if use_header_renderer {
            // `header_renderer` was checked for `Some` above; `unwrap_or`
            // merely avoids an unwrap and keeps the classic renderer as a
            // defensive fallback.
            template.header_renderer.unwrap_or(template.render)
        } else {
            template.render
        };
        // Any non-CPU device string is treated as an accelerator request. The
        // exact backend is resolved later by the model registry.
        let device_is_accelerator =
            std::env::var("CHEETAH_DEVICE").unwrap_or_else(|_| "cpu".into()) != "cpu";
        let mut effective_weight_paths = weight_paths.to_vec();
        let mut ant_plan = std::collections::BTreeMap::new();
        let mut ant_resident_bytes = 0u64;
        let mut ant_budget_bytes = AntSettings::default().vram_pool_bytes;
        let mut ant_settings = ant.cloned();
        let mut ant_units: Vec<AntUnit> = Vec::new();
        let mut ant_evicted: Vec<String> = Vec::new();
        let mut ant_layer_summary: Vec<AntLayerResidency> = Vec::new();
        let mut ant_unit_index: std::collections::BTreeMap<String, AntUnitRuntime> =
            std::collections::BTreeMap::new();
        let mut ant_runtime = AntRuntimeState::default();
        if let Some(settings) = ant {
            ant_budget_bytes = settings.vram_pool_bytes;
            if settings.enabled {
                // The topology gate: a declared-but-unexecutable topology
                // refuses LOUDLY with the capability named precisely (the
                // schema v2 convention). The unified topology executes on
                // the NATIVE backend when Ant-UMA is compiled: on a
                // unified-memory Mac the host RAM IS the GPU-accessible
                // pool — the store's Resident tier maps the unified
                // affinity directly.
                if !settings.topology.executable() {
                    return Err(format!(
                        "Ant settings declare the '{}' memory topology: {}. Set \"topology\": \"discrete_gpu\" in {} or remove the key.",
                        settings.topology.as_config_name(),
                        settings.topology.refusal(),
                        crate::ant::CHEETAH_ANT_SETTINGS_FILENAME,
                    ));
                }
                // Ant: derive the atomic-unit residency plan from the units manifest.
                //  Ant: 从 units manifest 派生原子单元驻留计划。
                if let Ok(manager) = Ant::with_settings(settings) {
                    if let Ok(units) = manager.units_for_model(model_dir) {
                        let plan = manager.plan_residency(&units);
                        for unit in &units {
                            let tier = plan
                                .get(&unit.unit_id)
                                .map(|tier| tier.as_str())
                                .unwrap_or("vram");
                            ant_plan.insert(unit.unit_id.clone(), tier.to_string());
                        }
                        let (resident_bytes, evicted_units) = ant_apply_budget(
                            &manager,
                            model_dir,
                            &units,
                            &plan,
                            ant_budget_bytes,
                            device_is_accelerator,
                        );
                        ant_resident_bytes = resident_bytes;
                        // Phase 2: track partial-layer residency for observability.
                        ant_layer_summary = Ant::layer_residency_summary(&units, &plan);
                        // Phase 3: seed the runtime bookkeeping from the load plan.
                        let mut promotion_queue: Vec<(i32, String)> = Vec::new();
                        for unit in &units {
                            let tier = plan
                                .get(&unit.unit_id)
                                .map(String::as_str)
                                .unwrap_or("vram");
                            let evicted = evicted_units.iter().any(|e| e == &unit.unit_id);
                            ant_unit_index.insert(
                                unit.unit_id.clone(),
                                AntUnitRuntime {
                                    bytes: unit.byte_size(),
                                    layer_id: unit.layer_id,
                                    tier: tier.to_string(),
                                    pinned: settings
                                        .resident_units
                                        .iter()
                                        .any(|pinned| pinned == &unit.unit_id),
                                },
                            );
                            if evicted {
                                ant_runtime.evicted.insert(unit.unit_id.clone());
                                continue;
                            }
                            match tier {
                                "vram" => {
                                    ant_runtime.vram_used_bytes = ant_runtime
                                        .vram_used_bytes
                                        .saturating_add(unit.byte_size());
                                }
                                "ram" => {
                                    ant_runtime.ram_used_bytes =
                                        ant_runtime.ram_used_bytes.saturating_add(unit.byte_size());
                                    promotion_queue.push((unit.layer_id, unit.unit_id.clone()));
                                }
                                _ => {}
                            }
                        }
                        promotion_queue.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        ant_runtime.promotion_queue = promotion_queue
                            .into_iter()
                            .map(|(_, unit_id)| unit_id)
                            .collect();
                        ant_units = units;
                        ant_evicted = evicted_units;
                    }
                    ant_settings = Some(settings.clone());
                }
            }
        }
        if let Some(settings) = ant
            && settings.enabled
            && !ant_units.is_empty()
        {
            effective_weight_paths =
                ant_resident_weight_paths(&weight_paths, &ant_units, &ant_plan, &ant_evicted);
        }
        // Ant: resolve the inference device from the residency plan. Resident VRAM
        // units load into the accelerator device; resident RAM-only units load into
        // the CPU device; disk units are excluded before the loader runs.
        let mut ant_resident_device: Option<Device> = None;
        let mut ant_resident_device_is_accelerator = device_is_accelerator;
        if let Some(settings) = ant_settings.as_ref()
            && settings.enabled
            && !ant_units.is_empty()
        {
            let mut resident_tiers: Vec<&str> = Vec::new();
            for unit in &ant_units {
                let tier = ant_plan
                    .get(&unit.unit_id)
                    .map(|tier| tier.as_str())
                    .unwrap_or("vram");
                if tier == "disk" || ant_evicted.iter().any(|e| e == &unit.unit_id) {
                    continue;
                }
                resident_tiers.push(tier);
            }
            if !resident_tiers.is_empty() {
                if resident_tiers.contains(&"vram") && device_is_accelerator {
                    let selected = std::env::var("CHEETAH_DEVICE").unwrap_or_else(|_| "cpu".into());
                    ant_resident_device = Some(super::registry::backend_device(&selected)?);
                } else if !resident_tiers.contains(&"vram") {
                    ant_resident_device = Some(Device::Cpu);
                    ant_resident_device_is_accelerator = false;
                }
            }
        }
        // Ant: prefer the native mmap-backed CPU backend for architectures that
        // support it — its tiers act on real pages.
        let native_enabled = std::env::var("CHEETAH_NATIVE")
            .map(|value| value != "0")
            .unwrap_or(true);
        let native_model = if device_is_accelerator || !native_enabled {
            None
        } else {
            match super::registry::backend_loader_for_architecture(&architecture, "native") {
                Some(super::registry::BackendLoader::Native(loader)) => {
                    let family = super::registry::family_for_architecture(&architecture)
                        .ok_or_else(|| {
                            format!(
                                "Architecture '{architecture}' registers a native backend without family parameters."
                            )
                        })?;
                    Some(
                        loader(model_dir, &config_bytes, &raw_config, &ant_plan, family)
                            .map(|runtime| (Device::Cpu, runtime))?,
                    )
                }
                _ => None,
            }
        };
        let (device, model) = if let Some((device, model)) = native_model {
            (device, model)
        } else if let Some(resident_device) = ant_resident_device {
            super::registry::load_model_for_device(
                &effective_weight_paths,
                &config_bytes,
                raw_config.clone(),
                &architecture,
                resident_device,
                &ant_plan,
            )?
        } else {
            super::registry::load_model(
                &effective_weight_paths,
                &config_bytes,
                raw_config,
                &architecture,
                &ant_plan,
            )?
        };
        let mut eos_token_ids = HashSet::new();
        if let Some(value) = config.eos_token_id {
            match value {
                serde_json::Value::Number(number) => {
                    if let Some(id) = number.as_u64().and_then(|id| u32::try_from(id).ok()) {
                        eos_token_ids.insert(id);
                    }
                }
                serde_json::Value::Array(ids) => {
                    for id in ids {
                        if let Some(id) = id.as_u64().and_then(|id| u32::try_from(id).ok()) {
                            eos_token_ids.insert(id);
                        }
                    }
                }
                _ => {}
            }
        }
        let stop_markers = manifest_stop_markers.unwrap_or_else(|| {
            super::registry::stop_markers_for_architecture(&architecture)
                .iter()
                .map(|marker| (*marker).to_owned())
                .collect()
        });
        for marker in &stop_markers {
            if let Some(id) = vocabulary.get(marker) {
                eos_token_ids.insert(*id);
            }
        }
        let family_context_cap = super::registry::family_for_architecture(&architecture)
            .and_then(|family| family.max_position_embeddings)
            .unwrap_or(usize::MAX);
        let this = Self {
            model: Mutex::new(LoadedModel { model, device }),
            token_texts: std::sync::Mutex::new(None),
            tokenizer,
            model_id: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("model")
                .to_owned(),
            architecture: Some(architecture),
            prompt_renderer,
            max_position_embeddings: config
                .max_position_embeddings
                .min(ctx_size)
                .min(family_context_cap),
            eos_token_ids,
            stop_markers,
            ant_plan,
            ant_resident_bytes,
            ant_budget_bytes,
            ant_settings,
            ant_units,
            ant_model_dir: Some(model_dir.to_path_buf()),
            ant_device_accelerator: ant_resident_device_is_accelerator,
            ant_layer_summary,
            ant_unit_index,
            ant_runtime: Mutex::new(ant_runtime),
            prefix_cache: Mutex::new(PrefixCache {
                entries: VecDeque::new(),
            }),
            #[cfg(feature = "speculative")]
            speculative: Mutex::new(None),
            #[cfg(feature = "speculative")]
            draft_head: Mutex::new(None),
            #[cfg(feature = "speculative")]
            mtp_draft: Mutex::new(None),
            #[cfg(feature = "speculative")]
            model_family,
            #[cfg(feature = "speculative")]
            hidden_size: hf_hidden_size,
            #[cfg(feature = "speculative")]
            vocab_size: hf_vocab_size,
        };
        // The draft head (2.0): CHEETAH_DRAFT_HEAD=<checkpoint dir> attaches
        // the trained head at load — the same documented env axis as the
        // quant selectors and CHEETAH_LORA. The `speculative` capability
        // (beta) gates it: without the feature the env var is inert.
        #[cfg(feature = "speculative")]
        if let Ok(dir) = std::env::var("CHEETAH_DRAFT_HEAD") {
            this.load_draft_head(std::path::Path::new(&dir))?;
        }
        // The MTP auto-wiring (2.1.2): the checkpoint's own draft block
        // attaches when present (the `mtp.*` units) — zero config. An
        // explicitly attached trained head wins (the env attach ran above);
        // CHEETAH_NO_MTP=1 opts out.
        #[cfg(feature = "speculative")]
        if std::env::var("CHEETAH_NO_MTP").as_deref() != Ok("1") {
            if let Some(executor) = this.model.lock().expect("model mutex").model.mtp_draft() {
                println!("cheetah: the MTP draft block attached (the checkpoint's own drafter — speculative rounds enabled)");
                *this.mtp_draft.lock().expect("the mtp mutex") = Some(executor);
            }
        }
        Ok(this)
    }

    /// The loaded model's display id (file stem or directory name).
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// The resolved architecture name from the model config; `None` when nothing was named.
    pub fn model_architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
    }

    /// Backend device label forwarded from the boxed [`ModelForward`] runtime.
    pub fn device_name(&self) -> &'static str {
        let loaded = self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loaded.model.device_name()
    }

    /// Ant: whether current runtime residency (VRAM + RAM occupancy tracked by
    /// the Phase 3 bookkeeping) stays within the configured budget.
    /// The planned resident bytes (VRAM + RAM) — the multi-tenant serve
    /// admission reduces the next tenant's budgets by this sum so the
    /// residents' total can never exceed the machine budget.
    pub fn ant_resident_bytes(&self) -> u64 {
        self.ant_resident_bytes
    }

    pub fn ant_within_budget(&self) -> bool {
        let state = self.ant_lock_runtime();
        state.vram_used_bytes.saturating_add(state.ram_used_bytes) <= self.ant_budget_bytes
    }

    /// Ant: push tier transitions into the model's real memory pages when the
    /// backend owns mmap-backed weights (native CPU backend); host-resident
    /// models report no tier control and only keep the C-side bookkeeping.
    fn ant_apply_real_tier(&self, page_ins: &[(String, i32)], evictions: &[String]) {
        if page_ins.is_empty() && evictions.is_empty() {
            return;
        }
        let Ok(mut loaded) = self.model.lock() else {
            return;
        };
        let Some(control) = loaded.model.as_ant_tier_control() else {
            return;
        };
        for (unit_id, tier) in page_ins {
            control.page_in_unit(unit_id, *tier);
        }
        for unit_id in evictions {
            control.evict_unit(unit_id);
        }
    }

    /// Locks the Ant bookkeeping mutex, recovering poisoned locks instead of
    /// panicking the server or REPL.
    fn ant_lock_runtime(&self) -> std::sync::MutexGuard<'_, AntRuntimeState> {
        self.ant_runtime
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Phase 3: page one unit in at `tier_value`, re-checking the configured
    /// budget before the swap executes. VRAM-targeted swaps evict residents to
    /// make room only when both VRAM swap and `allow_evict` permit it; the
    /// budget is re-checked before each eviction and once more before the
    /// swap-in itself, so units only swap in as memory becomes available.
    /// Returns true when the swap-in executed.
    fn ant_swap_in_unit(
        &self,
        manager: &Ant,
        unit_id: &str,
        tier_value: i32,
        allow_evict: bool,
    ) -> bool {
        let Some(settings) = self.ant_settings.as_ref() else {
            return false;
        };
        let Some(runtime) = self.ant_unit_index.get(unit_id) else {
            return false;
        };
        let mut state = self.ant_lock_runtime();
        if tier_value == 0 {
            // Eviction candidates run from the highest layer backwards; pinned
            // units, already-evicted units and the swap-in target never move.
            let mut evictable: Vec<(u64, i32, String)> = self
                .ant_unit_index
                .iter()
                .filter(|(candidate_id, candidate)| {
                    candidate_id.as_str() != unit_id
                        && candidate.tier == "vram"
                        && !candidate.pinned
                        && !state.evicted.contains(*candidate_id)
                })
                .map(|(candidate_id, candidate)| {
                    (candidate.bytes, candidate.layer_id, candidate_id.clone())
                })
                .collect();
            evictable.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
            let evictable: Vec<(u64, String)> = evictable
                .into_iter()
                .map(|(bytes, _, candidate_id)| (bytes, candidate_id))
                .collect();
            let Some(evictions) = ant_swap_fit(
                state.vram_used_bytes,
                settings.vram_pool_bytes,
                runtime.bytes,
                settings.allow_vram_swap && allow_evict,
                &evictable,
            ) else {
                state.swap_skips = state.swap_skips.saturating_add(1);
                return false;
            };
            if !evictions.is_empty() {
                let Some(model_dir) = self.ant_model_dir.as_deref() else {
                    return false;
                };
                for eviction in &evictions {
                    if manager.evict_unit(model_dir, eviction).is_ok() {
                        if let Some(evicted_runtime) = self.ant_unit_index.get(eviction) {
                            state.vram_used_bytes =
                                state.vram_used_bytes.saturating_sub(evicted_runtime.bytes);
                        }
                        state.evicted.insert(eviction.clone());
                        state.swaps_out = state.swaps_out.saturating_add(1);
                        // Ant: drop the unit's real pages on mmap backends.
                        self.ant_apply_real_tier(&[], std::slice::from_ref(eviction));
                    }
                }
                // Re-check before the swap: only proceed once the pool fits.
                if state.vram_used_bytes.saturating_add(runtime.bytes) > settings.vram_pool_bytes {
                    state.swap_skips = state.swap_skips.saturating_add(1);
                    return false;
                }
            }
            if manager.page_in(unit_id, 0).is_err() {
                return false;
            }
            // Ant: fault the unit's real pages in on mmap backends.
            self.ant_apply_real_tier(&[(unit_id.to_string(), 0)], &[]);
            state.vram_used_bytes = state.vram_used_bytes.saturating_add(runtime.bytes);
            state.swaps_in = state.swaps_in.saturating_add(1);
            state.evicted.remove(unit_id);
            // A VRAM swap-in leaves the promotion line.
            state.promotion_queue.retain(|queued| queued != unit_id);
            true
        } else {
            // RAM-targeted swap: enforce the RAM budget and skip when it does
            // not fit (evicting RAM residents to disk to make room thrashes).
            if state.ram_used_bytes.saturating_add(runtime.bytes) > settings.ram_budget_bytes {
                state.swap_skips = state.swap_skips.saturating_add(1);
                return false;
            }
            if manager.page_in(unit_id, 1).is_err() {
                return false;
            }
            // Ant: fault the unit's real pages in on mmap backends.
            self.ant_apply_real_tier(&[(unit_id.to_string(), 1)], &[]);
            state.swaps_in = state.swaps_in.saturating_add(1);
            if state.evicted.remove(unit_id) || state.runtime_resident.insert(unit_id.to_string()) {
                state.ram_used_bytes = state.ram_used_bytes.saturating_add(runtime.bytes);
            }
            // A newly RAM-resident unit joins the promotion line.
            if runtime.tier == "ram"
                && !state.promotion_queue.iter().any(|queued| queued == unit_id)
            {
                state.promotion_queue.push(unit_id.to_string());
            }
            true
        }
    }

    /// Generation hook: applies per-request resident-unit overrides — units the
    /// request pins that sit on the disk tier or were evicted are swapped back
    /// in (budget-checked, evictions allowed).
    fn apply_ant_request_overrides(&self, overrides: &HashSet<String>) -> Result<(), String> {
        let Some(settings) = self.ant_settings.as_ref() else {
            return Ok(());
        };
        if !settings.enabled || overrides.is_empty() || self.ant_units.is_empty() {
            return Ok(());
        }
        let Ok(manager) = Ant::with_settings(settings) else {
            return Ok(());
        };
        let targets: Vec<(String, i32)> = {
            let state = self.ant_lock_runtime();
            self.ant_units
                .iter()
                .filter(|unit| overrides.contains(&unit.unit_id))
                .filter(|unit| {
                    let tier = self
                        .ant_plan
                        .get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram");
                    if tier == "disk" {
                        return true;
                    }
                    state.evicted.contains(&unit.unit_id)
                })
                .map(|unit| {
                    let tier = self
                        .ant_plan
                        .get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram");
                    (unit.unit_id.clone(), if tier == "vram" { 0 } else { 1 })
                })
                .collect()
        };
        for (unit_id, tier_value) in targets {
            let _ = self.ant_swap_in_unit(&manager, &unit_id, tier_value, true);
        }
        Ok(())
    }

    /// Generation hook: swaps up to `prefetch_stages` evicted resident-tier
    /// units back in, ordered by tier priority then layer id — every swap
    /// re-checks the budget before it executes.
    fn prefetch_ant_units(&self) -> Result<(), String> {
        let Some(settings) = self.ant_settings.as_ref() else {
            return Ok(());
        };
        if !settings.enabled || settings.prefetch_stages <= 0 || self.ant_units.is_empty() {
            return Ok(());
        }
        let Ok(manager) = Ant::with_settings(settings) else {
            return Ok(());
        };
        let mut candidates: Vec<(u64, i32, String, i32)> = {
            let state = self.ant_lock_runtime();
            if state.evicted.is_empty() {
                return Ok(());
            }
            self.ant_units
                .iter()
                .filter(|unit| state.evicted.contains(&unit.unit_id))
                .filter(|unit| {
                    self.ant_plan
                        .get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram")
                        != "disk"
                })
                .map(|unit| {
                    let tier = self
                        .ant_plan
                        .get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram");
                    (
                        ant_tier_priority(tier),
                        unit.layer_id,
                        unit.unit_id.clone(),
                        if tier == "vram" { 0 } else { 1 },
                    )
                })
                .collect()
        };
        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for (_, _, unit_id, tier_value) in candidates
            .into_iter()
            .take(settings.prefetch_stages.max(0) as usize)
        {
            // Budget-checked swap-in per prefetch stage.
            let _ = self.ant_swap_in_unit(&manager, &unit_id, tier_value, true);
        }
        Ok(())
    }

    /// Phase 3: promote the in-memory (RAM-tier) units that are next in line
    /// into VRAM. Each swap re-checks the VRAM pool first and only executes
    /// when the unit fits without evicting anyone; the walk stops at the first
    /// unit that no longer fits, so later layers are never promoted at the
    /// expense of earlier ones.
    fn promote_ant_units(&self) {
        let Some(settings) = self.ant_settings.as_ref() else {
            return;
        };
        if !settings.enabled || self.ant_units.is_empty() {
            return;
        }
        let Ok(manager) = Ant::with_settings(settings) else {
            return;
        };
        let queue: Vec<String> = self.ant_lock_runtime().promotion_queue.clone();
        for unit_id in queue {
            if !self.ant_swap_in_unit(&manager, &unit_id, 0, false) {
                break;
            }
        }
    }

    /// Generation hook: pages evicted resident-tier units back in, then evicts
    /// lowest-priority residents (RAM first, highest layers first; pinned units
    /// never move) until the VRAM+RAM occupancy holds the configured budget.
    fn enforce_ant_budget(&self) {
        let Some(settings) = self.ant_settings.as_ref() else {
            return;
        };
        if !settings.enabled || settings.vram_pool_bytes == 0 {
            return;
        }
        let Ok(manager) = Ant::with_settings(settings) else {
            return;
        };
        let units = &self.ant_units;
        let plan = &self.ant_plan;

        let evicted_targets: Vec<(String, i32)> = {
            let state = self.ant_lock_runtime();
            if state.evicted.is_empty()
                && state.vram_used_bytes.saturating_add(state.ram_used_bytes)
                    <= settings.vram_pool_bytes
            {
                return;
            }
            units
                .iter()
                .filter(|unit| state.evicted.contains(&unit.unit_id))
                .filter(|unit| {
                    plan.get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram")
                        != "disk"
                })
                .map(|unit| {
                    let tier = plan
                        .get(&unit.unit_id)
                        .map(String::as_str)
                        .unwrap_or("vram");
                    (unit.unit_id.clone(), if tier == "vram" { 0 } else { 1 })
                })
                .collect()
        };

        // Ant: page evicted resident-tier units back in before enforcing the
        // memory budget again — each swap re-checks the budget first.
        for (unit_id, tier_value) in evicted_targets {
            self.ant_swap_in_unit(&manager, &unit_id, tier_value, true);
        }

        let mut state = self.ant_lock_runtime();
        let mut resident_bytes = state.vram_used_bytes.saturating_add(state.ram_used_bytes);
        if resident_bytes <= settings.vram_pool_bytes || !self.ant_device_accelerator {
            return;
        }
        let Some(model_dir) = self.ant_model_dir.as_deref() else {
            return;
        };
        // Ant: still over budget — evict lowest-priority residents (RAM tier
        // first, then the highest VRAM layers; pinned units never move) and
        // update the runtime bookkeeping with every eviction.
        let mut evictable: Vec<(u64, i32, String)> = self
            .ant_unit_index
            .iter()
            .filter(|(unit_id, runtime)| {
                if runtime.pinned || state.evicted.contains(*unit_id) {
                    return false;
                }
                match runtime.tier.as_str() {
                    "vram" => true,
                    "ram" => true,
                    "disk" => state.runtime_resident.contains(*unit_id),
                    _ => false,
                }
            })
            .map(|(unit_id, runtime)| {
                (
                    ant_tier_priority(runtime.tier.as_str()),
                    runtime.layer_id,
                    unit_id.clone(),
                )
            })
            .collect();
        evictable.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        for (_, _, unit_id) in evictable {
            if resident_bytes <= settings.vram_pool_bytes {
                break;
            }
            let Some(runtime) = self.ant_unit_index.get(&unit_id) else {
                continue;
            };
            if manager.evict_unit(model_dir, &unit_id).is_ok() {
                resident_bytes = resident_bytes.saturating_sub(runtime.bytes);
                match runtime.tier.as_str() {
                    "vram" => {
                        state.vram_used_bytes = state.vram_used_bytes.saturating_sub(runtime.bytes);
                    }
                    _ => {
                        state.ram_used_bytes = state.ram_used_bytes.saturating_sub(runtime.bytes);
                        state.runtime_resident.remove(&unit_id);
                    }
                }
                state.evicted.insert(unit_id.clone());
                state.promotion_queue.retain(|queued| queued != &unit_id);
                state.swaps_out = state.swaps_out.saturating_add(1);
                // Ant: drop the unit's real pages on mmap backends.
                self.ant_apply_real_tier(&[], std::slice::from_ref(&unit_id));
            }
        }
    }

    /// Creates an inference context. The context is a stateless placeholder —
    /// the KV state lives inside the model runtime — but the signature keeps
    /// the generation API backend-shaped.
    /// Attaches the speculative draft model (L6): a smaller same-tokenizer
    /// checkpoint (the same family's reduced size — e.g. 0.5B drafting for
    /// 1.5B). The draft reuses the registry's native loading path and is
    /// capability-probed against the TARGET: the speculative path needs
    /// `kv_truncate` + `forward_verify` on the target runtime (the native
    /// CPU backends; the Vulkan executor rides a later version).
    #[cfg(feature = "speculative")]
    pub fn load_draft(&self, path: &Path) -> Result<(), String> {
        let draft = load_draft_runtime(path)?;
        {
            let loaded = self
                .model
                .lock()
                .map_err(|_| "Model mutex was poisoned.".to_string())?;
            let mut model = loaded.model.clone();
            drop(loaded);
            // The cache is empty at load time — the probe's state is dropped.
            if !model.kv_truncate(0) {
                return Err(
                    "The loaded backend does not support KV truncation; the speculative draft needs the native CPU backend."
                        .to_string(),
                );
            }
            model.forward_verify(&[0], 0).map_err(|error| {
                format!("The loaded backend does not support the verification forward: {error}")
            })?;
            model.clear_cache();
        }
        *self
            .speculative
            .lock()
            .map_err(|_| "The draft mutex was poisoned.".to_string())? = Some(draft);
        Ok(())
    }

    /// Attach the trained draft head (2.0): opens the checkpoint, verifies
    /// the geometry fingerprint against the loaded model's first forward
    /// (lazy — the loop's first round validates), and stores it. The head
    /// path replaces the sibling-draft loop when attached.
    #[cfg(feature = "speculative")]
    pub fn load_draft_head(&self, path: &Path) -> Result<(), String> {
        let head = std::sync::Arc::new(crate::chat::draft_head::DraftHeadExecutor::open(path)?);
        // The fingerprint check: the head must match the loaded model's
        // family, hidden and vocab — a head trained for another geometry
        // fails loudly here, never silently. Skipped when the model's config
        // omitted the dims (synthetic fixtures).
        if self.hidden_size != 0 && self.vocab_size != 0 {
            head.config
                .verify_target(&self.model_family, self.hidden_size, self.vocab_size)?;
        }
        *self
            .draft_head
            .lock()
            .map_err(|_| "The draft-head mutex was poisoned.".to_string())? = Some(head);
        Ok(())
    }

    /// The `speculative` capability (beta) is not compiled in: the attach
    /// points error cleanly, mirroring the image capability's "not
    /// compiled in" posture — a flag naming a checkpoint never degrades
    /// silently to the plain loop.
    #[cfg(not(feature = "speculative"))]
    pub fn load_draft(&self, _path: &Path) -> Result<(), String> {
        Err("The speculative capability (beta) is not compiled in — rebuild with --features speculative.".to_string())
    }

    #[cfg(not(feature = "speculative"))]
    #[allow(dead_code)]
    pub fn load_draft_head(&self, _path: &Path) -> Result<(), String> {
        Err("The speculative capability (beta) is not compiled in — rebuild with --features speculative.".to_string())
    }

    pub fn new_context(&self) -> Result<InferenceContext, String> {
        Ok(InferenceContext)
    }

    /// Warms the model up with a single-token forward pass: faults in every
    /// weight page (mmap → OS page cache) and sweeps the LM head, so the
    /// first real request does not pay the cold start. The KV cache is
    /// cleared afterwards, leaving no state behind.
    pub fn warmup(&self) -> Result<(), String> {
        let loaded = self
            .model
            .lock()
            .map_err(|_| "Model mutex was poisoned.".to_string())?;
        let mut model = loaded.model.clone();
        drop(loaded);
        model
            .forward(&[0], 0)
            .map_err(|error| format!("Model warmup failed: {error}"))?;
        model.clear_cache();
        Ok(())
    }

    /// Renders and tokenizes one chat turn, truncating oldest turns (with a
    /// warning) until the input plus reserved generation tokens fits the
    /// context limit; a single turn that cannot fit is a hard error.
    ///
    /// Returns the prompt tokens and how many turns were dropped.
    pub fn prepare(
        &self,
        messages: &mut Vec<ChatMessage>,
        system: Option<&str>,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        let mut dropped_turns = 0;
        loop {
            let prompt = (self.prompt_renderer)(messages, system);
            let tokens = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|error| format!("Failed to tokenize input: {error}"))?
                .get_ids()
                .to_vec();
            if tokens.len().saturating_add(max_tokens) <= self.max_position_embeddings {
                return Ok((tokens, dropped_turns));
            }
            if messages.len() <= 1 {
                return Err(format!(
                    "Input plus reserved generation tokens exceeds the model context limit of {}; shorten the input or reduce --max-tokens.",
                    self.max_position_embeddings
                ));
            }
            let remove_count = if messages.len() > 2 { 2 } else { 1 };
            messages.drain(..remove_count);
            dropped_turns += 1;
            eprintln!(
                "{}",
                color::stderr(
                    "Context limit nearly reached; earlier conversation turns were truncated.",
                    Color::Yellow
                )
            );
        }
    }

    /// Builds the tool-calling prompt: injects the JSON tool instruction per
    /// `ToolChoice` (none / auto / required) ahead of the messages, maps the
    /// `developer` role to `system`, and tokenizes through [`Engine::prepare`].
    /// Returns the tokens plus the chat params carrying the template stop list.
    pub fn prepare_tool_chat(
        &self,
        messages_json: &str,
        tools_json: &str,
        choice: ToolChoice,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, ChatParams), String> {
        let mut messages: Vec<serde_json::Value> = serde_json::from_str(messages_json)
            .map_err(|error| format!("Failed to parse tool request messages: {error}"))?;
        let tool_instruction = match choice {
            ToolChoice::None => "Do not call tools; answer the user directly.".to_owned(),
            ToolChoice::Auto => format!(
                "If a tool is needed, respond only with JSON: {{\"tool_calls\":[{{\"name\":\"function_name\",\"arguments\":{{}}}}]}}. Available tools: {tools_json}"
            ),
            ToolChoice::Required => format!(
                "Call one of the available tools. Respond only with JSON: {{\"tool_calls\":[{{\"name\":\"function_name\",\"arguments\":{{}}}}]}}. Available tools: {tools_json}"
            ),
        };
        messages.insert(
            0,
            serde_json::json!({
                "role": "system",
                "content": tool_instruction
            }),
        );
        let mut chat_messages = messages
            .iter()
            .filter_map(|message| {
                let content = match message.get("content") {
                    Some(serde_json::Value::String(text)) => text.clone(),
                    Some(serde_json::Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|part| part.get("text").and_then(serde_json::Value::as_str))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => String::new(),
                };
                Some(ChatMessage::new(
                    match message.get("role")?.as_str()? {
                        "developer" => "system",
                        role => role,
                    },
                    content,
                ))
            })
            .collect::<Vec<_>>();
        let (tokens, _) = self.prepare(&mut chat_messages, None, max_tokens)?;
        Ok((
            tokens,
            ChatParams {
                additional_stops_json: "[]".into(),
            },
        ))
    }

    /// Upper bound on MCP tool rounds per generation: an agent loop that
    /// reaches it returns the last tool calls to the caller (the OpenAI
    /// client or the REPL user) instead of continuing silently.
    const MAX_TOOL_ROUNDS: usize = 8;

    /// The agentic tool loop for MCP-backed tools.
    ///
    /// Each round: render the tool instruction + serialize the conversation
    /// ([`Engine::prepare_tool_chat`]) → generate → parse the model output
    /// into tool calls ([`toolcalls::parse_tool_response`]). When every
    /// parsed call belongs to a connected MCP server, the calls execute
    /// through the registry, their results join the conversation as
    /// `role: "tool"` messages, and the loop continues; the first round with
    /// a plain answer — or any call the MCP registry does not own — returns,
    /// so client-declared tools keep their existing client-driven contract.
    /// Bounded by [`MAX_TOOL_ROUNDS`].
    pub fn generate_tool_chat(
        &self,
        messages_json: &str,
        tools_json: &str,
        tools: &[ToolDefinition],
        choice: ToolChoice,
        resolved: &ResolvedToolChoice,
        max_tokens: usize,
        options: &ChatOptions,
        extra_stop: &[String],
        sink: &mut dyn TextSink,
        resident_overrides: &HashSet<String>,
        mcp: Option<&McpRegistry>,
    ) -> Result<(Generation, ToolResponse), String> {
        let mut messages = messages_json.to_owned();
        let mut context = self.new_context()?;
        let mut rounds = 0usize;
        let mut hold = ToolStreamSink::new(sink);
        loop {
            let (tokens, chat_params) =
                self.prepare_tool_chat(&messages, tools_json, choice, max_tokens)?;
            let generation = self.generate_with_chat_params(
                &mut context,
                &tokens,
                options,
                extra_stop,
                &mut hold,
                &chat_params,
                resident_overrides,
            )?;
            let parsed = chat_params
                .parse(&generation.text, false)
                .unwrap_or_else(|_| generation.text.clone());
            let response =
                toolcalls::parse_tool_response(&parsed, &generation.text, tools, resolved);
            if let ToolResponse::Calls(calls) = &response
                && let Some(mcp) = mcp
                && !calls.is_empty()
                && calls.iter().all(|call| mcp.has_tool(&call.function.name))
                && rounds < Self::MAX_TOOL_ROUNDS
            {
                hold.drop_round();
                rounds += 1;
                let mut results = Vec::with_capacity(calls.len());
                for call in calls {
                    eprintln!(
                        "{}",
                        color::stderr(
                            &format!(
                                "[mcp] calling tool '{}' on server round {}",
                                call.function.name, rounds
                            ),
                            Color::Cyan
                        )
                    );
                    let text = mcp
                        .call(&call.function.name, &call.function.arguments)
                        .unwrap_or_else(|error| format!("[error] {error}"));
                    results.push((call.id.clone(), text));
                }
                messages = toolcalls::next_tool_round(&messages, calls, &results)?;
                continue;
            }
            hold.flush_round()?;
            return Ok((generation, response));
        }
    }

    /// Public generation entry (the context placeholder is ignored); delegates
    /// to [`Engine::generate_inner`].
    pub fn generate(
        &self,
        _context: &mut InferenceContext,
        prompt: &[u32],
        options: &ChatOptions,
        extra_stop: &[String],
        sink: &mut dyn TextSink,
        resident_overrides: &HashSet<String>,
    ) -> Result<Generation, String> {
        self.generate_inner(prompt, options, extra_stop, sink, resident_overrides, None)
    }

    /// The decoded token-text table for the grammar masking, built once
    /// per process (the decode of every vocab id — the one-time cost the
    /// constrained decoding pays on its first request).
    fn decoded_token_texts(&self) -> Result<std::sync::Arc<Vec<String>>, String> {
        let mut cached = self
            .token_texts
            .lock()
            .map_err(|_| "The token-text table mutex was poisoned.".to_string())?;
        if let Some(table) = cached.as_ref() {
            return Ok(std::sync::Arc::clone(table));
        }
        let size = self.tokenizer.get_vocab_size(true);
        let mut table = Vec::with_capacity(size);
        for id in 0..size {
            // The special tokens decode to their marker text, so the grammar
            // rejects them mid-document and the Done state admits them as
            // the stop.
            table.push(
                self.tokenizer
                    .decode(&[id as u32], true)
                    .unwrap_or_default(),
            );
        }
        let arc = std::sync::Arc::new(table);
        *cached = Some(std::sync::Arc::clone(&arc));
        Ok(arc)
    }

    /// The embedding entry (the /v1/embeddings surface): the model's
    /// forward returns the sentence vector for the embedding-model
    /// registrations (the mean-pooled final hidden states). A chat-model
    /// runtime returns its logits here — the caller (the embeddings route)
    /// is only served for embedding models.
    pub fn embed(&self, text: &str) -> Result<(Vec<f32>, usize), String> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|error| format!("Failed to tokenize the input: {error}"))?;
        let tokens = encoding.get_ids().to_vec();
        if tokens.is_empty() {
            return Err("The input is empty after tokenization.".to_string());
        }
        let count = tokens.len();
        let loaded = self
            .model
            .lock()
            .map_err(|_| "Model mutex was poisoned.".to_string())?;
        let mut model = loaded.model.clone();
        drop(loaded);
        Ok((model.forward(&tokens, 0)?, count))
    }

    /// The rerank scoring (2.0: the /v1/rerank route's backend): renders
    /// the Qwen3-Reranker instruction format, runs ONE prefill forward,
    /// and scores `logit(yes) − logit(no)` at the last position — the
    /// documented convention of the decoder-based rerankers. Meaningful
    /// only for reranker-trained models (a chat model's scores are
    /// noise), exactly like the embeddings route's contract. Returns the
    /// score and the prompt token count.
    pub fn rerank_score(&self, query: &str, document: &str) -> Result<(f32, usize), String> {
        let prompt = rerank_prompt(query, document);
        let encoding = self
            .tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|error| format!("Failed to tokenize the rerank input: {error}"))?;
        let tokens = encoding.get_ids().to_vec();
        if tokens.is_empty() {
            return Err("The rerank input is empty after tokenization.".to_string());
        }
        let count = tokens.len();
        let loaded = self
            .model
            .lock()
            .map_err(|_| "Model mutex was poisoned.".to_string())?;
        let mut model = loaded.model.clone();
        drop(loaded);
        let logits = model.forward(&tokens, 0)?;
        // The yes/no anchors, resolved through the loaded tokenizer so the
        // scoring follows whatever checkpoint's vocabulary is running.
        let id_of = |word: &str| -> Result<usize, String> {
            let encoding = self.tokenizer.encode(word, false).map_err(|error| {
                format!("Failed to resolve the rerank anchor `{word}`: {error}")
            })?;
            let ids = encoding.get_ids();
            if ids.len() != 1 {
                return Err(format!(
                    "The rerank anchor `{word}` is not a single token in this vocabulary."
                ));
            }
            Ok(ids[0] as usize)
        };
        let score = rerank_score_from_logits(&logits, id_of("yes")?, id_of("no")?)?;
        Ok((score, count))
    }

    /// The image-text chat entry (Part E1.2, the serve image-part path):
    /// the prompt tokens carry the single `<image>` token; the encoded image
    /// is preprocessed per the model's declaration, expanded into the
    /// declared grid span, and spliced into the prefill. Text-only models
    /// get a clean capability error.
    #[cfg(feature = "image")]
    pub fn generate_image(
        &self,
        prompt: &[u32],
        image_bytes: &[u8],
        options: &ChatOptions,
        extra_stop: &[String],
        sink: &mut dyn TextSink,
        resident_overrides: &HashSet<String>,
    ) -> Result<Generation, String> {
        let spec = self
            .model
            .lock()
            .map_err(|_| "Model mutex was poisoned.".to_string())?
            .model
            .image_spec()
            .ok_or_else(|| "This model does not declare the image capability.".to_string())?;
        let pixels = crate::chat::image::preprocess::preprocess(image_bytes, &spec)?;
        let grid = spec.image_size / spec.patch_size;
        let span = grid * grid;
        let start_idx = prompt
            .iter()
            .position(|token| *token == spec.image_token_id)
            .ok_or_else(|| format!("The prompt carries no {} image token.", spec.image_token_id))?;
        // Expand the single image token into the declared grid span; the
        // placement's start_idx refers to the expanded stream.
        let mut expanded = Vec::with_capacity(prompt.len() + span - 1);
        expanded.extend_from_slice(&prompt[..start_idx]);
        expanded.extend(std::iter::repeat(spec.image_token_id).take(span));
        expanded.extend_from_slice(&prompt[start_idx + 1..]);
        let placement = crate::chat::registry::ImagePlacement {
            start_idx,
            grid_h: grid,
            grid_w: grid,
            pixels,
        };
        self.generate_inner(
            &expanded,
            options,
            extra_stop,
            sink,
            resident_overrides,
            Some(&placement),
        )
    }

    /// Generation entry that extends the stop list with the chat template's own
    /// stop markers carried in [`ChatParams`].
    pub fn generate_with_chat_params(
        &self,
        _context: &mut InferenceContext,
        prompt: &[u32],
        options: &ChatOptions,
        extra_stop: &[String],
        sink: &mut dyn TextSink,
        params: &ChatParams,
        resident_overrides: &HashSet<String>,
    ) -> Result<Generation, String> {
        let mut stops = extra_stop.to_vec();
        let template_stops: Vec<String> = serde_json::from_str(&params.additional_stops_json)
            .map_err(|error| format!("Failed to parse template stop markers: {error}"))?;
        stops.extend(template_stops);
        self.generate_inner(prompt, options, &stops, sink, resident_overrides, None)
    }

    /// The core generation loop.
    ///
    /// Validates the context/token limits, runs the four Ant hooks (request
    /// overrides → prefetch → promote → enforce), clones the model out of the
    /// mutex, clears the KV cache, prefills the prompt, then samples token by
    /// token: stop markers are matched on the incrementally decoded text with
    /// character-boundary guards, each accepted token feeds back at its absolute
    /// position, and emitted deltas stream through the sink.
    fn generate_inner(
        &self,
        prompt: &[u32],
        options: &ChatOptions,
        extra_stop: &[String],
        sink: &mut dyn TextSink,
        resident_overrides: &HashSet<String>,
        images: Option<&crate::chat::registry::ImagePlacement>,
    ) -> Result<Generation, String> {
        if prompt.is_empty() {
            return Err("Input is empty after tokenization.".into());
        }
        if options.max_tokens == 0 {
            return Err("--max-tokens must be greater than 0.".into());
        }
        if prompt.len().saturating_add(options.max_tokens) > self.max_position_embeddings {
            return Err(format!(
                "Input plus reserved generation tokens exceeds the model context limit of {}.",
                self.max_position_embeddings
            ));
        }

        // The prefill clock covers everything before the first decode step:
        // Ant hooks, model setup and the prompt forward pass.
        let started = Instant::now();
        // Ant: apply per-request residency overrides, prefetch evicted units,
        // promote queued RAM residents into VRAM while the pool has room, then
        // enforce the resolved memory budget before generation — every swap
        // re-checks the budget before it executes.
        self.apply_ant_request_overrides(resident_overrides)?;
        self.prefetch_ant_units()?;
        self.promote_ant_units();
        self.enforce_ant_budget();

        let loaded = self
            .model
            .lock()
            .map_err(|_| "Model mutex was poisoned.".to_string())?;
        let mut model = loaded.model.clone();
        drop(loaded);
        model.clear_cache();
        // KV prefix reuse: restore a cached prefix's KV state and prefill only
        // the suffix (multi-turn history, tool rounds, identical retries).
        // Image turns skip the reuse — the placement indexes the full stream.
        let mut reused_positions = 0usize;
        let cached_prefix = if images.is_none() {
            self.prefix_cache
                .lock()
                .map_err(|_| "Prefix cache mutex was poisoned.".to_string())?
                .longest_prefix(prompt)
        } else {
            None
        };
        if let Some((positions, snapshot)) = cached_prefix
            && model.restore_kv_prefix(&snapshot, positions)
        {
            reused_positions = positions;
        }
        let decoding_started = Instant::now();
        // L6 speculative decoding: greedy + an attached draft + no grammar +
        // text-only turns route through the verify-round loop; everything
        // else rides the proven single-token loop unchanged.
        #[cfg(feature = "speculative")]
        let draft_attached = self
            .speculative
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        #[cfg(feature = "speculative")]
        let head_attached = self
            .draft_head
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        // Without the `speculative` capability (beta) neither flag nor path
        // exists — the dispatch blocks below compile out and the plain
        // single-token loop is the only generation route.
        let mut rng = StdRng::seed_from_u64(options.seed.unwrap_or_else(random_seed));
        let mut history = prompt.to_vec();
        let mut generated_tokens = Vec::new();
        let mut answer = String::new();
        let capture_text = sink.capture_text();
        let mut emitted_text_len = 0usize;
        let mut finish_reason = FinishReason::Length;
        let mut stop_markers = self.stop_markers.clone();
        stop_markers.extend(
            extra_stop
                .iter()
                .filter(|marker| !marker.is_empty())
                .cloned(),
        );

        // The head-drafted loop owns its prefill: ONE pass over the
        // (possibly prefix-restored) prompt produces the pre-norm hidden,
        // and the pending logits are the same final-norm + lm-head sweep
        // the shared forward ends with. Routing through the shared forward
        // here too would append the prompt's KV rows TWICE — every
        // downstream position then attends to duplicated context (the
        // output drifts AND the head's own draft input hidden is garbage).
        #[cfg(feature = "speculative")]
        let mtp_attached = self
            .mtp_draft
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        #[cfg(feature = "speculative")]
        if mtp_attached
            && !head_attached
            && options.temperature == 0.0
            && !options.response_format_json
            && images.is_none()
        {
            let mtp = self
                .mtp_draft
                .lock()
                .map_err(|_| "The MTP draft mutex was poisoned.".to_string())?
                .as_ref()
                .map(std::sync::Arc::clone)
                .expect("the MTP draft was just observed attached");
            let hidden =
                model.forward_last_hidden(&prompt[reused_positions..], reused_positions)?;
            let pending = model.lm_head_score(&hidden)?;
            let prefill_duration = started.elapsed();
            if prompt.len() >= PREFIX_CACHE_MIN_TOKENS
                && let Some(snapshot) = model.kv_snapshot()
                && snapshot.positions == prompt.len()
                && let Ok(mut cache) = self.prefix_cache.lock()
            {
                cache.insert(prompt.to_vec(), snapshot);
            }
            return self.generate_speculative_mtp(
                model,
                mtp,
                pending,
                hidden,
                prompt,
                options,
                sink,
                history,
                generated_tokens,
                answer,
                emitted_text_len,
                stop_markers,
                decoding_started,
                prefill_duration,
            );
        }
        #[cfg(feature = "speculative")]
        if head_attached
            && options.temperature == 0.0
            && !options.response_format_json
            && images.is_none()
        {
            let head = self
                .draft_head
                .lock()
                .map_err(|_| "The draft-head mutex was poisoned.".to_string())?
                .as_ref()
                .map(std::sync::Arc::clone)
                .expect("the draft head was just observed attached");
            let hidden =
                model.forward_last_hidden(&prompt[reused_positions..], reused_positions)?;
            let pending = model.lm_head_score(&hidden)?;
            let prefill_duration = started.elapsed();
            if prompt.len() >= PREFIX_CACHE_MIN_TOKENS
                && let Some(snapshot) = model.kv_snapshot()
                && snapshot.positions == prompt.len()
                && let Ok(mut cache) = self.prefix_cache.lock()
            {
                cache.insert(prompt.to_vec(), snapshot);
            }
            return self.generate_speculative_head(
                model,
                head,
                pending,
                hidden,
                prompt,
                options,
                sink,
                history,
                generated_tokens,
                answer,
                emitted_text_len,
                stop_markers,
                decoding_started,
                prefill_duration,
            );
        }
        let mut logits_values = if let Some(placement) = images {
            model
                .forward_with_images(&prompt[reused_positions..], std::slice::from_ref(placement))
                .map_err(|error| format!("Model inference failed: {error}"))?
        } else {
            model
                .forward(&prompt[reused_positions..], reused_positions)
                .map_err(|error| format!("Model inference failed: {error}"))?
        };
        // JSON-constrained decoding (L5): the grammar mask over the token
        // texts, advanced by every accepted token. The state is local to
        // this generation; the table is cached on the engine.
        let mut grammar = if options.response_format_json {
            Some(crate::chat::grammar::JsonGrammar::new())
        } else {
            None
        };
        let token_texts = if grammar.is_some() {
            Some(self.decoded_token_texts()?)
        } else {
            None
        };
        let prefill_duration = started.elapsed();
        // Cache the post-prefill KV state (before the decode loop appends
        // generated tokens) so future prompts sharing this history skip its
        // prefill entirely.
        if prompt.len() >= PREFIX_CACHE_MIN_TOKENS
            && let Some(snapshot) = model.kv_snapshot()
            && snapshot.positions == prompt.len()
            && let Ok(mut cache) = self.prefix_cache.lock()
        {
            cache.insert(prompt.to_vec(), snapshot);
        }
        #[cfg(feature = "speculative")]
        if draft_attached
            && options.temperature == 0.0
            && !options.response_format_json
            && images.is_none()
        {
            let draft = self
                .speculative
                .lock()
                .map_err(|_| "The draft mutex was poisoned.".to_string())?
                .as_ref()
                .map(|draft| draft.clone_box())
                .expect("the draft was just observed attached");
            return self.generate_speculative(
                model,
                draft,
                logits_values,
                prompt,
                options,
                sink,
                history,
                generated_tokens,
                answer,
                emitted_text_len,
                stop_markers,
                decoding_started,
                prefill_duration,
            );
        }
        for _ in 0..options.max_tokens {
            if sink.interrupted() {
                finish_reason = FinishReason::Stop;
                break;
            }
            if let (Some(grammar), Some(table)) = (grammar.as_mut(), token_texts.as_deref()) {
                grammar.mask_logits(&mut logits_values, table, &self.eos_token_ids);
            }
            let token = sample_token(&logits_values, &history, options, &mut rng)?;
            if let (Some(grammar), Some(table)) = (grammar.as_mut(), token_texts.as_deref()) {
                let text = table.get(token as usize).map(String::as_str).unwrap_or("");
                if !grammar.feed(text) {
                    return Err(
                        "The JSON constraint was violated by the sampled token.".to_string()
                    );
                }
            }
            if self.eos_token_ids.contains(&token) {
                finish_reason = FinishReason::Stop;
                break;
            }
            history.push(token);
            generated_tokens.push(token);
            let decoded = self
                .tokenizer
                .decode(&generated_tokens, true)
                .map_err(|error| format!("Failed to decode model output: {error}"))?;
            let stop_at = stop_markers
                .iter()
                .filter_map(|marker| decoded.find(marker))
                .min();
            let visible_end = stop_at.unwrap_or(decoded.len());
            if !decoded.is_char_boundary(visible_end) {
                return Err("Stop sequence split a decoded character.".into());
            }
            let emit_end = stable_emit_end(&decoded, emitted_text_len, visible_end);
            if emit_end < emitted_text_len {
                finish_reason = FinishReason::Stop;
                break;
            }
            let delta = &decoded[emitted_text_len..emit_end];
            if capture_text {
                answer.push_str(delta);
            }
            sink.push(delta)?;
            emitted_text_len = emit_end;
            if stop_at.is_some() {
                finish_reason = FinishReason::Stop;
                break;
            }
            logits_values = model
                .forward(&[token], history.len() - 1)
                .map_err(|error| format!("Model inference failed: {error}"))?;
        }
        let decode_duration = decoding_started.elapsed();
        sink.finish()?;
        model.clear_cache();
        tracing::debug!(
            prompt_tokens = prompt.len(),
            generated_tokens = generated_tokens.len(),
            elapsed_ms = started.elapsed().as_millis(),
            "generation complete"
        );
        Ok(Generation {
            text: answer,
            prompt_tokens: prompt.len(),
            generated_tokens: generated_tokens.len(),
            prefill_duration,
            decode_duration,
            finish_reason,
        })
    }

    /// The speculative decode loop (L6, greedy only). Round shape: the
    /// round's first input token is ALWAYS the target's own argmax for the
    /// next position (lossless by construction — it comes from the target's
    /// distribution, never from the draft), the draft then proposes up to
    /// `SPECULATIVE_K - 1` continuations, and ONE batched verify forward
    /// scores the whole span. Every drafted token is accepted only when the
    /// target's own penalized argmax agrees with it (the same
    /// [`greedy_token`] the plain loop samples), so the emitted sequence is
    /// bit-identical to the plain loop's; on a mismatch the target's token
    /// rides in as the correction. The KV rolls back to the accepted prefix
    /// (`kv_truncate`) and the last emitted token re-feeds as the next
    /// round's first input — its KV row appends there.
    #[cfg(feature = "speculative")]
    #[allow(clippy::too_many_arguments)]
    /// The head-drafted speculative loop (2.0): the MLP-only head drafts
    /// from the target's last hidden states (the chain runs through the
    /// draft token embeddings — every step stateless), the target's ONE
    /// verify-with-hidden forward per round produces both the acceptance
    /// scoring and the next round's draft input hidden. The lossless
    /// contract is structural: the verify alone decides what ships, so a
    /// garbage head degrades to the plain loop's output, never corrupts it.
    #[cfg(feature = "speculative")]
    #[allow(clippy::too_many_arguments)]
    fn generate_speculative_head(
        &self,
        mut model: Box<dyn ModelForward>,
        head: std::sync::Arc<crate::chat::draft_head::DraftHeadExecutor>,
        pending_logits: Vec<f32>,
        mut pending_hidden: Vec<f32>,
        prompt: &[u32],
        options: &ChatOptions,
        sink: &mut dyn TextSink,
        mut history: Vec<u32>,
        mut generated_tokens: Vec<u32>,
        mut answer: String,
        mut emitted_text_len: usize,
        stop_markers: Vec<String>,
        decoding_started: Instant,
        prefill_duration: std::time::Duration,
    ) -> Result<Generation, String> {
        let mut finish_reason = FinishReason::Length;
        let capture_text = sink.capture_text();
        let mut pending_token: Option<u32> = None;
        let mut committed = prompt.len();
        let spec_stats = std::env::var("CHEETAH_SPEC_STATS").is_ok();
        let (mut drafted_total, mut accepted_total, mut rounds) = (0usize, 0usize, 0usize);
        let mut verified_fingerprint = false;

        'rounds: loop {
            if sink.interrupted() {
                finish_reason = FinishReason::Stop;
                break;
            }
            if generated_tokens.len() >= options.max_tokens {
                finish_reason = FinishReason::Length;
                break;
            }
            let first_is_new = pending_token.is_none();
            let first = match pending_token.take() {
                Some(token) => token,
                None => greedy_token(&pending_logits, &history, options)?,
            };
            if first_is_new {
                // The verify walk's penalty window must include `first`
                // exactly as the plain loop's token-2 sample did.
                history.push(first);
            }
            if !verified_fingerprint {
                if pending_hidden.len() != head.config.hidden_size {
                    return Err(format!(
                        "Draft head: trained for hidden {}, the model's hidden is {}.",
                        head.config.hidden_size,
                        pending_hidden.len()
                    ));
                }
                verified_fingerprint = true;
            }
            // The head drafts k-1 continuations: each step reads [the
            // state's hidden, the previous token's embedding] — the chain
            // runs through the draft token embeddings, every step
            // stateless.
            let mut drafted = Vec::with_capacity(SPECULATIVE_K - 1);
            let mut h = pending_hidden.clone();
            let mut emb = model.embedding_row(first as usize)?;
            for _ in 1..SPECULATIVE_K {
                h = head.step(&h, &emb)?;
                let d_logits = model.lm_head_score(&h)?;
                let proposal = greedy_argmax(&d_logits)?;
                if self.eos_token_ids.contains(&proposal) {
                    break;
                }
                drafted.push(proposal);
                emb = model.embedding_row(proposal as usize)?;
            }
            // ONE verify-with-hidden forward over the span: the flattened
            // per-position logits (the acceptance) AND the per-position
            // pre-norm hiddens (the next round's draft input).
            let mut span = Vec::with_capacity(1 + drafted.len());
            span.push(first);
            span.extend_from_slice(&drafted);
            let (flat, hiddens_flat) = model
                .forward_verify_with_hidden(&span, committed)
                .map_err(|error| format!("Model inference failed: {error}"))?;
            let vocab = flat.len() / span.len();
            let hidden_width = hiddens_flat.len() / span.len();
            let mut round_tokens = Vec::with_capacity(span.len() + 1);
            if first_is_new {
                round_tokens.push(first);
            }
            let mut full_match = true;
            let mut hit_eos = false;
            // m = the last VERIFIED span row (the state's accepted end —
            // the next round's draft input hidden lives at row m).
            let mut m = 0usize;
            let drafted_this_round = drafted.len();
            for (j, drafted_token) in drafted.iter().enumerate() {
                let row_start = j * vocab;
                let verified =
                    greedy_token(&flat[row_start..row_start + vocab], &history, options)?;
                m = j;
                if self.eos_token_ids.contains(&verified) {
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                    break;
                }
                history.push(verified);
                round_tokens.push(verified);
                if verified != *drafted_token {
                    // The correction — the target's own token re-feeds next
                    // round; the state's end stays at row m (before it).
                    full_match = false;
                    break;
                }
            }
            if full_match && !hit_eos {
                m = span.len() - 1;
                let bonus = greedy_token(&flat[m * vocab..(m + 1) * vocab], &history, options)?;
                if self.eos_token_ids.contains(&bonus) {
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                } else {
                    history.push(bonus);
                    round_tokens.push(bonus);
                }
            }
            if hit_eos {
                break 'rounds;
            }
            let accepted_this_round = round_tokens.len() - 1;
            drafted_total += drafted_this_round;
            accepted_total += accepted_this_round;
            rounds += 1;
            if spec_stats {
                eprintln!(
                    "head round {rounds}: drafted {drafted_this_round}, accepted {accepted_this_round}, committed {committed}"
                );
            }
            // The next round's draft input: the hidden at the verified end
            // (row m — the correction and the bonus re-feed as inputs, their
            // hiddens compute in the next round's verify).
            pending_hidden = hiddens_flat[m * hidden_width..(m + 1) * hidden_width].to_vec();
            committed += round_tokens.len() - usize::from(first_is_new);
            if !model.kv_truncate(committed) {
                return Err("The speculative rollback lost KV truncation support.".to_string());
            }
            for token in round_tokens {
                if generated_tokens.len() >= options.max_tokens {
                    finish_reason = FinishReason::Length;
                    break 'rounds;
                }
                pending_token = Some(token);
                generated_tokens.push(token);
                let decoded = self
                    .tokenizer
                    .decode(&generated_tokens, true)
                    .map_err(|error| format!("Failed to decode model output: {error}"))?;
                let stop_at = stop_markers
                    .iter()
                    .filter_map(|marker| decoded.find(marker))
                    .min();
                let visible_end = stop_at.unwrap_or(decoded.len());
                if !decoded.is_char_boundary(visible_end) {
                    return Err("Stop sequence split a decoded character.".into());
                }
                let emit_end = stable_emit_end(&decoded, emitted_text_len, visible_end);
                if emit_end < emitted_text_len {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
                let delta = &decoded[emitted_text_len..emit_end];
                if capture_text {
                    answer.push_str(delta);
                }
                sink.push(delta)?;
                emitted_text_len = emit_end;
                if stop_at.is_some() {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
            }
        }
        sink.finish()?;
        model.clear_cache();
        if spec_stats && drafted_total > 0 {
            eprintln!(
                "head totals: {rounds} rounds, drafted {drafted_total}, accepted {accepted_total} ({:.0}% acceptance)",
                accepted_total as f64 / drafted_total as f64 * 100.0
            );
        }
        tracing::debug!(
            prompt_tokens = prompt.len(),
            generated_tokens = generated_tokens.len(),
            elapsed_ms = decoding_started.elapsed().as_millis(),
            "draft-head generation complete"
        );
        Ok(Generation {
            text: answer,
            prompt_tokens: prompt.len(),
            generated_tokens: generated_tokens.len(),
            prefill_duration,
            decode_duration: decoding_started.elapsed(),
            finish_reason,
        })
    }

    #[cfg(feature = "speculative")]
    #[allow(clippy::too_many_arguments)]
    fn generate_speculative_mtp(
        &self,
        mut model: Box<dyn ModelForward>,
        mtp: std::sync::Arc<std::sync::Mutex<crate::chat::draft_head::MtpDraftExecutor>>,
        pending_logits: Vec<f32>,
        mut pending_hidden: Vec<f32>,
        prompt: &[u32],
        options: &ChatOptions,
        sink: &mut dyn TextSink,
        mut history: Vec<u32>,
        mut generated_tokens: Vec<u32>,
        mut answer: String,
        mut emitted_text_len: usize,
        stop_markers: Vec<String>,
        decoding_started: Instant,
        prefill_duration: std::time::Duration,
    ) -> Result<Generation, String> {
        let mut finish_reason = FinishReason::Length;
        let capture_text = sink.capture_text();
        let mut pending_token: Option<u32> = None;
        let mut committed = prompt.len();
        let spec_stats = std::env::var("CHEETAH_SPEC_STATS").is_ok();
        let (mut drafted_total, mut accepted_total, mut rounds) = (0usize, 0usize, 0usize);
        let mut verified_fingerprint = false;

        'rounds: loop {
            if sink.interrupted() {
                finish_reason = FinishReason::Stop;
                break;
            }
            if generated_tokens.len() >= options.max_tokens {
                finish_reason = FinishReason::Length;
                break;
            }
            let first_is_new = pending_token.is_none();
            let first = match pending_token.take() {
                Some(token) => token,
                None => greedy_token(&pending_logits, &history, options)?,
            };
            if first_is_new {
                // The verify walk's penalty window must include `first`
                // exactly as the plain loop's token-2 sample did.
                history.push(first);
            }
            if !verified_fingerprint {
                let drafter_hidden = mtp
                    .lock()
                    .map_err(|_| "The MTP draft mutex was poisoned.".to_string())?
                    .config_hidden();
                if pending_hidden.len() != drafter_hidden {
                    return Err(format!(
                        "MTP draft: built for hidden {drafter_hidden}, the model's hidden is {}.",
                        pending_hidden.len()
                    ));
                }
                verified_fingerprint = true;
            }
            // The head drafts k-1 continuations: each step reads [the
            // state's hidden, the previous token's embedding] — the chain
            // runs through the draft token embeddings, every step
            // stateless.
            let mut drafted = Vec::with_capacity(SPECULATIVE_K - 1);
            let mut h = pending_hidden.clone();
            let mut emb = model.embedding_row(first as usize)?;
            // The per-round reset: the draft block's KV restarts every
            // round (the target's verify provides the fresh hidden).
            mtp.lock()
                .map_err(|_| "The MTP draft mutex was poisoned.".to_string())?
                .reset_round();
            for draft_index in 0..SPECULATIVE_K - 1 {
                h = mtp
                    .lock()
                    .map_err(|_| "The MTP draft mutex was poisoned.".to_string())?
                    .step_at(&h, &emb, committed + draft_index)?;
                let d_logits = model.lm_head_score(&h)?;
                let proposal = greedy_argmax(&d_logits)?;
                if self.eos_token_ids.contains(&proposal) {
                    break;
                }
                drafted.push(proposal);
                emb = model.embedding_row(proposal as usize)?;
            }
            // ONE verify-with-hidden forward over the span: the flattened
            // per-position logits (the acceptance) AND the per-position
            // pre-norm hiddens (the next round's draft input).
            let mut span = Vec::with_capacity(1 + drafted.len());
            span.push(first);
            span.extend_from_slice(&drafted);
            let (flat, hiddens_flat) = model
                .forward_verify_with_hidden(&span, committed)
                .map_err(|error| format!("Model inference failed: {error}"))?;
            let vocab = flat.len() / span.len();
            let hidden_width = hiddens_flat.len() / span.len();
            let mut round_tokens = Vec::with_capacity(span.len() + 1);
            if first_is_new {
                round_tokens.push(first);
            }
            let mut full_match = true;
            let mut hit_eos = false;
            // m = the last VERIFIED span row (the state's accepted end —
            // the next round's draft input hidden lives at row m).
            let mut m = 0usize;
            let drafted_this_round = drafted.len();
            for (j, drafted_token) in drafted.iter().enumerate() {
                let row_start = j * vocab;
                let verified =
                    greedy_token(&flat[row_start..row_start + vocab], &history, options)?;
                m = j;
                if self.eos_token_ids.contains(&verified) {
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                    break;
                }
                history.push(verified);
                round_tokens.push(verified);
                if verified != *drafted_token {
                    // The correction — the target's own token re-feeds next
                    // round; the state's end stays at row m (before it).
                    full_match = false;
                    break;
                }
            }
            if full_match && !hit_eos {
                m = span.len() - 1;
                let bonus = greedy_token(&flat[m * vocab..(m + 1) * vocab], &history, options)?;
                if self.eos_token_ids.contains(&bonus) {
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                } else {
                    history.push(bonus);
                    round_tokens.push(bonus);
                }
            }
            if hit_eos {
                break 'rounds;
            }
            let accepted_this_round = round_tokens.len() - 1;
            drafted_total += drafted_this_round;
            accepted_total += accepted_this_round;
            rounds += 1;
            if spec_stats {
                eprintln!(
                    "head round {rounds}: drafted {drafted_this_round}, accepted {accepted_this_round}, committed {committed}"
                );
            }
            // The next round's draft input: the hidden at the verified end
            // (row m — the correction and the bonus re-feed as inputs, their
            // hiddens compute in the next round's verify).
            pending_hidden = hiddens_flat[m * hidden_width..(m + 1) * hidden_width].to_vec();
            committed += round_tokens.len() - usize::from(first_is_new);
            if !model.kv_truncate(committed) {
                return Err("The speculative rollback lost KV truncation support.".to_string());
            }
            for token in round_tokens {
                if generated_tokens.len() >= options.max_tokens {
                    finish_reason = FinishReason::Length;
                    break 'rounds;
                }
                pending_token = Some(token);
                generated_tokens.push(token);
                let decoded = self
                    .tokenizer
                    .decode(&generated_tokens, true)
                    .map_err(|error| format!("Failed to decode model output: {error}"))?;
                let stop_at = stop_markers
                    .iter()
                    .filter_map(|marker| decoded.find(marker))
                    .min();
                let visible_end = stop_at.unwrap_or(decoded.len());
                if !decoded.is_char_boundary(visible_end) {
                    return Err("Stop sequence split a decoded character.".into());
                }
                let emit_end = stable_emit_end(&decoded, emitted_text_len, visible_end);
                if emit_end < emitted_text_len {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
                let delta = &decoded[emitted_text_len..emit_end];
                if capture_text {
                    answer.push_str(delta);
                }
                sink.push(delta)?;
                emitted_text_len = emit_end;
                if stop_at.is_some() {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
            }
        }
        sink.finish()?;
        model.clear_cache();
        if spec_stats && drafted_total > 0 {
            eprintln!(
                "head totals: {rounds} rounds, drafted {drafted_total}, accepted {accepted_total} ({:.0}% acceptance)",
                accepted_total as f64 / drafted_total as f64 * 100.0
            );
        }
        tracing::debug!(
            prompt_tokens = prompt.len(),
            generated_tokens = generated_tokens.len(),
            elapsed_ms = decoding_started.elapsed().as_millis(),
            "draft-head generation complete"
        );
        Ok(Generation {
            text: answer,
            prompt_tokens: prompt.len(),
            generated_tokens: generated_tokens.len(),
            prefill_duration,
            decode_duration: decoding_started.elapsed(),
            finish_reason,
        })
    }

    #[cfg(feature = "speculative")]
    fn generate_speculative(
        &self,
        mut model: Box<dyn ModelForward>,
        mut draft: Box<dyn ModelForward>,
        pending_logits: Vec<f32>,
        prompt: &[u32],
        options: &ChatOptions,
        sink: &mut dyn TextSink,
        mut history: Vec<u32>,
        mut generated_tokens: Vec<u32>,
        mut answer: String,
        mut emitted_text_len: usize,
        stop_markers: Vec<String>,
        decoding_started: Instant,
        prefill_duration: std::time::Duration,
    ) -> Result<Generation, String> {
        let mut finish_reason = FinishReason::Length;
        let capture_text = sink.capture_text();
        let mut pending_token: Option<u32> = None;
        let mut committed = prompt.len();
        // The acceptance instrumentation (CHEETAH_SPEC_STATS=1): the drafted
        // vs accepted counts are the rate-determining numbers of the whole
        // mechanism — the speedup is a function of this ratio alone.
        let spec_stats = std::env::var("CHEETAH_SPEC_STATS").is_ok();
        let (mut drafted_total, mut accepted_total, mut rounds) = (0usize, 0usize, 0usize);
        // The draft rides the OS page cache (no Ant plan): prefill its KV for
        // the prompt once; the per-round truncation keeps it aligned.
        draft.clear_cache();
        draft.forward(prompt, 0)?;

        'rounds: loop {
            if sink.interrupted() {
                finish_reason = FinishReason::Stop;
                break;
            }
            if generated_tokens.len() >= options.max_tokens {
                finish_reason = FinishReason::Length;
                break;
            }
            // The round's first input: the pending token re-feeds (round 2+,
            // its KV row appends here) or the target's argmax of the pending
            // distribution (round 1, from the prefill logits).
            // Whether the round's first input is a NEW token (round 1: the
            // target's argmax of the prefill distribution — it still needs
            // emitting) or the re-fed pending token (round 2+: already
            // emitted last round — it rides the verify input only to append
            // its KV row).
            let first_is_new = pending_token.is_none();
            let first = match pending_token.take() {
                Some(token) => token,
                None => greedy_token(&pending_logits, &history, options)?,
            };
            if first_is_new {
                // The verify walk's penalty window must include `first`
                // exactly as the plain loop's token-2 sample did.
                history.push(first);
            }
            // The draft proposes up to SPECULATIVE_K - 1 continuations. Plain
            // argmax — a proposal heuristic; the target's verification alone
            // decides what ships.
            let mut drafted = Vec::with_capacity(SPECULATIVE_K - 1);
            let mut d_logits = draft.forward(&[first], committed)?;
            for _ in 1..SPECULATIVE_K {
                let proposal = greedy_argmax(&d_logits)?;
                if self.eos_token_ids.contains(&proposal) {
                    break;
                }
                drafted.push(proposal);
                d_logits = draft.forward(&[proposal], committed + drafted.len())?;
            }
            // ONE batched verify forward over the whole span; every span
            // position appends its KV row (the rollback trims the rejects).
            let mut span = Vec::with_capacity(1 + drafted.len());
            span.push(first);
            span.extend_from_slice(&drafted);
            let flat = model
                .forward_verify(&span, committed)
                .map_err(|error| format!("Model inference failed: {error}"))?;
            let vocab = flat.len() / span.len();
            // The acceptance walk: row j (the distribution after consuming
            // span input j) verifies drafted token j+1. A mismatch promotes
            // the target's own token to the correction; a full match promotes
            // the last row's argmax as the bonus. Either way the round emits
            // at least two tokens from one verify forward.
            // The acceptance walk: row j (the distribution after consuming
            // span input j) verifies drafted token j+1. A mismatch promotes
            // the target's own token to the correction; a full match promotes
            // the last row's argmax as the bonus. Either way the round emits
            // at least two tokens from one verify forward.
            //
            // Every walked token joins `history` IMMEDIATELY: the repeat
            // penalty is a window over the recent context, and the plain
            // loop's window at position committed+j+1 already contains this
            // round's earlier tokens. A stale window flips near-tie argmaxes
            // and breaks the lossless contract.
            let mut round_tokens = Vec::with_capacity(span.len() + 1);
            if first_is_new {
                round_tokens.push(first);
            }
            let mut full_match = true;
            let mut hit_eos = false;
            let drafted_this_round = drafted.len();
            for (j, drafted_token) in drafted.iter().enumerate() {
                let row_start = j * vocab;
                let verified =
                    greedy_token(&flat[row_start..row_start + vocab], &history, options)?;
                if self.eos_token_ids.contains(&verified) {
                    // The target's own terminator: end without emitting it
                    // (the plain loop breaks before pushing an EOS too).
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                    break;
                }
                history.push(verified);
                round_tokens.push(verified);
                if verified != *drafted_token {
                    // The correction — the target's own token rides in.
                    full_match = false;
                    break;
                }
            }
            if full_match && !hit_eos {
                let last = span.len() - 1;
                let bonus =
                    greedy_token(&flat[last * vocab..(last + 1) * vocab], &history, options)?;
                if self.eos_token_ids.contains(&bonus) {
                    finish_reason = FinishReason::Stop;
                    hit_eos = true;
                } else {
                    history.push(bonus);
                    round_tokens.push(bonus);
                }
            }
            if hit_eos {
                break 'rounds;
            }
            let accepted_this_round = round_tokens.len() - 1; // minus the re-fed first
            drafted_total += drafted_this_round;
            accepted_total += accepted_this_round;
            rounds += 1;
            if spec_stats {
                eprintln!(
                    "spec round {rounds}: drafted {drafted_this_round}, accepted {accepted_this_round}, committed {committed}"
                );
            }
            // Roll both KVs back to the accepted prefix; the round's last
            // token re-feeds as the next round's first input (its KV row
            // appends there — with a full match the truncate is a no-op).
            // Round 1's `first` carries a KV row and sits inside
            // `round_tokens` (hence -1); round 2+'s re-fed first appends its
            // row as this round's input and is NOT in `round_tokens` (hence
            // the full count).
            committed += round_tokens.len() - usize::from(first_is_new);
            if !model.kv_truncate(committed) || !draft.kv_truncate(committed) {
                return Err("The speculative rollback lost KV truncation support.".to_string());
            }
            // Emit the round's tokens through the same streaming contract as
            // the plain loop (the history push already happened in the walk).
            for token in round_tokens {
                if generated_tokens.len() >= options.max_tokens {
                    finish_reason = FinishReason::Length;
                    break 'rounds;
                }
                pending_token = Some(token);
                generated_tokens.push(token);
                let decoded = self
                    .tokenizer
                    .decode(&generated_tokens, true)
                    .map_err(|error| format!("Failed to decode model output: {error}"))?;
                let stop_at = stop_markers
                    .iter()
                    .filter_map(|marker| decoded.find(marker))
                    .min();
                let visible_end = stop_at.unwrap_or(decoded.len());
                if !decoded.is_char_boundary(visible_end) {
                    return Err("Stop sequence split a decoded character.".into());
                }
                let emit_end = stable_emit_end(&decoded, emitted_text_len, visible_end);
                if emit_end < emitted_text_len {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
                let delta = &decoded[emitted_text_len..emit_end];
                if capture_text {
                    answer.push_str(delta);
                }
                sink.push(delta)?;
                emitted_text_len = emit_end;
                if stop_at.is_some() {
                    finish_reason = FinishReason::Stop;
                    break 'rounds;
                }
            }
        }
        sink.finish()?;
        model.clear_cache();
        draft.clear_cache();
        if spec_stats && drafted_total > 0 {
            eprintln!(
                "spec totals: {rounds} rounds, drafted {drafted_total}, accepted {accepted_total} ({:.0}% acceptance)",
                accepted_total as f64 / drafted_total as f64 * 100.0
            );
        }
        tracing::debug!(
            prompt_tokens = prompt.len(),
            generated_tokens = generated_tokens.len(),
            elapsed_ms = decoding_started.elapsed().as_millis(),
            "speculative generation complete"
        );
        Ok(Generation {
            text: answer,
            prompt_tokens: prompt.len(),
            generated_tokens: generated_tokens.len(),
            prefill_duration,
            decode_duration: decoding_started.elapsed(),
            finish_reason,
        })
    }
}

/// The drafted-span length per verify round: one target token plus
/// `SPECULATIVE_K - 1` draft proposals — the token-group size the batched
/// kernels are shaped for.
#[cfg(feature = "speculative")]
const SPECULATIVE_K: usize = 4;

/// Returns the longest byte offset `<= end` that is safe to stream out of an
/// incremental decode: the tail of `text[..end]` is trimmed while it ends in
/// a run of U+FFFD replacement characters.
///
/// Incremental tokenizer decode stands in one U+FFFD per still-unfinished
/// byte of a multi-byte character split across tokens, and those bytes turn
/// into the real character on the next token. Because a replacement
/// character's byte length differs from the character it stands in for, byte
/// offsets into the partially decoded string shift between tokens — so
/// trailing replacements are unstable and must be held back. `emitted` (bytes
/// already streamed) is never revisited, so the result stays at or after it.
fn stable_emit_end(text: &str, emitted: usize, end: usize) -> usize {
    let mut emit_end = end.min(text.len());
    while emit_end > emitted && text.is_char_boundary(emit_end) {
        let mut char_start = emit_end - 1;
        while char_start > emitted && !text.is_char_boundary(char_start) {
            char_start -= 1;
        }
        if !text.is_char_boundary(char_start) {
            break;
        }
        if text[char_start..emit_end]
            .chars()
            .all(|c| c == char::REPLACEMENT_CHARACTER)
        {
            emit_end = char_start;
        } else {
            break;
        }
    }
    emit_end
}

/// Resolves the weight paths and manifest stop markers for a model path
/// (directory or safetensors file).
fn resolve_model_files(path: &Path) -> Result<(Vec<PathBuf>, Option<Vec<String>>), String> {
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let manifest = read_model_manifest(model_dir)?;
    let stop_markers = manifest
        .as_ref()
        .map(parse_manifest_stop_markers)
        .transpose()?;
    let weight_paths = resolve_weight_files(path, manifest.as_ref())?;
    Ok((weight_paths, stop_markers))
}

/// Ant: rebuild a minimal config from the manifest's model-parameter snapshot
/// when the copied config.json is missing, so a prepared model directory
/// stays loadable on its own (parameters were snapshotted at `cheetah init`).
/// Family-specific extra fields (hidden_act / sliding_window / ...) required
/// by the backend-native inference paths are merged from the family constants.
fn synth_config_from_manifest(
    model_dir: &Path,
    read_error: &std::io::Error,
) -> Result<Vec<u8>, String> {
    let manifest = read_model_manifest(model_dir)?;
    let model = manifest
        .as_ref()
        .and_then(|manifest| manifest.get("model"))
        .and_then(|model| model.as_object())
        .ok_or_else(|| {
            format!(
                "Failed to read {}: {read_error}. The directory also has no manifest model-parameter snapshot; run `cheetah init` first.",
                model_dir.join("config.json").display()
            )
        })?;
    let required = [
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
    ];
    for name in required {
        if !model.contains_key(name) {
            return Err(format!(
                "Failed to read {}: {read_error}. The manifest snapshot is missing '{name}'; re-run `cheetah init`.",
                model_dir.join("config.json").display()
            ));
        }
    }
    let model_type = model
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut synthesized = model.clone();
    synthesized.insert(
        "architectures".into(),
        serde_json::Value::Array(vec![serde_json::Value::String(model_type.clone())]),
    );
    let default_max_position_embeddings = super::registry::family_for_architecture(&model_type)
        .and_then(|family| family.max_position_embeddings)
        .unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS);
    if !synthesized.contains_key("max_position_embeddings") {
        synthesized.insert(
            "max_position_embeddings".into(),
            serde_json::json!(default_max_position_embeddings),
        );
    }
    // Merge the family's fallback parameters and extra config fields, when
    // registered: family values fill any gap the manifest snapshot does not
    // cover (e.g. manifests written before the snapshot was extended).
    if let Some(family) = super::registry::family_for_architecture(&model_type) {
        if !synthesized.contains_key("rope_theta") {
            synthesized.insert("rope_theta".into(), serde_json::json!(family.rope_theta));
        }
        if !synthesized.contains_key("rms_norm_eps") {
            synthesized.insert(
                "rms_norm_eps".into(),
                serde_json::json!(family.rms_norm_eps),
            );
        }
        if !synthesized.contains_key("tie_word_embeddings") {
            synthesized.insert(
                "tie_word_embeddings".into(),
                serde_json::json!(family.tie_word_embeddings),
            );
        }
        if !family.extra_config_json.trim().is_empty() {
            let extra: serde_json::Value =
                serde_json::from_str(family.extra_config_json).map_err(|error| {
                    format!("Invalid family extra_config_json for '{model_type}': {error}")
                })?;
            if let Some(source) = extra.as_object() {
                for (key, value) in source {
                    synthesized.insert(key.clone(), value.clone());
                }
            }
        }
    }
    serde_json::to_vec(&synthesized)
        .map_err(|error| format!("Failed to synthesize config.json from the manifest: {error}"))
}

/// Reads `cheetah_manifest.json` when present (`None` otherwise); parse
/// errors are loud rather than silently ignored.
fn read_model_manifest(model_dir: &Path) -> Result<Option<serde_json::Value>, String> {
    let manifest_path = model_dir.join("cheetah_manifest.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let manifest = serde_json::from_slice(
        &fs::read(&manifest_path)
            .map_err(|error| format!("Failed to read {}: {error}", manifest_path.display()))?,
    )
    .map_err(|error| format!("Invalid Cheetah manifest: {error}"))?;
    Ok(Some(manifest))
}

/// Extracts the manifest's `stop_markers` list; a missing list or a
/// non-string marker is an error.
fn parse_manifest_stop_markers(manifest: &serde_json::Value) -> Result<Vec<String>, String> {
    let markers = manifest
        .get("stop_markers")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "Cheetah manifest is missing its stop_markers list.".to_string())?;
    markers
        .iter()
        .map(|marker| {
            marker
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| "Cheetah manifest contains a non-string stop marker.".to_string())
        })
        .collect()
}

/// Weight resolution chain: direct `.safetensors` file → manifest shards
/// (path-traversal checked, sorted, deduplicated) →
/// `model.safetensors.index.json` weight map → single `model.safetensors`.
fn resolve_weight_files(
    path: &Path,
    manifest: Option<&serde_json::Value>,
) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        if path.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
            return Err(format!(
                "Cheetah inference requires Safetensors weights: {}",
                path.display()
            ));
        }
        return Ok(vec![path.to_path_buf()]);
    }
    if let Some(manifest) = manifest {
        let shards = manifest
            .get("shards")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "Cheetah manifest is missing its shards list.".to_string())?;
        let mut files = HashSet::new();
        for shard in shards {
            let file = shard
                .get("file")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    "Cheetah manifest contains a shard without a file path.".to_string()
                })?;
            let relative = Path::new(file);
            if relative.as_os_str().is_empty()
                || !relative
                    .components()
                    .all(|component| matches!(component, std::path::Component::Normal(_)))
                || relative.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
            {
                return Err(format!(
                    "Cheetah manifest contains an unsafe or unsupported shard path: {file}"
                ));
            }
            let shard_path = path.join(relative);
            if !shard_path.is_file() {
                return Err(format!(
                    "Cheetah manifest shard does not exist: {}",
                    shard_path.display()
                ));
            }
            files.insert(shard_path);
        }
        let mut paths: Vec<_> = files.into_iter().collect();
        paths.sort();
        if paths.is_empty() {
            return Err("Cheetah manifest contains no weight shards.".into());
        }
        return Ok(paths);
    }
    let index_path = path.join("model.safetensors.index.json");
    if index_path.is_file() {
        let index: serde_json::Value = serde_json::from_slice(
            &fs::read(&index_path)
                .map_err(|error| format!("Failed to read {}: {error}", index_path.display()))?,
        )
        .map_err(|error| format!("Invalid Safetensors index: {error}"))?;
        let weight_map = index
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| "Safetensors index is missing its weight_map.".to_string())?;
        let files: HashSet<_> = weight_map
            .values()
            .filter_map(serde_json::Value::as_str)
            .collect();
        let mut paths = files
            .into_iter()
            .map(|file| path.join(file))
            .collect::<Vec<_>>();
        paths.sort();
        if paths.is_empty() {
            return Err("Safetensors index contains no weight files.".into());
        }
        return Ok(paths);
    }
    let single = path.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    Err(format!(
        "No model.safetensors or model.safetensors.index.json found in '{}'.",
        path.display()
    ))
}

/// Clock-derived sampling seed (nanoseconds since epoch; 0 pre-epoch) for
/// runs that did not pin `--seed`.
fn random_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or_default()
}

/// The greedy argmax over prepared scores — shared by [`sample_token`]'s
/// temperature-0 branch and the speculative acceptance walk.
fn greedy_argmax(scores: &[f32]) -> Result<u32, String> {
    scores
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index as u32)
        .ok_or_else(|| "Model returned an empty vocabulary.".to_string())
}

/// The penalized greedy token — exactly [`sample_token`]'s temperature-0
/// branch (repeat penalty on the last 64 tokens, then argmax). The
/// speculative acceptance walk compares against this so the lossless
/// property holds bit for bit against the plain loop.
#[allow(dead_code)] // speculative capability (beta)
fn greedy_token(logits: &[f32], history: &[u32], options: &ChatOptions) -> Result<u32, String> {
    let mut scores = logits.to_vec();
    if options.repeat_penalty > 1.0 {
        for token in history.iter().rev().take(64) {
            if let Some(score) = scores.get_mut(*token as usize) {
                if *score > 0.0 {
                    *score /= options.repeat_penalty;
                } else {
                    *score *= options.repeat_penalty;
                }
            }
        }
    }
    greedy_argmax(&scores)
}

/// Sampling pipeline over the full vocabulary: repeat penalty on the last 64
/// tokens → greedy argmax when temperature is 0 → temperature scaling →
/// optional top-k → top-p nucleus truncation → weighted sample.
///
/// Note: this top-k is generation sampling, unrelated to the MoE expert
/// routing top-k.
fn sample_token(
    logits: &[f32],
    history: &[u32],
    options: &ChatOptions,
    rng: &mut StdRng,
) -> Result<u32, String> {
    let mut scores = logits.to_vec();
    if options.repeat_penalty > 1.0 {
        for token in history.iter().rev().take(64) {
            if let Some(score) = scores.get_mut(*token as usize) {
                if *score > 0.0 {
                    *score /= options.repeat_penalty;
                } else {
                    *score *= options.repeat_penalty;
                }
            }
        }
    }
    if options.temperature == 0.0 {
        return greedy_argmax(&scores);
    }
    for score in &mut scores {
        *score /= options.temperature as f32;
    }
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    // Generation sampling top-k over the full vocabulary (NOT MoE expert routing).
    if options.top_k > 0 && options.top_k < order.len() {
        // Partial selection: park the k highest-scoring indices at the front
        // in O(V), then sort only those — a full-vocabulary sort dominated
        // per-token sampling cost at Qwen-scale vocabularies.
        let k = options.top_k;
        order.select_nth_unstable_by(k, |left, right| scores[*right].total_cmp(&scores[*left]));
        order[..k].sort_unstable_by(|left, right| scores[*right].total_cmp(&scores[*left]));
        order.truncate(k);
    } else if options.top_p < 1.0 {
        // top-p over the whole vocabulary: only this rare branch needs the
        // full descending order.
        order.sort_unstable_by(|left, right| scores[*right].total_cmp(&scores[*left]));
    }
    // else (top_k == 0 && top_p >= 1.0): every token is a candidate anyway
    // and the weighted draw is order-independent, so no sort at all.
    if scores.is_empty() {
        return Err("Model returned an empty vocabulary.".to_string());
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights = order
        .iter()
        .map(|index| (scores[*index] - max).exp())
        .collect::<Vec<_>>();
    let total: f32 = weights.iter().sum();
    let mut candidates = Vec::new();
    let mut cumulative = 0.0;
    for (index, weight) in order.into_iter().zip(weights) {
        if cumulative < options.top_p as f32 || candidates.is_empty() {
            cumulative += weight / total;
            candidates.push((index, weight));
        } else {
            break;
        }
    }
    let distribution = WeightedIndex::new(candidates.iter().map(|(_, weight)| *weight))
        .map_err(|error| format!("Failed to create token sampling distribution: {error}"))?;
    Ok(candidates[distribution.sample(rng)].0 as u32)
}

/// Interactive chat entry: validates that the path is a model directory or
/// safetensors file, loads the engine, prints the banner, and enters the
/// REPL loop.
pub(super) fn chat(
    path: &Path,
    options: ChatOptions,
    mut archive: ContextArchive,
    store: ContextStore,
    ant: Option<&AntSettings>,
    mcp: Option<&crate::mcp::McpRegistry>,
) -> Result<(), String> {
    if !path.is_dir() && path.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
        return Err(format!(
            "Chat inference requires a model directory or Safetensors file: {}",
            path.display()
        ));
    }
    let engine = load_engine_with_progress(path, options.threads, options.ctx_size, ant)?;
    // L6: attach the speculative draft when --draft names a checkpoint. A
    // failed attach aborts the launch — a silently ignored draft would run
    // at plain speed while the user believes otherwise.
    if let Some(draft_path) = &options.draft {
        engine.load_draft(std::path::Path::new(draft_path))?;
    }
    // Warm up so the first turn does not pay the mmap cold start.
    engine.warmup()?;
    println!(
        "{}",
        color::stdout(
            &format!(
                "Loaded {} model ({}). Enter /exit to quit.",
                engine.model_id(),
                engine.device_name()
            ),
            Color::Green
        )
    );
    chat_loop(&engine, options, &mut archive, store, mcp)
}

struct StdoutSink;

impl TextSink for StdoutSink {
    /// Prints one streamed chunk and flushes stdout; write failures surface as generation errors.
    fn push(&mut self, text: &str) -> Result<(), String> {
        print!("{text}");
        std::io::Write::flush(&mut std::io::stdout())
            .map_err(|error| format!("Failed to write response: {error}"))
    }

    /// Ends the turn with a newline.
    fn finish(&mut self) -> Result<(), String> {
        println!();
        Ok(())
    }
}

/// Formats the post-turn stats line (tokens + tok/s, plus the prefill window,
/// or "speed unavailable" when the decode window could not be measured).
fn format_generation_stats(generation: &Generation) -> String {
    let speed = match generation.tokens_per_second() {
        Some(tokens_per_second) => format!("{tokens_per_second:.2} tokens/s"),
        None => "speed unavailable".to_string(),
    };
    format!(
        "Generated {} tokens ({speed}). Prefill {} tokens in {} ms.",
        generation.generated_tokens,
        generation.prompt_tokens,
        generation.prefill_duration.as_millis()
    )
}

/// The interactive REPL: slash commands (`/exit`, `/help`, `/clear`,
/// `/save <name>`), history replay from the archive, and per-turn
/// prepare → generate → stats with archive bookkeeping.
fn chat_loop(
    engine: &Engine,
    options: ChatOptions,
    archive: &mut ContextArchive,
    store: ContextStore,
    mcp: Option<&crate::mcp::McpRegistry>,
) -> Result<(), String> {
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut messages = Vec::new();
    for turn in &archive.turns {
        messages.push(ChatMessage::new("user", turn.user.clone()));
        messages.push(ChatMessage::new("assistant", turn.assistant.clone()));
    }
    loop {
        print!("{}", color::stdout("> ", Color::Cyan));
        std::io::stdout()
            .flush()
            .map_err(|error| format!("Failed to show chat prompt: {error}"))?;
        let mut line = String::new();
        if input
            .read_line(&mut line)
            .map_err(|error| format!("Failed to read input: {error}"))?
            == 0
        {
            println!();
            return Ok(());
        }
        let text = line.trim();
        match text {
            "/exit" | "/quit" => return Ok(()),
            "/help" => {
                println!(
                    "{}",
                    color::stdout(
                        "/exit, /quit  Exit the chat\n/clear        Clear conversation\n/save <name>  Save conversation",
                        Color::Cyan
                    )
                );
                continue;
            }
            "/clear" => {
                messages.clear();
                archive.turns.clear();
                archive.updated_at = random_seed();
                println!("{}", color::stdout("Conversation cleared.", Color::Green));
                continue;
            }
            value if value.starts_with("/save ") => {
                let name = value.trim_start_matches("/save ").trim();
                if name.is_empty() {
                    println!("{}", color::stdout("Usage: /save <name>", Color::Yellow));
                    continue;
                }
                archive.name = name.to_owned();
                archive.turns = messages
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| ConversationTurn {
                        user: pair[0].content.clone(),
                        assistant: pair[1].content.clone(),
                    })
                    .collect();
                store.save(archive)?;
                println!(
                    "{}",
                    color::stdout(&format!("Saved context '{name}'."), Color::Green)
                );
                continue;
            }
            _ if text.is_empty() => continue,
            _ => {}
        }
        let user = text.to_owned();
        messages.push(ChatMessage::new("user", user.clone()));
        let mut sink = StdoutSink;
        let generation = match mcp {
            // MCP configured: the tools flow runs the agentic loop (tool
            // calls execute server-side and the model answers with their
            // results); the history keeps only the final text.
            Some(mcp) => {
                let tools = mcp.tool_definitions();
                let tools_json = serde_json::to_string(&tools)
                    .map_err(|error| format!("Failed to serialize MCP tools: {error}"))?;
                let history_json = serde_json::to_string(
                    &messages
                        .iter()
                        .map(|message| {
                            serde_json::json!({"role": message.role, "content": message.content})
                        })
                        .collect::<Vec<_>>(),
                )
                .map_err(|error| format!("Failed to serialize chat history: {error}"))?;
                engine
                    .generate_tool_chat(
                        &history_json,
                        &tools_json,
                        &tools,
                        ToolChoice::Auto,
                        &toolcalls::ResolvedToolChoice::Auto,
                        options.max_tokens,
                        &options,
                        &[],
                        &mut sink,
                        &HashSet::new(),
                        Some(mcp),
                    )
                    .map(|(generation, _)| generation)
            }
            None => {
                let (tokens, _) =
                    engine.prepare(&mut messages, options.system.as_deref(), options.max_tokens)?;
                let mut context = engine.new_context()?;
                engine
                    .generate(
                        &mut context,
                        &tokens,
                        &options,
                        &[],
                        &mut sink,
                        &HashSet::new(),
                    )
                    .map(|generation| generation)
            }
        };
        match generation {
            Ok(generation) => {
                println!(
                    "{}",
                    color::stdout(&format_generation_stats(&generation), Color::Green)
                );
                let assistant = generation.text;
                messages.push(ChatMessage::new("assistant", assistant.clone()));
                archive.turns.push(ConversationTurn { user, assistant });
            }
            Err(error) => {
                messages.pop();
                return Err(error);
            }
        }
    }
}

/// A perplexity measurement: the mean per-token negative log-likelihood,
/// its exponential (the reported PPL), and how many tokens contributed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PplReport {
    /// Mean negative log-likelihood over the scored tokens (natural log).
    pub mean_nll: f64,
    /// exp(mean_nll) — the reported perplexity.
    pub perplexity: f64,
    /// Tokens that contributed to the mean (every token with a predecessor
    /// inside its window).
    pub scored: usize,
    /// Tokens fed to the model (scored plus the per-window priming tokens).
    pub tokens: usize,
}

impl PplReport {
    /// Bits per token: mean NLL converted to base 2.
    pub fn bits_per_token(&self) -> f64 {
        self.mean_nll / std::f64::consts::LN_2
    }
}

/// Cross-entropy of `target` under `logits`, via a numerically stable
/// log-softmax in f64.
fn nll_from_logits(logits: &[f32], target: usize) -> Result<f64, String> {
    if target >= logits.len() {
        return Err(format!(
            "Model logits cover {} entries; target token id {target} is out of range.",
            logits.len()
        ));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max = if max.is_finite() { max } else { 0.0 };
    let log_sum = logits
        .iter()
        .map(|&value| ((value - max) as f64).exp())
        .sum::<f64>()
        .ln();
    Ok(max as f64 + log_sum - logits[target] as f64)
}

/// Mean NLL over `tokens` scored through `model` with non-overlapping
/// windows of `window` tokens: each window's first token primes the KV
/// cache and is not scored; every later token's cross-entropy comes from
/// the logits its predecessor produced. Positions are relative to the
/// window start because each window starts from a cleared cache.
pub(crate) fn perplexity_over(
    model: &mut dyn ModelForward,
    tokens: &[u32],
    window: usize,
) -> Result<(f64, usize), String> {
    if window < 2 {
        return Err("The perplexity window must be at least 2 tokens.".into());
    }
    if tokens.len() < 2 {
        return Err("The corpus is too short to score (need at least 2 tokens).".into());
    }
    let mut total_nll = 0.0f64;
    let mut scored = 0usize;
    let mut start = 0usize;
    while start + 1 < tokens.len() {
        let end = (start + window).min(tokens.len());
        model.clear_cache();
        let mut logits = model.forward(&[tokens[start]], 0)?;
        for offset in 1..(end - start) {
            let target = tokens[start + offset] as usize;
            total_nll += nll_from_logits(&logits, target)?;
            scored += 1;
            logits = model.forward(&[tokens[start + offset]], offset)?;
        }
        start = end;
    }
    Ok((total_nll / scored as f64, scored))
}

impl Engine {
    /// Computes the perplexity of `text` through this engine's model and
    /// tokenizer: encode, cap at `max_tokens` scored tokens, then score
    /// with non-overlapping windows of the engine's effective context.
    /// The device, Ant plan, and quantization environment all apply — the
    /// same command under CHEETAH_QUANT_Q8/Q4 measures those
    /// configurations.
    pub fn perplexity_text(&self, text: &str, max_tokens: usize) -> Result<PplReport, String> {
        if text.trim().is_empty() {
            return Err("The corpus is empty.".into());
        }
        let mut ids: Vec<u32> = self
            .tokenizer
            .encode(text, false)
            .map_err(|error| format!("Failed to tokenize the corpus: {error}"))?
            .get_ids()
            .to_vec();
        if ids.len() < 2 {
            return Err("The corpus tokenized to fewer than 2 tokens.".into());
        }
        ids.truncate(max_tokens.max(2));
        let tokens = ids.len();
        let (mean_nll, scored) = {
            let mut loaded = self
                .model
                .lock()
                .map_err(|_| "Model lock is poisoned.".to_string())?;
            perplexity_over(loaded.model.as_mut(), &ids, self.max_position_embeddings)?
        };
        let ppl = mean_nll.exp();
        Ok(PplReport {
            mean_nll,
            perplexity: ppl,
            scored,
            tokens,
        })
    }
}

/// The Qwen3-Reranker instruction format: the judge system prompt, the
/// document before the query, closed by the reasoning opener — the
/// documented prompt the yes/no scoring was trained against.
pub(crate) fn rerank_prompt(query: &str, document: &str) -> String {
    format!(
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query provided by the User. Your goal is to work through the Document and provide the reasoning behind the relevance score assigned to the Document, followed by a final relevance score between 0 and 10.<|im_end|>\n<|im_start|>user\n<Document>: {document}\n<Query>: {query}\n<|im_end|>\n<|im_start|>assistant\n<arg_key>\n\n"
    )
}

/// The yes/no scoring: `logit(yes) − logit(no)` — positive means the
/// document matches the query under the reranker's trained judgment.
pub(crate) fn rerank_score_from_logits(
    logits: &[f32],
    yes_id: usize,
    no_id: usize,
) -> Result<f32, String> {
    if yes_id >= logits.len() || no_id >= logits.len() {
        return Err(format!(
            "The rerank anchors exceed the vocabulary ({yes_id}/{no_id} vs {}).",
            logits.len()
        ));
    }
    Ok(logits[yes_id] - logits[no_id])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rerank prompt: the judge system prompt first, the document
    /// before the query, closed by the reasoning opener.
    #[test]
    fn rerank_prompt_carries_document_before_query_and_reasoning_opener() {
        let prompt = rerank_prompt("什么是 rust", "Rust 是一门系统语言");
        assert!(
            prompt.starts_with("<|im_start|>system\nJudge whether the Document"),
            "{prompt}"
        );
        assert!(
            prompt.contains("<Document>: Rust 是一门系统语言"),
            "{prompt}"
        );
        assert!(prompt.contains("<Query>: 什么是 rust"), "{prompt}");
        assert!(
            prompt.ends_with("<|im_start|>assistant\n<arg_key>\n\n"),
            "{prompt}"
        );
        // The document precedes the query (the Qwen3-Reranker order).
        assert!(prompt.find("<Document>:").unwrap() < prompt.find("<Query>:").unwrap());
    }

    /// The yes/no scoring: positive when the yes logit wins, negative when
    /// the no logit wins, and a loud error when the anchors exceed the
    /// vocabulary.
    #[test]
    fn rerank_score_is_the_yes_no_logit_difference() {
        let logits = vec![0.1, 2.5, 0.3, 1.5];
        assert!((rerank_score_from_logits(&logits, 1, 3).unwrap() - 1.0).abs() < 1e-6);
        assert!((rerank_score_from_logits(&logits, 3, 1).unwrap() + 1.0).abs() < 1e-6);
        let error = rerank_score_from_logits(&logits, 1, 9).unwrap_err();
        assert!(error.contains("exceed the vocabulary"), "{error}");
    }

    fn temporary_directory(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("cheetah_{name}_{}_{}", std::process::id(), nonce));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn resolves_safetensors_from_cheetah_manifest() {
        let directory = temporary_directory("manifest_weights");
        let weights = directory.join(".cheetah/weights");
        fs::create_dir_all(&weights).unwrap();
        fs::write(weights.join("layer_0.safetensors"), []).unwrap();
        fs::write(weights.join("layer_1.safetensors"), []).unwrap();
        fs::write(directory.join("model.safetensors"), []).unwrap();
        fs::write(
            directory.join("cheetah_manifest.json"),
            r#"{"stop_markers":["<|eot_id|>"],"shards":[{"file":".cheetah/weights/layer_1.safetensors"},{"file":".cheetah/weights/layer_0.safetensors"}]}"#,
        )
        .unwrap();

        let (files, stop_markers) = resolve_model_files(&directory).unwrap();
        assert_eq!(
            files,
            vec![
                weights.join("layer_0.safetensors"),
                weights.join("layer_1.safetensors")
            ]
        );
        assert_eq!(stop_markers, Some(vec!["<|eot_id|>".to_string()]));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn rejects_unsafe_manifest_shard_paths() {
        let directory = temporary_directory("unsafe_manifest");
        fs::write(
            directory.join("cheetah_manifest.json"),
            r#"{"stop_markers":[],"shards":[{"file":"../outside.safetensors"}]}"#,
        )
        .unwrap();

        let error = resolve_model_files(&directory).unwrap_err();
        assert!(error.contains("unsafe or unsupported shard path"));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn stable_emit_end_holds_back_incomplete_multibyte_tail() {
        // An emoji split across tokens: the lossy incremental decode stands
        // in one U+FFFD per unfinished byte until the character completes.
        let partial = "Привет! \u{FFFD}\u{FFFD}";
        let complete = "Привет! 😊";
        let emitted = stable_emit_end(partial, 0, partial.len());
        assert_eq!(&partial[..emitted], "Привет! ");
        let emitted = stable_emit_end(complete, emitted, complete.len());
        assert_eq!(&complete[..emitted], complete);
    }

    #[test]
    fn stable_emit_end_keeps_interior_replacements() {
        let text = "a\u{FFFD}b";
        assert_eq!(stable_emit_end(text, 0, text.len()), text.len());
    }

    #[test]
    fn stable_emit_end_trims_before_stop_marker() {
        let text = "hi\u{FFFD}\u{FFFD}<end>";
        let end = text.find("<end>").unwrap();
        assert_eq!(stable_emit_end(text, 0, end), "hi".len());
    }

    #[test]
    fn stable_emit_end_never_revisits_emitted_prefix() {
        let text = "ok\u{FFFD}\u{FFFD}";
        assert_eq!(stable_emit_end(text, "ok".len(), text.len()), "ok".len());
    }

    #[test]
    fn stable_emit_end_handles_ascii_unchanged() {
        let text = "plain ascii output";
        assert_eq!(stable_emit_end(text, 0, text.len()), text.len());
    }

    #[test]
    fn resolves_direct_weight_file_and_parent_manifest_metadata() {
        let directory = temporary_directory("direct_manifest_metadata");
        let weights = directory.join("model.safetensors");
        fs::write(&weights, []).unwrap();
        fs::write(
            directory.join("cheetah_manifest.json"),
            r#"{"stop_markers":["<|stop|>"],"shards":[]}"#,
        )
        .unwrap();

        let (files, stop_markers) = resolve_model_files(&weights).unwrap();
        assert_eq!(files, vec![weights]);
        assert_eq!(stop_markers, Some(vec!["<|stop|>".to_string()]));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn renders_qwen_chatml_prompt_with_system_message() {
        let template = super::super::registry::chat_template_for_architecture("qwen2")
            .expect("qwen2 chat template");
        let prompt = (template.render)(&[ChatMessage::new("user", "hello")], Some("Be brief."));
        assert!(prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn renders_llama_instruction_prompt() {
        let template = super::super::registry::chat_template_for_architecture("llama")
            .expect("llama chat template");
        let prompt = (template.render)(&[ChatMessage::new("user", "hello")], Some("Be brief."));
        assert!(prompt.contains("<<SYS>>\nBe brief.\n<</SYS>>"));
        assert!(prompt.ends_with("hello [/INST]"));
    }

    #[test]
    fn renders_mistral_instruction_prompt() {
        let template = super::super::registry::chat_template_for_architecture("MistralForCausalLM")
            .expect("mistral chat template");
        let prompt = (template.render)(
            &[
                ChatMessage::new("user", "hello"),
                ChatMessage::new("assistant", "hi"),
            ],
            Some("Be brief."),
        );
        assert!(prompt.starts_with("<s>[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nhello [/INST]"));
        assert!(prompt.ends_with(" hi </s>"));
    }

    #[test]
    fn renders_llama3_header_prompt() {
        let template = super::super::registry::chat_template_for_architecture("llama")
            .expect("llama chat template");
        let prompt = (template.header_renderer.unwrap())(
            &[ChatMessage::new("user", "hello")],
            Some("Be brief."),
        );
        assert!(prompt.starts_with("<|begin_of_text|><|start_header_id|>system"));
        assert!(prompt.ends_with("<|start_header_id|>assistant<|end_header_id|>\n"));
    }

    #[test]
    fn ant_resident_weight_paths_keep_only_resident_units() {
        let units = vec![
            AntUnit {
                unit_id: "model.embed_tokens.weight".to_string(),
                name: "embed_tokens".to_string(),
                dtype: "F32".to_string(),
                shape: vec![1, 4096],
                bytes: 1024,
                source_file: "model-00001-of-00002.safetensors".to_string(),
                source_offset: 0,
                shard: "model-00001-of-00002.safetensors".to_string(),
                layer_id: 0,
            },
            AntUnit {
                unit_id: "model.layers.0.weight".to_string(),
                name: "layers_0".to_string(),
                dtype: "F32".to_string(),
                shape: vec![1, 4096],
                bytes: 2048,
                source_file: "model-00001-of-00002.safetensors".to_string(),
                source_offset: 0,
                shard: "model-00001-of-00002.safetensors".to_string(),
                layer_id: 0,
            },
            AntUnit {
                unit_id: "model.layers.1.weight".to_string(),
                name: "layers_1".to_string(),
                dtype: "F32".to_string(),
                shape: vec![1, 4096],
                bytes: 4096,
                source_file: "model-00002-of-00002.safetensors".to_string(),
                source_offset: 0,
                shard: "model-00002-of-00002.safetensors".to_string(),
                layer_id: 1,
            },
        ];
        let mut plan = std::collections::BTreeMap::new();
        plan.insert("model.embed_tokens.weight".to_string(), "ram".to_string());
        plan.insert("model.layers.0.weight".to_string(), "vram".to_string());
        plan.insert("model.layers.1.weight".to_string(), "disk".to_string());
        let evicted = vec!["model.layers.0.weight".to_string()];

        let paths = ant_resident_weight_paths(
            &[
                PathBuf::from("/tmp/model-00001-of-00002.safetensors"),
                PathBuf::from("/tmp/model-00002-of-00002.safetensors"),
            ],
            &units,
            &plan,
            &evicted,
        );

        // The RAM-resident embedding and the evicted VRAM layer share the first
        // shard; the disk-tier layer is dropped entirely.
        assert_eq!(paths.len(), 1);
        assert_eq!(
            paths[0].file_name().and_then(|name| name.to_str()),
            Some("model-00001-of-00002.safetensors")
        );
    }

    #[test]
    fn ant_resident_weight_paths_keep_everything_when_ant_disabled() {
        let units = vec![AntUnit {
            unit_id: "model.layers.0.weight".to_string(),
            name: "layers_0".to_string(),
            dtype: "F32".to_string(),
            shape: vec![1, 4096],
            bytes: 2048,
            source_file: "model-00001-of-00002.safetensors".to_string(),
            source_offset: 0,
            shard: "model-00001-of-00002.safetensors".to_string(),
            layer_id: 0,
        }];
        let plan = std::collections::BTreeMap::from([(
            "model.layers.0.weight".to_string(),
            "vram".to_string(),
        )]);
        let evicted: Vec<String> = Vec::new();

        let paths = ant_resident_weight_paths(
            &[PathBuf::from("/tmp/model-00001-of-00002.safetensors")],
            &units,
            &plan,
            &evicted,
        );

        // Resident-tier units are kept unless they were evicted.
        assert_eq!(paths.len(), 1);
    }

    #[test]
    fn sampling_is_deterministic_for_fixed_seed() {
        let options = ChatOptions {
            temperature: 0.7,
            top_p: 0.9,
            ..ChatOptions::default()
        };
        let mut first = StdRng::seed_from_u64(42);
        let mut second = StdRng::seed_from_u64(42);
        let logits = [0.1, 0.7, 0.3];
        assert_eq!(
            sample_token(&logits, &[], &options, &mut first).unwrap(),
            sample_token(&logits, &[], &options, &mut second).unwrap()
        );
    }

    #[test]
    fn generation_stats_report_decode_speed_and_handle_unavailable_speed() {
        let generation = Generation {
            text: String::new(),
            prompt_tokens: 0,
            generated_tokens: 6,
            prefill_duration: Duration::from_millis(1500),
            decode_duration: Duration::from_secs(2),
            finish_reason: FinishReason::Stop,
        };
        assert_eq!(generation.tokens_per_second(), Some(3.0));
        assert_eq!(
            format_generation_stats(&generation),
            "Generated 6 tokens (3.00 tokens/s). Prefill 0 tokens in 1500 ms."
        );

        let no_tokens = Generation {
            generated_tokens: 0,
            ..generation.clone()
        };
        assert_eq!(no_tokens.tokens_per_second(), None);
        assert_eq!(
            format_generation_stats(&no_tokens),
            "Generated 0 tokens (speed unavailable). Prefill 0 tokens in 1500 ms."
        );

        let zero_duration = Generation {
            decode_duration: Duration::ZERO,
            ..generation
        };
        assert_eq!(zero_duration.tokens_per_second(), None);
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;

    /// Builds a synthetic snapshot covering `positions` positions on
    /// `layers` layers, one f32 per (position, dim) with dim = 4.
    fn snapshot(positions: usize, layers: usize) -> KvSnapshot {
        KvSnapshot {
            positions,
            starts: vec![0; layers],
            min_restore_keep: 0,
            kv_k: (0..layers)
                .map(|layer| {
                    (0..positions * 4)
                        .map(|i| (layer * 1000 + i) as f32)
                        .collect()
                })
                .collect(),
            kv_v: (0..layers)
                .map(|layer| {
                    (0..positions * 4)
                        .map(|i| -((layer * 1000 + i) as f32))
                        .collect()
                })
                .collect(),
            q8: None,
        }
    }

    fn entry_cache(tokens: &[u32], positions: usize) -> PrefixCache {
        let mut cache = PrefixCache {
            entries: VecDeque::new(),
        };
        cache.insert(tokens.to_vec(), snapshot(positions, 2));
        cache
    }

    /// A Q8 snapshot's prefix-cache accounting must charge the int8 codes plus
    /// the scale head, not a phantom f32 expansion.
    #[test]
    fn quantized_snapshot_bytes_count_codes_and_scales() {
        let layer = || crate::chat::registry::QuantizedKvLayer {
            codes: vec![7; 16],
            scales: vec![0.5; 2],
        };
        let snapshot = KvSnapshot {
            positions: 2,
            starts: vec![0],
            min_restore_keep: 0,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            q8: Some(crate::chat::registry::QuantizedKvSnapshot {
                starts: vec![0],
                kv_k: vec![layer()],
                kv_v: vec![layer()],
            }),
        };
        // Two layers of 16 codes + 2 scales × 4 bytes = 48 bytes.
        assert_eq!(snapshot.storage_bytes(), 48);

        let mut cache = PrefixCache {
            entries: VecDeque::new(),
        };
        cache.insert(vec![1, 2, 3], snapshot);
        assert_eq!(cache.entries[0].bytes, 48);
    }

    /// Longest-prefix selection: an entry that strictly prefixes the prompt
    /// matches at its full length; a longer entry clamps to prompt.len()-1 so
    /// at least one token stays to forward.
    #[test]
    fn longest_prefix_matches_entry_prefix_and_clamps_full_hits() {
        // Strict prefix entry (16 tokens) against a 20-token prompt.
        let tokens: Vec<u32> = (1..=16).collect();
        let mut cache = entry_cache(&tokens, 16);
        let prompt: Vec<u32> = (1..=20).collect();
        let (shared, snap) = cache
            .longest_prefix(&prompt)
            .expect("extended history must hit");
        assert_eq!(shared, 16);
        assert_eq!(snap.positions, 16);

        // Identical repeat (full hit): clamped so the last token re-forwards.
        let (shared, _) = cache
            .longest_prefix(&tokens)
            .expect("identical prompt must hit");
        assert_eq!(shared, 15, "full hits keep one token to forward");

        // Disjoint history must not match.
        assert!(
            cache
                .longest_prefix(&(100..104).collect::<Vec<u32>>())
                .is_none()
        );
    }

    /// Short shared prefixes and below-threshold prompts are rejected: reuse
    /// must not churn the cache for nearly-disjoint conversations.
    #[test]
    fn reuse_requires_meaningful_prefix() {
        let tokens: Vec<u32> = (1..=16).collect();
        let mut cache = entry_cache(&tokens, 16);
        // Only 2 shared positions (< PREFIX_MIN_REUSE_POSITIONS).
        assert!(cache.longest_prefix(&[1, 2, 9, 10]).is_none());
        // Short prompt (entry prefix match, but too few shared positions).
        assert!(cache.longest_prefix(&[1, 2, 3]).is_none());
    }

    /// LRU + budgets: the oldest entry is evicted beyond the entry cap, and
    /// a single oversized snapshot is still retained (budget evicts only
    /// while more than one entry exists).
    #[test]
    fn insert_evicts_lru_within_entry_budget() {
        let mut cache = PrefixCache {
            entries: VecDeque::new(),
        };
        let rounds = (PREFIX_CACHE_MAX_ENTRIES + 2) as u32;
        for round in 0..rounds {
            let tokens: Vec<u32> = (0..PREFIX_CACHE_MIN_TOKENS as u32)
                .map(|i| i + round * 100)
                .collect();
            cache.insert(tokens, snapshot(4, 2));
        }
        assert_eq!(
            cache.entries.len(),
            PREFIX_CACHE_MAX_ENTRIES,
            "entry count must be capped"
        );
        // Only the newest PREFIX_CACHE_MAX_ENTRIES rounds survive; the front
        // holds the oldest of those.
        assert_eq!(
            cache.entries.front().unwrap().tokens[0],
            (rounds - PREFIX_CACHE_MAX_ENTRIES as u32) * 100,
            "oldest entries must be evicted first"
        );
    }
}

#[cfg(test)]
mod tool_stream_tests {
    use super::*;

    /// Recording sink: captures what the wrapper streamed.
    #[derive(Default)]
    struct RecordingSink {
        chunks: Vec<String>,
        captured: String,
    }

    impl TextSink for RecordingSink {
        fn push(&mut self, text: &str) -> Result<(), String> {
            self.chunks.push(text.to_owned());
            self.captured.push_str(text);
            Ok(())
        }

        fn capture_text(&self) -> bool {
            true
        }
    }

    /// Plain text streams through immediately (no hold markers).
    #[test]
    fn plain_text_streams_through() -> Result<(), String> {
        let mut inner = RecordingSink::default();
        {
            let mut sink = ToolStreamSink::new(&mut inner);
            sink.push("The weather is sunny today.")?;
        }
        assert_eq!(inner.chunks, vec!["The weather is sunny today."]);
        Ok::<(), String>(())
    }

    /// Once a `{` appears, everything from it is held; the round decision
    /// either flushes (prose) or drops it (tool call).
    #[test]
    fn brace_holds_and_round_decision_decides() -> Result<(), String> {
        let mut inner = RecordingSink::default();
        {
            let mut sink = ToolStreamSink::new(&mut inner);
            sink.push("Let me check: {\"tool_calls\":[")?;
            sink.drop_round();
        }
        assert_eq!(inner.chunks, vec!["Let me check: "]);
        Ok::<(), String>(())
    }

    /// A flush at round end releases the held prose (brace-bearing text that
    /// turned out to be a plain answer).
    #[test]
    fn flush_round_releases_held_prose() -> Result<(), String> {
        let mut inner = RecordingSink::default();
        {
            let mut sink = ToolStreamSink::new(&mut inner);
            sink.push("JSON looks like {\"a\": 1} in Rust syntax.")?;
            sink.flush_round()?;
        }
        assert_eq!(
            inner.chunks,
            vec!["JSON looks like ", "{\"a\": 1} in Rust syntax."]
        );
        assert_eq!(inner.captured, "JSON looks like {\"a\": 1} in Rust syntax.");
        Ok::<(), String>(())
    }

    /// Code fences hold exactly like braces (the fenced tool-call shape).
    #[test]
    fn fence_holds_like_brace() -> Result<(), String> {
        let mut inner = RecordingSink::default();
        {
            let mut sink = ToolStreamSink::new(&mut inner);
            sink.push("```json")?;
        }
        assert!(inner.chunks.is_empty());
        Ok::<(), String>(())
    }

    /// Deltas across pushes stay stitched: the hold marker may span pushes.
    #[test]
    fn hold_marker_spanning_pushes_holds() -> Result<(), String> {
        let mut inner = RecordingSink::default();
        {
            let mut sink = ToolStreamSink::new(&mut inner);
            sink.push("text with no marker yet")?;
            sink.push(" then {\"tool")?;
            sink.flush_round()?;
        }
        assert_eq!(
            inner.chunks,
            vec!["text with no marker yet", " then ", "{\"tool"]
        );
        assert_eq!(inner.captured, "text with no marker yet then {\"tool");
        Ok::<(), String>(())
    }
}

#[cfg(all(test, feature = "speculative"))]
mod speculative_tests {
    use super::*;

    /// A synthetic GARBAGE head at the model's hidden size: deterministic
    /// pattern weights, ~0% acceptance — exactly the lossless contract's
    /// worst case (the verify alone decides what ships). Written as a real
    /// checkpoint so it exercises the full load path.
    fn synthetic_garbage_head(hidden: usize, head_int: usize) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cheetah-dh-spec-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config = serde_json::json!({
            "arch": "cheetah_draft_head",
            "target_family": "qwen2",
            "hidden_size": hidden,
            "vocab_size": 151936,
            "head_intermediate": head_int,
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        let pattern = |n: usize, m: usize, k: usize, scale: f64| -> Vec<f32> {
            (0..n)
                .map(|i| ((i % m) as f64 / (k as f64) - 0.5) as f32 * scale as f32)
                .collect()
        };
        let tensors = [
            (
                "fc.weight",
                vec![hidden, 2 * hidden],
                pattern(hidden * 2 * hidden, 9, 17, 2.0),
            ),
            ("ln_fc.weight", vec![1, hidden], pattern(hidden, 3, 5, 1.0)),
            (
                "gate.weight",
                vec![head_int, hidden],
                pattern(head_int * hidden, 11, 23, 2.0),
            ),
            (
                "up.weight",
                vec![head_int, hidden],
                pattern(head_int * hidden, 13, 29, 2.0),
            ),
            (
                "down.weight",
                vec![hidden, head_int],
                pattern(hidden * head_int, 7, 19, 2.0),
            ),
            ("ln_out.weight", vec![1, hidden], pattern(hidden, 4, 7, 1.0)),
        ];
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
        std::fs::write(dir.join("model.safetensors"), out).unwrap();
        dir
    }

    /// The draft head's lossless contract (2.0): the head-drafted loop with
    /// a GARBAGE head (~0% acceptance) must produce the identical output as
    /// the plain loop — the verify alone decides what ships, so a garbage
    /// head degrades to the plain loop, never corrupts it. This goes through
    /// the FULL engine path (`generate`), which is where the prefill-side
    /// contract lives (the head branch must not re-append the prompt's KV).
    #[test]
    fn draft_head_greedy_matches_plain_loop() {
        if std::env::var("CHEETAH_TEST_SPEC").is_err() {
            eprintln!("skipping (set CHEETAH_TEST_SPEC=1)");
            return;
        }
        let model_path = std::env::var("CHEETAH_TEST_SPEC_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from("/home/benny/models/qwen-0.5b-prepared"));
        if !model_path.is_dir() {
            eprintln!("skipping: {} not present", model_path.display());
            return;
        }
        let options = ChatOptions {
            temperature: 0.0,
            max_tokens: 24,
            ..ChatOptions::default()
        };
        let prompt: Vec<u32> = (1..=8).collect();

        let plain_engine = Engine::load(&model_path, None, 512, None).unwrap();
        let mut context = plain_engine.new_context().unwrap();
        let mut plain_sink = CaptureSink {
            text: String::new(),
        };
        let plain = plain_engine
            .generate(
                &mut context,
                &prompt,
                &options,
                &[],
                &mut plain_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        let head_path = synthetic_garbage_head(896, 128);
        let head_engine = Engine::load(&model_path, None, 512, None).unwrap();
        head_engine.load_draft_head(&head_path).unwrap();
        let mut head_context = head_engine.new_context().unwrap();
        let mut head_sink = CaptureSink {
            text: String::new(),
        };
        let head_result = head_engine
            .generate(
                &mut head_context,
                &prompt,
                &options,
                &[],
                &mut head_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        assert_eq!(
            head_result.text, plain.text,
            "The draft-head output must match the plain loop's output (the lossless contract)."
        );
        assert_eq!(
            head_result.generated_tokens, plain.generated_tokens,
            "the token count must match too"
        );
    }

    /// The MTP auto-wiring's lossless contract (2.1.2): the checkpoint's own
    /// MTP block drafts the rounds (the auto-attach fires — zero config)
    /// and the output must match the plain loop's — the verify alone
    /// decides what ships, so even a mediocre MTP drafter degrades to the
    /// plain loop's output, never corrupts it. Real model (the qwen3.5-2B
    /// prepared dir, whose checkpoint ships the `mtp.*` units); env-gated
    /// like the other speculative tests.
    #[test]
    /// The deterministic-inference proof (2.1.3): the same seed produces
    /// the identical output across two runs (the sampled path, not greedy —
    /// the greedy path is already deterministic). Env-gated on the model.
    #[test]
    fn seeded_sampling_is_reproducible() {
        if std::env::var("CHEETAH_TEST_SPEC").is_err() {
            eprintln!("skipping (set CHEETAH_TEST_SPEC=1)");
            return;
        }
        let model_path = std::path::PathBuf::from("/home/benny/models/qwen-0.5b-prepared");
        if !model_path.is_dir() {
            eprintln!("skipping: {} not present", model_path.display());
            return;
        }
        let options = ChatOptions {
            temperature: 0.7,
            top_p: 0.95,
            seed: Some(42),
            max_tokens: 12,
            ..ChatOptions::default()
        };
        let prompt: Vec<u32> = (1..=8).collect();

        let engine1 = Engine::load(&model_path, None, 512, None).unwrap();
        let mut ctx1 = engine1.new_context().unwrap();
        let mut sink1 = CaptureSink { text: String::new() };
        let gen1 = engine1
            .generate(&mut ctx1, &prompt, &options, &[], &mut sink1, &std::collections::HashSet::new())
            .unwrap();

        let engine2 = Engine::load(&model_path, None, 512, None).unwrap();
        let mut ctx2 = engine2.new_context().unwrap();
        let mut sink2 = CaptureSink { text: String::new() };
        let gen2 = engine2
            .generate(&mut ctx2, &prompt, &options, &[], &mut sink2, &std::collections::HashSet::new())
            .unwrap();

        assert_eq!(gen1.text, gen2.text, "the same seed must produce the same text");
        assert_eq!(gen1.generated_tokens, gen2.generated_tokens);
    }

    fn mtp_draft_greedy_matches_plain_loop() {
        if std::env::var("CHEETAH_TEST_SPEC").is_err() {
            eprintln!("skipping (set CHEETAH_TEST_SPEC=1)");
            return;
        }
        let model_path = std::path::PathBuf::from("/home/benny/models/qwen3.5-2b-init");
        if !model_path.is_dir() {
            eprintln!("skipping: {} not present", model_path.display());
            return;
        }
        let options = ChatOptions {
            temperature: 0.0,
            max_tokens: 12,
            ..ChatOptions::default()
        };
        let prompt: Vec<u32> = (1..=8).collect();

        let plain_engine = Engine::load(&model_path, None, 512, None).unwrap();
        let mut context = plain_engine.new_context().unwrap();
        let mut plain_sink = CaptureSink {
            text: String::new(),
        };
        let plain = plain_engine
            .generate(
                &mut context,
                &prompt,
                &options,
                &[],
                &mut plain_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        // The MTP auto-attach fires at Engine::load (the checkpoint ships
        // the `mtp.*` units) — no explicit attach call. The probe asserts
        // it before the run.
        let mtp_engine = Engine::load(&model_path, None, 512, None).unwrap();
        assert!(
            mtp_engine
                .mtp_draft
                .lock()
                .unwrap()
                .is_some(),
            "the MTP draft block did not auto-attach on a checkpoint that ships it"
        );
        let mut mtp_context = mtp_engine.new_context().unwrap();
        let mut mtp_sink = CaptureSink {
            text: String::new(),
        };
        let mtp_result = mtp_engine
            .generate(
                &mut mtp_context,
                &prompt,
                &options,
                &[],
                &mut mtp_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        assert_eq!(
            mtp_result.text, plain.text,
            "The MTP-drafted output must match the plain loop's output (the lossless contract)."
        );
        assert_eq!(
            mtp_result.generated_tokens, plain.generated_tokens,
            "the token count must match too"
        );
    }

    struct CaptureSink {
        text: String,
    }

    impl TextSink for CaptureSink {
        fn push(&mut self, text: &str) -> Result<(), String> {
            self.text.push_str(text);
            Ok(())
        }
    }

    /// The lossless speculative contract (L6): greedy generation with the
    /// SAME model attached as its own draft must produce the identical text
    /// as the plain loop — identical weights accept every proposal
    /// (acceptance 100%), exercising the full-match, truncate and re-feed
    /// paths end to end. Env-gated (CHEETAH_TEST_SPEC=1): a debug-profile
    /// run doubles every forward.
    #[test]
    fn speculative_greedy_matches_plain_loop() {
        if std::env::var("CHEETAH_TEST_SPEC").is_err() {
            eprintln!("skipping real-model speculative test (set CHEETAH_TEST_SPEC=1)");
            return;
        }

        let path = std::env::var("CHEETAH_TEST_SPEC_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from("/home/benny/models/qwen-0.5b-prepared"));
        if !path.is_dir() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let options = ChatOptions {
            temperature: 0.0,
            max_tokens: 24,
            ..ChatOptions::default()
        };
        let prompt: Vec<u32> = (1..=8).collect();

        let plain_engine = Engine::load(&path, None, 512, None).unwrap();
        let mut context = plain_engine.new_context().unwrap();
        let mut plain_sink = CaptureSink {
            text: String::new(),
        };
        let plain = plain_engine
            .generate(
                &mut context,
                &prompt,
                &options,
                &[],
                &mut plain_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        // The same model doubles as its own draft: every proposal matches.
        let spec_engine = Engine::load(&path, None, 512, None).unwrap();
        spec_engine.load_draft(&path).unwrap();
        let mut spec_context = spec_engine.new_context().unwrap();
        let mut spec_sink = CaptureSink {
            text: String::new(),
        };
        let spec = spec_engine
            .generate(
                &mut spec_context,
                &prompt,
                &options,
                &[],
                &mut spec_sink,
                &std::collections::HashSet::new(),
            )
            .unwrap();

        assert_eq!(
            plain.text, spec.text,
            "same-model speculative output must be lossless"
        );

        assert_eq!(
            plain.generated_tokens, spec.generated_tokens,
            "the token count must match too"
        );
        // The self-draft timing is the mechanism's CEILING probe, not the
        // product number: the draft here costs the same per forward as the
        // target, so the real 0.5B→1.5B pairing is where the speedup lives.
        let (plain_rate, spec_rate) = (
            plain.tokens_per_second().unwrap_or(0.0),
            spec.tokens_per_second().unwrap_or(0.0),
        );
        eprintln!(
            "plain: {} tokens at {plain_rate:.2} tokens/s | spec: {} tokens at {spec_rate:.2} tokens/s | self-draft ratio {spec_rate:.3}/{plain_rate:.3} = {:.2}x",
            plain.generated_tokens,
            spec.generated_tokens,
            spec_rate / plain_rate.max(0.001),
        );
    }

    /// The bit-exactness probe at the real-model scale: `forward_verify`'s
    /// rows vs per-position forwards on the prepared checkpoint. A failure
    /// here IS the lossless divergence's root cause — the verify path's math
    /// differs from the plain loop's decode path by ulps, and the babbling
    /// regime's near-tie argmaxes flip. The per-row max_diff prints whether
    /// the drift is 1-ulp noise or structural.
    #[test]
    fn speculative_verify_rows_match_per_position_on_the_real_model() {
        if std::env::var("CHEETAH_TEST_SPEC").is_err() {
            eprintln!("skipping real-model verify probe (set CHEETAH_TEST_SPEC=1)");
            return;
        }
        let path = std::env::var("CHEETAH_TEST_SPEC_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from("/home/benny/models/qwen-0.5b-prepared"));
        if !path.is_dir() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let config_bytes = std::fs::read(path.join("config.json")).unwrap();
        let raw_config: serde_json::Value = serde_json::from_slice(&config_bytes).unwrap();
        let architecture = raw_config["architectures"][0]
            .as_str()
            .unwrap_or(raw_config["model_type"].as_str().unwrap_or("qwen2"))
            .to_owned();
        // The same native loading path Engine::load runs — load_model itself
        // is the Vulkan/fallback entry and always errors for native.
        let loader =
            match crate::chat::registry::backend_loader_for_architecture(&architecture, "native") {
                Some(crate::chat::registry::BackendLoader::Native(loader)) => loader,
                _ => panic!("the probe architecture has no native backend"),
            };
        let family = crate::chat::registry::family_for_architecture(&architecture)
            .expect("the probe architecture registers family parameters");
        let mut model = loader(
            &path,
            &config_bytes,
            &raw_config,
            &std::collections::BTreeMap::new(),
            family,
        )
        .unwrap();
        let vocab = model.forward(&[1], 0).unwrap().len();

        // The verify path: a 4-token span through the chunked machinery.
        model.clear_cache();
        model.forward(&[1, 2, 3, 4], 0).unwrap();
        let flat = model.forward_verify(&[5, 6, 7, 8], 4).unwrap();

        // The plain decode path: per-position forwards over the same span.
        model.clear_cache();
        model.forward(&[1, 2, 3, 4], 0).unwrap();
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|j| model.forward(&[5 + j as u32], 4 + j).unwrap())
            .collect();

        for (j, reference) in rows.iter().enumerate() {
            let row = &flat[j * vocab..(j + 1) * vocab];
            let max_diff = row
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let flips = row
                .iter()
                .zip(reference.iter())
                .filter(|(a, b)| a.total_cmp(b) != std::cmp::Ordering::Equal)
                .count();
            eprintln!("row {j}: max_diff={max_diff:.3e} argmax_flips_vs_reference={flips}");
            assert_eq!(
                row, reference,
                "row {j} diverges from the per-position forward (max_diff={max_diff:.3e})"
            );
        }
    }
}

#[cfg(test)]
mod ppl_tests {
    use super::*;

    /// A mock that "knows" one rule: the next token is (prev + 1) % vocab —
    /// its logits strongly favor exactly that continuation. A corpus
    /// following the cycle scores near PPL 1; anything else scores high.
    #[derive(Clone)]
    struct MockModel {
        vocab: u32,
        last: Option<u32>,
    }

    impl ModelForward for MockModel {
        fn forward(&mut self, tokens: &[u32], _offset: usize) -> Result<Vec<f32>, String> {
            self.last = tokens.last().copied();
            // The logits this call RETURNS are the prediction for the NEXT
            // token — they must favor (input + 1) % vocab, matching the
            // cycle the corpus follows.
            let favored = self.last.map(|prev| (prev + 1) % self.vocab);
            Ok((0..self.vocab)
                .map(|v| if Some(v) == favored { 10.0 } else { 0.0 })
                .collect())
        }

        fn clear_cache(&mut self) {
            self.last = None;
        }

        fn device_name(&self) -> &'static str {
            "mock"
        }
    }

    #[test]
    fn perplexity_scores_a_learnable_cycle_near_one() {
        let mut model = MockModel {
            vocab: 32,
            last: None,
        };
        let corpus: Vec<u32> = (0..100).map(|i| (i % 32) as u32).collect();
        let (nll, scored) = perplexity_over(&mut model, &corpus, 16).unwrap();
        // 7 windows over 100 tokens (6 full + 1 short): 100 - 7 priming.
        assert_eq!(scored, 93);
        assert!(
            nll < 0.01,
            "learnable cycle must score near zero NLL: {nll}"
        );
        assert!((nll.exp() - 1.0).abs() < 0.01);
    }

    #[test]
    fn perplexity_scores_a_scrambled_corpus_high() {
        let mut model = MockModel {
            vocab: 32,
            last: None,
        };
        // +7 steps never coincide with the +1 continuation the mock favors.
        let corpus: Vec<u32> = (0..100).map(|i| ((i * 7) % 32) as u32).collect();
        let (nll, _) = perplexity_over(&mut model, &corpus, 16).unwrap();
        assert!(
            nll > 5.0,
            "a corpus that always misses the favored token must score ~10 nll: {nll}"
        );
    }

    #[test]
    fn perplexity_is_deterministic_and_covers_window_boundaries() {
        let corpus: Vec<u32> = (0..100).map(|i| ((i * 7) % 32) as u32).collect();
        let run = |v1: u32| -> (f64, usize) {
            let mut model = MockModel {
                vocab: 32,
                last: Some(v1),
            };
            perplexity_over(&mut model, &corpus, 16).unwrap()
        };
        let a = run(3);
        let b = run(3);
        assert_eq!(a, b, "same corpus must score identically");
        assert!(
            a.1 >= 90,
            "a 100-token corpus at window 16 must cross >= 6 windows"
        );
        // The priming state (v1) must not leak: a different priming changes
        // only the first scored token's context, not the reported count.
        let c = run(9);
        assert_eq!(a.1, c.1);
    }

    #[test]
    fn perplexity_rejects_degenerate_inputs() {
        let mut model = MockModel {
            vocab: 32,
            last: None,
        };
        assert!(perplexity_over(&mut model, &[1], 16).is_err());
        assert!(perplexity_over(&mut model, &[1, 2, 3], 1).is_err());
    }

    /// Integration against a real prepared model when present (native CPU,
    /// no Vulkan needed): finite, positive PPL over a deterministic corpus.
    #[test]
    fn perplexity_text_against_real_prepared_model() {
        // Env-gated (CHEETAH_TEST_PPL=1): a debug-profile decode runs 10-20x
        // slower than release — 32 sequential per-token forwards would
        // otherwise stall every routine suite run. The fast daily check is
        // the release-built CLI: `cheetah ppl <model> --corpus <file>`.
        if std::env::var("CHEETAH_TEST_PPL").is_err() {
            eprintln!("skipping real-model ppl test (set CHEETAH_TEST_PPL=1)");
            return;
        }
        let path = Path::new("/home/benny/models/qwen-0.5b-prepared");
        if !path.is_dir() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let engine = Engine::load(path, None, 512, None).unwrap();
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(8);
        let report = engine.perplexity_text(&text, 32).unwrap();
        assert!(report.perplexity.is_finite() && report.perplexity > 0.0);
        assert_eq!(report.tokens, 32);
        eprintln!(
            "ppl={:.4} bits/token={:.3}",
            report.perplexity,
            report.bits_per_token()
        );
    }
}
