//! Cheetah's local model command-line interface (binary entry point).
//!
//! `main.rs` does only three things:
//! 1. parses the first CLI argument and dispatches to the matching
//!    subcommand (`init` / `chat` / `serve` / `inspect` / `context` ...);
//! 2. assembles the runtime dependencies for each subcommand (Ant
//!    settings, conversation archive, ChatOptions);
//! 3. converts the backend's `Result<_, String>` errors into a [`RunError`]
//!    with an exit code, printed to stderr.
//!
//! Argument parsing lives in `cli.rs`; subcommand implementations live in
//! their own modules (`chat/`, `serve/`, `inspect.rs`, `ant.rs`). See
//! `docs/CODEBASE.md` §2 for the end-to-end data flows.

mod ant;
mod chat;
mod cli;
mod color;
mod context;
#[cfg(feature = "hub")]
mod hub;
mod inspect;
mod mcp;
mod options;
mod serve;

use cheetah::native;
use cli::{ContextCommand, RunError};
use context::{ContextArchive, ContextStore};

use inspect::ModelInfo;
use options::ChatOptions;
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Process entry point: runs [`run`] and prints errors to stderr in red,
/// then hands the [`RunError`]-mapped exit code back to the OS.
fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!(
                "{}",
                color::stderr(&format!("Error: {error}"), color::Color::Red)
            );
            error.exit_code()
        }
    }
}

/// Subcommand dispatcher: routes on the first argument to each
/// subcommand implementation.
fn run(args: Vec<String>) -> Result<(), RunError> {
    // Dispatch the first argument to a subcommand, while preserving the
    // legacy bare-model chat form. (No arguments is equivalent to
    // `cheetah chat .`, i.e. load the model in the current directory.)
    let Some(command) = args.first().map(String::as_str) else {
        return run_chat(
            Path::new("."),
            ChatOptions::default(),
            cli::ContextCliOptions::default(),
            cli::McpCliOptions::default(),
        );
    };

    match command {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        "formats" => {
            print_formats();
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!(
                "{}",
                color::stdout(
                    &format!("cheetah {}", env!("CARGO_PKG_VERSION")),
                    color::Color::Cyan
                )
            );
            Ok(())
        }
        "load" | "inspect" => run_inspect_command(&args[1..]),
        "init" | "prepare" => run_init_command(&args[1..]),
        "chat" => {
            let (path, options, context_options, mcp_options) = cli::parse_chat_args(&args[1..])?;
            run_chat(&path, options, context_options, mcp_options)
        }
        "context" => {
            let (operation, options) = cli::parse_context_args(&args[1..])?;
            run_context_command(operation, options.directory)
        }
        "serve" => {
            let (serve_options, chat_options, mcp_options) = cli::parse_serve_args(&args[1..])?;
            runtime(serve::serve(serve_options, chat_options, &mcp_options))
        }
        "ppl" => run_ppl_command(&args[1..]),
        "merge" => run_merge_command(&args[1..]),
        value if !value.starts_with('-') => {
            let (path, options, context_options, mcp_options) = cli::parse_chat_args(&args)?;
            run_chat(&path, options, context_options, mcp_options)
        }
        other => Err(RunError::usage(format!(
            "Unknown command '{other}'. Run `cheetah help` for usage."
        ))),
    }
}

/// `cheetah init <src> <dst>`: prepares an HF-format model into the local
/// format.
///
/// Flow (see docs/CODEBASE.md §2.3):
/// 1. read metadata such as `config.json` from the source directory;
/// 2. call the C-side `cheetah_init_model` to write aligned shards, the
///    manifest (`cheetah_manifest.json`), the units
///    (`cheetah_units.json`), and to copy config/tokenizer;
/// 3. resolve Ant settings and run the residency planner, assigning each
///    atomic unit to one of the three tiers (VRAM → RAM → disk) and
///    immediately `page_in`-ing it into the target tier.
fn run_init_command(args: &[String]) -> Result<(), RunError> {
    // init takes two positional arguments (source and destination) plus the
    // optional --endpoint selection; Ant is configured automatically (see
    // below).
    // The optional endpoint/mirror selection (issue #12): a preset name
    // (hf, hf-mirror) or an URL. The CLI flag overrides the HF_ENDPOINT env.
    #[cfg_attr(not(feature = "hub"), allow(unused_mut, unused_variables))]
    let mut endpoint_override: Option<String> = None;
    let mut positional: Vec<&String> = Vec::new();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--endpoint" {
            #[cfg(feature = "hub")]
            match args.get(index + 1) {
                Some(value) if !value.starts_with('-') => {
                    endpoint_override = Some(value.to_string());
                    index += 2;
                }
                _ => {
                    return Err(RunError::usage(
                        "--endpoint requires a value (hf, hf-mirror, or an https URL).",
                    ));
                }
            }
            #[cfg(not(feature = "hub"))]
            {
                let _ = index;
                return Err(RunError::usage(
                    "--endpoint requires the hub feature (rebuild with --features hub).",
                ));
            }
        } else if arg.starts_with('-') {
            return Err(RunError::usage(
                "Usage: cheetah init [--endpoint <hf|hf-mirror|url>] <source> <destination>",
            ));
        } else {
            positional.push(&args[index]);
            index += 1;
        }
    }
    if positional.len() != 2 {
        return Err(RunError::usage(
            "Usage: cheetah init [--endpoint <hf|hf-mirror|url>] <source> <destination>",
        ));
    }
    #[allow(unused_mut)]
    let mut source = PathBuf::from(&positional[0]);
    #[cfg(feature = "hub")]
    if !source.is_dir() {
        let candidate = source.to_string_lossy().to_string();
        if candidate.contains('/') {
            // Not a local directory but shaped like a Hugging Face repo id —
            // download into the cache, then run the local flow on it.
            let cache = runtime(crate::hub::download_repo(
                &candidate,
                endpoint_override.as_deref(),
            ))?;
            source = cache;
        }
    }
    // Parse the architecture metadata on the Rust side first, then let the
    // C side do the actual shard/manifest writing.
    let metadata = runtime(chat::model_metadata_for_init(&source))?;
    let destination = PathBuf::from(&positional[1]);
    runtime(native::init_model_with_metadata(
        &source,
        &destination,
        metadata,
    ))?;

    // Ant: after native preparation, route each atomic unit through the
    // built-in residency planner (VRAM -> RAM -> disk) with the automatic
    // settings — the preset file when one exists, otherwise the built-in
    // defaults — and persist it so chat/serve load the same plan.
    let settings = resolve_ant_settings(&destination)?;
    let ant = runtime(ant::Ant::with_settings(&settings))?;
    runtime(ant.write_settings_for_model(&destination, &settings))?;
    let units = runtime(ant.units_for_model(&destination))?;
    let plan = ant.plan_residency(&units);
    // Apply the plan unit by unit and count units per tier; the tier
    // string maps to the C-side tier number (0=vram, 1=ram, 2=disk).
    // A failed page_in is deliberately ignored: one unit failing to
    // residency must not abort the whole init.
    let (mut vram_units, mut ram_units, mut disk_units) = (0u64, 0u64, 0u64);
    for (unit_id, tier) in &plan {
        let tier_value = match tier.as_str() {
            "vram" => {
                vram_units += 1;
                0i32
            }
            "ram" => {
                ram_units += 1;
                1i32
            }
            _ => {
                disk_units += 1;
                2i32
            }
        };
        let _ = ant.page_in(unit_id, tier_value);
    }
    println!(
        "{}",
        color::stdout(
            &format!(
                "ant plan: {} unit(s) -> {} vram, {} ram, {} disk (settings: {})",
                plan.len(),
                vram_units,
                ram_units,
                disk_units,
                destination
                    .join(ant::CHEETAH_ANT_SETTINGS_FILENAME)
                    .display()
            ),
            color::Color::Cyan
        )
    );

    println!(
        "{}",
        color::stdout(
            &format!("Model prepared in '{}'.", positional[1]),
            color::Color::Green
        )
    );
    Ok(())
}

/// Ant: resolve the effective settings for a model directory — the preset
/// file written at init (or a hand-tuned one) when present and enabled,
/// otherwise the built-in defaults. Ant configures itself; there are no
/// command-line knobs.
pub(crate) fn resolve_ant_settings(model_dir: &Path) -> Result<ant::AntSettings, RunError> {
    let probe_ant = runtime(ant::Ant::with_settings(&ant::AntSettings::default()))?;
    let settings = match probe_ant.settings_for_model(model_dir) {
        Ok(preset) if preset.enabled => preset,
        _ => {
            // The auto-fit (2.1.0): the absent preset derives its budgets
            // from the machine and the model's footprint. The hand-tuned
            // presets above are never touched; the reads failing degrades
            // to the conservative defaults, it never guesses.
            match (model_weight_bytes(model_dir), machine_ram_bytes()) {
                (Some(model_bytes), Some(ram)) => ant::auto_fit_settings(model_bytes, ram),
                _ => ant::AntSettings::default(),
            }
        }
    };
    Ok(settings)
}

/// The machine's total physical RAM, per OS — the auto-fit derivation's
/// signal. The substrate ships no memory wrapper, so this is the plain
/// per-OS read; `None` (and the conservative defaults) when it fails.
fn machine_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
        let kib: u64 = line["MemTotal:".len()..].trim().split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("sysctl")
            .arg("-n")
            .arg("hw.memsize")
            .output()
            .ok()?;
        String::from_utf8(output.stdout).ok()?.trim().parse().ok()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None // the documented fallback: the conservative defaults
    }
}

/// The model's weight bytes: the prepared directory's safetensors shards,
/// summed. `None` when the directory reads empty (the derivation degrades).
fn model_weight_bytes(model_dir: &Path) -> Option<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(model_dir).ok()? {
        let entry = entry.ok()?;
        if entry.file_name().to_string_lossy().ends_with(".safetensors") {
            total += entry.metadata().ok()?.len();
        }
    }
    if total == 0 {
        None
    } else {
        Some(total)
    }
}

/// `cheetah inspect` / `cheetah load`: inspect a Safetensors file or model
/// directory and print (or save) a metadata report.
fn run_inspect_command(args: &[String]) -> Result<(), RunError> {
    let options = cli::parse_inspect_args(args)?;
    let info = runtime(inspect::inspect_model(&options.path))?;
    let report = if options.json {
        render_json(&info)?
    } else {
        render_model(&info, options.show_all)
    };
    if let Some(path) = options.output {
        write_report(&path, &report)?;
    } else if options.json {
        println!("{report}");
    } else {
        println!("{}", color::stdout(&report, color::Color::Cyan));
    }
    Ok(())
}

/// Writes an inspection report to a file (overwrites any existing content)
/// with a trailing newline.
fn write_report(path: &Path, report: &str) -> Result<(), RunError> {
    std::fs::write(path, format!("{report}\n")).map_err(|error| {
        RunError::Runtime(format!(
            "Failed to write inspection report '{}': {error}",
            path.display()
        ))
    })
}

/// Entry point for the chat subcommand (and the legacy bare-model form):
/// resolves Ant settings, restores/creates the conversation archive, and
/// hands everything to `chat::chat`.
fn run_chat(
    path: &Path,
    requested_options: ChatOptions,
    context_options: cli::ContextCliOptions,
    mcp_options: cli::McpCliOptions,
) -> Result<(), RunError> {
    // MCP: connect the configured servers up front so a broken server fails
    // before the model loads rather than mid-conversation.
    let mcp = runtime(crate::mcp::registry_from_flags(
        &mcp_options.servers,
        mcp_options.config.as_deref(),
    ))?;
    // Ant: resolve effective memory settings from the model's preset file
    // (written at init) or the built-in defaults.
    let settings = resolve_ant_settings(path)?;

    // Ant: warn when the target model has not been prepared for Ant memory
    // management (chat still works, just without tiered residency).
    let ant_manager = runtime(ant::Ant::with_settings(&settings))?;
    if !ant_manager.model_is_initialized(path) {
        ant_manager.not_initialized_warning(&path.display().to_string(), path);
    }

    // A named archive supplies its saved options unless the caller
    // explicitly provided chat options (restored conversations adopt the
    // archived options; only explicitly passed flags are validated against
    // them).
    let chat_options_specified = context_options.chat_options_specified;
    let store = ContextStore::new(context_options.directory);
    let archive = match context_options.name {
        Some(name) => runtime(store.load(&name))?,
        None => runtime(ContextArchive::new(path, requested_options.clone()))?,
    };
    let options = if archive.name.is_empty() {
        requested_options
    } else {
        runtime(archive.validate_for_launch(path, &requested_options, chat_options_specified))?
    };
    runtime(chat::chat(
        path,
        options,
        archive,
        store,
        Some(&settings),
        mcp,
    ))
}

/// `cheetah context list | delete <name>`: manage saved conversation
/// archives in the archive directory.
fn run_context_command(
    operation: ContextCommand,
    directory: Option<PathBuf>,
) -> Result<(), RunError> {
    let store = ContextStore::new(directory);
    match operation {
        ContextCommand::List => {
            for archive in runtime(store.list())? {
                println!(
                    "{}",
                    color::stdout(
                        &format!("{:<24} {:>5} turns", archive.name, archive.turns.len()),
                        color::Color::Cyan
                    )
                );
            }
            Ok(())
        }
        ContextCommand::Delete(name) => {
            runtime(store.delete(&name))?;
            println!(
                "{}",
                color::stdout(&format!("Deleted context '{name}'."), color::Color::Green)
            );
            Ok(())
        }
    }
}

/// `cheetah ppl <model> --corpus <file>`: perplexity measurement through
/// the standard engine load — device selection, Ant plan, and the
/// quantization environment all apply, so the same command measures FP16
/// vs Q8/Q4 by toggling `CHEETAH_QUANT_Q8`/`CHEETAH_QUANT_Q4`.
/// `cheetah merge <model-dir> --lora <adapter-dir> -o <output-dir>`:
/// bakes the adapter into a copy of the prepared model (the LoRA v1
/// merge-style export) — the result loads as a standalone model dir.
fn run_merge_command(args: &[String]) -> Result<(), RunError> {
    let mut model_dir: Option<std::path::PathBuf> = None;
    let mut adapter_dir: Option<std::path::PathBuf> = None;
    let mut output_dir: Option<std::path::PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--lora" => {
                index += 1;
                adapter_dir = Some(std::path::PathBuf::from(
                    args.get(index)
                        .ok_or_else(|| RunError::usage("--lora requires a directory."))?,
                ));
            }
            "--output" | "-o" => {
                index += 1;
                output_dir = Some(std::path::PathBuf::from(
                    args.get(index)
                        .ok_or_else(|| RunError::usage("--output requires a directory."))?,
                ));
            }
            value if !value.starts_with('-') => {
                model_dir = Some(std::path::PathBuf::from(value));
            }
            other => {
                return Err(RunError::usage(format!(
                    "Unknown option '{other}' for merge. Run `cheetah help` for usage."
                )));
            }
        }
        index += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| RunError::usage("merge requires the prepared model directory."))?;
    let adapter_dir =
        adapter_dir.ok_or_else(|| RunError::usage("merge requires --lora <adapter directory>."))?;
    let output_dir = output_dir
        .ok_or_else(|| RunError::usage("merge requires --output <destination directory>."))?;
    let report = runtime(chat::merge_export(&model_dir, &adapter_dir, &output_dir))?;
    println!(
        "{}",
        color::stdout(
            &format!(
                "merged {} unit(s) into '{}' ({} unit(s) untouched) — the output loads as a standalone model directory",
                report.merged_units.len(),
                report.output_dir.display(),
                report.untouched_units
            ),
            color::Color::Green
        )
    );
    for unit in &report.merged_units {
        println!(
            "  {} [{} × {} elements]",
            unit.unit_id, unit.dtype, unit.elements
        );
    }
    Ok(())
}

fn run_ppl_command(args: &[String]) -> Result<(), RunError> {
    let (path, options) = cli::parse_ppl_args(args)?;
    let settings = resolve_ant_settings(&path)?;
    let engine = runtime(chat::load_engine_with_progress(
        &path,
        options.threads,
        options.ctx_size,
        Some(&settings),
    ))?;
    let text = std::fs::read_to_string(&options.corpus).map_err(|error| {
        RunError::usage(format!(
            "Cannot read the corpus file '{}': {error}",
            options.corpus.display()
        ))
    })?;
    let report = runtime(engine.perplexity_text(&text, options.max_tokens))?;
    println!(
        "{}",
        color::stdout(
            &format!(
                "perplexity {:.4} | mean nll {:.4} | {} tokens scored ({} fed) | {:.3} bits/token",
                report.perplexity,
                report.mean_nll,
                report.scored,
                report.tokens,
                report.bits_per_token()
            ),
            color::Color::Cyan
        )
    );
    Ok(())
}

/// Adapts the backend's `Result<_, String>` errors into [`RunError::Runtime`].
fn runtime<T>(result: Result<T, String>) -> Result<T, RunError> {
    result.map_err(RunError::Runtime)
}

/// Prints the supported model formats (`cheetah formats`).
fn print_formats() {
    println!(
        "{}",
        color::stdout(
            "Supported model formats:\n  .safetensors   Local inference and model inspection\n  model directory  config.json, tokenizer.json, and Safetensors weights",
            color::Color::Cyan
        )
    );
}

/// Prints the full CLI help text (`cheetah help` / `--help`).
fn print_help() {
    println!(
        "{}",
        color::stdout(
            "cheetah - Local Safetensors inference and gateway\n\
    \n\
    Usage:\n\
    cheetah                                  Load the model in the current directory and chat\n\
    cheetah <model-path>                      Load a model directory or Safetensors file and chat\n\
    cheetah chat <model-path>                 Same as above\n\
    cheetah serve <name-or-path> [options]    Run an OpenAI-compatible API server\n\
    cheetah inspect <model-path> [options]    Inspect Safetensors weights\n\
    cheetah load <model-path> [options]       Compatibility alias for inspect\n\
    cheetah init <source-dir> <destination-dir>  Prepare aligned static model shards\n\
    cheetah prepare <source-dir> <destination-dir>  Alias for init\n\
    cheetah merge <model-dir> --lora <adapter-dir> -o <dir>  Bake a LoRA adapter into a copy of the prepared model\n\
    cheetah ppl <model-path> --corpus <file> [options]  Measure perplexity over a text corpus\n\
    cheetah context list [--context-dir <path>]  List saved contexts\n\
    cheetah context delete <name> [--context-dir <path>]  Delete a context\n\
    cheetah formats                           List supported formats\n\
    cheetah version                           Show the version (--version / -V)\n\
    cheetah help                              Show this help\n\
    \n\
    Chat options:\n\
    --threads N          Number of inference threads (default: physical core count)\n\
    --max-tokens N       Maximum tokens to generate per turn (default: 256)\n\
    --ctx-size N         Context window size in tokens (default: 8192)\n\
    --temperature F      Sampling temperature (default: 0, deterministic; around 0.8 for varied output)\n\
    --top-p F            Nucleus sampling threshold (default: 0.9; only used when temperature > 0)\n\
    --top-k N            Number of top-k sampling candidates (default: disabled)\n\
    --repeat-penalty F   Repetition penalty (default: 1, disabled)\n\
    --seed N             Random seed for reproducible generation\n\
    --system \"...\"       System prompt, included only in the first turn\n\
    --context <name>     Resume a saved chat context\n\
    --context-dir <path> Context archive directory (also used by /save)\n\
    \n\
    MCP options (cheetah chat <model-path> | cheetah serve <name-or-path>):\n\
    --mcp-server name=cmd [args...]  Connect one MCP stdio server; its tools join every request\n\
                                     and its tool calls execute server-side (repeatable)\n\
    --mcp-config <path>  JSON file: {servers: [{name, command, args: [...]}]} (once)\n\
    \n\
    Ant memory options (cheetah init <source-dir> <destination-dir> | cheetah chat <model-path> | cheetah serve <name-or-path>):\n\
                          after setup, init/chat/serve execute with the configured settings\n\
    User-managed defaults live in <model-dir>/cheetah_ant_settings.json.\n\
    \n\
    Server options (cheetah serve):\n\
    --model <name>        Model name or Safetensors model path (legacy syntax)\n\
    --model-dir <dir>     Directory to search for models by name (default: .)\n\
    --host <address>      Address to listen on (default: 127.0.0.1)\n\
    --port <port>         Port to listen on (default: 8080; 0 assigns a free port)\n\
    --max-concurrent-generations <N> Maximum concurrent inference requests (default: 1)\n\
    --generate-key        Generate and print an API key\n\
    --api-key <KEY>       Set the API key\n\
    These options can be combined with chat options to set server defaults.\n\
    \n\
    Inspection options (cheetah inspect):\n\
    --all                 Show all tensors (default: at most 20)\n\
    --json                Output JSON\n\
    -o, --output <file>   Save the report to a file (overwrites; no terminal output)\n\
    \n\
    Server API endpoints:\n\
    POST /v1/chat/completions    Supports streaming (SSE)\n\
    POST /v1/completions         Non-streaming only; prompt is sent as one message\n\
    GET  /v1/models              List loaded models\n\
    GET  /v1/models/:id          Get a single model\n\
    GET  /health                 Health check (no authentication required)\n\
    \n\
    Examples:\n\
    cd /home/user/models/qwen-0.5b && cheetah\n\
    cheetah /home/user/models/qwen-0.5b --threads 8 --max-tokens 128\n\
    cheetah /home/user/models/qwen-0.5b --temperature 0.7 --top-k 50 --seed 42\n\
    cheetah /home/user/models/qwen-0.5b --system \"You are a concise assistant.\"\n\
    cheetah /home/user/models/qwen-0.5b --temperature 0\n\
    cheetah serve qwen-0.5b --model-dir ./models --port 8080 --generate-key\n\
    cheetah serve /home/user/models/qwen-0.5b --port 8080 --api-key secret\n\
    cheetah inspect /home/user/models/qwen-0.5b\n\
    cheetah inspect ./model.safetensors --json\n\
    cheetah init ./hf-model ./prepared-model\n\
    cargo build --release --features cuda\n\
    CHEETAH_DEVICE=cuda ./target/release/cheetah /home/user/models/qwen-0.5b\n\
    cargo build --release --features metal\n\
    CHEETAH_DEVICE=metal ./target/release/cheetah /home/user/models/qwen-0.5b\n\
    \n\
    Set CHEETAH_DEVICE to cpu (default), cuda, or metal; GPU choices require building with the matching --features option.\n\
    Enter /exit to leave a chat. Press Ctrl-C to stop the server.",
            color::Color::Cyan
        )
    );
}

/// Renders a human-readable inspection report (banner, metadata, tensor
/// table bounded to [`DEFAULT_TENSOR_LIMIT`] entries unless `show_all`).
fn render_model(info: &ModelInfo, show_all: bool) -> String {
    let mut output = String::new();
    use std::fmt::Write as _;

    writeln!(&mut output, "Model: {}", info.path.display()).unwrap();
    writeln!(&mut output, "Format: {}", info.format).unwrap();
    writeln!(&mut output, "File size: {}", format_size(info.file_size)).unwrap();
    writeln!(&mut output, "Tensor count: {}", info.tensors.len()).unwrap();
    writeln!(&mut output, "Status: File mapped and header validated").unwrap();

    if !info.metadata.is_empty() {
        output.push_str("\nMetadata:\n");
        for (key, value) in &info.metadata {
            writeln!(&mut output, "  {key}: {value}").unwrap();
        }
    }
    if !info.tensors.is_empty() {
        output.push_str("\nTensors:\n");
        // Keep terminal output bounded by default; JSON export remains
        // complete and machine-readable.
        let count = if show_all {
            info.tensors.len()
        } else {
            info.tensors.len().min(DEFAULT_TENSOR_LIMIT)
        };
        for tensor in info.tensors.iter().take(count) {
            let bytes = tensor
                .bytes
                .map(|size| format!("  {}", format_size(size)))
                .unwrap_or_default();
            writeln!(
                &mut output,
                "  {}  {:?}  {}{}",
                tensor.name, tensor.shape, tensor.dtype, bytes
            )
            .unwrap();
        }
        if count < info.tensors.len() {
            writeln!(
                &mut output,
                "  Omitted tensors: {} (use --all to show all)",
                info.tensors.len() - count
            )
            .unwrap();
        }
    }
    output.trim_end().to_string()
}

/// Renders the inspection report as pretty-printed JSON (complete tensor
/// list, unlike the bounded terminal rendering).
fn render_json(info: &ModelInfo) -> Result<String, RunError> {
    let output = serde_json::json!({
        "path": info.path,
        "format": info.format,
        "file_size": info.file_size,
        "tensor_count": info.tensors.len(),
        "metadata": info.metadata,
        "tensors": info.tensors.iter().map(|tensor| serde_json::json!({
            "name": tensor.name,
            "shape": tensor.shape,
            "dtype": tensor.dtype,
            "bytes": tensor.bytes,
        })).collect::<Vec<_>>(),
    });
    serde_json::to_string_pretty(&output)
        .map_err(|error| RunError::Runtime(format!("Failed to generate JSON output: {error}")))
}

/// Formats a byte count in binary units (B/KB/MB/GB/TB, 1024-based).
fn format_size(size: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = size as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{size} {}", UNITS[unit])
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// Maximum number of tensors shown in the default (non `--all`) terminal
/// report.
const DEFAULT_TENSOR_LIMIT: usize = 20;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn inspect_text_export_limits_tensors_by_default() {
        let info = ModelInfo {
            path: PathBuf::from("model.safetensors"),
            file_size: 1,
            format: "Safetensors".to_string(),
            tensors: (0..21)
                .map(|index| inspect::TensorInfo {
                    name: format!("tensor_{index}"),
                    shape: vec![1],
                    dtype: "F32".to_string(),
                    bytes: Some(4),
                })
                .collect(),
            metadata: Vec::new(),
        };
        let report = render_model(&info, false);
        assert!(report.contains("tensor_19"));
        assert!(!report.contains("tensor_20"));
        assert!(report.contains("Omitted tensors: 1"));
        assert!(render_model(&info, true).contains("tensor_20"));
    }

    #[test]
    fn inspect_json_export_preserves_structured_schema() {
        let info = ModelInfo {
            path: PathBuf::from("model.safetensors"),
            file_size: 1,
            format: "Safetensors".to_string(),
            tensors: Vec::new(),
            metadata: Vec::new(),
        };
        let report: serde_json::Value = serde_json::from_str(&render_json(&info).unwrap()).unwrap();
        assert_eq!(report["tensor_count"], 0);
        assert_eq!(report["format"], "Safetensors");
    }

    #[test]
    fn inspect_report_export_overwrites_existing_file() {
        let path = std::env::temp_dir().join(format!(
            "cheetah-report-{}-{}.txt",
            std::process::id(),
            TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, "old report").unwrap();

        write_report(&path, "new report").unwrap();

        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new report\n");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn no_arguments_launches_chat_from_the_current_directory() {
        let error = run(Vec::new()).unwrap_err();
        assert!(error.to_string().contains("config.json"));
    }
}
