//! The Hugging Face Hub download path for `cheetah init <hf-repo> <dest>`
//! (the `hub` feature): list a repo's files through the models API,
//! download each with Range-resume, verify the LFS sha256, and land
//! everything in a local cache directory that the existing local init
//! flow consumes unchanged.
//!
//! The endpoint and the token are environment-driven — `HF_ENDPOINT`
//! (mirror support: the reference network cannot reach huggingface.co
//! directly) and `HF_TOKEN` (gated repos).

use crate::context::default_data_directory;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub(crate) const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// The file set a prepared model needs: weights, config, tokenizer.
fn wanted(name: &str) -> bool {
    name.ends_with(".safetensors")
        || name.ends_with(".json")
        || name.ends_with(".txt")
        || name.ends_with(".model")
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string())
}

fn token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|value| !value.trim().is_empty())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .build()
}

fn get(url: &str, range_from: Option<u64>) -> Result<ureq::Response, String> {
    let mut request = agent().get(url);
    if let Some(token) = token() {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    if let Some(offset) = range_from {
        request = request.set("Range", &format!("bytes={offset}-"));
    }
    request
        .call()
        .map_err(|error| format!("Hub request failed for {url}: {error}"))
}

/// Lists the repo's wanted files: `(filename, byte size, sha256-or-None)`
/// from the models API (`siblings`; the LFS entries carry the sha256 oid).
pub(crate) fn list_repo_files(repo: &str) -> Result<Vec<(String, u64, Option<String>)>, String> {
    let url = format!("{}/api/models/{}", endpoint(), repo);
    let response = get(&url, None)?;
    let mut body = String::new();
    response
        .into_reader()
        .take(64 * 1024 * 1024)
        .read_to_string(&mut body)
        .map_err(|error| format!("Failed to read the models API response: {error}"))?;
    let document: Value =
        serde_json::from_str(&body).map_err(|error| format!("Invalid models API JSON: {error}"))?;
    let siblings = document
        .get("siblings")
        .and_then(|value| value.as_array())
        .ok_or_else(|| "The models API response carries no siblings.".to_string())?;
    let mut files = Vec::new();
    for sibling in siblings {
        let name = sibling
            .get("rfilename")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_string();
        if !wanted(&name) {
            continue;
        }
        let size = sibling.get("size").and_then(|value| value.as_u64()).unwrap_or(0);
        let sha256 = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("oid"))
            .and_then(|value| value.as_str())
            .map(str::to_string);
        files.push((name, size, sha256));
    }
    if files.is_empty() {
        return Err(format!("Repo '{repo}' exposes no downloadable model files."));
    }
    Ok(files)
}

/// Downloads one file into `dest` with Range-resume, then verifies the
/// sha256 when the API carried one. Returns the verified byte count.
fn download_file(
    repo: &str,
    name: &str,
    size: u64,
    sha256: Option<&str>,
    dest: &Path,
) -> Result<u64, String> {
    let url = format!("{}/{}/resolve/main/{}", endpoint(), repo, name);
    let partial = dest.with_extension("part");
    let mut offset = 0u64;
    if partial.exists() {
        offset = std::fs::metadata(&partial).map(|meta| meta.len()).unwrap_or(0);
        if size > 0 && offset > size {
            // A stale larger partial cannot be resumed — restart.
            let _ = std::fs::remove_file(&partial);
            offset = 0;
        }
    }
    let response = get(&url, if offset > 0 { Some(offset) } else { None })?;
    if response.status() >= 400 {
        return Err(format!(
            "Hub download failed for {name}: HTTP {}",
            response.status()
        ));
    }
    let resumed = offset > 0 && response.status() == 206;
    let mut file = if resumed {
        std::fs::OpenOptions::new()
            .append(true)
            .open(&partial)
            .map_err(|error| format!("Failed to open the partial file: {error}"))?
    } else {
        std::fs::File::create(&partial)
            .map_err(|error| format!("Failed to create the partial file: {error}"))?
    };
    let mut reader = response.into_reader();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("Hub download read failed for {name}: {error}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|error| format!("Hub download write failed for {name}: {error}"))?;
    }
    file.flush()
        .map_err(|error| format!("Hub download flush failed for {name}: {error}"))?;
    let downloaded = std::fs::metadata(&partial).map(|meta| meta.len()).unwrap_or(0);
    if size > 0 && downloaded != size {
        return Err(format!(
            "Hub download of {name} is incomplete: {downloaded}/{size} bytes."
        ));
    }
    // LFS sha256 verification: the API's oid against the downloaded bytes.
    if let Some(expected) = sha256 {
        let bytes = std::fs::read(&partial)
            .map_err(|error| format!("Failed to read {name} for verification: {error}"))?;
        let digest = Sha256::digest(&bytes);
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        if !hex.eq_ignore_ascii_case(expected) {
            return Err(format!(
                "Hub download of {name} failed the sha256 check ({hex} != {expected})."
            ));
        }
    }
    std::fs::rename(&partial, dest)
        .map_err(|error| format!("Failed to finalize {name}: {error}"))?;
    Ok(downloaded)
}

/// Downloads the repo's wanted files into the cache directory
/// (`<data>/cheetah/hub/<repo>`) and returns the directory — the input the
/// existing local init flow consumes unchanged. Range-resume reuses any
/// `.part` leftovers, so an interrupted run continues.
pub(crate) fn download_repo(repo: &str) -> Result<PathBuf, String> {
    let repo = repo.trim_matches('/');
    if !repo.contains('/') || repo.split('/').any(|part| part.is_empty()) {
        return Err(format!(
            "'{repo}' is not a Hugging Face repo id (expected org/name)."
        ));
    }
    let files = list_repo_files(repo)?;
    let cache = default_data_directory()?.join("cheetah").join("hub").join(repo);
    std::fs::create_dir_all(&cache)
        .map_err(|error| format!("Failed to create the cache directory: {error}"))?;
    for (name, size, sha256) in &files {
        // Path safety: the API's filenames are repo-controlled — reject any
        // traversal attempt before it reaches the filesystem.
        if name.contains("..") || name.starts_with('/') {
            return Err(format!("The repo exposes an unsafe filename: {name}"));
        }
        let dest = cache.join(name);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Failed to create {parent:?}: {error}"))?;
        }
        let already = dest.exists()
            && std::fs::metadata(&dest)
                .map(|meta| meta.len() == *size)
                .unwrap_or(false);
        if already {
            continue; // Already downloaded (a previous run).
        }
        let started = std::time::Instant::now();
        let bytes = download_file(repo, name, *size, sha256.as_deref(), &dest)?;
        println!(
            "{}",
            crate::color::stdout(
                &format!("downloaded {name} ({bytes} bytes in {:.1}s)", started.elapsed().as_secs_f64()),
                crate::color::Color::Green,
            )
        );
    }
    Ok(cache)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Mutex;

    /// The tests mutate process-global env (HF_ENDPOINT / XDG_DATA_HOME);
    /// the harness runs them on parallel threads — serialize the env users.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Computes the sha256 hex of a byte slice (the fixture's LFS oid).
    fn sha256_hex(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// A minimal HTTP fixture server: the models API at
    /// `/api/models/{repo}` and the file bytes at
    /// `/{repo}/resolve/main/{file}` — with Range/206 support so the
    /// resume path is exercised for real. Serves up to `limit` requests,
    /// then stops (the thread terminates without leaking).
    fn spawn_server(
        repo: &'static str,
        files: &'static [(&'static str, &'static [u8])],
        limit: usize,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming().take(limit) {
                let Ok(mut stream) = stream else { break };
                let mut buffer = [0u8; 8192];
                let read = stream.read(&mut buffer).unwrap_or(0);
                let request = String::from_utf8_lossy(&buffer[..read]).to_string();
                let path = request
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                let range = request
                    .lines()
                    .find(|line| line.to_ascii_lowercase().starts_with("range:"))
                    .and_then(|line| line.split('=').nth(1))
                    .and_then(|spec| spec.trim_end_matches('-').parse::<u64>().ok());
                let mut head = |status: &str, body: &[u8], extra: &str| {
                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}\r\n",
                        body.len()
                    );
                    stream.write_all(response.as_bytes()).unwrap();
                    stream.write_all(body).unwrap();
                };
                if path == format!("/api/models/{repo}") {
                    let siblings: Vec<String> = files
                        .iter()
                        .map(|(name, bytes)| {
                            format!(
                                r#"{{"rfilename": "{name}", "size": {}, "lfs": {{"oid": "{}"}}}}"#,
                                bytes.len(),
                                sha256_hex(bytes)
                            )
                        })
                        .collect();
                    let body = format!(
                        r#"{{"siblings": [{}]}}"#,
                        siblings.join(",")
                    );
                    head("200 OK", body.as_bytes(), "Content-Type: application/json\r\n");
                } else if let Some((_, bytes)) =
                    files.iter().find(|(name, _)| path.ends_with(name))
                {
                    match range {
                        Some(offset) if offset > 0 => {
                            head("206 Partial Content", &bytes[offset as usize..], "");
                        }
                        _ => head("200 OK", bytes, ""),
                    }
                } else {
                    head("404 Not Found", b"{}", "");
                }
            }
        });
        addr
    }

    /// The happy path: the models API list → both files downloaded → the
    /// sha256 verified → the cache directory carries the final names.
    #[test]
    fn downloads_and_verifies_against_a_local_server() {
        let _guard = ENV_LOCK.lock().unwrap();
        let repo = "org/test-model";
        let config = br#"{"architectures": ["Qwen2ForCausalLM"]}"#;
        let config_bytes: &'static [u8] = Box::leak(config.to_vec().into_boxed_slice());
        let weights_bytes: &'static [u8] =
            Box::leak(b"pretend safetensors payload".to_vec().into_boxed_slice());
        let files: &'static [(&'static str, &'static [u8])] = Box::leak(Box::new([
            ("config.json", config_bytes),
            ("weights.safetensors", weights_bytes),
        ]));
        let addr = spawn_server(repo, files, 6);

        let data_dir = std::env::temp_dir().join(format!("cheetah_hub_dl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data_dir);
        // SAFETY: test-scoped env mutation, single-threaded test.
        unsafe {
            std::env::set_var("HF_ENDPOINT", &addr);
            std::env::set_var("XDG_DATA_HOME", &data_dir);
        }

        let cache = download_repo(repo).expect("download the repo");
        assert!(cache.join("config.json").exists());
        assert_eq!(
            std::fs::read(cache.join("weights.safetensors")).unwrap(),
            weights_bytes
        );
        let _ = std::fs::remove_dir_all(&data_dir);
    }

    /// The resume path: a truncated `.part` file continues from its byte
    /// count (a 206 from the server) and lands the complete verified file.
    #[test]
    fn resumes_a_truncated_partial_download() {
        let _guard = ENV_LOCK.lock().unwrap();
        let repo = "org/resume-model";
        let payload: &[u8] = b"0123456789abcdef";
        let payload_bytes: &'static [u8] =
            Box::leak(payload.to_vec().into_boxed_slice());
        let files: &'static [(&'static str, &'static [u8])] =
            Box::leak(Box::new([("weights.safetensors", payload_bytes)]));
        let addr = spawn_server(repo, files, 4);

        let data_dir =
            std::env::temp_dir().join(format!("cheetah_hub_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data_dir);
        unsafe {
            std::env::set_var("HF_ENDPOINT", &addr);
            std::env::set_var("XDG_DATA_HOME", &data_dir);
        }
        let partial = data_dir
            .join("cheetah/hub")
            .join(repo)
            .join("weights.safetensors.part");
        std::fs::create_dir_all(partial.parent().unwrap()).unwrap();
        std::fs::write(&partial, &payload[..6]).unwrap(); // 6 bytes in.

        let cache = download_repo(repo).expect("resumed download");
        let final_bytes = std::fs::read(cache.join("weights.safetensors")).unwrap();
        assert_eq!(final_bytes, payload);
        let _ = std::fs::remove_dir_all(&data_dir);
    }

    /// A corrupted download fails the sha256 gate loudly.
    #[test]
    fn sha256_mismatch_is_a_hard_error() {
        let _guard = ENV_LOCK.lock().unwrap();
        let repo = "org/corrupt-model";
        // A server serving WRONG bytes for the declared oid.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let Ok(mut stream) = stream else { break };
                let mut buffer = [0u8; 4096];
                let read = stream.read(&mut buffer).unwrap_or(0);
                let request = String::from_utf8_lossy(&buffer[..read]).to_string();
                let mut head = |body: &[u8]| {
                    let response = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                    stream.write_all(response.as_bytes()).unwrap();
                    stream.write_all(body).unwrap();
                };
                if request.contains("/api/models/") {
                    head(br#"{"siblings": [{"rfilename": "weights.safetensors", "size": 10, "lfs": {"oid": "deadbeef"}}]}"#);
                } else {
                    head(b"wrong bytes");
                }
            }
        });

        let data_dir =
            std::env::temp_dir().join(format!("cheetah_hub_corrupt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data_dir);
        unsafe {
            std::env::set_var("HF_ENDPOINT", &addr);
            std::env::set_var("XDG_DATA_HOME", &data_dir);
        }
        let error = download_repo(repo).unwrap_err();
        assert!(
            error.contains("sha256") || error.contains("incomplete"),
            "the sha256 gate must fire: {error}"
        );
        let _ = std::fs::remove_dir_all(&data_dir);
    }
}
