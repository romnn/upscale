//! First-run download of a model's weights from Hugging Face into a local cache.
//!
//! The library ([`candle_upscale::ModelId::manifest`]) only NAMES the upstream
//! URLs, digests and cache-relative destinations; the blocking HTTP GET, the
//! digest check, the temp-then-rename, and the per-file progress bar live here
//! so the library stays network- and UI-free.

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use candle_upscale::WeightFile;
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use ureq::Agent;

/// Read/write buffer for the streaming copy. Large enough that the per-chunk
/// syscall and progress-bar update overhead is negligible against multi-GB
/// downloads.
const CHUNK: usize = 256 * 1024;

/// The OS-standard cache base — `~/.cache` on Linux, `~/Library/Caches` on
/// macOS, `%LOCALAPPDATA%` on Windows. Falls back to `~/.cache`, then a relative
/// `.cache`, when both the OS cache and home dirs are unknown, so a headless host
/// never panics resolving it.
fn os_cache() -> PathBuf {
    dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|home| home.join(".cache")))
        .unwrap_or_else(|| PathBuf::from(".cache"))
}

/// This app's cache root (`<os-cache>/upscale`): the whole tree `cache clean`
/// (with no model) removes and `cache dir` prints.
pub fn cache_dir() -> PathBuf {
    os_cache().join("upscale")
}

/// Directory holding every model's downloaded weights (`<cache_dir>/models`).
fn models_root() -> PathBuf {
    cache_dir().join("models")
}

/// The cache sub-directory for a single model's weights (`<models_root>/<name>`),
/// which holds one directory per manifest and is the target of
/// `cache clean --model`.
pub fn model_cache_dir(model_name: &str) -> PathBuf {
    models_root().join(model_name)
}

/// Recursively sum the byte size of every regular file under `path`, or `0` if it
/// does not exist or cannot be read. Used to report how much `cache clean` frees
/// before it deletes. Entry metadata is not symlink-followed, but the cache only
/// ever holds files this tool wrote, so there are no symlinks to chase.
pub fn dir_size(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.metadata() {
            Ok(meta) if meta.is_dir() => dir_size(&entry.path()),
            Ok(meta) => meta.len(),
            Err(_) => 0,
        })
        .sum()
}

/// Ensure every file in `files` exists under the model's cache dir, downloading
/// any that are missing, and return the directory to use as `weights_root`.
///
/// Files land under `<model_cache_dir>/<key>/<file.dest>`, where the key is
/// derived from the manifest's digests and destinations.
/// A file there was verified against its digest before it was renamed into
/// place, so an existing file is reused without hashing it again.
/// A manifest with new digests gets a new key, so files cached for another
/// manifest are never reused.
/// They stay on disk until `cache clean` removes them.
/// With `quiet`, no progress bar or notes are drawn.
///
/// # Errors
/// Fails if the cache dir cannot be created, the HTTP GET fails or
/// returns an error status, a downloaded file does not hash to its manifest
/// digest, or the streamed bytes cannot be written.
pub fn ensure_weights(model_name: &str, files: &[WeightFile], quiet: bool) -> Result<PathBuf> {
    let root = model_cache_dir(model_name).join(manifest_key(files));
    let missing: Vec<&WeightFile> = files
        .iter()
        .filter(|file| !root.join(file.dest).is_file())
        .collect();
    if !missing.is_empty() && !quiet {
        eprintln!("downloading {model_name} weights to {}…", root.display());
    }
    let agent = Agent::new_with_defaults();
    for file in missing {
        let dest = root.join(file.dest);
        download_file(&agent, file.url, file.sha256, &dest, quiet)
            .with_context(|| format!("download {}", file.url))?;
    }
    Ok(root)
}

/// A short hex key naming one manifest's files: the start of a SHA-256 over
/// every file's destination and digest.
fn manifest_key(files: &[WeightFile]) -> String {
    let mut hasher = Sha256::new();
    for file in files {
        hasher.update(file.dest.as_bytes());
        hasher.update(b"\0");
        hasher.update(file.sha256.as_bytes());
        hasher.update(b"\n");
    }
    let mut key = format!("{:x}", hasher.finalize());
    key.truncate(16);
    key
}

/// Stream `url` to `dest` and keep it only if its content hashes to `sha256`.
///
/// The body goes to a uniquely named temp file beside `dest`, so concurrent
/// downloads never share scratch space, and is renamed onto `dest` only after
/// its digest matches.
/// The rename is atomic on the same filesystem and never replaces an existing
/// file, so `dest` only ever exists as the verified file; a cut-off, corrupted
/// or otherwise wrong body is deleted.
/// HF `resolve` links redirect to a CDN blob; ureq follows those automatically.
fn download_file(agent: &Agent, url: &str, sha256: &str, dest: &Path, quiet: bool) -> Result<()> {
    let dir = dest
        .parent()
        .with_context(|| format!("{} has no parent directory", dest.display()))?;
    fs::create_dir_all(dir).with_context(|| format!("create cache dir {}", dir.display()))?;

    let resp = match agent.get(url).call() {
        Ok(resp) => resp,
        Err(ureq::Error::StatusCode(code)) => bail!("server returned HTTP {code}"),
        Err(err) => return Err(anyhow!(err)).context("request failed"),
    };
    let total = resp.body().content_length();

    let name = dest.file_name().map_or_else(
        || dest.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let bar = if quiet {
        None
    } else {
        Some(download_bar(&name, total)?)
    };

    let mut tmp =
        NamedTempFile::new_in(dir).with_context(|| format!("create temp in {}", dir.display()))?;
    let mut hasher = Sha256::new();
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let read = reader.read(&mut buf).context("read response body")?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        tmp.write_all(&buf[..read])
            .with_context(|| format!("write {}", tmp.path().display()))?;
        if let Some(bar) = &bar {
            bar.inc(read as u64);
        }
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != sha256 {
        bail!("downloaded content has SHA-256 {actual}, expected {sha256}");
    }
    // A power loss after the rename must not leave a short file that the
    // cache-hit check would accept.
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("sync {}", tmp.path().display()))?;
    match tmp.persist_noclobber(dest) {
        Ok(_) => {}
        // Another run published the same verified file first, and may already
        // have it open, so keep its copy and drop this one.
        Err(err) if err.error.kind() == ErrorKind::AlreadyExists && dest.is_file() => {}
        Err(err) => {
            return Err(err.error).with_context(|| format!("rename into {}", dest.display()));
        }
    }
    if let Some(bar) = bar {
        bar.finish();
    }
    Ok(())
}

/// Per-file download bar: a byte gauge with rate and ETA when the server sent a
/// `Content-Length`, else a byte-counting spinner. Drawn to stderr (like the
/// upscale bar) with the same cyan/blue style, the filename in the message.
fn download_bar(name: &str, total: Option<u64>) -> Result<ProgressBar> {
    let (bar, template) = match total {
        Some(total) => (
            ProgressBar::new(total),
            "  {msg}  {bar:32.cyan/blue} {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>11} eta {eta}",
        ),
        None => (
            ProgressBar::new_spinner(),
            "  {msg}  {bytes:>10} {bytes_per_sec:>11} [{elapsed_precise}]",
        ),
    };
    bar.set_style(
        ProgressStyle::with_template(template)
            .context("build download progress-bar template")?
            .progress_chars("=>-"),
    );
    bar.set_message(name.to_owned());
    // Keep the rate/elapsed refreshing during the slow TLS handshake and the
    // first chunk of a large file, which otherwise looks stalled.
    bar.enable_steady_tick(Duration::from_millis(120));
    Ok(bar)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::thread;

    use ureq::Agent;

    use super::download_file;

    /// SHA-256 of `hello`, the payload every server below means to send.
    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    /// Serve `response` verbatim to one request on a local port, then close the
    /// connection, and return the URL to fetch.
    fn serve_once(response: &'static [u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
                line.clear();
            }
            reader.get_mut().write_all(response).unwrap();
        });
        format!("http://{addr}/weights.safetensors")
    }

    /// Download `url` straight from the loopback server, ignoring any proxy
    /// the test environment sets.
    fn fetch(url: &str, test: &str) -> (anyhow::Result<()>, PathBuf) {
        let agent: Agent = Agent::config_builder().proxy(None).build().into();
        let dir =
            std::env::temp_dir().join(format!("upscale-download-{test}-{}", std::process::id()));
        let dest = dir.join("weights.safetensors");
        let result = download_file(&agent, url, HELLO_SHA256, &dest, true);
        (result, dest)
    }

    fn assert_rejected_by_digest(result: anyhow::Result<()>, dest: &Path) {
        let err = format!("{:#}", result.unwrap_err());
        assert!(
            err.contains(&format!("expected {HELLO_SHA256}")),
            "unexpected error: {err}"
        );
        assert!(!dest.exists());
        let leftovers = std::fs::read_dir(dest.parent().unwrap()).unwrap().count();
        assert_eq!(leftovers, 0, "a rejected download left a temp file behind");
    }

    #[test]
    fn keeps_a_close_delimited_body() {
        let url = serve_once(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhello");
        let (result, dest) = fetch(&url, "close-delimited");
        result.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    #[test]
    fn keeps_a_chunked_body() {
        let url = serve_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n3\r\nhel\r\n2\r\nlo\r\n0\r\n\r\n",
        );
        let (result, dest) = fetch(&url, "chunked");
        result.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    /// ureq decodes a gzip-encoded body, so the decoded content is what gets
    /// hashed and kept.
    #[test]
    fn keeps_a_gzip_encoded_body_as_decoded() {
        let url = serve_once(
            b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 25\r\nConnection: close\r\n\r\n\
              \x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\xcb\x48\xcd\xc9\xc9\x07\x00\x86\xa6\x10\x36\x05\x00\x00\x00",
        );
        let (result, dest) = fetch(&url, "gzip");
        result.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    /// A connection that drops mid-body reads as a clean end of a
    /// close-delimited body; only the digest tells it apart.
    #[test]
    fn rejects_a_body_cut_off_at_eof() {
        let url = serve_once(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhel");
        let (result, dest) = fetch(&url, "truncated");
        assert_rejected_by_digest(result, &dest);
    }

    /// A file another run already published at the destination is kept, and
    /// this run's verified copy is dropped.
    #[test]
    fn keeps_a_file_another_run_published_first() {
        let url =
            serve_once(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello");
        let dir =
            std::env::temp_dir().join(format!("upscale-download-published-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Different bytes than the served body, so an overwrite would show.
        std::fs::write(dir.join("weights.safetensors"), b"first").unwrap();
        let (result, dest) = fetch(&url, "published");
        result.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"first");
        let entries = std::fs::read_dir(dest.parent().unwrap()).unwrap().count();
        assert_eq!(entries, 1, "the losing run left its temp file behind");
    }

    #[test]
    fn rejects_a_corrupted_body_of_the_right_size() {
        let url =
            serve_once(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhellx");
        let (result, dest) = fetch(&url, "corrupted");
        assert_rejected_by_digest(result, &dest);
    }
}
