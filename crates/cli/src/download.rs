//! First-run download of a model's weights from Hugging Face into a local cache.
//!
//! The library ([`candle_upscale::ModelId::manifest`]) only NAMES the upstream
//! URLs and cache-relative destinations; the blocking HTTP GET, the
//! `.part`-temp-then-rename, and the per-file progress bar live here so the
//! library stays network- and UI-free.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use candle_upscale::WeightFile;
use indicatif::{ProgressBar, ProgressStyle};
use ureq::http::StatusCode;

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
/// the download destination root and the target of `cache clean --model`.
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
/// any that are missing, and return that cache dir for use as `weights_root`.
///
/// Each file lands at `<cache_root>/<model_name>/<file.dest>`. An existing,
/// non-empty file is reused (so a second run does not re-download); a missing
/// one is streamed to a sibling `.part` temp and atomically renamed on success,
/// so an interrupted download never leaves a truncated file that a later run
/// would mistake for complete. With `quiet`, no progress bar or notes are drawn.
///
/// # Errors
/// Fails if the cache dir cannot be created, the HTTP GET fails or returns a
/// non-200 status, the response declares no `Content-Length` or ends short of
/// it, or the streamed bytes cannot be written.
pub fn ensure_weights(model_name: &str, files: &[WeightFile], quiet: bool) -> Result<PathBuf> {
    let root = model_cache_dir(model_name);
    let missing: Vec<&WeightFile> = files
        .iter()
        .filter(|file| !is_present(&root.join(file.dest)))
        .collect();
    if !missing.is_empty() && !quiet {
        eprintln!(
            "downloading {model_name} weights to {} (first run)…",
            root.display()
        );
    }
    for file in missing {
        let dest = root.join(file.dest);
        download_file(file.url, &dest, quiet).with_context(|| format!("download {}", file.url))?;
    }
    Ok(root)
}

/// Whether `path` is an existing, non-empty regular file — the cache-hit test.
/// A zero-byte file (e.g. a leftover from a failed create) counts as absent so
/// it is re-fetched rather than loaded as a truncated weight.
fn is_present(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

/// Stream `url` to `dest`, via a sibling `<dest>.part` temp renamed on success.
///
/// The rename is atomic on the same filesystem, so `dest` only ever exists once
/// fully written. HF `resolve` links redirect to a CDN blob; ureq follows those
/// automatically. A non-200 final status is reported rather than silently
/// writing an error page to disk.
///
/// Only a body that matches its declared `Content-Length` is published.
/// Without one, the body ends wherever the connection does, so a dropped
/// connection would read as a complete, truncated weight that every later run
/// reuses.
fn download_file(url: &str, dest: &Path, quiet: bool) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create cache dir {}", parent.display()))?;
    }

    let resp = match ureq::get(url).call() {
        Ok(resp) => resp,
        Err(ureq::Error::StatusCode(code)) => bail!("server returned HTTP {code}"),
        Err(err) => return Err(anyhow!(err)).context("request failed"),
    };
    if resp.status() != StatusCode::OK {
        bail!("server returned HTTP {} (expected 200)", resp.status());
    }
    let Some(total) = resp.body().content_length() else {
        bail!("server sent no Content-Length, so a cut-off download could not be detected");
    };

    let name = dest.file_name().map_or_else(
        || dest.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let bar = if quiet {
        None
    } else {
        Some(download_bar(&name, total)?)
    };

    let tmp = part_path(dest);
    let mut reader = resp.into_body().into_reader();
    // The file closes at the end of this block, before the rename publishes it.
    {
        let mut file =
            fs::File::create(&tmp).with_context(|| format!("create temp {}", tmp.display()))?;
        let mut buf = vec![0u8; CHUNK];
        let mut received: u64 = 0;
        loop {
            let read = reader.read(&mut buf).context("read response body")?;
            if read == 0 {
                break;
            }
            file.write_all(&buf[..read])
                .with_context(|| format!("write {}", tmp.display()))?;
            received += read as u64;
            if let Some(bar) = &bar {
                bar.inc(read as u64);
            }
        }
        if received != total {
            bail!("response ended after {received} of {total} bytes");
        }
        file.flush()
            .with_context(|| format!("flush {}", tmp.display()))?;
    }
    fs::rename(&tmp, dest)
        .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
    if let Some(bar) = bar {
        bar.finish();
    }
    Ok(())
}

/// The `<dest>.part` scratch path, formed by appending to the full destination
/// (not replacing its extension) so it stays unique per file and beside `dest`
/// on the same filesystem — a prerequisite for the atomic rename.
fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

/// Per-file download bar: a byte gauge with rate and ETA. Drawn to stderr (like
/// the upscale bar) with the same cyan/blue style, the filename in the message.
fn download_bar(name: &str, total: u64) -> Result<ProgressBar> {
    let bar = ProgressBar::new(total);
    bar.set_style(
        ProgressStyle::with_template(
            "  {msg}  {bar:32.cyan/blue} {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>11} eta {eta}",
        )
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
    use std::path::PathBuf;
    use std::thread;

    use super::{download_file, part_path};

    /// Serve `response` verbatim to one request on a local port, then close the
    /// connection, and return the URL to fetch.
    fn serve_once(response: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
                line.clear();
            }
            reader.get_mut().write_all(response.as_bytes()).unwrap();
        });
        format!("http://{addr}/weights.safetensors")
    }

    fn scratch_dest(test: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("upscale-download-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("weights.safetensors")
    }

    #[test]
    fn publishes_a_body_that_matches_its_content_length() {
        let url =
            serve_once("HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello");
        let dest = scratch_dest("complete");
        download_file(&url, &dest, true).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert!(!part_path(&dest).exists());
    }

    /// A connection that drops mid-body must not leave a cached weight behind.
    #[test]
    fn rejects_a_body_cut_short_of_its_content_length() {
        let url =
            serve_once("HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nhello");
        let dest = scratch_dest("truncated");
        assert!(download_file(&url, &dest, true).is_err());
        assert!(!dest.exists());
    }

    /// A close-delimited body cannot be told apart from a cut-off one.
    #[test]
    fn rejects_a_body_without_content_length() {
        let url = serve_once("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhello");
        let dest = scratch_dest("unframed");
        assert!(download_file(&url, &dest, true).is_err());
        assert!(!dest.exists());
    }
}
