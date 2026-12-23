#!/usr/bin/env python3
"""Download a public Hugging Face snapshot using only Python's standard library.

This is a fallback for machines without the hf CLI or huggingface_hub. It supports
resumable .part downloads and writes blobs plus snapshot links in HF cache format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward Hugging Face credentials to a storage CDN."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_request is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc
            new_host = urllib.parse.urlsplit(new_request.full_url).netloc
            if old_host != new_host:
                for mapping in (new_request.headers, new_request.unredirected_hdrs):
                    for key in list(mapping):
                        if key.lower() == "authorization":
                            del mapping[key]
        return new_request


OPENER = urllib.request.build_opener(SafeRedirect())


def _fmt_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0:
            if unit == "B":
                return f"{int(n)} B"
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class DownloadProgress:
    """Render download progress to stderr.

    Uses an in-place bar on a TTY and periodic lines otherwise. Progress is
    suppressed entirely when ``quiet`` is true.
    """

    def __init__(self, total_files: int, total_bytes: int, quiet: bool = False):
        self.total_files = total_files
        self.total_bytes = total_bytes
        self.files_done = 0
        self.bytes_done = 0
        self.current_file = ""
        self.current_bytes = 0
        self.quiet = quiet
        self.tty = sys.stderr.isatty() and not quiet
        self._last = 0.0
        self._start = time.time()

    def update(self, current_bytes: int) -> None:
        self.current_bytes = current_bytes
        self._render()

    def file_complete(self, file_bytes: int) -> None:
        self.files_done += 1
        self.bytes_done += file_bytes
        self.current_bytes = 0
        self._render(force=True)
        if self.tty:
            sys.stderr.write("\n")
        sys.stderr.flush()

    def _render(self, force: bool = False) -> None:
        if self.quiet:
            return
        now = time.time()
        if self.tty:
            if not force and now - self._last < 0.4:
                return
            self._last = now
        else:
            if not force and now - self._last < 5.0:
                return
            self._last = now
        done = self.bytes_done + self.current_bytes
        if self.total_bytes > 0:
            pct = min(100.0, done / self.total_bytes * 100.0)
        else:
            pct = 0.0
        elapsed = now - self._start
        speed = done / elapsed if elapsed > 0 else 0.0
        remaining = max(0.0, self.total_bytes - done)
        eta = remaining / speed if speed > 0 else 0.0
        file_label = f"[{self.files_done + 1}/{self.total_files}] {self.current_file}"
        if self.tty:
            bar_len = 28
            filled = int(bar_len * pct / 100.0) if self.total_bytes > 0 else 0
            bar = "#" * filled + "-" * (bar_len - filled)
            line = (
                f"\r[{bar}] {pct:5.1f}% | {_fmt_bytes(done)}/{_fmt_bytes(self.total_bytes)} | "
                f"{_fmt_bytes(speed)}/s | ETA {_fmt_time(eta)} | {file_label}"
            )
            sys.stderr.write(line)
        else:
            line = (
                f"Progress: {pct:.1f}% ({_fmt_bytes(done)}/{_fmt_bytes(self.total_bytes)}) "
                f"{_fmt_bytes(speed)}/s ETA {_fmt_time(eta)} | {file_label}"
            )
            sys.stderr.write(line + "\n")
        sys.stderr.flush()


def token_value(cache: Path) -> str | None:
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value
    candidates = []
    if os.environ.get("HF_TOKEN_PATH"):
        candidates.append(Path(os.environ["HF_TOKEN_PATH"]))
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "token")
    candidates.extend((cache / "token", Path.home() / ".cache/huggingface/token"))
    for path in candidates:
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path.read_text(encoding="utf-8").strip() or None
        except OSError:
            pass
    return None


def open_url(url: str, token: str | None, headers: dict | None = None, timeout: int = 120):
    request = urllib.request.Request(url, headers=headers or {})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    return OPENER.open(request, timeout=timeout)


def list_files(repo_id: str, revision: str, token: str | None, endpoint: str) -> list[dict]:
    repo = urllib.parse.quote(repo_id, safe="/")
    rev = urllib.parse.quote(revision, safe="")
    url = f"{endpoint.rstrip('/')}/api/models/{repo}/tree/{rev}?recursive=true&expand=false"
    with open_url(url, token, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, list):
        raise RuntimeError("Hugging Face returned an unexpected file list")
    files = [
        item
        for item in data
        if isinstance(item, dict) and item.get("type") == "file" and isinstance(item.get("path"), str)
    ]
    if not files:
        raise RuntimeError("Hugging Face returned no files for this revision")
    return files


def expected_size(item: dict) -> int | None:
    size = item.get("size")
    if isinstance(size, int) and size >= 0:
        return size
    if isinstance(size, str) and size.isdigit():
        return int(size)
    return None


def valid_file(path: Path, expected: int | None) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if expected is None:
            return size > 0
        return size == expected
    except OSError:
        return False


def blob_name(item: dict, relative: str) -> str:
    lfs = item.get("lfs") or {}
    oid = lfs.get("oid") if isinstance(lfs, dict) else None
    if isinstance(oid, str) and oid:
        return oid
    return hashlib.sha256(relative.encode("utf-8")).hexdigest()


def link_snapshot(blob: Path, snapshot: Path) -> None:
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.is_symlink() or snapshot.exists():
        if snapshot.is_dir() and not snapshot.is_symlink():
            raise RuntimeError(f"Snapshot path is a directory: {snapshot}")
        snapshot.unlink()
    try:
        snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
    except OSError:
        try:
            os.link(blob, snapshot)
        except OSError:
            shutil.copyfile(blob, snapshot)


def download_blob(url: str, blob: Path, expected: int | None, token: str | None, force: bool, on_bytes=None) -> None:
    if not force and valid_file(blob, expected):
        return
    blob.parent.mkdir(parents=True, exist_ok=True)
    partial = blob.with_name(blob.name + ".part")
    existing = partial.stat().st_size if partial.exists() else 0
    if expected is not None and existing == expected and partial.exists():
        os.replace(partial, blob)
        return
    if expected is not None and existing > expected:
        partial.unlink()
        existing = 0

    headers = {"Range": f"bytes={existing}-"} if existing else {}
    request = urllib.request.Request(url, headers=headers)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with OPENER.open(request, timeout=120) as response:
            append = existing > 0 and getattr(response, "status", 200) == 206
            current = existing
            with partial.open("ab" if append else "wb") as output:
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    current += len(chunk)
                    if on_bytes is not None:
                        on_bytes(current)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected is not None and existing == expected:
            os.replace(partial, blob)
            return
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} while downloading {url}: {detail}") from exc

    actual = partial.stat().st_size
    if expected is not None and actual != expected:
        raise RuntimeError(
            f"Incomplete download for {url}: {actual}/{expected} bytes; rerun to resume"
        )
    os.replace(partial, blob)


def download_file(item: dict, repo_id: str, revision: str, repository: Path, snapshot: Path, token: str | None, force: bool, endpoint: str, on_bytes=None) -> None:
    relative = item["path"]
    expected = expected_size(item)
    snapshot_file = snapshot / relative
    if not force and valid_file(snapshot_file, expected):
        return
    blob = repository / "blobs" / blob_name(item, relative)
    if not force and valid_file(blob, expected):
        link_snapshot(blob, snapshot_file)
        return
    url = (
        f"{endpoint.rstrip('/')}/{urllib.parse.quote(repo_id, safe='/')}"
        f"/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(relative, safe='/')}"
    )
    download_blob(url, blob, expected, token, force, on_bytes=on_bytes)
    link_snapshot(blob, snapshot_file)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        print("HF download error: HF_HUB_OFFLINE=1 prevents downloading", file=sys.stderr)
        return 1
    try:
        cache = Path(args.cache_dir).resolve()
        repository = cache / "hub" / f"models--{args.repo_id.replace('/', '--')}"
        revision = args.revision
        if not revision:
            ref = repository / "refs/main"
            revision = ref.read_text(encoding="utf-8").strip() if ref.is_file() else "main"
        snapshot = repository / "snapshots" / revision
        token = token_value(cache)
        files = list_files(args.repo_id, revision, token, args.endpoint)
        total_bytes = sum(expected_size(item) or 0 for item in files)
        progress = DownloadProgress(len(files), total_bytes, quiet=args.quiet)
        for item in files:
            progress.current_file = item["path"]
            download_file(item, args.repo_id, revision, repository, snapshot, token, args.force, args.endpoint, on_bytes=progress.update)
            progress.file_complete(expected_size(item) or 0)
        refs = repository / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(revision + "\n", encoding="utf-8")
        print(f"Downloaded {len(files)} files to {snapshot}")
    except KeyboardInterrupt:
        print("Download interrupted; rerun to resume from .part files", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"HF download error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
