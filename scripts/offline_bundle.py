#!/usr/bin/env python3
"""Create and safely extract compressed offline model/image bundles."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time


ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_PARTS = {".no_exist", ".locks", "__pycache__", ".DS_Store"}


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


class BundleProgress:
    """Render bundle-creation progress to stderr.

    Uses an in-place bar on a TTY and periodic lines otherwise. Progress is
    suppressed entirely when ``quiet`` is true.
    """

    def __init__(self, total_bytes: int, quiet: bool = False):
        self.total_bytes = total_bytes
        self.done_bytes = 0
        self.current_bytes = 0
        self.current_name = ""
        self.quiet = quiet
        self.tty = sys.stderr.isatty() and not quiet
        self._last = 0.0
        self._start = time.time()

    def update(self, current_bytes: int) -> None:
        self.current_bytes = current_bytes
        self._render()

    def file_complete(self, file_bytes: int) -> None:
        self.done_bytes += file_bytes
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
        done = self.done_bytes + self.current_bytes
        if self.total_bytes > 0:
            pct = min(100.0, done / self.total_bytes * 100.0)
        else:
            pct = 0.0
        elapsed = now - self._start
        speed = done / elapsed if elapsed > 0 else 0.0
        remaining = max(0.0, self.total_bytes - done)
        eta = remaining / speed if speed > 0 else 0.0
        if self.tty:
            bar_len = 28
            filled = int(bar_len * pct / 100.0) if self.total_bytes > 0 else 0
            bar = "#" * filled + "-" * (bar_len - filled)
            line = (
                f"\r[{bar}] {pct:5.1f}% | {_fmt_bytes(done)}/{_fmt_bytes(self.total_bytes)} | "
                f"{_fmt_bytes(speed)}/s | ETA {_fmt_time(eta)} | {self.current_name}"
            )
            sys.stderr.write(line)
        else:
            line = (
                f"Bundling: {pct:.1f}% ({_fmt_bytes(done)}/{_fmt_bytes(self.total_bytes)}) "
                f"{_fmt_bytes(speed)}/s ETA {_fmt_time(eta)} | {self.current_name}"
            )
            sys.stderr.write(line + "\n")
        sys.stderr.flush()


class _CountingFile:
    """File wrapper that reports bytes read to a progress object."""

    def __init__(self, fileobj, progress: BundleProgress):
        self._file = fileobj
        self._progress = progress
        self._read = 0

    def read(self, size: int = -1):
        data = self._file.read(size)
        self._read += len(data)
        self._progress.update(self._read)
        return data


def repo_dir(cache: Path, repo_id: str) -> Path:
    return cache / "hub" / f"models--{repo_id.replace('/', '--')}"


def resolve_revision(repo: Path, revision: str) -> str:
    if revision:
        return revision
    ref = repo / "refs/main"
    if ref.is_file():
        value = ref.read_text(encoding="utf-8").strip()
        if value:
            return value
    return "main"


def validate_snapshot(snapshot: Path, kind: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_checkpoint.py"), str(snapshot), kind],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Invalid {kind} snapshot {snapshot}: {detail}")


def archive_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if any(part in EXCLUDED_PARTS for part in PurePosixPath(info.name).parts):
        return None
    return info


def _compute_total(source: Path) -> int:
    """Sum the data bytes that will be written to the tarball for ``source``.

    Symlinks and directories contribute no data bytes, matching the size that
    tarfile stores for those entry types.
    """
    total = 0
    try:
        if source.is_symlink():
            return 0
        if source.is_file():
            total += source.stat().st_size
        elif source.is_dir():
            for child in source.iterdir():
                if child.name in EXCLUDED_PARTS:
                    continue
                total += _compute_total(child)
    except OSError:
        return total
    return total


def _repo_total(repository: Path) -> int:
    total = 0
    for name in ("blobs", "snapshots", "refs"):
        source = repository / name
        if source.is_dir():
            total += _compute_total(source)
    return total


def _stream_add(bundle: tarfile.TarFile, source: Path, arcname: str, progress: BundleProgress) -> None:
    """Add ``source`` to the tarball with byte-level progress reporting.

    Directories are added as entries and then recursed into, mirroring
    ``tarfile.TarFile.add(..., recursive=True)`` while reporting progress.
    """
    if any(part in EXCLUDED_PARTS for part in PurePosixPath(arcname).parts):
        return
    source = Path(source)
    tarinfo = bundle.gettarinfo(str(source), arcname=arcname)
    if tarinfo is None:
        return
    if tarinfo.isreg():
        with source.open("rb") as fileobj:
            bundle.addfile(tarinfo, fileobj=_CountingFile(fileobj, progress))
        progress.file_complete(tarinfo.size)
    elif tarinfo.isdir():
        bundle.addfile(tarinfo)
        progress.file_complete(0)
        for child in sorted(source.iterdir()):
            if child.name in EXCLUDED_PARTS:
                continue
            _stream_add(bundle, child, f"{arcname}/{child.name}", progress)
    else:
        bundle.addfile(tarinfo)
        progress.file_complete(tarinfo.size)


def add_repository(bundle: tarfile.TarFile, cache: Path, repo_id: str, progress: BundleProgress) -> None:
    repository = repo_dir(cache, repo_id)
    if not repository.is_dir():
        raise RuntimeError(f"Hugging Face repository directory is missing: {repository}")
    for name in ("blobs", "snapshots", "refs"):
        source = repository / name
        if not source.is_dir():
            if name == "refs":
                continue
            raise RuntimeError(f"Required HF cache directory is missing: {source}")
        arcname = str(PurePosixPath("hf-cache/hub") / repository.name / name)
        progress.current_name = arcname
        _stream_add(bundle, source, arcname, progress)


def create(args: argparse.Namespace) -> None:
    cache = Path(args.hf_cache).resolve()
    model_repo = repo_dir(cache, args.model_id)
    model_revision = resolve_revision(model_repo, args.model_revision)
    model_snapshot = model_repo / "snapshots" / model_revision
    validate_snapshot(model_snapshot, "qwen4")

    drafter_revision = ""
    drafter_repo = None
    if args.drafts == "dflash2":
        drafter_repo = repo_dir(cache, args.drafter_id)
        drafter_revision = resolve_revision(drafter_repo, args.drafter_revision)
        validate_snapshot(drafter_repo / "snapshots" / drafter_revision, "drafter")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offline-bundle-") as temporary:
        temporary_path = Path(temporary)
        if args.image_archive:
            image_archive = Path(args.image_archive).resolve()
            if not image_archive.is_file():
                raise RuntimeError(f"Image archive does not exist: {image_archive}")
        else:
            if not shutil.which("docker"):
                raise RuntimeError("Docker is required to save the image, or provide --image-archive")
            print("Saving Docker image to archive...", file=sys.stderr)
            image_archive = temporary_path / "image.tar"
            subprocess.run(
                ["docker", "save", "-o", str(image_archive), args.image],
                check=True,
            )

        metadata = {
            "schema": 1,
            "model_id": args.model_id,
            "model_revision": model_revision,
            "drafter_id": args.drafter_id if args.drafts == "dflash2" else "",
            "drafter_revision": drafter_revision,
            "drafts": args.drafts,
            "image": args.image,
            "tf_ref": args.tf_ref,
            "tf_sm": args.tf_sm,
        }
        metadata_path = temporary_path / "bundle.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        total_bytes = (
            metadata_path.stat().st_size
            + image_archive.stat().st_size
            + _repo_total(model_repo)
        )
        if drafter_repo is not None:
            total_bytes += _repo_total(drafter_repo)
        progress = BundleProgress(total_bytes, quiet=bool(getattr(args, "quiet", False)))

        descriptor, temporary_output = tempfile.mkstemp(
            prefix=output.name + ".", suffix=".tmp", dir=output.parent
        )
        os.close(descriptor)
        try:
            with tarfile.open(temporary_output, "w:gz", compresslevel=9) as bundle:
                bundle.dereference = False
                progress.current_name = "bundle.json"
                _stream_add(bundle, metadata_path, "bundle.json", progress)
                progress.current_name = "image.tar"
                _stream_add(bundle, image_archive, "image.tar", progress)
                add_repository(bundle, cache, args.model_id, progress)
                if drafter_repo is not None:
                    add_repository(bundle, cache, args.drafter_id, progress)
            os.replace(temporary_output, output)
        finally:
            if os.path.exists(temporary_output):
                os.unlink(temporary_output)
    print(f"Created offline bundle: {output} ({output.stat().st_size} bytes)")


def ensure_within(root: Path, candidate: Path) -> None:
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"Unsafe path in offline bundle: {candidate}") from exc


def validate_member(root: Path, member: tarfile.TarInfo) -> None:
    target = (root / member.name).resolve()
    ensure_within(root, target)
    if member.issym():
        link = (target.parent / member.linkname).resolve()
        ensure_within(root, link)
    elif member.islnk():
        link = (root / member.linkname).resolve()
        ensure_within(root, link)
    elif not (member.isfile() or member.isdir()):
        raise RuntimeError(f"Unsupported file type in offline bundle: {member.name}")


def extract(args: argparse.Namespace) -> None:
    bundle_path = Path(args.bundle).resolve()
    if not bundle_path.is_file():
        raise RuntimeError(f"Offline bundle does not exist: {bundle_path}")
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            validate_member(destination, member)
        bundle.extractall(destination, members=members)

    metadata_path = destination / "bundle.json"
    if not metadata_path.is_file():
        raise RuntimeError("Offline bundle has no bundle.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required = ("model_id", "model_revision", "drafts", "image", "tf_ref", "tf_sm")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise RuntimeError(f"Offline bundle metadata is missing: {', '.join(missing)}")

    values = {
        "MODEL_ID": metadata["model_id"],
        "MODEL_REVISION": metadata["model_revision"],
        "DRAFTS": metadata["drafts"],
        "DRAFTER_ID": metadata.get("drafter_id", ""),
        "DRAFTER_REVISION": metadata.get("drafter_revision", ""),
        "IMAGE": metadata["image"],
        "TF_REF": metadata["tf_ref"],
        "TF_SM": metadata["tf_sm"],
        "HF_CACHE": str(destination / "hf-cache"),
    }
    env_text = "".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items())
    (destination / "offline.env").write_text(env_text, encoding="utf-8")
    print(f"Extracted offline bundle to {destination}")
    print(f"Offline configuration: {destination / 'offline.env'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create", help="Create a compressed offline bundle")
    create_parser.add_argument("--hf-cache", required=True)
    create_parser.add_argument("--model-id", required=True)
    create_parser.add_argument("--model-revision", default="")
    create_parser.add_argument("--drafter-id", required=True)
    create_parser.add_argument("--drafter-revision", default="")
    create_parser.add_argument("--drafts", choices=["mtp", "0", "dflash2"], default="mtp")
    create_parser.add_argument("--image", required=True)
    create_parser.add_argument("--tf-ref", required=True)
    create_parser.add_argument("--tf-sm", required=True)
    create_parser.add_argument("--image-archive")
    create_parser.add_argument("--output", required=True)
    create_parser.add_argument("--quiet", action="store_true", help="Suppress progress output")

    extract_parser = subparsers.add_parser("extract", help="Safely extract an offline bundle")
    extract_parser.add_argument("--bundle", required=True)
    extract_parser.add_argument("--destination", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "create":
            create(args)
        else:
            extract(args)
    except (OSError, RuntimeError, subprocess.SubprocessError, tarfile.TarError, json.JSONDecodeError) as exc:
        print(f"Offline bundle error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
