# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Fixed

## [1.1.0] - 2026-12-23

FlashNext optimisations, published benchmark results, and a single Apache-2.0 license.

### Added

- Default to the local FlashNext patch derived from MiaAI-Lab, FP8 KV and built-in MTP.
- Include attribution, a per-request diagnostic and a separate upstream image for rollback.
- Full streaming benchmark sweep in the README: decode ×1–×4 (Prose and Python) and
  a prefill sweep from 4K to 128K, with MTP on and off.
- `tools/benchmark.py` auto-detects the API key: `TENSORFOLD_API_KEY`, then the
  `API_KEY_FILE` path, then the key start.sh generates at
  `~/.local/state/qwen4-cyber-tf/api_key`; an explicit `--api-key` still wins.

### Changed

- README restructured as **Performance ahead of Configuration**: the single-stream
  trial table is replaced by the full streaming sweep, with the old numbers removed.
- Unified the recipe license on **Apache-2.0**: the root `LICENSE` replaces the
  scaffold's MIT text, and the README states one license for the whole repository.

## [1.0.0] - 2026-12-23

Initial release of the Qwen4-35B-A3B FP8 Cyber single-DGX-Spark TensorFold recipe, scaffolded
from the shared single-Spark TensorFold template.

### Added

- Qwen4-35B-A3B FP8 Cyber single-Spark TensorFold recipe: Docker image plus start/stop/status
  scripts running a dedicated TensorFold CUDA server on one GB10/SM12.1 device.
- Editable `model-config.env` with serving defaults.
- Decode and prefill benchmark report generator and memory fit check.
- Offline model and image preparation workflow with compressed bundles.
- Safe uninstall script that removes only recipe-owned resources.
