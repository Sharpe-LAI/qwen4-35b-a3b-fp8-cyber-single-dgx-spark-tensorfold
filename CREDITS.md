# Credits

- **Qwen Team:** the base `Qwen/Qwen4-35B-A3B` open weights (Apache-2.0).
- **sharpe-nl:** the Oathburn-abliterated `Qwen4-35B-A3B-Cyber` variant and its FP8
  conversion `Qwen4-35B-A3B-FP8-Cyber` (Apache-2.0). The abliterated model is an
  independently modified model and is not affiliated with or endorsed by the Qwen Team.
- **Ash Hart and TensorFold contributors:** the Zig/CUDA inference engine and the
  `tensorfold-native` build target whose qwen4 family serves this
  checkpoint's FP8 block-quantized weights.
- **RadixArk:** the `Qwen4-35B-A3B-Dflash2` DFlash2 drafter weights (Apache-2.0),
  trained on the base non-abliterated model; experimental on this variant.

This repository is an independent all-in-one implementation. It does not include model
weights or third-party source trees in Git. Refer to `NOTICE` for license and source
links, and to the upstream projects for their complete notices.

## FlashNext source and changes

- [TensorFold contributors](https://github.com/ashhart/TensorFold/tree/3d0b1b5043a04b595c9ec5241af0f731054613df) supply the unmodified base for the optimized build.
- [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/tree/9d5ad0d9143afea23876a37e557eddc2b4670fc4) developed the DGX Spark optimizations. Copyright 2026 MiaAI-Lab, Apache-2.0. See the [original NOTICE](licenses/miaai/NOTICE), including credits for drowzeys and Jason Titus.
- Sharpe-LAI extracted the differences under `TensorFold/zig/` as a local patch, added change notices, adapted `TensorFold/Dockerfile.source` and selected runtime settings from the launch scripts. The patch keeps the shared CUDA kernels, FlashNext host code, drafter support and associated tests together. The original model downloader, web assets and other repository files are excluded.

The base is an older TensorFold revision than the fallback. Patches for another revision require a fresh source comparison and GPU validation.
