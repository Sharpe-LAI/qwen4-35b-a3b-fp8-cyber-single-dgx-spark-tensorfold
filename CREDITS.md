# Credits

- **Qwen Team:** the base `Qwen/Qwen4-35B-A3B` open weights (Apache-2.0).
- **sharpe-nl:** the Oathburn-abliterated `Qwen4-35B-A3B-Cyber` variant and its FP8
  conversion `Qwen4-35B-A3B-FP8-Cyber` (Apache-2.0). The abliterated model is an
  independently modified model and is not affiliated with or endorsed by the Qwen Team.
- **Ash Hart and TensorFold contributors:** the Zig/CUDA inference engine and the
  `tensorfold-native` (`-Dgpu=spark`) build target whose qwen4 family serves this
  checkpoint's FP8 block-quantized weights.
- **RadixArk:** the `Qwen4-35B-A3B-Dflash2` DFlash2 drafter weights (Apache-2.0),
  trained on the base non-abliterated model; experimental on this variant.

This repository is an independent all-in-one implementation. It does not include model
weights or third-party source trees in Git. Refer to `NOTICE` for license and source
links, and to the upstream projects for their complete notices.
