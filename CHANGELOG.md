# Changelog

## Unreleased

- **Downloaded weights are verified against pinned digests.** The CLI fetches each weight from a
  fixed Hugging Face revision and keeps it only when its SHA-256 matches, so a cut-off or corrupted
  download is never cached. Weights cached by an earlier version are downloaded once more; the old
  copies stay on disk until `sd-upscale cache clean` removes them.
- **FlashAttention is the `flash-attn` feature of `candle-upscale`.** The `cuda` feature no longer
  builds the FlashAttention kernels; `flash-attn` does, and turns on `cuda` and `vosr` with it.
  Library builds that want FlashAttention for VOSR add the feature. The CLI on Linux keeps it on
  by default.
- **`sd-upscale` runs on burn 0.22.** `Upscaler` and the model types no longer take a backend
  parameter; they run on whichever `burn::tensor::Device` they are given. The CPU backend for its
  tests is Flex, so the `ndarray` feature is now `flex`.
