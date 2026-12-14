# 2026-12-09 — c4140 + c4140-2 multi-node (PP2×TP4) benchmark

Three models run cross-node over the 100G RoCE link (8× V100-32GB). Settings + full context:
infra-landscape `runbooks/8xv100-multinode-journal.md` (launch scripts in `scripts/multinode/`).

- Qwen3.8-27B-QUASAR-NVFP4 — 39/43, decode ~50 t/s (prefix `...-64k-32gb-`)
- Qwen3.8-Flash-Next-NVFP4 — 41/43, decode ~58 t/s (prefix `...-64k-`); + native MTP 1.65–2.36× (`...-64k-mtp-speed`)
- DeepSeek-V4-Flash-0731-NVFP4 (304B MoE) — 40/43, decode ~37 t/s (prefix `...-32k-`)
