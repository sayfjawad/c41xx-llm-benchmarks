# Vervolgmetingen 26–27 november 2026

Verslag: [8xV100-TWEE-NODES.md](../../8xV100-TWEE-NODES.md).

| Bestanden | Wat |
|---|---|
| `v4o-off-*` | DeepSeek-V4-Flash-0731 officieel (FP8 + MXFP4), 2 nodes, zonder speculatie, 8 slots |
| `v4o-dsp5-g32-*` | idem met DSpark 5 (probabilistisch), 4 slots, CUDA-graphs tot 32 tokens |
| `v4-512k-u90/` | NVFP4, 512k-venster, geheugen 0.90: naalden bij 505.147 tokens, 5/5 |
| `q27-154-262k-*` | Qwen3.8-27B + DFlash2 op c4130-2, 1Cat 1.5.4, productie-instellingen |
| `q27-154-1m-*`, `q27-154-1m-sweep/`, `q27-154-1m-followup.json` | idem met YaRN 4× en 1M-venster; naalden ~440k/~860k; vervolgvraag (antwoorden verwijderd) |
| `qwen27-n0-*`, `flashnext-none-*`, `flashnext-mtp4-*` | referenties op één node (c4140, 1.5.2) |
| `prd-qwen27-speed.json` | losse verzoeken naar de productieserver (26-11) |
| `*.sh`, `*.py` | scripts zoals gebruikt (IP-adressen vervangen) |
