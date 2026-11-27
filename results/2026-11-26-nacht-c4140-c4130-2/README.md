# Nachtrun 26 november 2026 (c4140 + c4130-2, 1Cat 1.5.2)

DeepSeek-V4-Flash-0731 **NVFP4**, PP2×TP4 over twee nodes. Verslag: [8xV100-TWEE-NODES.md](../../8xV100-TWEE-NODES.md).

| Bestanden | Wat | Let op |
|---|---|---|
| `c4140+c4130-2-deepseek-v4-flash-nvfp4-262k-*`, `battery-v4-flash-262k.log` | 43-puntsbatterij en sweep, 262k | |
| `v4-off-*` | snelheid, gelijktijdigheid, gelijkheid zonder speculatie | |
| `v4-dspark3-*`, `v4-dspark5-*` | bedoeld met DSpark 3/5 | **draaiden zonder speculatie**: het startscript op de nodes was verouderd. Gelden als extra runs zonder spec. |
| `v4-512k/`, `v4-1m/` | naalden bij ~440k en ~860k, geheugen 0.97 | 440k gaf HTTP 500 (OOM bij prefill); opgelost in de vervolgmeting |
| `overnight.sh`, `model-node.sh`, `dsv4-node.sh` | scripts zoals gebruikt | de `model-node.sh` hier is de lokale versie; op de nodes stond een oudere |

Praktijktestscores in het verslag zijn herscoord; de ruwe antwoorden zijn niet gepubliceerd (privé-code).
