# Modelkeuze voor 8× V100-32GB (256 GB VRAM): mogelijkheden (2026-11-26)

> Uitkomst van de tests: [8xV100-TWEE-NODES.md](8xV100-TWEE-NODES.md).

Eis: **context ≥ 262k, liefst groter**; zo nieuw en slim mogelijk (GLM, DeepSeek, Qwen).
Hardware: `c4140` + `c4130-2`, 1Cat-vLLM 1.5.2, PP2×TP4 over 100G. Zie [TESTPLAN-8xV100-32GB.md](TESTPLAN-8xV100-32GB.md).

Herkomst per regel: **gemeten** (door ons), **gemeld** (1Cat-README/releases), **niet geverifieerd** (extern gesprek of eigen schatting).

## Nieuwste open releases (Hugging Face, gecontroleerd 2026-11-26)

| Familie | Nieuwste open | Datum |
|---|---|---|
| GLM | GLM-5.3 en GLM-5.3-Flash | 25-08-2026 (geen GLM-5.4-gewichten gevonden) |
| DeepSeek | DeepSeek-V4.1-Flash-1017 | 17-10-2026 |
| Qwen (tekst) | Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.8-2.4T | 05 t/m 24-08-2026 |

## Kandidaten

| # | Model / variant | Gewichten | Nodes | Context | Snelheid decode | Stand |
|---|---|---|---|---|---|---|
| 1 | **DeepSeek-V4-Flash-0731 NVFP4** (nvidia) | 176 GB | 2 | native 1M; capaciteit gemeten ~1,35M tokens bij 262k-instelling | 33 t/s zonder speculatie, 40–48 met DSpark 5 (**gemeten**, 2 nodes); ~73 t/s **gemeld** (1 machine) | **getest**: 41/43, Java 30/30, 5/5 bij 505k; te traag over 2 nodes ([hfst. 4](8xV100-TWEE-NODES.md)) |
| 2 | Qwen3.8-Flash-Next NVFP4 | 126 GB | 1 | 262k (**gemeten**) | ~110–125 t/s, MTP4 (**gemeten**) | referentie, staat op `c4140` |
| 3 | Qwen3.8-27B NVFP4 + DFlash2 | 20 GB | 1 (4 GPU) | 262k | 350–550 t/s (**gemeten** op C4130) | snelste, minst "slim" |
| 4 | DeepSeek-V4.1-Flash-1017, community IQ2 + DSpark5 | ~140–190 GB (niet geverifieerd) | 2 | 1M | tot ~200 t/s **gemeld** (community, open PR, 8 GPU) | nieuwste; hoog risico (zware quantisatie, aparte loader) |
| 5 | GLM-5.3-Flash NVFP4 | 204 GB | 2 | 262k+ onzeker: weinig ruimte over | ~53 t/s **gemeld**, zonder MTP | past krap |
| 6 | GLM-5.3-Flash Q3 GGUF, llama.cpp RPC | 138 GB | 2 | 252k (**gemeten** op 192 GB) | 8–15 t/s (**gemeten**) | al getest, traag |
| 7 | Qwen3.5-397B IQ3, llama.cpp RPC | 140 GB | 2 | 253k (**gemeten** op 192 GB) | 14–26 t/s (**gemeten**) | al getest, traag |
| — | DeepSeek-V4.1-Flash officieel NVFP4 | 429 GB | | | | past niet |
| — | GLM-5.3 (753B), V4-Pro, Qwen3.8-2.4T | | | | | past niet of alleen op 1–2 bit |

## Wat uit het externe gesprek anders is dan gedacht

- "V100 kan geen FP8/FP4, dus vast aan GGUF": **te somber.** 1Cat draait NVFP4 op V100 met eigen kernels; V4-Flash NVFP4
  laadt en antwoordt correct (**gemeten**).
- "V4-Flash in eigen formaat (~167 GB)": het officiële FP8/FP4-formaat niet; wij gebruiken de NVFP4-variant (176 GB).
- KV-cache: V4 op 1Cat eist `--kv-cache-dtype fp8_e4m3` (**gemeten**). Bij een 262k-instelling is er plaats voor ~1,35M
  tokens; bij een 32k-instelling meldde vLLM maar ~89k (schaalt dus niet lineair met de instelling).
- Qwen3.8-Flash-Next boven 262k is YaRN-extrapolatie; kwaliteit daar is niet getest (**niet geverifieerd**).
- KV-cijfers voor GLM en de GB-schattingen voor community-quants: **niet geverifieerd**.

## Voorgestelde experimentvolgorde

1. **V4-Flash**: batterij op 262k (loopt), daarna 512k en 1M met naalden in een echt lang document.
2. **Flash-Next op dezelfde batterij** is er al: vergelijk kwaliteit. Alleen als V4-Flash duidelijk beter is, loont het dat
   twee nodes bezet zijn.
3. V4-Flash versnellen: PP2×TP4-varianten, `max-num-batched-tokens`, 8 gelijktijdige gebruikers; DSpark zodra een
   drafter en 1Cat-ondersteuning bevestigd zijn (zit niet in deze download).
4. Is 1 te traag of niet beter: **V4.1-Flash community-variant** (eerst haalbaarheid: welke 1Cat-versie en loader).
5. GLM-5.3-Flash NVFP4 als kwaliteitsvergelijking, met beperkte context.

Nieuwe downloads naar `c4130-2:/data/models` (1,5 TB vrij) en over 100G naar `c4140`.

## Aandachtspunt: de kwaliteitstest is verzadigd

Onze 43-punten-batterij onderscheidde 397B niet van Flash-Next. Voor deze keuze is een zwaardere set nodig: eigen
Nederlandstalige documentvragen op echte lengte, code met uitvoerbare tests, lange agent-ketens, blinde paarvergelijking.
