# 8× V100-32GB over c4140 + c4130-2: testlog (2026-11-26)

> Dit is het chronologische log, inclusief achterhaalde tussenstanden. Het eindverslag staat in [8xV100-TWEE-NODES.md](8xV100-TWEE-NODES.md).

Uitvoering van het testplan "LLM-inferentie op 2× C4140" (Sayf, 2026-11-26), met twee afwijkingen in de hardware:
node 2 is **c4130-2** (Dell **C4130**, 128 GB RAM) in plaats van een C4140; node 1 is **c4140** (320 GB RAM).
c4140-2 (4×16 GB) doet niet mee en houdt de scrib-r-productieworkers. ECC-test en burn-in van c4140: **overgeslagen** (besluit Sayf).

## Doel en succescriteria (bevestigd door Sayf, 2026-11-26)

**Doel:** een slimmer model dat beide machines nodig heeft (8× V100, 256 GB), met een groter contextvenster dan
productie, zonder achteruitgang in kwaliteit en liefst ook niet in snelheid. Draaien op 1Cat (SM70-kernels), met
speculatieve decodering waar dat kan.

**De lat is productie** op de `c4130`: Qwen3.8-27B NVFP4 + DFlash2 op 1Cat, 262k context, **300–550 t/s totaal bij
meerdere gebruikers** (eerdere metingen, zie [MODELKEUZE-256GB.md](MODELKEUZE-256GB.md)). Kanttekening: met de
productie-instelling `--max-num-seqs 4` maten we op 11 oktober ~190 t/s totaal ([README.md](README.md)); 1Cat 1.5.3
meldt voor hetzelfde profiel 479 t/s (8K, 8 gelijktijdig) en 304 t/s (64K, 4 gelijktijdig).

| # | Criterium | Wanneer gehaald |
|---|---|---|
| 1 | Context | 262k is het minimum. 5/5 naalden bij ~440k (instelling 512k) en ~860k (1M), met echte lange invoer. Dat de server de instelling accepteert telt niet. |
| 2 | Kwaliteit | Minstens gelijk aan productie op toetsen die onderscheid maken: de Java-praktijktest en een zwaardere eigen set. De 43-puntsbatterij is verzadigd (39–41 voor alles). |
| 3 | Snelheid | Totaal bij 4 en 8 gebruikers in de buurt van de lat; één gebruiker apart voor Nederlands en code. |
| 4 | Scope | Alleen modellen die 8 GPU's nodig hebben, op 1Cat. |

**Niet meer doen:** single-node Qwen3.8-27B en Flash-Next opnieuw meten; die staan al in [C4140-NODES.md](C4140-NODES.md).

## Stand na de nachtrun van 2026-11-26 (V4-Flash-0731 NVFP4, PP2×TP4, 1Cat 1.5.2)

Ruwe data: [`results/2026-11-26-nacht-c4140-c4130-2/`](results/2026-11-26-nacht-c4140-c4130-2/).

> **Correctie 2026-11-27:** deze tabel is achterhaald; zie [Vervolgmetingen 26–27 november](#vervolgmetingen-2627-november).
> De Java-score 20/30 was een scorefout (V4-Flash: 30/30), de 440k-fout was geheugen (opgelost), en DSpark stond in deze
> run nooit aan (verouderd startscript op de nodes).

| | V4-Flash, 8× V100 | Productie Qwen 27B + DFlash2 | Criterium |
|---|---|---|---|
| 43-puntsbatterij | 41/43 | 39/43 | 2: onderscheidt niet |
| Java-praktijktest | ~~20/30~~ **30/30** na herscoring | 28/30 (Flash-Next 1 node: 29/30) | 2: gehaald |
| Naalden | 5/5 tot 253k; 440k: HTTP 500 (OOM, opgelost) | 5/5 tot 253k | zie vervolg |
| Eén gebruiker | 31–33 t/s | ~100 NL, 350–390 code | 3: **niet gehaald** |
| Totaal 8 gebruikers | 139–168 t/s | 300–550 | 3: **niet gehaald** |
| DSpark 3/5 | ~~geen winst~~ stond niet aan | | zie vervolg |

Fouten in de run zelf: Flash-Next kreeg zijn startscript niet op c4140; Qwen 27B + DFlash2 liep vast op geheugen
(`--gpu-memory-utilization 0.90`, 64 slots). Beide waren single-node en vallen buiten het doel. Bij de herhaling bleek
verder: Flash-Next accepteert alleen MTP (geen DFlash2), en 512k/1M passen niet met de gebruikte geheugeninstelling.

## Vervolgmetingen 26–27 november

Ruwe data: [`results/2026-11-27-vervolg-c4140-c4130-2/`](results/2026-11-27-vervolg-c4140-c4130-2/).

**Meetfouten gevonden en hersteld**

1. `model-node.sh` op de nodes was een oudere kopie zonder `--speculative-config`: alle DSpark-runs van de nachtrun draaiden
   **zonder** speculatie. Het script controleert nu vóór het meten dat de server de speculatie echt heeft.
2. De praktijktest telde een batch als 0/10 als het model de vorm `N: 1: antwoord` letterlijk overnam. Herscoord met een
   tolerante parser (`bench_repo.py` aangepast): V4-Flash Java **30/30** in alle runs; overige modellen ongewijzigd.

**DeepSeek-V4-Flash, PP2×TP4 over twee nodes (1Cat 1.5.2)**

| | NVFP4 (nvidia) | Officieel FP8 + MXFP4, zonder spec | Officieel + DSpark 5 (probabilistisch) |
|---|---|---|---|
| 1 gebruiker, 4k / 32k / 131k (t/s) | 33,2 / 32,0 / 31,3 | 33,7 / 32,2 / 31,5 | **40,8 / 47,9 / 40,0** |
| Chat totaal 4 / 8 gebruikers | 84 / 139 | 85 / 132 | 53 / – (4 slots) |
| Gemiddelde acceptatielengte | | | ~3,0 (2,4–3,9) |
| Python / Java | 30/30, 30/30 | 30/30, 30/30 | 30/30, 30/30 |
| Naalden 440k (505.147 tokens) | 5/5, 11,5 min (`--gpu-memory-utilization 0.90`) | | |

- 440k faalde eerst door OOM in de sparse-attention-indexer bij prefill (`0.97` liet 187 MiB vrij); bij `0.90` 5/5.
- DSpark werkt **niet** met het NVFP4-checkpoint (drafter-MoE-vorm 4096/2048/256/6 niet gevalideerd in 1Cat, ook niet op
  `main`); wel met het officiële checkpoint. De drafter heeft `kv_cache_dtype: fp8_e4m3` nodig.
- Met DSpark kost stage 2 (c4130-2, met drafter) 8,3 GB CUDA-graphs per GPU bij 8 slots; 64 tokens gaf nog −0,6 GB KV;
  pas bij 4 slots en graphs tot 32 tokens start het (505k KV-tokens).
- DSpark: +20–50% voor één gebruiker, maar **trager** bij 4 gelijktijdige gebruikers (53 tegen 85 t/s).
- Het checkpointformaat verklaart het verschil met de gemelde 73,5 t/s niet. Waarschijnlijkste oorzaak: 1Cat mat op één
  machine met 8 GPU's, wij over 100G tussen twee machines (NCCL 7 GB/s). Niet bewezen.

**Qwen3.8-27B NVFP4 + DFlash2 op c4130-2 alleen (4 GPU's), 1Cat 1.5.4**

Productie-instellingen (`0.80`, 4 slots), eigen 1.5.4-image met RDMA. Voor 1M: YaRN factor 4 (`--hf-overrides`), drafter
met YaRN-config (eigen kopie van `incoai/Qwen3.8-27B-DFlash2` met aangepaste `rope_parameters`; de door 1Cat gebruikte
`Yarn4x`-drafter is niet publiek), `0.83`.

| | Productie (oude build) | 1.5.4, 262k | 1.5.4, YaRN, venster 1M |
|---|---|---|---|
| KV-capaciteit | | 1,6M tokens | 2,0M tokens |
| Chat totaal 4 / 8 / 16 gebruikers | ~190 (okt.) | 248 / 246 / 248 | 246 / 249 / 246 |
| RAG ~6k totaal 4 / 16 | ~90 | 100 / 104 | 81 / 77 |
| Eerste token, nieuw 32k / 131k | 8,0 / 46 s | 7,4 / 41 s | **20,8 / 277 s** |
| Praktijktest, eerste batch (~190k tokens) | 80–123 s | 69 s | **589 s** |
| Python / Java | 30/30, 28/30 | 30/30, 28/30 | 30/30, 29/30 |
| Naalden 440k (506.217 tokens) | | | **5/5**, 68 min |
| Naalden 860k | | | afgebroken na 2 uur (client-timeout) |
| Vervolgvraag op 422k-document | | | eerste 50 min, vervolg 56 s |

- 1.5.4 met de productie-instellingen is al beter dan de huidige productie (chat ~248 t/s totaal), bij gelijke kwaliteit.
- Het 1M-venster kost niets op korte chat, maar maakt **prefill 3–7× trager**. Alle SM70-versnellingspaden staan aan;
  de long-context-route meldt `capability=262144`. 1Cat PR #1425 mat alleen decode met een 1M-venster. Melden bij 1Cat.

**Stand tegenover de criteria**

| Criterium | V4-Flash, 2 nodes | Qwen 27B, YaRN 1M, 1 node |
|---|---|---|
| 1 Context > 262k | 5/5 bij 505k (11,5 min); 1M niet getest | 5/5 bij 506k (68 min); 860k niet gehaald |
| 2 Kwaliteit | Java 30/30 (beste) | Java 29/30 |
| 3 Snelheid | **niet gehaald**: 34–48 t/s één gebruiker, ~130 totaal | chat gehaald; lange prefill **niet** |
| 4 Scope (8 GPU's nodig) | ja | nee (één node) |

## Wat de 1Cat-repo zegt (gelezen 2026-11-26, `main` `44708bdb95`, laatste tag v1.5.4)

- **Onze DSpark stond verkeerd.** Zonder `"draft_sample_method":"probabilistic"` is de drafter one-hot; onder
  `temperature=1` zakt de acceptatie dan naar ~16% tegen ~28% probabilistisch
  ([sm70_deepseek_v4_dspark_acceptance.md](https://github.com/1CatAI/1Cat-vLLM/blob/main/docs/design/sm70_deepseek_v4_dspark_acceptance.md)).
  Het 0731-checkpoint declareert zelf blokgrootte 5. Dat verklaart waarschijnlijk de ontbrekende winst.
- **V4-Flash op 8 GPU's**, gemeld: 73,5 t/s zonder speculatie (PP2×TP4), GSM8K 64/64, HumanEval 29/32. Wij haalden 31–33;
  dat verschil is nog niet verklaard (andere build, klok, instellingen).
- **V4.1-Flash-1017 op 8 GPU's** (community, PR #1370 open, #1488): 88–99 t/s voor één gebruiker, tot 200 t/s op code
  (IQ2_XXS), voorbeeldprofiel 512k. Maar **PP2×TP4 verwerkt één request per stap**: gelijktijdige gebruikers worden
  geweigerd. De 1M-context en ~1800 t/s bij 64 gebruikers zijn alleen gemeten op **vier** C4140's (16 GPU's, PP4×TP4).
- **GLM-5.3-Flash NVFP4**: 53 t/s zonder MTP; DFlash2-integratie is gemerged (#501, #503) maar niet gebenchmarkt.
- **De lat zelf kan omhoog.** 1Cat 1.5.3 meldt voor 27B met native MTP4 **892 t/s totaal** bij 8 gelijktijdig (8K) en
  720 bij 64K; DFlash2 479. Productie draait een build uit de 1.5.1-tijd (image `1dee519…`).
- **Flash-Next in 1.5.4** (#1570): `--decode-context-parallel-size 2` geeft 1,54M KV-tokens op 4 GPU's (meer
  gelijktijdige lange requests, geen venster boven 262k); naalden 12/12 van 64K tot 240K.

**Gevolg voor het doel:** op 2 nodes is er geen bekende 1Cat-route die tegelijk >262k, meerdere gebruikers en
productiesnelheid haalt. V4-Flash is de enige kandidaat die gelijktijdige gebruikers toelaat; V4.1 alleen één gebruiker.

## Vervolg (voorstel, nog niet uitgevoerd)

1. V4-Flash opnieuw met probabilistische DSpark (blok 5) en een recentere 1Cat-build; eerst 1 gebruiker tegen de gemelde
   73,5 t/s, dan 4/8 gebruikers.
2. De HTTP 500 bij 440k uitzoeken (serverlog van `v4-512k-dspark5`); zonder dit faalt criterium 1.
3. Pas als 1 en 2 slagen: kwaliteit op de Java-test en de zwaardere set.
4. Los van het experiment: productie naar 1Cat 1.5.3/1.5.4 (eventueel native MTP4) meten. Dat verhoogt de lat.

## Fase 0: baseline

| | c4140 (rank 0) | c4130-2 (rank 1) |
|---|---|---|
| GPU's | 4× V100-SXM2-32GB, NVLink NV2 all-to-all | idem |
| Driver / VBIOS / limiet | 580.178.04 / 88.00.80.00.01 / 300 W | idem |
| ECC | aan, 0 fouten | **uit** (geen tellers; niet getoetst) |
| NVLink per GPU-paar | 48 GB/s | 48 GB/s |
| 100G | `enp94s0np0` `10.77.77.1`, `mlx5_0` | `enp5s0f1np1` `10.77.77.2`, `mlx5_1` |
| NIC ↔ GPU | NODE | PIX (zelfde switch) |

**Burn-in c4130-2** (15 min, FP16-matmul met controle tegen referentie, `scripts/testplan/burn.py`): geslaagd.
Max 73/66/68/78 °C, ~295 W per GPU, geen thermische throttling of power brake, 0 rekenafwijkingen, geen Xid/MCE.
Systeemvermogen ~1,55 kW (iDRAC), gelijk verdeeld over beide PSU's (3,4 A elk). Inlet 21 °C, exhaust 42 °C.
PSU-beleid: *Not Redundant* (2× 1600 W delen de last); bij uitval van één PSU is er vrijwel geen marge.

**Netwerk**

| Meting | Resultaat |
|---|---|
| ping jumbo (8972, DF) | ~0,25 ms |
| `ib_write_bw` (4 QP) | 84,8 Gbit/s (c4140 → c4130-2), 87,3 omgekeerd |
| `ib_write_lat` | 1,07 µs typisch |
| iperf3 -P 8 | 74,4 Gbit/s |
| NCCL all-reduce 8 GPU, RoCE (`NET/IB`) | **7,0 GB/s** busbw |
| idem, TCP (`NCCL_IB_DISABLE=1`) | 3,3 GB/s |

Tuning zonder effect (7,0–7,1 GB/s): `MaxReadReq` van de c4140-NIC 512 → 4096 (`setpci`), governor `performance` op
c4130-2. GPUDirect RDMA niet te testen: `modprobe nvidia_peermem` geeft `Invalid argument` op beide nodes.
Beide instellingen zijn tijdelijk (weg na reboot).

**Go/no-go fase 0:** NVLink en NCCL-via-IB goed, maar NCCL haalt ~56% van de lijnsnelheid (criterium >80%): formeel
**no-go**. Doorgegaan omdat PP2 alleen activaties over de link stuurt; TP8 over de nodes niet doen.
Ter vergelijking: c4140 ↔ c4140-2 haalde 98 Gbit/s en 11,7 GB/s ([C4140-NODES.md](C4140-NODES.md)).

**Correcties op het plan:** ~48 GB/s per NVLink-paar is normaal voor 2 links per paar (niet ~150); RAM is 320/128 GB,
niet 256 GB per node.

## Fase 3a: haalbaarheid DeepSeek (1Cat 1.5.2, image `1cat152-rdma:local`)

- Modelklassen aanwezig: `DeepseekV4ForCausalLM`, `DeepseekV41ForCausalLM`, `Glm5Next*`; `dspark` komt in de code voor.
- Checkpointgroottes (Hugging Face): V4-Flash-0731-NVFP4 (nvidia) 176 GB, V4-Flash-NVFP4 168 GB, GLM-5.3-Flash-NVFP4
  203–204 GB, V4.1-Flash-1017-NVFP4 429 GB (past niet).
- Gekozen: **`nvidia/DeepSeek-V4-Flash-0731-NVFP4`**; eis context **≥ 262k**, liefst groter (model: 1.048.576).
- Opstelling: PP2×TP4, `scripts/testplan/dsv4-node.sh`; contextstappen 32k → 262k → 512k → 1M. Resultaten: volgt.

Ruwe data: [`results/2026-11-26-fase0-c4140-c4130-2/`](results/2026-11-26-fase0-c4140-c4130-2/).
