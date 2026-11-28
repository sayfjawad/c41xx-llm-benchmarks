# Hoofdstuk 4: 8× V100 over twee machines (c4140 + c4130-2)

Gemeten van 26 op 27 november 2026. Chronologisch testlog met alle tussenstappen: [TESTPLAN-8xV100-32GB.md](TESTPLAN-8xV100-32GB.md).
Modelkeuze vooraf: [MODELKEUZE-256GB.md](MODELKEUZE-256GB.md). Ruwe data: [`results/2026-11-26-nacht-c4140-c4130-2/`](results/2026-11-26-nacht-c4140-c4130-2/)
en [`results/2026-11-27-vervolg-c4140-c4130-2/`](results/2026-11-27-vervolg-c4140-c4130-2/).

> **Update 27 november (avond):** Flash-Next over twee nodes haalt wel de criteria; zie [sectie 11](#11-vervolg-27-november-qwen38-flash-next-over-twee-nodes). De conclusie in sectie 7 gaat over V4-Flash en de 27B.

## 1. De vraag

Productie draait op één C4130 (4× V100-32GB): **Qwen3.8-27B NVFP4 + DFlash2 op 1Cat-vLLM, 262k context**, onder echte
belasting van meerdere gebruikers. Met een tweede machine met 4× V100-32GB is er 256 GB VRAM. De vraag:

> Kan een slimmer model dat beide machines nodig heeft een **groter contextvenster** geven (512k is goed, 1M ideaal),
> zonder achteruitgang in kwaliteit en liefst ook niet in snelheid?

Gebruik: grote invoer verwerken (code, architectuur). Runtime: 1Cat-vLLM, omdat die de SM70-instructieset benut.

| # | Criterium | Wanneer gehaald |
|---|---|---|
| 1 | Context | 262k is het minimum. 5/5 naalden bij ~440k (512k-venster) en ~860k (1M) met echte lange invoer. |
| 2 | Kwaliteit | Minstens gelijk aan productie op toetsen die onderscheid maken. |
| 3 | Snelheid | Totaal bij 4 en 8 gebruikers in de buurt van productie (300–550 t/s uit eerdere metingen); één gebruiker apart. |
| 4 | Scope | Een model dat 8 GPU's nodig heeft. |

## 2. Hardware en verbinding

| | c4140 (pipeline-stap 1) | c4130-2 (pipeline-stap 2) |
|---|---|---|
| Chassis / RAM | Dell C4140, 320 GB | Dell C4130 (teruggehaald uit het datacenter), 128 GB |
| GPU's | 4× V100-SXM2-32GB, NVLink all-to-all (48 GB/s per paar) | idem |
| Driver | 580.178.04, 300 W limiet | idem; ECC staat uit |
| 100G | ConnectX-5 `10.77.77.1` | ConnectX `10.77.77.2` |

Directe 100G-kabel, MTU 9000, alleen gebruikt voor NCCL/Gloo tussen de twee nodes.

| Meting | Resultaat |
|---|---|
| `ib_write_bw` (RoCE) | 84,8 / 87,3 Gbit/s |
| `ib_write_lat` | 1,07 µs |
| iperf3 -P 8 | 74,4 Gbit/s |
| NCCL all-reduce, 8 GPU's, RoCE | **7,0 GB/s** busbw (TCP: 3,3) |
| Ter vergelijking c4140 ↔ c4140-2 (hfst. 3) | 98 Gbit/s, 11,7 GB/s |

GPUDirect RDMA werkt op geen van beide nodes (`nvidia_peermem`: *Invalid argument*). Burn-in c4130-2: 15 minuten FP16
met referentiecontrole, max. 78 °C, ~295 W per GPU, geen throttling of rekenfouten.

## 3. Software

| Image | Inhoud | Gebruikt voor |
|---|---|---|
| `1cat152-rdma:local` | 1Cat-vLLM **1.5.2** + `libibverbs` ([Dockerfile.1cat-rdma](scripts/multinode/Dockerfile.1cat-rdma)) | V4-Flash over twee nodes |
| `1cat154-rdma:local` | 1Cat-vLLM **1.5.4** (officiële release-wheel, SHA-256 gecontroleerd) + RDMA ([Dockerfile.1cat154-rdma](scripts/multinode/Dockerfile.1cat154-rdma)) | Qwen 27B op c4130-2 |
| productie (`q38` op c4130) | build uit de 1.5.1-tijd | referentie |

Het 1.5.4-image is gebouwd met 1Cat's eigen `docker/Dockerfile.sm70-release`, met de internationale Ubuntu- en
PyPI-bronnen in plaats van de Chinese mirrors, en daarna naar c4130-2 gekopieerd (`docker save | ssh … docker load`).

**Checkpoints**

| Model | Checkpoint | Grootte |
|---|---|---|
| DeepSeek-V4-Flash | `nvidia/DeepSeek-V4-Flash-0731-NVFP4` (NVFP4-experts) | 176 GB |
| DeepSeek-V4-Flash | `deepseek-ai/DeepSeek-V4-Flash-0731` (officieel, FP8 + MXFP4) | 156 GiB |
| Qwen3.8-27B | `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` + `incoai/Qwen3.8-27B-DFlash2` | 20 + 3,6 GB |

Checkpoints worden op c4130-2 gedownload en daarna over de 100G-link naar c4140 gekopieerd met `tar | nc`, gebonden aan
het link-adres (156 GiB in 145 s). Daarna controle op bestandsaantal en grootte per bestand.

## 4. Opstellingen

### DeepSeek-V4-Flash, PP2×TP4 over twee nodes

[`scripts/testplan/model-node.sh`](scripts/testplan/model-node.sh) start op elke node één container: rank 0 (c4140)
draait de API, rank 1 (c4130-2) is headless.

```bash
# op c4130-2 en daarna op c4140
MODEL=DeepSeek-V4-Flash-0731 NAME=deepseek-v4-flash SEQS=8 \
  EXTRA='--trust-remote-code --kv-cache-dtype fp8_e4m3 --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4' \
  bash model-node.sh <rank 1|0> 262144
```

Kern van het commando: `--tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank <r> --master-addr 10.77.77.1`,
`--max-num-batched-tokens 2048`, `--gpu-memory-utilization 0.97` (standaard), NCCL via `NCCL_IB_HCA`/`NCCL_IB_GID_INDEX=3`.
V4 eist `--kv-cache-dtype fp8_e4m3`.

| Variant | Extra instellingen |
|---|---|
| 512k-venster | `--max-model-len 524288`, **`--gpu-memory-utilization 0.90`**, 1 slot |
| DSpark 5 | `SPECFILE` met `{"method":"dspark","model":"/models/DeepSeek-V4-Flash-0731","num_speculative_tokens":5,"draft_sample_method":"probabilistic","kv_cache_dtype":"fp8_e4m3"}`; **4 slots** en `COMPFILE` met `{"max_cudagraph_capture_size":32}` |

### Qwen3.8-27B + DFlash2 op c4130-2 alleen

[`scripts/testplan/qwen-prd-node.sh`](scripts/testplan/qwen-prd-node.sh) neemt de argumenten van de productiecontainer over
(`--gpu-memory-utilization 0.80`, `--max-num-seqs 4`, `--max-num-batched-tokens 4096`, E4M3-KV, block 2048 / mamba-block
8192, prefix-cache, DFlash2 met 7 draft-tokens), maar op 1.5.4.

- **`262k`:** exact productie.
- **`1m`:** daarbovenop YaRN factor 4 via `--hf-overrides` (`rope_type: yarn`, `factor: 4.0`,
  `original_max_position_embeddings: 262144`), `--max-model-len 1048576`, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` en geheugen 0.83,
  zoals in 1Cat PR #1425.
- **YaRN-drafter:** de drafter die 1Cat gebruikte (`incoai/Qwen3.8-27B-DFlash2-Yarn4x`) is niet publiek. De DFlash2-drafter
  gebruikt sliding-window-attentie (2048 tokens), dus we maakten zelf een kopie met alleen een aangepaste `config.json`
  (`max_position_embeddings: 1048576` en dezelfde YaRN-`rope_parameters`). Dat dit gelijk is aan `Yarn4x` is een aanname.

## 5. Tests

De bestaande batterij ([METHODOLOGY.md](METHODOLOGY.md)) onderscheidt grote modellen nauwelijks meer (39–41 van 43 voor
alles). Daarom kwamen er tests bij; zie [METHODOLOGY.md § 8× V100](METHODOLOGY.md#aanvullingen-voor-de-8-v100-runs-nov-2026).

| Test | Script | Wat |
|---|---|---|
| Batterij (43 punten) + sweep | `run_vllm_battery.sh` | als hoofdstuk 3 |
| Snelheid | `bench_vllm_speed.py` | 1 gebruiker, 4k / 32k / 131k, koude prefill + warme decode |
| Gelijktijdigheid | `bench_concurrency.py` | chat (korte prompt, 400 tokens uit) en RAG (~6k prompt) bij 1–64 gebruikers |
| Praktijktest | [`bench_repo.py`](scripts/bench_repo.py) | ~190k tokens eigen code + documentatie, 3×10 controleerbare vragen; Python- en Java/Kotlin-set |
| Gelijkheid | [`lossless.py`](scripts/lossless.py) | 4 vaste prompts bij temperatuur 0, vergeleken tussen varianten |
| Lange naalden | `bench_longctx_sweep.py --sizes 440000,860000` | 5 feiten op 0/25/50/75/100% in een document van ~505k / ~990k tokens |
| Vervolgvraag | [`followup.py`](scripts/followup.py) | hetzelfde 422k-document twee keer met een andere slotvraag: hergebruikt de server de prefix? |

De runs zijn onbewaakt gestart met [`overnight.sh`](scripts/testplan/overnight.sh), [`step1c.sh`](scripts/testplan/step1c.sh)
en [`qwen1m.sh`](scripts/testplan/qwen1m.sh): nodes cordonen in k3s, GPU-temperatuur elke 45 s (noodstop bij 85 °C),
servers starten, meten, logs bewaren, en na afloop opruimen en uncordonen.

## 6. Resultaten

### DeepSeek-V4-Flash, 8× V100 over twee nodes

**Kwaliteit** (NVFP4-checkpoint, 262k-venster)

| Zware | Long-ctx | Betrouwb. | Tools | Kennis | Rekenen | Totaal | Sweep 5/5 tot | Praktijktest Python / Java |
|---|---|---|---|---|---|---|---|---|
| 4/4 | 6/6 | 5/5 | 4/4 | 12/14 | 10/10 | **41/43** | 253k | 30/30 / **30/30** |

**Snelheid** (tokens/s; chat = totaal over alle gebruikers)

| | NVFP4, zonder spec | Officieel, zonder spec | Officieel + DSpark 5 |
|---|---|---|---|
| 1 gebruiker, decode 4k / 32k / 131k | 33,2 / 32,0 / 31,3 | 33,7 / 32,2 / 31,5 | **40,8 / 47,9 / 40,0** |
| Eerste token, nieuw 32k / 131k | 14,3 / 76 s | 14,4 / 76 s | 14,5 / 78 s |
| Chat totaal, 1 / 4 / 8 gebruikers | 36 / 84 / 139 | 37 / 85 / 132 | 36 / 53 / – |
| RAG totaal, 1 / 4 / 8 gebruikers | 19 / 20 / 25 | 18 / 21 / 24 | 24 / 17 / – |
| Gemiddelde acceptatielengte | | | ~3,0 (2,4–3,9) |
| Slots (`--max-num-seqs`) | 8 | 8 | 4 |

- Het checkpointformaat maakt voor snelheid en kwaliteit geen verschil.
- **DSpark** maakt één gebruiker 20–50% sneller, maar vier gelijktijdige gebruikers trager (53 tegen 85 t/s).
- 1Cat meldt 73,5 t/s zonder speculatie op 8 GPU's (PR #344); wij halen 33. 1Cat mat op **één** machine met 8 GPU's. Bij ons
  gaat elke token over de 100G-link tussen de pipeline-stappen (NCCL 7 GB/s). Dat is de waarschijnlijkste verklaring, niet bewezen.

**Context boven 262k**

| Venster / geheugen | KV-capaciteit | Verzoek | Resultaat |
|---|---|---|---|
| 512k / 0.97 | 1,85M tokens | ~440k | HTTP 500: CUDA OOM in de sparse-attention-indexer bij prefill (187 MiB vrij) |
| 1M / 0.97 | 2,0M tokens | ~440k / ~860k | HTTP 500 na 45 min / server weg |
| **512k / 0.90** | 1,16M tokens | **505.147 tokens** | **5/5, 11,5 min tot eerste token** |

1M is na de geheugenfix niet opnieuw getest.

### Qwen3.8-27B + DFlash2 op één node (c4130-2), 1Cat 1.5.4

| | Productie (oude build) | 1.5.4, productie-instellingen, 262k | 1.5.4, YaRN, **1M-venster** |
|---|---|---|---|
| KV-capaciteit | | 1,6M tokens | 2,0M tokens |
| Chat totaal, 1 / 4 / 8 / 16 gebruikers | ~190 bij 10–20 (okt.) | 105 / 248 / 246 / 248 | 107 / 246 / 249 / 246 |
| RAG totaal, 1 / 4 / 16 gebruikers | ~90 | 81 / 100 / 104 | 66 / 81 / 77 |
| Eerste token, nieuw 4k / 32k / 131k | 1,0 / 8,0 / 46 s | 1,0 / 7,4 / 41 s | 0,9 / **20,8 / 277 s** |
| Prefill 131k | 2.796 t/s | 3.126 t/s | **462 t/s** |
| Praktijktest: eerste batch (~190k tokens) | 80–123 s | 69 s | **589 s** |
| Praktijktest Python / Java | 30/30, 28/30 | 30/30, 28/30 | 30/30, 29/30 |
| Naalden ~440k (506.217 tokens) | | | **5/5, 68 min** |
| Naalden ~860k | | | niet klaar binnen de client-timeout van 2 uur |
| Vervolgvraag, 422k-document | | | eerste vraag 50 min, vervolgvraag **56 s** |

- De productiekolom komt uit losse verzoeken naar de live server (26-11, met de belasting van dat moment) en de
  gelijktijdigheidstest van 11 oktober.
- **1.5.4 met de productie-instellingen** levert ~248 t/s totaal bij 4–16 gebruikers. Met 4 slots verzadigt het bij 4.
  Korte prompts lopen iets sneller dan op de huidige productiebuild, bij gelijke kwaliteit.
- **YaRN met een 1M-venster** kost niets op korte chat en het model haalt nog 5/5 bij 506k. Maar **het inlezen is 3–7×
  trager** zodra het venster groter is dan 262k, en dat raakt juist grote invoer. Alle SM70-versnellingspaden staan aan
  (`/v1/sm70/acceleration`); de long-context-route logt `capability=262144`. 1Cat PR #1425 mat met een 1M-venster alleen decode.

### Referentie: modellen op één node (c4140, 1Cat 1.5.2)

Deze runs vallen buiten de scope (één node), maar staan in de data.

| | Chat totaal 1 / 4 / 8 (16 / 64) | Decode 1 gebruiker 32k | Praktijktest Python / Java |
|---|---|---|---|
| Qwen3.8-27B zonder drafter, 64 slots, 0.90 | 52 / 127 / – (352 / **602**) | 105 | 30/30, 28/30 |
| Qwen3.8-Flash-Next, geen speculatie | 90 / 207 / 350 | 92 | 30/30, 29/30 |
| Qwen3.8-Flash-Next, MTP4 | 105 / 225 / 330 | 121 | 30/30, 29/30 |

Flash-Next accepteert in 1.5.2 alleen MTP als speculatie (DFlash2 geweigerd). Een 512k- of 1M-venster paste met
`--gpu-memory-utilization 0.89` niet (2,2 GiB KV beschikbaar, 3,0 / 5,8 GiB nodig).

## 7. Stand tegenover de criteria

| Criterium | V4-Flash, 2 nodes | Qwen 27B + YaRN 1M, 1 node |
|---|---|---|
| 1 Context > 262k | ✅ 5/5 bij 505k (11,5 min); 1M niet opnieuw getest | ✅ 5/5 bij 506k (68 min); ❌ 860k niet binnen 2 uur |
| 2 Kwaliteit | ✅ Java 30/30, de hoogste score | ✅ Java 29/30 |
| 3 Snelheid | ❌ 34–48 t/s voor één gebruiker, ~130 t/s totaal | ✅ korte chat; ❌ inlezen van lange invoer |
| 4 Scope | ✅ | ❌ (één node) |

**Conclusie**

1. **Het grotere model is slimmer en kan 512k, maar is over twee machines te traag** voor productie. Met deze chassis
   (4 SXM2-sloten elk) is één machine met 8 GPU's niet te maken.
2. **Een groter venster voor het productiemodel is technisch mogelijk op één node.** De tweede machine is daarvoor niet nodig,
   maar 1Cat leest boven 262k nu 3–7× trager in. Dat moet eerst opgelost worden.
3. **Los van het experiment:** 1.5.4 met de huidige productie-instellingen is een veilige verbetering voor productie.

## 8. Meetfouten en hoe ze gevonden zijn

| # | Fout | Gevolg | Hoe gevonden | Oplossing |
|---|---|---|---|---|
| 1 | `flashnext-node.sh` niet naar c4140 gekopieerd | 5 Flash-Next-configuraties faalden in 13 s | startlogs: *No such file or directory* | script kopiëren en controleren vóór de run |
| 2 | `model-node.sh` op de nodes was een oudere kopie | alle "DSpark"-runs van de nachtrun draaiden **zonder** speculatie | engine-log: `speculative_config=None` | md5 van het script vergelijken; vóór het meten in `docker inspect` checken dat `--speculative-config` erin zit |
| 3 | Scorer van de praktijktest | V4-Flash Java 20/30 en 10/30 in plaats van 30/30 | antwoorden naast elkaar: inhoud gelijk, vorm `N: 1: …` | parser accepteert dat voorvoegsel; alles herscoord |
| 4 | Geheugen 0.97 bij 512k | 440k-verzoek: HTTP 500 | serverlog continu meeschrijven: OOM in de indexer | 0.90 |
| 5 | DSpark-drafter | start niet | log per node | `kv_cache_dtype: fp8_e4m3`; officieel checkpoint (NVFP4-drafter-MoE 4096/2048/256/6 niet gevalideerd in 1Cat); graphs tot 32 tokens en 4 slots (stap 2 gebruikte 8,3 GB aan CUDA-graphs) |
| 6 | Qwen 27B + DFlash2 op c4140, 0.90 en 64 slots | OOM bij opstarten (drafter-warmup vroeg 2,3 GiB) | serverlog | vervangen door de 1.5.4-test met productie-instellingen |
| 7 | Wachtende sessie | hing na afloop van de nachtrun | `pgrep -f "bash ./overnight.sh"` vond zichzelf | wachten op procesnummer, niet op commandotekst |

## 9. Open punten

- **1Cat melden:** prefill boven 262k met YaRN is 3–7× trager (131k: 462 tegen 3.126 t/s), met deze meetgegevens.
- **1M voor V4-Flash** opnieuw testen met geheugen 0.90.
- **860k voor Qwen** met een langere client-timeout; de server is mogelijk wel klaar gekomen.
- **Gelijkheid:** met DSpark waren 1 van 4 antwoorden bij temperatuur 0 tekengelijk aan zonder. Speculatie hoort de verdeling
  niet te veranderen; de praktijktest liet geen kwaliteitsverlies zien. Nog niet onderzocht.
- **Productie naar 1.5.4:** eerst meten op de c4130 zelf (eigen klokken en belasting).

## 10. Reproduceren

| Bestand | Doel |
|---|---|
| [scripts/testplan/model-node.sh](scripts/testplan/model-node.sh) | 1Cat over twee nodes (PP2×TP4), met `SPECFILE` en `COMPFILE` |
| [scripts/testplan/qwen-prd-node.sh](scripts/testplan/qwen-prd-node.sh) | Qwen 27B met productie-instellingen, optioneel YaRN 1M |
| [scripts/testplan/qwen-node.sh](scripts/testplan/qwen-node.sh), [flashnext-node.sh](scripts/testplan/flashnext-node.sh) | single-node referenties |
| [scripts/testplan/overnight.sh](scripts/testplan/overnight.sh), [step1c.sh](scripts/testplan/step1c.sh), [qwen1m.sh](scripts/testplan/qwen1m.sh) | onbewaakte runs zoals uitgevoerd (IP-adressen vervangen door plaatshouders) |
| [scripts/bench_repo.py](scripts/bench_repo.py), [followup.py](scripts/followup.py), [lossless.py](scripts/lossless.py) | nieuwe tests |
| [scripts/multinode/Dockerfile.1cat154-rdma](scripts/multinode/Dockerfile.1cat154-rdma) | 1Cat 1.5.4-image met RDMA |

De corpora en vragen van de praktijktest zijn niet gepubliceerd: ze bevatten deels code uit privé-repo's.

## 11. Vervolg 27 november: Qwen3.8-Flash-Next over twee nodes

Flash-Next was alleen op één node gemeten. 1Cat 1.5.4 ondersteunt voor dit model ook pipeline-parallel (voorwaarde: alle
PLE-lagen op de eerste node; hier alleen laag 2).

**Opstelling:** `Qwen3.8-Flash-Next` NVFP4 + MTP4, PP2×TP4 over RoCE, image `1cat154-rdma:local`, `--max-model-len 1048576`
(YaRN ×4), 4 slots, `--max-num-batched-tokens 4096`, geheugen 0.89, KV-historie in host-RAM (`qsa_host_kv`). KV-capaciteit
1.661.709 tokens. Data: [`results/2026-11-27-flashnext-2node/`](results/2026-11-27-flashnext-2node/).

| | Flash-Next, 2 nodes, 1M | Qwen 27B + DFlash2 (eerdere metingen) |
|---|---|---|
| 43-puntsbatterij | **41/43** (zware 4, long-ctx 6, betrouwb. 5, tools 4, kennis 12, rekenen 10) | 39/43 (productie, oktober) |
| Praktijktest Python / Java | **30/30 / 30/30** | 30/30 / 28/30 (1.5.4, 262k) |
| Eerste batch praktijktest (~189k tokens) | **25 s** | 69 s |
| Sweep 5/5 | tot 253k | tot 253k |
| Naalden 506.217 tokens | **5/5 in 119 s** | 5/5 in 68 min (YaRN 1M, 1 node) |
| Naalden 988.853 tokens | **5/5 in 357 s** | niet klaar binnen 2 uur |
| Eerste token, nieuw 32k / 131k | **3,5 / 15,0 s** | 7,4 / 40,9 s (262k) |
| Decode, 1 gebruiker, 4k / 32k / 131k | 114 / 109 / 127 t/s | 100 / – / 96 t/s |
| Chat totaal 1 / 4 / 8 / 16 | 102 / **301 / 279 / 289** | 105 / 248 / 246 / 248 (262k) |
| RAG ~10k totaal 1 / 4 / 8 / 16 | 90 / **140 / 178 / 158** | 81 / 100 / 105 / 104 (262k) |
| GPU's | 8 | 4 |

**Kanttekeningen**
- De 27B-kolom is niet opnieuw gemeten. Op code is DFlash2 sneller (350–390 t/s in oktober; Flash-Next ~215 t/s in een
  losse, andere prompt).
- Elke kwaliteitstoets is één run. YaRN geldt ook voor korte prompts.
- Niet getest: meerdere lange verzoeken tegelijk, en prefix-hergebruik bij een vervolgvraag.
- De server waarschuwt dat prefill boven `qsa_host_kv_hot_tokens` (32768) superlineair wordt; bij 1M gaf dat 357 s.

**Meetfout:** `bench_vllm_speed.py` gebruikte bij elke run dezelfde prompts. Een tweede run raakte de prefix-cache en
meldde 80k–207k t/s "koude" prefill. Het script maakt de prompts nu uniek per run; bovenstaande cijfers zijn daarna gemeten.

**Als service:** [scripts/multinode/flashnext-service/](scripts/multinode/flashnext-service/). Beide helften moeten samen
starten en bij uitval samen herstarten. Gereed na ~5 min; herstel na uitval van één helft 6,5 min; reboot nog niet getest.
Aanvulling 28 november: reboot getest; c4130-2 gereed na 7,5 min (één keer), c4140 na 9,5–10 min (twee keer). Op c4140
was daarvoor een maatregel nodig tegen een kernel panic door de onboard Intel X710 bij het afsluiten.

**Stand tegenover de criteria:** context ✅ (5/5 bij 989k), kwaliteit ✅, snelheid ✅ ten opzichte van de 27B-metingen
behalve code, scope ✅ voor vensters boven 262k (bij 262k volstaat één node, zie hoofdstuk 3).
