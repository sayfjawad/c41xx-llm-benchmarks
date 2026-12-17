# DeepSeek-V4.1-Flash-1214 (GGUF) op c4140 + c4140-2: journaal

Live journaal van de test (gestart 2026-12-17). Elke stap, elk probleem en elk resultaat komt hier, op het moment dat
het gebeurt. Cijfers zijn **gemeten** tenzij er **schatting** staat. Lessen staan onderaan in *Do's en don'ts*.

## Doel

Het nieuwste DeepSeek-model, [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
draaien op de twee C4140's (8× V100-SXM2-32GB = 256 GB VRAM). Wens van Sayf: **zoveel mogelijk in VRAM, verdeeld over
beide machines**; wat niet past mag naar het RAM. Daarna snelheid en kwaliteit meten.

## Het model

| | |
|---|---|
| Architectuur | `DeepseekV41ForCausalLM` (`deepseek_v41`), MoE, 40 lagen, 384 routed experts + 1 shared, 6 actief per token, vision-encoder, 3 MTP-lagen (DSpark) |
| Grootte | **763B parameters**, origineel ~510 GB (FP8 dense + FP4 experts) |
| Context | 1M (max_position_embeddings 1.048.576) |
| Past origineel? | **Nee.** 510 GB tegen 256 GB VRAM. Ook een officiële NVFP4 (~430 GB) past niet. |

Gekozen: **unsloth GGUF** (meest gedownloade quant). Groottes (gemeten uit de HF-boom):

| Quant | Grootte | Inschatting |
|---|---|---|
| UD-IQ1_S | 233 GB | past net in VRAM, weinig ruimte voor KV; kwaliteit 1-bit |
| UD-IQ1_M | 250 GB | past niet met marge |
| **UD-IQ2_XXS** | **300 GB** | **eerste keus**: ~210–220 GB in VRAM, rest van de experts in RAM |
| UD-Q2_K_XL | 335 GB | later, als IQ2_XXS goed werkt |
| UD-IQ3_XXS en hoger | 395 GB+ | grotendeels RAM, waarschijnlijk te traag |

Runtime: **llama.cpp** (RPC over de 100G-link + `--fit`/`--n-cpu-moe` voor experts in RAM). 1Cat-vLLM valt af: geen
GGUF voor deze architectuur en het model past niet als NVFP4.

## Uitgangssituatie hardware

| | c4140 (rank 0, 10.77.77.1) | c4140-2 (rank 1, 10.77.77.2) |
|---|---|---|
| CPU | 2× Gold 6138 (40 cores), AVX-512, geen AMX | 2× Gold 6152 (44 cores), AVX-512 |
| RAM | 310 GB, 10× 32 GB (A1–A5/B1–B5 = 5 van 6 kanalen per socket), **nooit gememtest** | 251 GB, 8× 32 GB (4 van 6 kanalen) |
| GPU | 4× V100-SXM2-32GB | 4× V100-SXM2-32GB |
| Data | NVMe `/data` 1,9 TB (697 GB vrij) | RAID0 `/data` 954 GB (508 GB vrij) |
| Link | 100G DAC, MTU 9000 | idem |

Gevolg: de experts die naar het RAM moeten, gaan naar **c4140** (meer RAM, meer kanalen).

## Tijdlijn

### 2026-12-17

1. **Aanzetten via iDRAC.** Beide stonden uit. Redfish `POST …/ComputerSystem.Reset {"ResetType":"On"}` op
   `192.168.50.217` (c4140) en `192.168.50.128` (c4140-2): HTTP 204. POST duurde lang (geheugentraining, iDRAC
   `BootProgress = SMM initialization`), daarna `OSRunning`.
2. **Quant-keuze** (zie boven). Sayf: "uiteraard niet het grote model, maar een quant"; zoveel mogelijk in VRAM.
3. **Download UD-IQ2_XXS** naar `c4140:/data/models/DeepSeek-V4.1-Flash-1214-GGUF/` met `hf download` uit
   `/data/vllm-venv` (`HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_HIGH_PERFORMANCE=1`). Snelheid 80–120 MB/s (gemeten),
   300 GB ≈ 45–60 min.
4. **GPU's bleken bezet na de boot.**
   - `brain-gpu0..3` op c4140-2: Deck Studio llama-server-workers (Qwen3.8-27B Q4_K_M), `restart=unless-stopped`,
     dus na elke boot weer actief, ~22 GB per GPU.
   - `mnserve` op beide nodes: Qwen3.8-Flash-Next-NVFP4 PP2×TP4 (1Cat 1.5.4).
   - Met akkoord van Sayf gestopt. **Probleem:** `docker stop mnserve` werd binnen een minuut ongedaan gemaakt.
     **Oorzaak:** `mnserve.service` (systemd, op c4140) draait een supervisor die elke ~15 s beide containers
     controleert en herstart. **Oplossing:** `sudo systemctl stop mnserve` op c4140 (ExecStopPost stopt beide nodes).
5. **llama.cpp bouwen.** Oude build op c4140 was van 2026-10-09 en kent `deepseek_v41` niet. Master `26c4f74c`
   (2026-12-16) heeft wel ondersteuning (`llama-kv-cache-dsv4.cpp`, `dsv4-hc.cu`, `lightning-indexer.cu`).
   - **Probleem 1:** target `rpc-server` bestaat niet meer. Heet nu **`ggml-rpc-server`**.
   - **Probleem 2 (c4140, host-build):** `nvcc 12.4` + host-gcc 13 faalt op
     `amxtileintrin.h: __builtin_ia32_ldtilecfg is undefined` (in `internal-ops.cu`, via `immintrin.h`).
     `-DGGML_NATIVE=OFF` lost het **niet** op; het is de gcc-13-header, niet `-march=native`.
   - **Probleem 3 (c4140-2, container-build):** compileren lukt in `nvidia/cuda:12.4.1-devel-ubuntu22.04`
     (gcc 11), maar de link faalt zonder `libcuda.so.1`. **Oplossing:** container met `--gpus all` (of de stub uit
     `build-llamacpp-rpc.sh`).
   - **Uiteindelijk:** één build in de container op c4140-2 (`/data/llama.cpp-dsv41/build-docker/bin`), de binaries
     via de 100G-link naar `c4140:/data/llama.cpp-dsv41-bin` gekopieerd. Beide nodes draaien llama.cpp in hetzelfde
     CUDA-image. `llama-server --list-devices` ziet 4× V100 op c4140.
6. **Controle vooraf (lessen uit eerdere journaals toegepast):**
   - k3s: **beide nodes gecordoned** (`kubectl --context k3s-multicode cordon c4140 c4140-2`), zoals in het testplan.
     Er draaiden geen GPU-pods.
   - **Valkuil:** de standaard kubectl-context op hp-z8 is `odp-aks-p-001` (Eneco PRD). Alleen read-only
     opvragingen gingen daarheen. Altijd `--context k3s-multicode` meegeven.
   - `rafaat/temp-watchdog` (DaemonSet) leest alleen CPU-pakkettemperatuur en schaalt rafaat-Deployments af bij
     ≥80 °C. Raakt deze test niet, maar bevestigt: bij expert-offload is de **CPU** het warmterisico.
   - ECC-tellers c4140: 0 CE / 0 UE. SEL: inlet-temperatuurwaarschuwing op 2026-12-14 tijdens de Deck Studio-batch.
   - DSV4-CUDA-code heeft geen sm_80+-guards. **Onbekend:** of FlashAttention voor DeepSeeks MLA-kopmaat op Volta
     een kernel heeft. Daarom start met `-fa auto` en het log lezen.
7. **Scripts** (deze repo, `scripts/multinode/`): `dsv41-rpc-worker.sh` (c4140-2), `dsv41-server.sh` (c4140),
   `dsv41-tempguard.sh` (hp-z8: GPU of CPU ≥85 °C twee keer achter elkaar → beide containers weg).

8. **Download klaar** (03:19): 6 delen, 300.475.475.709 bytes, gelijk aan de grootte op Hugging Face. Deel 6 is
   135 GB. Gemiddeld ~100 MB/s.
9. **Start run 1** (UD-IQ2_XXS, ctx 32k, `--fit on --fit-target 1536`, `-fa auto`, `-ctk/-ctv q8_0`):
   - RPC-worker op c4140-2 draait: 4× V100 aangeboden, luistert alleen op `10.77.77.2:50052`, transport TCP.
   - Temperatuurbewaking gestart en **op verzoek van Sayf weer gestopt** ("ik accepteer dat de temperatuur kan
     oplopen"). Er is in deze test dus géén automatische noodstop op temperatuur.
   - llama-server waarschuwt: `/proc/sys/kernel/numa_balancing is enabled` (kan prestaties schaden bij CPU-offload);
     nog niet aangepast, eerst zien of het laadt.

10. **Laden gaat traag over RPC/TCP.** Het hele GGUF staat na ~2 min in de page cache (301 GB), daarna stuurt
    llama-server het deel voor c4140-2 over de link met **~260 MB/s** (gemeten op `enp94s0np0` tx). Er staan
    ~74 GB op c4140-2 na 3 min. Het log zegt niets tijdens het laden (verbosity 3): voortgang alleen via
    `nvidia-smi`, `/proc/<pid>/io` en de tx-teller van de 100G-NIC.
11. **Vraag Sayf: gebruiken we de Mellanox-100G met RDMA?** Antwoord: wel de 100G-link (`10.77.77.0/30`), **niet
    RDMA**. De worker meldt `transport : TCP`. llama.cpp heeft sinds kort een Linux-RDMA-transport
    (`GGML_RPC_RDMA`, ibverbs + `rdma_cm`, chunks van 256 KiB, auto-negotiatie bij de HELLO-handshake). Dat gaat
    **alleen aan als `libibverbs` er bij het bouwen is**; het CUDA-image heeft die niet, dus onze build is TCP-only.
    `rdma_cm` zoekt de GID zelf op via het IP, dus het probleem met de verschuivende GID-index (Flash-Next-service,
    2026-11-28) speelt hier niet.
    - Actie: tweede build `build-rdma` (zelfde commit) met `libibverbs-dev librdmacm-dev` en `-DGGML_RPC_RDMA=ON`.
      Runtime-eisen in de container (zelfde als 1Cat/RoCE): `--device /dev/infiniband`, `--ulimit memlock=-1`,
      `--cap-add IPC_LOCK`, mlx5-provider (`ibverbs-providers`) in het image.
    - Plan: eerst TCP volledig meten (baseline), dan RDMA, en laadtijd + t/s naast elkaar zetten.

12. **Run 1 geladen en gemeten** (03:28 klaar; laden ~8 min, vooral de RPC-overdracht):

    | Meting (run 1: TCP, `--fit on --fit-target 1536`, ctx 32k) | Waarde |
    |---|---|
    | Laadtijd | ~8 min |
    | VRAM gebruikt | ~167 van 256 GB (c4140 22/24/24/19 GB, c4140-2 19/17/20/21 GB) |
    | Decode | **18,9–19,1 t/s** (gemeten, thinking aan en uit) |
    | Prefill 5.063 tokens | **430 t/s**, 12 s tot eerste token |
    | Prefill 20.257 tokens | **346 t/s**, 59 s tot eerste token |
    | GPU-belasting tijdens decode | 5–8 % (de CPU/RAM-kant bepaalt het tempo) |
    | Kwaliteit (rooktest) | correct, coherent Nederlands antwoord (Amsterdam/Den Haag, 1588); denkt eerst ~1.500 tekens |

    - Sneller dan de schatting vooraf (8–15 t/s) en prefill veel beter dan `MOE-OFFLOAD.md` vreesde.
    - Waarschuwing in het log: `resolve_fused_ops: fused DeepSeek V4 HC pre not supported, set to disabled` (een
      laag valt op RPC1 terwijl zijn gefuseerde HC-pre-op op RPC0 staat). Kost mogelijk wat snelheid.
    - **`--fit` laat ~85–90 GB VRAM ongebruikt.** Het schuift experts per hele laag (~7 GB per laag bij dit model),
      verdeeld over 8 GPU's, plus een marge per apparaat. Opgemerkt door Sayf: "ik zie nog veel open ruimte in de VRAM".
13. **Volgende runs, één variabele per run:**
    - Run 2: zelfde `--fit`-verdeling, maar de **RDMA-build** (effect van RDMA los te zien, vooral laadtijd).
    - Run 3: RDMA + **handmatige verdeling** (`-ot` per laag naar een vaste GPU, elke kaart tot ~30 GB) zodat de
      CPU minder experts uit het RAM hoeft te lezen.
    - RDMA-runtime-image `llamacpp-rdma:local` op beide nodes (CUDA-image + `libibverbs1 librdmacm1
      ibverbs-providers rdma-core`). `ibv_devinfo` in de container: `mlx5_0`/`mlx5_1`, RoCE, PORT_ACTIVE.

14. **Mellanox-compatibiliteit gecontroleerd** (vraag Sayf: "ik heb zowel CX-4 als CX-5"):

    | | c4140 | c4140-2 |
    |---|---|---|
    | Kaart | ConnectX-5 (MT27800, `15b3:1017`), 1 poort | ConnectX-4 (MT27700, `15b3:1013`), 2 poorten |
    | Firmware | 16.30.1206 | 12.20.1010 (oud, ~2017) |
    | Driver | inbox `mlx5_core`, kernel 7.0.0-48 | inbox `mlx5_core`, kernel 7.0.0-42 |
    | MLNX_OFED | nee | nee |
    | 100G-link | `mlx5_0` = `enp94s0np0` | `mlx5_0` = `enp94s0f0np0` (tweede poort `mlx5_1` ook ACTIVE 100G) |
    | RoCE v2-GID | index 3, `::ffff:10.77.77.1` | index 3, `::ffff:10.77.77.2` |

    - Geen mix van driverstacks (beide inbox), beide RoCE v2, al bewezen samen via NCCL in de PP2×TP4-runs.
    - **Ruwe RDMA-test** (`ibv_rc_pingpong -d mlx5_0 -g 3 -s 1048576 -m 4096`, in `llamacpp-rdma:local`):
      **80,5 Gbit/s**, 208 µs per 1 MB-iteratie (gemeten). ~300× de 260 MB/s van RPC over TCP.
    - Aandachtspunten: oude CX-4-firmware, licht verschillende kernels, en de tweede actieve CX-4-poort (pas op met
      een vastgezet apparaat zoals `NCCL_IB_HCA`; `rdma_cm` kiest op IP en heeft er geen last van).
15. **Run 2 gestart** (03:35:07): RDMA-build, verder gelijk aan run 1. Worker meldt
    `transport : TCP (RDMA auto-negotiate enabled)`: de verbinding begint op TCP en schakelt bij de handshake over.

16. **Run 2 resultaat:** worker logt `RDMA probed: dev=mlx5_0 gid=3 RoCEv2` en `RDMA activated … mtu=4096`.

    | | Run 1 (TCP) | Run 2 (RDMA) |
    |---|---|---|
    | Laadtijd | ~8 min | 4 min 10 s (*vooral door de RPC-cache van run 1, niet door RDMA*) |
    | Decode | 18,9 t/s | **24,0–24,5 t/s (+27 %)** |
    | Prefill 5.063 tok | 430 t/s | 431 t/s |
    | Prefill 20.257 tok | 346 t/s | 360 t/s |

    Uitvoer identiek (zelfde 423 tokens bij temperatuur 0), dus puur transportwinst. Decode stuurt per token kleine
    activaties over de link: daar telt latency, en RDMA wint precies daar. Prefill is rekenwerk en verandert nauwelijks.
    - Valkuil bij vergelijken: de RPC-cache (`-c`) maakt de tweede laadtijd korter, los van de transportlaag. Laadtijd
      eerlijk vergelijken vraagt een lege cache.

17. **Correctie: er staan géén experts in het RAM.** Analyse van de GGUF (`gguf-layer-sizes.py`, gemeten):
    - De 40 lagen samen: **164 GB** (157 GB experts + 7 GB attention/norm/router). Experts per laag 2,9–4,6 GB.
    - **`per_layer_token_embd.weight` = 135 GB** (Q5_K, 768.022.850 × 256): de **Engram**-n-gramtabel van V4.1.
      Dat is een opzoektabel (per token een paar rijen), en llama.cpp houdt hem in het RAM, net als `token_embd`.
      In de quant staat hij volledig in het laatste deel (deel 6, 135,2 GB).
    - Dus: alle lagen inclusief alle experts stonden al in VRAM (164 GB + KV + buffers ≈ 167 GB gemeten). De
      "ongebruikte" VRAM kan de snelheid niet verbeteren door experts te verplaatsen: er valt niets te verplaatsen.
    - **Mijn eerdere uitleg aan Sayf (130–140 GB experts in het RAM, 25–30 t/s door VRAM te vullen) was fout.** Ik had
      het aangenomen uit de totale grootte en de ongebruikte VRAM, zonder de tensoren te bekijken.
    - Waarom de GPU's maar 5–8 % doen: llama.cpp's layer-split draait de lagen na elkaar over 8 GPU's (elk hooguit
      ~1/8 van de tijd bezig) en elke token gaat over de RPC-link. Daarom gaf RDMA (latency) +27 %.
18. **Wat de vrije VRAM wél kan doen.** Laatste deel = Engram-tabel (uit de HF-lijst; voor IQ2_XXS bevestigd):

    | Quant | Totaal | Engram (RAM) | Lagen (VRAM) | Past? |
    |---|---|---|---|---|
    | UD-IQ2_XXS | 300 GB | 135 GB | 165 GB | ja, ~85 GB over |
    | **UD-Q2_K_XL** | 335 GB | 135 GB | **200 GB** | **ja**, ~50 GB over voor KV/buffers |
    | UD-IQ3_XXS | 395 GB | 161 GB | 234 GB | net, weinig ruimte voor KV |
    | UD-IQ3_S | 424 GB | 161 GB | 262 GB | nee |

    - Besluit: **UD-Q2_K_XL downloaden** (03:47; door Sayf eerder goedgekeurd als optie 3). Verwachting: betere
      kwaliteit bij ongeveer dezelfde snelheid, omdat alles in VRAM blijft.
    - Intussen test: `-sm tensor` (lagen over GPU's verdelen zodat ze tegelijk rekenen) op de huidige quant.

19. **Run 3: `-sm tensor` (RDMA, verder gelijk) — mislukt als versnelling.**
    - `--fit` werkt niet in deze modus: `llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort`; het
      model laadt dan zonder fit (alle 8 GPU's gelijk, ~22 GB elk). Laadtijd 8 min 45 s.
    - **Decode ~0,63 t/s** (gemeten via `n_decode_total`: 19 stappen in 30 s), tegen 24 t/s met layer-split: ~38×
      trager. GPU's op 1 %, één CPU-thread op ~100 %. Elke laag vraagt nu synchronisatie over alle 8 GPU's, ook de 4
      achter de RPC-link.
    - Uitvoer bij temperatuur 0 is **anders** dan bij layer-split (na 452 tokens nog niet klaar, layer-split stopt
      op 423): de rekenvolgorde verandert.
    - Afgebroken na ~15 min, terug naar de run 2-instelling (layer-split + RDMA).

20. **Download UD-Q2_K_XL klaar** (tijdens de nacht): 7 delen, 334.793.555.357 bytes, gelijk aan HF.
21. **Besluit Sayf (ochtend):** "alleen een echt goede RDMA-test, geen tijd verspillen met TCP; doe de runs die
    ertoe doen." Vanaf hier alleen RDMA. Machines blijven in testtoestand tot Sayf anders zegt.
22. **Run 4 gestart** (05:59:47 UTC): UD-Q2_K_XL, RDMA, layer-split, `--fit on`, ctx 32k. Nieuw model, dus de
    RPC-cache is leeg voor deze tensoren: dit is de eerste eerlijke meting van laden over RDMA. Throughput wordt
    elke 15 s gelogd uit `mlx5_0/ports/1/counters/port_xmit_data` (×4 bytes).
    - Plan na het laden: rooktest (zelfde vraag als run 1/2), prefill 5k/20k, daarna de kwaliteitsbatterij
      (hard, longctx, notulen, tools, knowledge, math) met `BENCH_MAX_TOKENS=8000` (les C4140-NODES §5.6).
      De long-context-sweep slaan we over bij een 32k-venster: die gaat ervan uit dat thinking standaard uit staat
      op de server, en bij deze llama-server staat het aan.

23. **Meetfout: RoCE-verkeer is onzichtbaar in de gewone tellers.** Tijdens het laden van run 4 gaven
    `mlx5_0/ports/1/counters/port_xmit_data` en de netdev-`tx_bytes` op c4140 **0 MB/s**, terwijl de RPC-cache op
    c4140-2 groeide (148 → 158 GB) en de VRAM daar volliep tot 93,6 GB, en de worker twee RDMA-QP's actief meldde.
    RDMA omzeilt de kernel-netwerkstack, en op deze kaarten telt `port_xmit_data` het RoCE-verkeer niet mee. Ook de
    "0 MB/s" bij run 2 (toegeschreven aan de cache) is dus niet betrouwbaar. Meet RDMA-overdracht aan de
    **ontvangende kant** (groei van RPC-cache/VRAM) of met de `hw_counters` (`rx_write_requests` e.d.).
    - De overdracht naar c4140-2 was binnen ~2,5 min klaar (eerste meting op 15 s toonde al volle VRAM op c4140;
      bij de controle op ~4 min stond c4140-2 stil op 93,6 GB). Exacte RDMA-doorvoer: niet vastgelegd.
24. **Laden run 4 duurt langer door de page cache.** De page cache (310 GB RAM) zat vol met UD-IQ2_XXS; de nieuwe
    335 GB past er niet naast, dus llama-server leest van de NVMe (63 GB na ~4 min). Bij het vergelijken van laadtijden
    altijd vermelden of het model al in de page cache stond.
25. **Meting draait nu los van de laptop** (`dsv41-measure.sh run4-q2kxl-rdma`, `setsid nohup` op c4140):
    wacht op de server en doet dan rooktest, prefill en batterij. Voortgang:
    `/data/bench-run/dsv41-results/run4-q2kxl-rdma/progress.log`. Reden: Sayfs laptop valt geregeld uit.

26. **Run 4 resultaat (snelheid)** — geladen in 14 min 36 s (van NVMe, page cache niet warm):

    | | Run 2 (UD-IQ2_XXS, RDMA) | **Run 4 (UD-Q2_K_XL, RDMA)** |
    |---|---|---|
    | Decode | 24,0–24,5 t/s | **25,6–27,0 t/s** |
    | Prefill 5.063 tok | 431 t/s (12 s) | 436 t/s (12 s) |
    | Prefill 20.257 tok | 360 t/s (56 s) | 365 t/s (56 s) |
    | VRAM | ~167 GB | ~196 GB (c4140 25,8/27,6/26,8/22,2 GB; c4140-2 93,6 GB): alle lagen in VRAM |
    | Rooktest | correct, 423 tokens | correct en vollediger (noemt ook de koning), 237 tokens (korter redeneren) |

    - **Grotere quant, toch sneller.** Waarschijnlijke verklaring (niet bewezen): IQ2_XXS is een i-quant met
      zwaardere dequantisatie per gewicht (codeboeken), Q2_K een eenvoudige K-quant die op Volta (geen moderne
      int8-paden) goedkoper uit te pakken is. Zolang alles in VRAM past, kost meer bits hier geen snelheid.
    - Kwaliteitsbatterij gestart 06:15:56 UTC (duurt enkele uren).

27. **Run 4 kwaliteit: 41/43** (batterij 06:15:56–06:22:50 UTC, dus ~7 min, niet uren; korte antwoorden bij ~26 t/s).

    | Zwaar | Long-ctx | Betrouwb. | Tools | Kennis | Rekenen | **Totaal** |
    |---|---|---|---|---|---|---|
    | 4/4 | 6/6 | 5/5 | 4/4 | 12/14 | 10/10 | **41/43** |

    Ter vergelijking (zelfde batterij en scorer): Flash-Next 41/43, DeepSeek-V4-Flash NVFP4 40/43, Qwen3.8-27B 39/43.
    Ruwe resultaten: `results/dsv41/run4-q2kxl-rdma/`.
28. **De twee "fouten" zijn scorerfouten.** Het model antwoordde beide keren goed:
    - `muziek_1`: "Vier delen." De scorer eist `"deel"` in het antwoord, en het meervoud **"delen"** bevat dat niet
      (d-e-l-e-n). Juist antwoord afgekeurd.
    - `geografie_1`: "Calypso-diepte … ongeveer **5.267** meter". De scorer kent `5267` en `5 267`, niet de Nederlandse
      duizendtalpunt `5.267`.
    - Dus feitelijk **43/43**. Maar de fout is **systematisch**: in `results/` zijn 19 eerdere runs op dezelfde
      manier afgekeurd (o.a. DeepSeek-V4-Flash op beide vragen, Flash-Next, Qwen3.5-397B, GLM-5.3-Flash, Llama-3.3).
      De onderlinge vergelijking blijft eerlijk (iedereen met dezelfde scorer), maar alle absolute scores staan
      1–2 punten te laag.
    - **Niet zelf herberekend**: dat verandert het gepubliceerde dashboard. Voorstel aan Sayf: `bench_knowledge.py`
      repareren (`"delen"` en `5.267`/`5.270` accepteren) en alle bewaarde antwoorden opnieuw scoren.

29. **Run 5 gestart** (06:28 UTC): UD-Q2_K_XL, RDMA, **ctx 262.144**, server-standaard thinking uit
    (`--chat-template-kwargs '{"enable_thinking":false}'`, zodat de sweep geldig is; de batterij zet thinking per
    verzoek aan voor hard/kennis/rekenen). Meting: prefill 4k/32k/120k + volledige batterij met sweep
    8k/32k/64k/128k/220k (≈253k tokens). Eis uit `MODELKEUZE-256GB.md`: context ≥ 262k.
    - Te controleren na het laden: of `--fit` bij de grotere KV-cache lagen naar het RAM heeft geschoven (VRAM-totaal
      vergelijken met de ~196 GB van run 4); dat zou de decode-snelheid verlagen.

30. **Run 5 geladen** (06:37 UTC, ~8,5 min; page cache warm voor Q2_K_XL). `n_ctx_slot = 262144`.
    - VRAM: c4140 27,9/29,8/28,9/24,3 GB, c4140-2 27,1/22,8/24,4/30,5 GB = **~216 GB** (run 4: ~196 GB). De KV-cache
      voor 262k kost dus maar **~20 GB** (DeepSeeks gecomprimeerde CSA/HCA-attention); er zijn geen lagen naar het RAM
      geschoven.
    - Decode bij 5k-prompt **26,9 t/s** (gelijk aan run 4), prefill 5k 437 t/s. Rooktest zonder thinking: 85 tokens,
      correct.

31. **Run 5 lange-context-prefill** (prompts groter dan gevraagd door de tokenizer):

    | Prompt | Prefill | Tijd | Decode daarna |
    |---|---|---|---|
    | 5.063 tok | 437 t/s | 12 s | 26,9 t/s |
    | 40.521 tok | 277 t/s | 146 s | 24,2 t/s |
    | 151.960 tok | **115 t/s** | **22 min** | 24,5 t/s |

    - **Decode blijft ~24–27 t/s, ook bij 152k context**: de gecomprimeerde attention houdt de KV-leeskosten laag.
    - **Prefill is de zwakke plek**: bij 152k tokens 22 minuten wachten op het eerste token. Praktisch bruikbaar tot
      ~40k (2,5 min); daarboven alleen voor batch/achtergrondwerk.
    - Batterij met 262k context (thinking per verzoek): zwaar 4/4, long-ctx 6/6, tools 4/4, kennis 12/14 (dezelfde
      twee scorerfouten), rekenen 10/10. Notulen-score en sweep volgen.
    - 07:36 UTC: de wachtlus op de laptop is door Claude Code gestopt (geheugentekort op de laptop); de meting op
      c4140 loopt gewoon door. Bevestigt de do "metingen op de GPU-machine zelf draaien".

32. **Run 5 klaar** (08:37 UTC). Batterij **41/43** (feitelijk 43/43, zelfde scorerfouten), betrouwbaarheid 5/5,
    **sweep 5/5 op elke grootte tot 252.580 tokens**:

    | Sweep | Prompt | Prefill | Decode | Score |
    |---|---|---|---|---|
    | 8k | 10.109 | 401 t/s | 26,4 t/s | 5/5 |
    | 32k | 38.428 | 276 t/s | 26,6 t/s | 5/5 |
    | 64k | 75.989 | 189 t/s | 25,7 t/s | 5/5 |
    | 128k | 150.986 | 114 t/s | 23,2 t/s | 5/5 |
    | 220k | 252.580 | 74 t/s (~57 min) | 23,2 t/s | 5/5 |

    - VRAM bleef constant (~216 GB) over alle groottes: de KV-cache is vooraf volledig gereserveerd.
    - **Conclusie DSV4.1-Flash UD-Q2_K_XL op 8× V100 over RDMA:** volle 262k context, foutloos ophalen tot 252k,
      decode 23–27 t/s, kwaliteit gelijk aan onze beste modellen. Zwakte: prefill (74 t/s bij 252k).
    - Ruwe resultaten: `results/dsv41/run5-q2kxl-rdma-262k/`.

33. **Oordeel Sayf (2026-12-17): "mogelijk, maar niet praktisch".** Tijd tot het eerste token is te lang: 2,5 min
    bij 40k, 22 min bij 152k, ~57 min bij 253k. Decode (23–27 t/s) en kwaliteit (41/43) zijn goed, maar de prefill
    (74–437 t/s) maakt lange context onbruikbaar voor interactief werk.
    - Nog niet geprobeerd: grotere `-b`/`-ub` (standaard ubatch 512; GPU-belasting was maar 5–8%), en prefix-caching
      voor herhaalde vragen over hetzelfde document.

34. **Run 6: ubatch 512 → 2048** (zelfde Q2_K_XL, RDMA, 262k). `-ub 2048 -b 2048`:

    | Prompt | Run 5 (ub 512) | Run 6 (ub 2048) | Δ |
    |---|---|---|---|
    | 5k | 437 t/s (12 s) | 562 t/s (9 s) | **+28%** |
    | 40k | 277 t/s (146 s) | 319 t/s (127 s) | **+15%** |
    | 152k | 115 t/s (22 min) | 119 t/s (21 min) | +3% |

    - **ubatch helpt alleen kort/middel**: bij 152k is prefill volledig attention-gebonden; de GPU's zitten dan aan
      hun rekenplafond en een grotere batch doet niets meer. Bevestigt dat lange-context-prefill op V100 (geen FA2,
      geen BF16) tegen het hardware-plafond zit.
    - Decode zakte licht (24,0/23,4/22,0 tegen 26,9/24,2/24,5) — de grotere batch reserveert meer VRAM/registers.
    - **Do:** `-ub` groter helpt prefill tot ~40k context (+15–28%), daarna niet; meten per regime, niet één waarde.
    - **Do:** bij "GPU-belasting 5–8%" altijd eerst `nvidia-smi dmon` tijdens *prefill* kijken, niet tijdens decode —
      de twee regimes zijn anders gebonden.

*(vervolg: Strata-spike alleen op verzoek van Sayf; is single-node en kan de 2-node 763B niet versnellen)*

## Herstellen na de test

| Wat | Commando |
|---|---|
| Testcontainers weg | c4140: `sudo docker rm -f dsv41-server`; c4140-2: `docker rm -f dsv41-rpc` |
| mnserve terug | c4140: `sudo systemctl start mnserve` (gereed na ~5 min) |
| Deck Studio-workers terug | c4140-2: `docker start brain-gpu0 brain-gpu1 brain-gpu2 brain-gpu3` |
| k3s | `kubectl --context k3s-multicode uncordon c4140 c4140-2` |

## Do's en don'ts (wordt aangevuld)

**Do**
- Lees eerst de eerdere journaals (`C4140-NODES.md`, `MOE-OFFLOAD.md`, infra-landscape `runbooks/8xv100-multinode-*`).
- Bouw llama.cpp voor V100 in `nvidia/cuda:12.4.1-devel-ubuntu22.04` (gcc 11), met `CMAKE_CUDA_ARCHITECTURES=70`
  en `GGML_RPC=ON`; link met `--gpus all` of de libcuda-stub. Draai de binaries in hetzelfde image.
- Vrij de GPU's via de beheerder van de dienst: `systemctl stop mnserve`, niet `docker stop`.
- Cordon beide nodes in k3s voor een test, en geef altijd `--context k3s-multicode` mee.
- Bewaak GPU **en** CPU-temperatuur bij expert-offload.
- Bind `ggml-rpc-server` alleen aan het 100G-link-IP (geen authenticatie).
- Bouw llama.cpp-RPC **met RDMA** (`libibverbs-dev librdmacm-dev` in het build-image, `GGML_RPC_RDMA=ON`) en draai
  het in een image met `libibverbs1 librdmacm1 ibverbs-providers` + `--device /dev/infiniband --ulimit memlock=-1
  --cap-add IPC_LOCK`. Gemeten: decode +27 % (18,9 → 24,0 t/s) bij identieke uitvoer.
- Controleer de Mellanox-kaarten aan beide kanten (`/sys/class/infiniband/*`: fw, netdev, RoCE v2-GID) en doe een
  ruwe RDMA-test (`ibv_rc_pingpong -g 3`) voordat je een RDMA-pad vertrouwt. CX-5 ↔ CX-4 met inbox-drivers: 80 Gbit/s.

**Don't**
- Geen host-build met nvcc 12.4 op een systeem met gcc 13 (Ubuntu 26.04 op c4140).
- Niet vertrouwen op `docker stop` voor containers met een supervisor of `restart=unless-stopped`.
- Niet uitgaan van oude targetnamen: `rpc-server` → `ggml-rpc-server`.
- Niet aannemen waar een model "in het RAM" staat zonder de tensoren te bekijken. Lees de GGUF per tensor
  (`gguf-layer-sizes.py`) voordat je een VRAM/RAM-verdeling verklaart of een verbetering belooft. Bij V4.1 is
  135 GB van de 300 GB een opzoektabel (Engram), geen experts.
- RDMA-doorvoer niet meten met `port_xmit_data` of netdev-tellers: RoCE-verkeer staat daar niet in (gemeten 0 MB/s
  tijdens een echte overdracht). Meet aan de ontvangende kant of met `hw_counters`.
- Niet automatisch de kleinste quant kiezen: op V100 was UD-Q2_K_XL (335 GB) **sneller** dan UD-IQ2_XXS
  (300 GB), 26–27 tegen 24 t/s, zolang alle lagen in VRAM passen. Meet beide.
- Een "fout" in de batterij niet zomaar als modelfout boeken: lees het antwoord. Keyword-scorers struikelen over
  Nederlandse vormen (meervoud "delen", duizendtalpunt "5.267").
- Lange metingen niet vanaf de laptop laten lopen: start ze met `setsid nohup` op de GPU-machine zelf en schrijf
  alles naar `/data/bench-run/...` (de laptop valt geregeld uit).
- Geen `-sm tensor` over llama.cpp-RPC: ~38× trager dan `-sm layer` (0,63 tegen 24 t/s), en `--fit` werkt er niet
  mee. Over twee machines blijft layer-split de enige zinnige modus.
- Niet aannemen dat "over de 100G-link" ook RDMA betekent: controleer de `transport`-regel van `ggml-rpc-server`.
  Een build zonder `libibverbs-dev` is stilletjes TCP-only.
