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

*(vervolg: eerste start, VRAM/RAM-verdeling, snelheid, kwaliteit)*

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

**Don't**
- Geen host-build met nvcc 12.4 op een systeem met gcc 13 (Ubuntu 26.04 op c4140).
- Niet vertrouwen op `docker stop` voor containers met een supervisor of `restart=unless-stopped`.
- Niet uitgaan van oude targetnamen: `rpc-server` → `ggml-rpc-server`.
