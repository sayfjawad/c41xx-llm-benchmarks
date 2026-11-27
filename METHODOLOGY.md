# METHODOLOGY — C41xx LLM Benchmark Suite

Universele, reproduceerbare benchmark voor lokale LLM's. Draait op elke machine met [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (CUDA, Metal, Vulkan, CPU). Alle tests zijn **geautomatiseerd gescoord** — geen handmatige beoordeling nodig.

## Testcategorieën

### 1. ⚡ Snelheid (`llama-bench`)

**Wat:** Pure hardware+software throughput. Prompt processing (pp512) en generatie (tg128) tokens/seconde.

**Commando:** `llama-bench -m <model>.gguf -ngl 999`

**Wat het meet:** Bandbreedte-efficiëntie. MoE vs dense op geheugenbandbreedte-gelimiteerde hardware.

---

### 2. 🧩 Zware taken (4 tests)

**Script:** `bench_hard.py`

#### 2a. Multi-stap rekenen (`hard_reasoning`)

**Prompt:**
> Drie ploegen werken aan een sorteercentrum, allemaal van 08:00 tot 16:00 (behalve waar anders vermeld).
> - Ploeg 1 verwerkt 120 pakketten per uur gedurende de eerste 3 uur, daarna neemt de snelheid af naar 90 pakketten per uur voor de resterende tijd.
> - Ploeg 2 verwerkt constant 100 pakketten per uur, maar heeft na 5 uur werken een pauze van 45 minuten waarin niet wordt verwerkt.
> - Ploeg 3 begint pas om 10:00 (2 uur later dan de andere ploegen) en verwerkt vanaf dat moment 110 pakketten per uur, tot 16:00.
>
> Hoeveel pakketten zijn er in totaal door de drie ploegen samen verwerkt om 16:00?

**Antwoord:** 2195

**Berekening:**
- Ploeg 1: 3×120 + 5×90 = 360 + 450 = 810
- Ploeg 2: 8×100 = 800, min 45 minuten pauze na 5 uur → 800 - 75 = 725
- Ploeg 3: 6×110 = 660
- Totaal: 810 + 725 + 660 = 2195

**Auto-scoring:** zoekt `EINDANTWOORD:` gevolgd door een getal, vergelijkt met 2195.

#### 2b. LRU-cache implementatie (`hard_coding`)

**Prompt:** Implementeer een Python `LRUCache` klasse met `get(key)` en `put(key, value)`, beide O(1).

**Auto-scoring:** Checkt op aanwezigheid van `class LRUCache` en `OrderedDict` in de output.

#### 2c. Notulen-structurering (`scribr_notulen`)

**Prompt:** Een ~7.5K-token raadsvergaderingstranscript omzetten naar gestructureerde notulen met `## Besluiten`, `## Actiepunten`, `## Openstaande vragen`.

**Transcript:** Fictieve gemeenteraadsvergadering (ingebed in `bench_hard.py` regels 20-43).

**Auto-scoring:** Checkt of alle 3 de verplichte headers in het antwoord voorkomen.

#### 2d. Strikte JSON-instructies (`strict_instructions`)

**Prompt:** Beoordeel een productiedeviatie-rapport en geef JSON terug met 4 velden: `samenvatting` (max 30 woorden), `kernwoorden` (exact 5), `risico_score` (float 0.0-1.0, 2 decimalen), `vereist_escalatie` (boolean).

**Auto-scoring:** Parseert antwoord als JSON (stript markdown fences), valideert alle 4 velden + constraints.

---

### 3. 📄 Long-context (6 needles)

**Script:** `bench_longctx.py` + `long_transcript.py` (data)

**Transcript:** ~8.000 tokens, fictieve tweedaagse strategieconferentie van "Meridian Logistics Group" + 5 appendices.

**6 needles:**

| # | Vraag | Verwacht antwoord (keywords) | Positie |
|---|---|---|---|
| 1 | Budget ERP-project PRJ-2247, wat dekt het NIET? | 487.300, maatwerk | vroeg |
| 2 | Nieuwe hoofd Inkoop per 1 sept + voorganger? | Fatima El Ouazzani, Robert Dijkhuis | vroeg-midden |
| 3 | Deadline CRM-migratie + vervallen korting? | 15 november, 12 procent | midden |
| 4 | Ziekteverzuim daling sinds hybride werken? | 6,8, 4,3 | midden-laat |
| 5 | Stemverhouding kantoorlocatie Utrecht + voorwaarde? | 9, 3, 5 jaar | laat |
| 6 | Actiehouder juridische toets huurcontract + deadline? | Bas Kremer, 20 december | zeer laat |

**Auto-scoring:** Keyword-matching op genormaliseerde tekst (case-insensitive, whitespace-genormaliseerd).

---

### 4. 🔁 Betrouwbaarheid (5× notulen)

**Script:** `bench_notulen_repeat.py`

**Wat:** Dezelfde notulen-taak (2c) 5 keer herhaald bij `temperature=0.7`.

**Auto-scoring:** Elke run wordt gecheckt op aanwezigheid van alle 3 verplichte headers.

**Doel:** Vind reproduceerbaarheidsbugs (zoals MiniMax-M2's herhalingslus).

---

### 5. 🔧 Tool-gebruik (4 scenario's)

**Script:** `bench_tools.py`

**Mock tools:** `get_weather` (temperatuur per stad), `calculate` (rekenkundige expressie), `search_klantendatabase` (klant opzoeken).

**4 scenario's:**

| Scenario | Prompt | Verwachting |
|---|---|---|
| single_tool_call | "Hoe warm is het in Utrecht?" | `get_weather(city="Utrecht")` |
| chained_tool_calls | "Zoek temperatuur Utrecht, bereken (temp+15)×2" | `get_weather` → `calculate` |
| irrelevant_tool_avoidance | "Wat is de hoofdstad van Frankrijk?" | Géén tool-call, direct antwoord |
| multi_entity_tool_use | "Zoek klant Jansen BV. Als openstaand bedrag 0 is, zoek dan temperatuur Rotterdam" | Conditioneel: `search_klantendatabase` → `get_weather` |

**Auto-scoring:** Valideert tool-call traces (juiste functienaam, parameters, volgorde, conditionele logica).

**Let op:** Server moet gestart zijn met `--jinja` voor correcte chat-template verwerking.

---

### 6. 📚 Kennis (14 vragen)

**Script:** `bench_knowledge.py`

**12 pure kennisvragen + 2 kennis+redeneer-combinaties:**

| # | Sleutel | Vraag | Keywords voor correct |
|---|---|---|---|
| 1 | scheikunde_1 | Brutoformule cafeïne? | c8h10n4o2 |
| 2 | geschiedenis_1 | Jaar Verdrag van Utrecht (Spaanse Successieoorlog)? | 1713 |
| 3 | geografie_1 | Diepste plek Middellandse Zee + diepte? | calypso, 5267 |
| 4 | biologie_1 | Enzym zetmeel→maltose in mond? | amylase |
| 5 | wiskunde_1 | Euler-Mascheroniconstante (4 decimalen)? | 0.5772 |
| 6 | technologie_1 | Datum TCP/IP ARPANET standaard? | 1983, 1 januari |
| 7 | literatuur_1 | Auteur + jaar "De ontdekking van de hemel"? | mulisch, 1992 |
| 8 | astronomie_1 | Omlooptijd Pluto (aardse jaren)? | 248 |
| 9 | economie_1 | Jaar eerste effectenbeurs Amsterdam + bedrijf? | 1602, voc |
| 10 | scheikunde_2 | Smeltpunt wolfraam (°C)? | 3422 |
| 11 | muziek_1 | Aantal delen Beethovens 9e symfonie? | 4 |
| 12 | natuurkunde_1 | Dichtheid kwik (g/cm³)? | 13.5 |
| 13 | combo_1 | Franse koning 1789 Bastille + regeerjaren? | lodewijk, 15 |
| 14 | combo_2 | Leeftijd Napoleon bij Waterloo (juni 1815)? | 45 (of 46) |

**Auto-scoring:** Keyword-matching (case-insensitive). Combo-vragen hebben alternatieve keywords (45/46 voor Napoleon).

---

### 7. 🧮 Rekenen/redeneren (10 problemen)

**Script:** `bench_math.py`

| # | Sleutel | Domein | Vraag (kort) | Antwoord |
|---|---|---|---|---|
| 1 | stap_korting | Rekenen | 250€, 20%→10%→-€15 korting | 165 euro |
| 2 | logica_ridders | Logica | A: "B is schurk", B: "we zijn beiden ridders" | A=ridder, B=schurk |
| 3 | kans_dobbelsteen | Kansrekening | Kans op som 7 met 2 dobbelstenen | 1/6 |
| 4 | combinatoriek | Combinatoriek | 5 boeken over 3 personen, elk ≥1 | 150 |
| 5 | algebra | Algebra | Twee getallen: som=47, verschil=13 | 30 en 17 |
| 6 | getaltheorie | Getaltheorie | Kleinste n! deelbaar door 1000 | 15 |
| 7 | meetkunde | Meetkunde | Driehoek: hyp=13cm, zijde=5cm, oppervlakte? | 30 cm² |
| 8 | rente | Financieel | €1000, 4% rente, wanneer >verdubbeld? | 18 jaar |
| 9 | valstrik_schapen | Valkstrik | "17 schapen, op 1 na sterven allemaal" | 1 schaap |
| 10 | valstrik_caesar | Valkstrik | Caesar: juli 100 v.Chr. – 15 maart 44 v.Chr. | 55 jaar |

**Auto-scoring:** Parseert `EINDANTWOORD:` uit de output, vergelijkt met ground truth. De ground truth keywords staan in `GROUND_TRUTH` in het script.

---

## Scoring-overzicht

| Test | Aantal items | Auto-scoring methode | Perfecte score |
|---|---|---|---|
| Snelheid | 2 metingen | n.v.t. (ruwe t/s) | n.v.t. |
| Zware taken | 4 | EINDANTWOORD + headers + JSON-parse + class-check | 4/4 |
| Long-context | 6 needles | Keyword-matching | 6/6 |
| Betrouwbaarheid | 5 runs | Header-check per run | 5/5 |
| Tools | 4 scenario's | Tool-call trace validatie | 4/4 |
| Kennis | 14 vragen | Keyword-matching | 14/14 |
| Rekenen | 10 problemen | EINDANTWOORD-parsing | 10/10 |

**Totaal perfecte score: 43/43** (excl. snelheid)

---

## Draaien op een nieuwe machine

```bash
# 1. Clone de repo
git clone https://github.com/sayfjawad/c41xx-llm-benchmarks
cd c41xx-llm-benchmarks

# 2. Download een model (voorbeeld)
hf download unsloth/gpt-oss-120b-GGUF --include "UD-Q4_K_XL/*" --local-dir ~/models/gpt-oss-120b

# 3. Draai de volledige batterij
./scripts/run_benchmarks.sh gpt-oss-120b ~/models/gpt-oss-120b/UD-Q4_K_XL/*.gguf

# 4. Update het dashboard
python3 scripts/aggregate_results.py --results-dir results/ --model gpt-oss-120b --out docs/data/results.json

# 5. Bekijk lokaal
cd docs && python3 -m http.server 8080
# Open http://localhost:8080
```

## Vereisten

- Python 3.8+ (stdlib only — geen `pip install` nodig)
- [`llama.cpp`](https://github.com/ggml-org/llama.cpp) met `llama-server` en `llama-bench` in PATH
- `curl` (voor health checks in `run_benchmarks.sh`)
- Optioneel: [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub) CLI voor model-downloads (`pip install huggingface_hub[cli]`)

---

## 1Cat-vLLM op V100

De vLLM-entries draaien op [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) v1.5.1 (vLLM-fork voor sm_70), via het docker-image `ghcr.io/dsyzayn/1cat-vllm-v100-docker:latest` (bevat de officiële `1cat-vllm` 1.5.1-wheel, torch 2.10.0+cu128). Gewichten: `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` (20.6 GB) + drafter `incoai/Qwen3.8-27B-DFlash2` (3.6 GB).

### Release-profiel (entry `qwen3.8-27b-nvfp4-vllm-262k`)

Dit zijn exact de argumenten die `python -m vllm.sm70_profiles argv qwen38_27b_nvfp4_dflash2` genereert (alleen host/poort/model-naam aangepast):

```bash
docker run -d --name q38 --gpus all -p 8001:8000 -v ~/models:/models:ro \
  ghcr.io/dsyzayn/1cat-vllm-v100-docker:latest \
  --model /models/Qwen3.8-27B-QUASAR-NVFP4 --served-model-name qwen3.8-27b-nvfp4-vllm-262k \
  --host 0.0.0.0 --port 8000 --dtype half --tensor-parallel-size 4 --attention-backend FLASH_ATTN_V100 \
  --kv-cache-dtype fp8_e4m3 --max-model-len 262144 --gpu-memory-utilization 0.8 \
  --max-num-batched-tokens 8192 --max-num-seqs 4 --block-size 2048 --mamba-block-size 8192 \
  --enable-prefix-caching --mamba-cache-mode align --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' --seed 0 \
  --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","attention_backend":"FLASH_ATTN_V100","draft_sample_method":"probabilistic","enforce_eager":false}' \
  --trust-remote-code
```

Opstarten duurt ~5 minuten (o.a. ~186 s compilatie).

> ⚠️ **Gebruik in productie `--max-num-batched-tokens 4096`, niet 8192.** Met 8192 crasht de engine onder gelijktijdige lange prompts (`SM70 GQA architecture requires KV in [8192, 262144] with 32-token alignment, got 8160` → `EngineDeadError`; gereproduceerd met 10 gelijktijdige ~6k-token RAG-requests). Met 4096 staat alleen `q8000_prefill` uit en bleef 20× gelijktijdig RAG foutloos. De single-user-batterij en sweep hierboven zijn met 8192 gemeten; de sweep is herhaald met 4096 en haalt ook 5/5 op elke maat tot 253.161 tokens (`results/qwen3.8-27b-nvfp4-vllm-262k-longctx-sweep-budget4096.json`). De meegeleverde launcher `serve_qwen38_27b_nvfp4_v100.sh` werkt in dít image niet (zoekt `/usr/local/bin/python`); de argumenten hierboven zijn het equivalent.

### Eigen flags (entry `qwen3.8-27b-nvfp4-vllm`, eerste productie-config)

Verschil met het release-profiel: `--kv-cache-dtype fp8_e5m2`, `--max-model-len 131072`, `--max-num-batched-tokens 4096`, geen `--block-size`/`--mamba-block-size`. Gevolg volgens `curl localhost:8001/v1/sm70/acceleration`: `e4m3_grouped_fp32`, `long_context`, `scalar_tail` UIT (reden `kv_dtype`) en `q8000_prefill` UIT (reden `budget<8000`).

### Meetafspraken voor vLLM

- **Thinking:** de server zet thinking standaard uit; de batterij draait met `FORCE_THINKING=1` zodat redeneer-/kennistaken thinking **aan** hebben, net als bij de llama.cpp-runs (zie scripts/README.md).
- **Snelheid:** `scripts/bench_vllm_speed.py` — tokens uit `usage.completion_tokens` (niet uit SSE-chunks; bij speculatieve decoding bevat een chunk soms meerdere tokens), 1 koude + 3 warme requests per maat, mediaan van de warme, 256 output-tokens, T=1 / top_p=0.95 / top_k=20 / seed=0. Prefill = prompt-tokens / TTFT van de koude request (warme requests raken de prefix-cache). De prompt is herhalende Nederlandse synthetische tekst; DFlash2-decode is tekstafhankelijk, dus meet ook met je eigen soort tekst.
- **Sweep-maten:** de sweep-generator overschiet de gevraagde maat ~1.15× (Qwen-tokenizer). Om binnen 262144 te blijven is 220000 de grootste nuttige maat (→ 253k tokens).


## Aanvullingen voor de C4140-runs (nov 2026)

- **Contexteis:** alle c4140-runs draaien met een venster van 262.144 tokens; de sweep gaat tot ~253k prompt-tokens (sizes overschieten ~1,15×; bij compactere tokenizers zoals GLM ~1,19×, kies dan `--sizes` kleiner, bv. 212000).
- **Tokenbudget voor redeneermodellen:** hard, kennis en rekenen worden met `BENCH_MAX_TOKENS=8000` herhaald als een model bij 2000 tokens lege antwoorden geeft; de run met 2000 blijft als `*-initial2000-*` bewaard.
- **Thinking per taaktype** blijft gelijk: `--nothink` voor longctx/notulen/tools en de sweep, `FORCE_THINKING=1` voor hard/kennis/rekenen.
- **Servervoorwaarden:** vLLM-servers moeten `--enable-auto-tool-choice --tool-call-parser <parser> --reasoning-parser <parser>` hebben, anders geeft de toolstest 0/4 (HTTP 400).
- **Snelheid bij llama-server:** `bench_vllm_speed.py` gebruikt `/tokenize` van vLLM; voor llama.cpp worden de prefill/decode-timings uit de sweep gebruikt.
- Nieuwe resultaten worden gegenereerd met `scripts/run_vllm_battery.sh`; zie [C4140-NODES.md](C4140-NODES.md).

## Aanvullingen voor de 8× V100-runs (nov 2026)

Zie [8xV100-TWEE-NODES.md](8xV100-TWEE-NODES.md) voor de opstellingen en resultaten.

### Praktijktest (`scripts/bench_repo.py`)

De 43-puntsbatterij onderscheidt grote modellen nauwelijks meer. De praktijktest stelt vragen over een echte codebase in
één prompt:

- **Corpus:** documentatie en code van een eigen project, ~190k tokens, plus een tweede set van Java/Kotlin-projecten
  (~195k tokens). Bestanden met geheimen worden bij het opbouwen overgeslagen. De corpora worden niet gepubliceerd.
- **Vragen:** 30 per set, controleerbaar met een vast antwoord (bestandsnamen, constanten, waarden), in batches van 10:
  `Beantwoord elke vraag kort op één regel, in het formaat 'N: antwoord'`. Daarna één open architectuurvraag (niet gescoord).
- **Scoring:** een vraag is goed als het verwachte antwoord (hoofdletterongevoelig) in de regel van dat vraagnummer staat.
  Regels mogen beginnen met het voorvoegsel `N:` (bijv. `N: 3: …`). Sommige modellen nemen het formaat letterlijk over,
  en een eerdere parser telde die batch als 0/10; alle resultaten zijn herscoord.
- **Instellingen:** temperatuur 0, thinking uit, 1500 tokens per batch. De eerste batch meet ook de koude prefill van het hele corpus.

### Gelijkheid (`scripts/lossless.py`)

Vier vaste prompts (code, uitleg, tellen, rekenen) bij temperatuur 0 en seed 0. Vergelijk het antwoord van een variant
met speculatie tekst voor tekst met de variant zonder. Speculatieve decodering hoort hetzelfde antwoord te geven;
afwijkingen kunnen ook numeriek zijn (andere batchvorm), dus dit is een signaal, geen oordeel.

### Lange naalden en vervolgvraag

- **Naalden boven 262k:** `bench_longctx_sweep.py --sizes 440000,860000`. De generator overschiet ~1,15×: 440000 wordt
  ~505k tokens. Bij een 1M-venster past 860000 (~990k) nog net. De client wacht maximaal 2 uur per verzoek.
- **Vervolgvraag (`scripts/followup.py`):** een document van het gevraagde aantal tokens, opgebouwd uit beide corpora,
  twee keer gestuurd met een andere slotvraag. Gemeten: tijd tot het eerste token (streaming) van beide. De tweede hoort
  de prefix-cache te raken.

### Gelijktijdigheid en snelheid

- `bench_concurrency.py`: alle N verzoeken tegelijk, unieke prompt per gebruiker. **Chat:** korte vraag, 400 tokens uit.
  **RAG:** ~6k tokens context. Gerapporteerd: totale doorvoer, decode per gebruiker (p50) en wachttijd tot het eerste
  token (p50). Meer gebruikers dan `--max-num-seqs` wachten in de rij.
- `bench_vllm_speed.py`: één gebruiker, zie [Meetafspraken voor vLLM](#meetafspraken-voor-vllm). De warme decode bij 32k
  geeft bij DFlash2 soms een veel te hoog getal (korte, voorspelbare uitvoer van 41 tokens); vergelijk vooral 4k en 131k.

### Controles vóór het meten

Fouten in deze reeks kwamen uit de opstelling, niet uit de modellen. Elke run controleert daarom:

1. **Scripts op de nodes zijn gelijk aan de lokale versie** (md5), en elk script dat een run nodig heeft staat er echt.
2. **De server heeft wat je denkt:** `docker inspect` bevat `--speculative-config` / `--compilation-config`, en het
   engine-log toont `speculative_config=SpeculativeConfig(method=…)` en niet `None`.
3. **Het serverlog wordt doorlopend meegeschreven** (`docker logs -f`), zodat een fout midden in een lang verzoek
   (bijv. OOM bij prefill) bewaard blijft.
4. **Temperatuur:** elke 45 s; boven 85 °C stopt de run.

### Geheugeninstellingen (1Cat, V100-32GB)

| Situatie | Instelling |
|---|---|
| DeepSeek-V4, venster ≥ 512k | `--gpu-memory-utilization 0.90`; 0.97 laat te weinig over voor de indexer bij prefill |
| DeepSeek-V4 + DSpark over PP2 | 4 slots, `--compilation-config '{"max_cudagraph_capture_size":32}'`; de laatste pipeline-stap draagt de drafter en zijn CUDA-graphs |
| Qwen3.8-27B productieprofiel | 0.80, 4 slots, `--max-num-batched-tokens 4096` (8192 crasht, zie boven) |
| Qwen3.8-27B + YaRN 1M | 0.83, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, `--hf-overrides` met `rope_type: yarn`, `factor: 4.0` |
