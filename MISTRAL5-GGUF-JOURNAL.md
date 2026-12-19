# Mistral 5 Nano en Flash (GGUF) op c4140 + c4140-2: journaal

Live journaal (gestart 2026-12-18). Cijfers zijn **gemeten** tenzij er **schatting** staat.

## Doel

Mistral 5 (NemoChonk Preview, uitgebracht 17-12-2026) draaien op de C4140's; snelheid en de 43-puntenbatterij meten,
vergelijkbaar met Qwen3.8-Flash-Next (41/43 op twee nodes).

| Model | Bestand | Plaats |
|---|---|---|
| Nano 95B-A7B | ggml-org MXFP4, 60 GB (originele 4-bit experts) | c4140, één node |
| Flash 422B-A24B | ggml-org MXFP4, 255 GB (eerst IQ2_M gekozen, zie stap 2) | c4140-2 (server) + c4140 (RPC-worker, RDMA) |

## Keuzes

- **llama.cpp**, niet de vLLM-fork van Mistral: die ondersteunt alleen Hopper en Blackwell. Build: master `5079a972`
  (na #35028 modelondersteuning en #35052 MTP), in het CUDA 12.4-image, sm_70, RPC + RDMA.
- **Flash wordt vanaf c4140-2 geserveerd**: daar is 363 GB vrij, op c4140 178 GB. Niets verwijderd.
- **Flash IQ2_M van ggml-org** in plaats van Q3_K_M van mrfakename: die laatste is geüpload vóór de merge van #35028.
- **Redeneren kan niet uit** (template kent alleen low/high/max). `m5-proxy.py` zet voor de batterij "thinking uit" om in
  `low` en "aan" in `high`, en verhoogt max_tokens naar 8000. Batterij zelf ongewijzigd. Kanttekening bij de vergelijking:
  andere modellen deden de formaattaken zonder redeneren.

## Tijdlijn

1. 2026-12-18 20:41 UTC: downloads (beide nodes) en build (c4140-2) gestart, los van de laptop. Beide nodes waren al
   gecordoned; mnserve en brain-gpu-workers stonden al uit (DeepSeek-V4.1-test).
2. **Flash-quant gewisseld vóór de test: IQ2_M → MXFP4.** Aanleiding: melding op de ggml-org-repo dat Flash IQ2_M blijft
   herhalen, en een A100-test waarin Nano IQ2_M 21% haalde op MMLU-Pro tegen 82% voor MXFP4 (bronnen van anderen, niet zelf
   gemeten). Gedeeltelijke IQ2_M-download (~10 GB) verwijderd. MXFP4 is 237,5 GiB op 256 GiB VRAM: waarschijnlijk moeten
   enkele MoE-lagen naar het RAM (`--n-cpu-moe`).
3. **Contextvenster, berekend uit params.json (schatting, F16-KV):** alleen de Sparse-MQA-lagen bewaren KV per token
   (256 K + 256 V + 128 indexer). Nano 8 lagen + MTP = 11,25 KiB/token: 2,9 GiB bij 262k, 11,3 GiB bij 1M. Flash 12 lagen + MTP
   = 16,25 KiB/token: 4,1 GiB bij 262k, 16,3 GiB bij 1M.
4. **Andermans V100-meting** (llama.cpp #35028, thegliffy): Nano Q4_K_M op 2x V100, `-c 262144 -fa on`; prompt van 185k:
   prefill ~680 t/s, decode 42 t/s, naald gevonden. MTP: op een A100 trager (46,8 -> 28,0 t/s), dus met en zonder meten.
5. **Runtime voor Nano gewisseld: llama.cpp → 1Cat** (na teruglezen van de oude journaals en recepten, op verzoek van Sayf).
   1Cat `main` ondersteunt sinds 18-12-2026 Mistral 5 Nano op 4x V100-32GB (#1934, #1942, #1943). Release v2.0.0 bevat dit
   **niet**; daarom eigen image uit commit `c961b11` (`docker/Dockerfile.v2`, CUDA 12.8). Nodig: de officiële MXFP4-safetensors
   (64 GB) plus ~66 GB schijf voor de eenmalige `.1cw`-pack. Gedeeltelijke Nano-GGUF verwijderd, Flash-download gepauzeerd.
   Cijfers van 1Cat zelf (**niet door ons gemeten**), 4x V100-32GB: één gebruiker 227–266 t/s op code, 402 t/s in de synthetische
   test; 8 gebruikers ~925–983 t/s; prefill ~10.200 t/s bij 128k; KV-pool 5,8M tokens (FP8).

## Wat wel en niet kan (uit eerdere runs en de broncode)

| Keuze | Besluit | Waarom |
|---|---|---|
| Nano, 1 node, 1Cat TP4 | **ja, hoofdtest** | TP4 binnen één node is het enige pad met alle sm_70-kernels |
| Nano over 2 nodes | nee | 1Cat weigert `--pp > 1` voor dit model; een model dat op één node past is daar sneller |
| DFlash2 bij Mistral 5 | nee | 1Cat weigert `--dflash2-dir`; ingebouwde MTP3 is het alternatief |
| Flash op 1Cat | nee | geen pipeline over nodes; alleen Nano is door 1Cat getest |
| Flash op llama.cpp RPC/RDMA | later, laag verwacht | eerdere 2-node-runs haalden 8–27 t/s; alleen voor kwaliteit |
| 2-bit-quants | nee | meldingen van herhaling en kwaliteitsverlies |

## Testplan (Nano, 1Cat, tegenover Qwen3.8-27B + DFlash2)

1. `onecat doctor` en `onecat plan`: past het, welk venster? Controleren dat MTP echt aan staat (les 26-11: DSpark stond stil uit).
2. Rooktest: Nederlands, code, tool-call; geen `[THINK]` in het antwoord.
3. Snelheid: 1 gebruiker (Nederlands en code apart), 1/4/8/16 gebruikers, unieke prompts (prefix-cache-les 27-11).
4. Context: naalden bij 32k, 128k, 253k, ~500k, ~990k.
5. 43-puntenbatterij met `BENCH_MAX_TOKENS=8000`, plus de Python/Java-praktijktest (batterij is verzadigd op 39–41).

## Tijdlijn (vervolg)

6. 2026-12-18 20:53 UTC: `dsv41-server` op c4140 verwijderd (akkoord Sayf), 4 GPU's vrij. `dsv41-rpc` op c4140-2 staat nog aan.
7. 20:56 UTC: `m5-nano-run.sh` los gestart op c4140: wacht op image en gewichten, daarna doctor, plan, server, rooktest, snelheid,
   controle dat MTP echt tokens voorstelt, batterij, praktijktest, contextsweep. Stopt zelf bij een fout. Resultaten:
   `c4140:/data/bench-run/m5-results/nano/`. Docker Hub is traag (~1,7 MB/s); de gewichten komen met ~120 MB/s binnen.
8. 21:07-21:09 UTC: 1Cat-image gebouwd, doctor en plan goed, server klaar met venster 1.048.576. 1Cat slaat het beeldgedeelte van Nano
   over: alleen tekst. llama.cpp op c4140-2 is ook gebouwd (reserve voor Flash).
9. 21:10 UTC, snelheid (gemeten, `m5-nlcode.py`): 1 gebruiker 190-210 t/s (NL-vraag) en 234-260 t/s (code-vraag); 16 gebruikers samen
   1.078 / 1.282 t/s, 0 mislukt. MTP staat aan (46% van de voorgestelde tokens geaccepteerd). **Let op:** ook met `enable_thinking=false`
   redeneert Nano eerst in het Engels, dus deze cijfers meten vooral denktekst.
10. 21:13 UTC, batterij: 39/43 (zwaar 4/4, long-ctx 6/6, tools 4/4, kennis 13/14, rekenen 10/10, betrouwbaarheid 2/5). De 3 missers bij
    betrouwbaarheid liepen tegen max_tokens 3000 aan tijdens het denken (leeg antwoord). Prefill 10.905 t/s @31k, 10.154 t/s @128k-klasse.
11. 21:14 UTC, praktijktest: Python 30/30, Java 19/30. Java nog niet geldig: 10 missers komen uit één batch die op 1.500 tokens is afgekapt;
    1 echte fout (verkeerd bestand). Beide architectuurvragen leeg door de limiet van 3.000.
12. 21:18 UTC, contextsweep: 5/5 op 28.655, 112.147, 187.821, 375.070 en 732.566 tokens (3,5 / 12 / 20 / 45 / 109 s), geen OOM.
13. Alleen het antwoord geteld (`m5-answerspeed.py`, effort low): NL 179-250 t/s, code T=0 375 t/s; antwoord begint pas na 5-15 s denken.
14. Gestart: herhaling met max_tokens 8000 (`m5-rerun-budget.sh`), daarna `m5-reliability.py`: denkgrens (`thinking_token_budget`) tegen
    denken uit/low/high, 10 keer per instelling. Uitkomst volgt.
15. 21:25-21:29 UTC, herhaling met max_tokens 8000: betrouwbaarheid 5/5, Python 30/30, Java 29/30 (1 echte fout: verkeerd bestand),
    5/5 feiten in 979.485 tokens in 165 s op één node, geen OOM. Hoogste GPU-temperatuur 80 °C.
16. 21:33 UTC, notulen 10x per instelling, 5 tegelijk, max_tokens 3000 tenzij anders vermeld (`m5-reliability.py`; toetst alleen of de 3 koppen er zijn):

    | Instelling | Goed | Mediaan tijd | Tokens (mediaan / max) |
    |---|---|---|---|
    | denken uit | 5/10 | 22,0 s | 2.979 / 3.000 |
    | low | 8/10 | 9,2 s | 1.189 / 3.000 |
    | high | 4/10 | 22,3 s | 3.000 / 3.000 |
    | denken uit, max_tokens 8000 | 10/10 | 24,9 s | 3.248 / 4.932 |
    | **low + thinking_token_budget 500** | **10/10** | 9,1 s | 865 / 909 |
    | low + thinking_token_budget 1000 | 10/10 | 12,1 s | 1.231 / 1.435 |
    | high + thinking_token_budget 1000 | 10/10 | 14,4 s | 1.367 / 1.396 |

17. 21:38 UTC, kwaliteit met denkgrens (500 en 1000 gaven dezelfde scores, 1 run per grens): batterij 41/43, Python 30/30, Java 30/30.
    De 2 missers zijn fouten van de scorer, niet van Nano: "5.267 meter" en "3.422 °C" (Nederlandse punt) worden niet herkend.
    Zonder die fout 43/43; dezelfde correctie maakt de eerste run 14/14 op kennis. `bench_knowledge.py` is nog niet aangepast.
18. Snelheid met denkgrens, 1 gebruiker, T=0.6: antwoord begint na 3,4 s (grens 500) of 5,5 s (1000), maar schrijft met ~147 t/s in plaats van
    215-352. Oorzaak gemeten: met grens 0 MTP-voorstellen, zonder grens 1.222. De code (`ThinkingBudgetMask::supports_spec_verify`) zet MTP
    tijdens het denken bewust uit; waarom het in het antwoord niet terugkomt is niet uitgezocht. Geen bestaande 1Cat-issue gevonden.

### Do's en don'ts (Nano op 1Cat)
- Do: `reasoning_effort: "low"` + `thinking_token_budget: 500` meesturen; de grens werkt niet samen met `enable_thinking: false`.
- Don't: op `enable_thinking: false` vertrouwen; Nano denkt dan toch, soms tot de limiet, en geeft een leeg antwoord.
- Don't: snelheid mét denkgrens vergelijken met snelheid zónder; MTP staat dan uit.
- Let op: lange prompts brengen de GPU's tot 80 °C (grens 85).

## Eerlijke vergelijking Nano en Qwen3.8-27B (2026-12-18, op verzoek van Sayf)

19. De eerdere vergelijking was niet eerlijk: Qwen zonder denken tegenover Nano mét denken, andere scripts, andere limieten.
    Qwen draait in productie (c4130) met `enable_thinking: false`.
20. Gevonden: Nano kan echt zonder denken als het prompt eindigt op een leeg `[THINK][/THINK]` (via `/v1/completions`). MTP blijft dan aan:
    ~174 t/s NL, 331-347 t/s code (proef, 1 run). Een denkgrens in twee aanroepen houdt MTP ook aan.
21. Opzet (`scripts/fair/`): beide modellen na elkaar op dezelfde 4 GPU's van c4140, venster 262.144, Qwen met de productie-instellingen van c4130
    (zelfde image, gewichten, DFlash2, 4 slots, zonder beeld-instellingen), zelfde prompts, 16.000 tokens ruimte. Standen: Nano uit / grens 500 /
    low / high; Qwen uit / grens 500 / aan. Scorer herkent nu ook "5.267" en "3.422". c4130 zelf wordt niet belast. Resultaten volgen.
22. 22:18 UTC: Nano-helft klaar, 0 mislukte verzoeken. Zonder denken Java 24/30 (vooral verkeerde bestanden), met grens 500 / low / high 30/30.
    Grens in twee aanroepen houdt MTP aan: code 331-347 t/s, wachttijd 2-3 s. Daarna is Qwen gestart op 1Cat 1.5.4 (productie-instellingen).
23. Idee van Sayf: nieuwe 1Cat ook met Qwen3.8-27B testen. 1Cat-issue #649 gaat over precies onze gewichten (QUASAR-NVFP4): met denken aan sluit
    het model `<think>` nooit. Het issue is op 4 dec gesloten, maar de melder wees de 4-bit aandachtslagen in de gewichten aan als oorzaak;
    een expliciete bevestiging van de fix is niet gevonden. Dus zelf meten. `thinking_token_budget` (#1862) is wel toegevoegd.
24. `fair-run-qwen2.sh` klaargezet: zelfde Qwen-gewichten + DFlash2 op 1CatRT main (c961b11), zelfde tests, plus de eigen denkgrens van 1Cat.
    `onecat plan` accepteert dit (262.144, dflash2 k=7, tot 64 tegelijk).
25. 22:24 UTC: lange-contexttest voor Qwen gaf HTTP 400 door onze opzet: dezelfde tekst is voor Qwen ~253k tokens (Nano 188k) en met 16.000
    tokens ruimte past dat niet in 262.144. Proxy probeert het nu opnieuw met 4.000; losse herhaling gestart (`sweepfix.log`).
26. Scorer kennis keurt goede antwoorden af ("4." en "Vier" bij Beethoven, "Louis XVI ... 15 jaar"). Alle runs aan het eind met dezelfde
    soepelere regel opnieuw scoren uit de bewaarde antwoorden. Echte fout van Qwen (uit en grens 500): schrijver van De ontdekking van de hemel.
27. Andere Qwen-gewichten gezocht (idee Sayf). `nvidia/Qwen3.8-27B-NVFP4` (20,4 GB, Apache 2.0): aandacht/GDN in FP8, MLP en lm_head in NVFP4,
    dezelfde indeling als RadixArk, die volgens issue #649 wel goed denkt. QUASAR-gewichten op de Hub: geen nieuwere gewichten gezien in de laatste
    zes commits (alleen README). Schijf c4140: 63 GB vrij; gewichten plus 1Cat-pack kosten ~43 GB, dus eerst het QUASAR-pack van de test opruimen.
28. Let op bij 1CatRT 2.0: twee open meldingen van 18 dec (#1937, #1938) over kwaliteitsverlies bij Qwen4-35B met DFlash2. Ander model, wel op letten.
29. Akkoord Sayf: NVIDIA-versie testen na de wachtrij. `fair-run-nvidia.sh` klaargezet: wacht op deel 2, ruimt het QUASAR-testpack op, downloadt
    met sha256-controle, test op de nieuwe 1Cat en valt terug op 1.5.4 als die de indeling niet laadt. Daarna draait Nano weer.
30. Qwen (QUASAR, 1.5.4) kwaliteit klaar: uit en grens 500 Java 28/30, denken aan 30/30; Python overal 30/30; kennis 11/14 vóór herscoren; 253k
    tokens 5/5 in alle drie standen. Denken liep niet vast (notulen 4.637-6.823 tokens), dus bug #649 hier niet gezien.
31. Akkoord Sayf: ook `Qwen/Qwen3.8-27B-FP8` (29 GB) en daarna `RadixArk/Qwen4-35B-A3B-NVFP4` (44 GB) met DFlash2. `fair-run-fp8-qwen4.sh` wacht
    op deel 3 en draait vanuit /dev/shm, omdat /data 97% vol is; wordt daarna opgeruimd. Let op: #1937/#1938 gaan over juist dit Qwen4-model.
32. Op verzoek van Sayf: verslag per run met redenering en resultaten, in het Engels om te delen: `FAIR-COMPARISON-C4140.md`. Tabellen komen
    automatisch uit de ruwe resultaten (`scripts/fair/collect.sh`). De repo is openbaar, dus de antwoorden op de praktijktest (privécode) blijven weg.
33. Qwen-snelheid (QUASAR, 1.5.4) zonder denken: code 417 t/s tegen 320 voor Nano, NL 109 tegen 168; 4 gebruikers 613 tegen 511 t/s; 16
    gebruikers 696 tegen 971 t/s met 21 s wachten door de 4 slots. Lezen: 259k tokens in 116 s; Nano 236k in 26 s.
34. 23:04 UTC: Qwen (QUASAR, 1.5.4) klaar, hoogste GPU 78 °C. **Correctie op 30:** met onbeperkt denken geeft Qwen bij het schrijven van code
    in 16 van 17 verzoeken geen antwoord: alle 16.000 tokens gaan op aan denken. Nederlands: 20 van 20 wel een antwoord. Past bij issue #649;
    of het een lus is weten we niet, want de denktekst was niet bewaard. `fairspeed.py` bewaart nu het einde ervan. Les: scores van 30/30
    zeggen niets over lange schrijftaken. 23:04 UTC: run 3 (zelfde gewichten, nieuwe 1Cat) is gestart.
35. 23:27 UTC, voorstel Sayf: c4140-2 meegebruiken. FP8 en Qwen4 draaien daar nu tegelijk met run 3 en 4 op c4140. `dsv41-rpc` gestopt (niet
    verwijderd; `sudo docker start dsv41-rpc`). Image en scripts gekopieerd, gewichten QUASAR en DFlash2 met sha256 gelijk bevonden. Verschillen:
    ECC aan (c4140) / uit (c4140-2), driver 580.196 / 580.178, Xeon 6138 / 6152. Daarom eerst een ijkmeting op c4140-2 (`fair-run-node2.sh`).
36. 23:52 UTC: run 3 (QUASAR op nieuwe 1Cat) klaar. Zonder denken NL 129 t/s (+19%), code 444 (+6%), 4 gebruikers 576 (-6%), 16 gebruikers 968
    (+39%, wachten 0,3 s in plaats van 21 s). Kwaliteit gelijk. Onbeperkt denken bij code: weer 16 van 17 zonder volledig antwoord. Geen
    herhaalde zinnen: het model blijft zinnig controleren en uitbreiden zonder af te ronden. De engine is dus niet de oorzaak.
37. IJkmeting c4140-2 binnen 4% van c4140. GPU's daar 80-83 °C onder volle last (afremmen bij 87, noodstop test bij 85). Run 5 (FP8) loopt
    sinds 23:39 UTC, sha256 66/66 goed. Run 4 (NVIDIA) downloadt op c4140.
38. 00:31 UTC: run 5 (FP8, c4140-2) klaar. Geen enkele test beter dan 4-bit; 1 gebruiker ~20% trager (NL 102, code 366 t/s), 16 gebruikers gelijk
    (966). Onbeperkt denken bij code: weer 16 van 17 zonder volledig antwoord. Het ligt dus niet aan de 4-bit compressie, maar aan het modelgedrag.
39. 23:55 UTC: nieuwe 1Cat laadt de NVIDIA-gewichten niet (4-bit lm_head, dtype U8). Run 4 draait daarom op 1.5.4.
40. 00:39 UTC: Qwen4 met KV fp8 + DFlash2 crasht bij meerdere verzoeken tegelijk (CUDA 719, Xid 43). 00:41 opnieuw gestart met int8-KV en een
    belastingproef vooraf; terugval: ingebouwde MTP-4, daarna fp8 zonder CUDA-graphs (`fair-run-qwen4-retry.sh`).
41. 00:51 UTC: run 4 (NVIDIA op 1.5.4) klaar. 17-22% trager dan QUASAR op dezelfde 1Cat (NL 89, code 343, 16 gebruikers 540 t/s), kwaliteit gelijk
    op een vraag na. Onbeperkt denken: 16 van 17 codeverzoeken en 1 van 20 Nederlandse afgekapt op 16.000 tokens. Nano draait weer op c4140.
42. 00:50 UTC: Qwen4 met int8-KV + DFlash2 doorstaat de belastingproef (32/32, 12 tegelijk); volledige test loopt.
43. 01:09 UTC: run 6 (Qwen4, int8-KV, DFlash2 van incoai) klaar. Snelst van alles: NL 281, code 775, 16 gebruikers 1.816 t/s; 259k tokens
    lezen in 16 s; Java 29/30/30/30. MAAR: in 25 van 80 Nederlandse antwoorden Chinese tekens, 2 daarvan eindeloos herhaald. De kwaliteitstest
    zag dit niet; ontdekt doordat twee antwoorden onverklaarbaar afgekapt waren. Past bij 1CatRT #1938 (incoai-drafter 206 -> 176 van 249).
44. 01:10 UTC: oorzaak zoeken met vijf instellingen, elk 48 Nederlandse opdrachten (`fair-run-qwen4-garbage.sh`): DFlash2 incoai, zonder
    voorspellen, DFlash2 RadixArk, MTP-4, en zonder voorspellen met FP16-KV.
45. 01:20 UTC: eerste poging: alleen DFlash2 incoai gelukt (10 van 48 met Chinese tekens). De andere vier startten niet: elke instelling maakt
    een eigen pack van 45 GB in RAM en mijn script ruimde de vorige niet op. Hersteld en opnieuw gedaan.
46. 01:33 UTC: alle vijf instellingen gemeten. Met tekens: DFlash2 incoai 10, DFlash2 RadixArk 13, MTP-4 6, zonder voorspellen 10, zonder
    voorspellen met FP16-KV 9 (van 48). Voorspellen en KV-formaat zijn dus niet de oorzaak; vermoeden uit stap 43 weerlegd. Blijft over: deze
    4-bit gewichten, de 1Cat-code voor dit model, of het model zelf. In 68 code-antwoorden geen enkel geval.
47. Eindtabel en advies in het verslag: QUASAR houden, nieuwe 1Cat eerst nog testen met afbeeldingen en duur, Nano voor lange documenten en
    Nederlands, Qwen4 nog niet voor Nederlands. c4140-2 is leeg; Nano draait op c4140.
48. 07:01 UTC, besluit Sayf: Nano is nu een vaste dienst op c4140 (`nano.service`, 127.0.0.1:8093) in plaats van de testcontainer `m5-server`.
    Getest: start in 15 s, terug na 59 s na een geforceerde crash, temperatuurstop werkt. `mnserve` start niet meer automatisch.
49. 07:05 UTC, akkoord Sayf: run 7 gestart op c4140-2: Qwen4 in de officiële 8-bit versie (`Qwen/Qwen4-35B-A3B-FP8`, 56 GB). Vraag: komen de
    Chinese tekens door de 4-bit gewichten? Reden: het runbook in infra-landscape raadt de 4-bit versie van RadixArk af (onvolledige
    MTP-gegevens). Eerst 3 x 48 Nederlandse opdrachten; bij hooguit 2 van 144 fout volgt de volledige test (`fair-run-qwen4-fp8.sh`).
50. 07:19 UTC: run 7 klaar. Officiële 8-bit Qwen4: 23 van 144 antwoorden met Chinese tekens (zonder voorspellen 6, MTP-4 11, DFlash2 6), tegen
    27 van 144 kapotte antwoorden in 4-bit met dezelfde instellingen (26 met Chinese tekens, 1 met alleen herhaling). De 4-bit gewichten zijn dus niet de oorzaak; tweede vermoeden weerlegd. Volledige test niet
    gedraaid (grens was 2 van 144). Blijft over: 1Cat of het model zelf. De woorden passen meestal in de zin, wat eerder op taalwisseling door
    het model lijkt (interpretatie). Volgende stap zou een andere engine zijn. c4140-2 is weer leeg.
51. 07:32 UTC, akkoord Sayf: zelfde 48 opdrachten op de Raider 16 (Strata, Qwen4 Compact), dus zonder 1Cat. Laptop is offline; test staat klaar
    (`scripts/fair/garbage_openai.py`, uitgeprobeerd op Nano: 4 van 4 schoon) en start zodra hij online komt. Let op bij het lezen: andere
    compressie (Compact) en andere voorspeller dan op de V100's.
