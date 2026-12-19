# Mistral 5 Nano, Qwen3.8-27B and Qwen4-35B on four Tesla V100s: a like-for-like test

*18 and 19 December 2026. All runs are done.*
*All numbers are our own measurements unless marked as a claim or an estimate. Live log (Dutch): [MISTRAL5-GGUF-JOURNAL.md](MISTRAL5-GGUF-JOURNAL.md). Tables: [TABLES.md](results/2026-12-18-fair-c4140/TABLES.md). Raw data: [results/2026-12-18-fair-c4140](results/2026-12-18-fair-c4140).*

## The result

All with a 262,144-token window on 4× V100 32 GB. t/s = answer tokens per second.

| | Nano 95B-A7B | Qwen3.8 QUASAR | Qwen3.8 QUASAR | Qwen3.8 NVIDIA | Qwen3.8 8-bit | Qwen4-35B-A3B |
|---|---|---|---|---|---|---|
| 1Cat version | new | 1.5.4 (production) | new | 1.5.4 | new | new |
| **No thinking** | | | | | | |
| Dutch, 1 user (t/s) | 168 | 109 | 129 | 89 | 101 | **281** |
| Code, 1 user (t/s) | 320 | 417 | 444 | 343 | 366 | **775** |
| 4 users, total (t/s) | 511 | 613 | 576 | 511 | 524 | **1,061** |
| 16 users, total (t/s) | 971 | 696 | 968 | 540 | 966 | **1,816** |
| Typical wait with 16 users | 0.1 s | 21 s | 0.3 s | 22 s | 0.3 s | 0.1 s |
| Python / Java (of 30) | 30 / 24 | 30 / 28 | 30 / 28 | 30 / 29 | 30 / 28 | 30 / 29 |
| **Thinking capped at 500 tokens** | | | | | | |
| Dutch, 1 user (t/s, wait) | 177, 2.7 s | 121, 0.9 s | 130, 0.7 s | 98, 0.9 s | 102, 0.8 s | **279, 0.6 s** |
| Code, 1 user (t/s, wait) | 334, 2.3 s | 370, 2.1 s | 421, 1.7 s | 330, 2.4 s | 329, 2.3 s | **765, 1.2 s** |
| 16 users, total (t/s) | 815 | 631 | 885 | 498 | 856 | **1,472** |
| Python / Java (of 30) | **30 / 30** | 30 / 28 | 30 / 28 | 30 / 28 | 30 / 28 | **30 / 30** |
| **Other** | | | | | | |
| Reading the same long text | 26 s for 1.06M characters | 116 s for 0.9M | 103 s for 0.9M | 128 s for 0.9M | 107 s for 0.9M | **16 s for 0.9M** |
| Code requests finished with the most thinking | **17 of 17** | 1 of 17 | 1 of 17 | 1 of 17 | 1 of 17 | 2 of 17 |
| Answers with stray Chinese characters | **0 of 148** | 0 of 111 | 1 of 111 | 0 of 111 | 1 of 111 | **25 of 148** |

**What we would do with it**
- **Keep the QUASAR weights of Qwen3.8 for production**, without thinking or with a cap. Other weights were slower and not better. The new 1Cat gives 39% more output with 16 users and almost no queue. We have not tested images or long-term stability on it yet.
- **Use Nano for long documents and Dutch text.** It reads about four times as fast as Qwen3.8 and its text was clean. Cap its thinking at 500 tokens for code. 1Cat runs it without images for now.
- **Do not use Qwen4 for Dutch yet**, however fast it is: 1 in 5 Dutch answers or more had Chinese characters in it (run 6). We found none in 68 code answers.
- **Never let Qwen3.8 think without a limit about code.**

## Why we did this

Our production model is Qwen3.8-27B (4-bit, DFlash2) on a Dell C4130 with 4× V100 32 GB from 2017. When Mistral released Mistral 5 with open weights, we wanted to know if the Nano version (95B parameters, 6.7B active) is a better use of the same hardware.

**Our first comparison was wrong.** It set Qwen *without* thinking against Nano *with* thinking, with different scripts and different answer limits. This document is the corrected version.

## How we kept it fair

| Choice | Reason |
|---|---|
| Runs 1 to 4 on the same machine and the same 4 GPUs, one after the other; runs 5 and 6 on a twin machine with a calibration run | No hidden hardware difference |
| Same 262,144-token window | The production setting |
| Same thinking modes: none, capped at 500 tokens, unlimited | Compare like with like |
| Same prompts and 16,000 tokens of room (4,000 if a prompt would not fit otherwise) | No model loses points because its answer was cut off |
| Speed counts answer tokens only, plus the wait before the answer | That is what a user notices; thinking tokens are not an answer |
| Quality tests first, speed tests alone on the machine | Quality runs side by side to save time, which would spoil speed numbers |
| Same text for long prompts, not the same token count | Qwen needs about 35% more tokens than Nano for our Dutch text |

Unlimited thinking is each model at its own best, not a strict match: the models have different levels.

**What the tests are:** a 43-point battery in Dutch (hard tasks, long context, reliability, tools, knowledge, maths), 30 questions each about a real Python and a real Java code base of about 175,000 tokens, five facts hidden in about 1 million characters, and speed with 1, 4, 8 and 16 users.

**Not published:** answers to the Python/Java questions, because they are about private code. Only the scores are in the results.

## Run 1: Mistral 5 Nano, new 1Cat

**Setup:** official MXFP4 weights (about 64 GB), 1CatRT `main` at `c961b11`, MTP with 3 steps, FP8 context memory, text only (1Cat skips the image part).

**Why this engine:** support for Nano on V100 was merged on the day we tested. Version 2.0.0 does not have it yet.

| Thinking | Java (30) | Dutch, 1 user | Code, 1 user | 16 users, total |
|---|---|---|---|---|
| none | 24 | 168 t/s, no wait | 320 t/s, no wait | 971 t/s |
| **capped at 500** | **30** | 177 t/s after 2.7 s | 334 t/s after 2.3 s | 815 t/s |
| low | 30 | 195 t/s after 5.3 s | 352 t/s after 15 s | 295 t/s |
| high | 30 | 232 t/s after 9.5 s | 369 t/s after 36 s | 187 t/s |

Everything else was at or near the maximum in all modes.

**What we learned**
- `enable_thinking: false` does **not** stop Nano from thinking. In our earlier test, 5 of 10 answers came back incomplete, mostly empty, because thinking used up the 3,000-token limit.
- Ending the prompt with an empty `[THINK][/THINK]` does stop it.
- 1Cat's own `thinking_token_budget` works, but speculative decoding then stays off: about 147 t/s. Asking for the thinking first (with a limit) and the answer in a second call keeps it on: 331–347 t/s for code.
- More thinking than 500 tokens gained no points on these tests, but made people wait much longer.

## Run 2: Qwen3.8-27B, current 1Cat (our production setup)

**Setup:** `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` (19 GB, nearly all 4-bit), DFlash2 with 7 draft tokens, 1Cat-vLLM 1.5.4, FP8 context memory, 4 requests at once. Same as production, without the image settings.

| Thinking | Java (30) | Dutch, 1 user | Code, 1 user | 16 users, total |
|---|---|---|---|---|
| none | 28 | 109 t/s, no wait | 417 t/s, no wait | 696 t/s |
| capped at 500 | 28 | 121 t/s after 0.9 s | 370 t/s after 2.1 s | 631 t/s |
| unlimited | 30 | 453 t/s after 22 s | **no answer** | 33 t/s |

**What we learned**
- For one person writing code without thinking, Qwen is the fastest: 417 against 320 t/s.
- With 4 users it also leads (613 against 511 t/s). Beyond its 4 slots, people queue: with 16 users the typical wait is 21 s, against 0.1 s for Nano.
- Reading is its weak side: about 259,000 tokens took 116 s. Nano read 236,000 tokens in 26 s.
- **Unlimited thinking is not usable for writing code in this setup.** In 16 of 17 coding requests Qwen used all 16,000 tokens for thinking and gave no answer. All 20 Dutch requests in the same test did get an answer.
- This fits [1Cat issue #649](https://github.com/1CatAI/1CatRT/issues/649), which reports that exactly these weights do not stop thinking. See run 3 for what the thinking looks like.
- **The quality tests missed this completely.** Qwen scored 30/30 on Java questions and 4/4 on hard tasks with unlimited thinking. Only a longer coding task showed the problem.
- The 453 t/s for Dutch is only the answer. A person waits 22 s first, so the answer is finished later (23 s) than without thinking (6 s).

## Run 3: the same Qwen weights, new 1Cat

**Setup:** same files as run 2, on 1CatRT `c961b11`, DFlash2 with up to 7 draft tokens, up to 64 requests at once (chosen by 1Cat).

**Why:** to separate the software from the model, and to see if the new version solves the endless thinking.

| Without thinking | Old 1Cat (4 slots) | New 1Cat | Difference |
|---|---|---|---|
| Dutch, 1 user | 109 t/s | 129 t/s | +19% |
| Code, 1 user | 417 t/s | 444 t/s | +6% |
| 4 users, total | 613 t/s | 576 t/s | -6% |
| 8 users, total | 663 t/s | 809 t/s | +22% |
| 16 users, total | 696 t/s | 968 t/s | +39% |
| Typical wait with 16 users | 21 s | 0.3 s | |
| Reading 259,000 tokens | 116 s | 103 s | 11% less time |

**What we learned**
- Quality did not change beyond one point: Python 30, Java 28 / 28 / 30 (none, capped, unlimited), the same as on the old version.
- **The new 1Cat does not solve the endless thinking.** Again 16 of 17 coding requests with unlimited thinking had no complete answer after 16,000 tokens. All 20 Dutch requests did.
- **It is not a simple loop.** The end of the thinking in the three single-user requests is sensible text about the code. The model keeps checking and extending ("Now, final answer." and then more thinking) instead of finishing. That differs from the repeated sentences in issue #649.
- So the engine is not the cause. What remains is this set of weights or the model itself. Runs 4 and 5 use other weights.
- 1Cat's own `thinking_token_budget` also works for Qwen, but writes slower (about 97 t/s overall for Dutch), as with Nano.
- With the same engine, most of Nano's lead with 16 users is gone: 971 against 968 t/s. Nano keeps a clear lead in reading and in Dutch.

## Run 4: NVIDIA's version of Qwen3.8-27B, 1Cat 1.5.4

**Setup:** `nvidia/Qwen3.8-27B-NVFP4` (20 GB: attention in 8-bit, the rest in 4-bit), DFlash2, 4 slots. The new 1Cat cannot load these weights (see below), so compare this run with run 2.

**Why:** issue #649 blames the 4-bit attention layers for the endless thinking. This version keeps those in 8-bit.

| Without thinking, 1Cat 1.5.4 | QUASAR (run 2) | NVIDIA | Difference |
|---|---|---|---|
| Dutch, 1 user | 109 t/s | 89 t/s | -18% |
| Code, 1 user | 417 t/s | 343 t/s | -18% |
| 4 users, total | 613 t/s | 511 t/s | -17% |
| 16 users, total | 696 t/s | 540 t/s | -22% |
| Reading 259,000 tokens | 116 s | 128 s | 11% more time |
| Python / Java | 30 / 28 | 30 / 29 | one question |

**What we learned**
- Slower everywhere, with the same quality within one question per test.
- **The thinking is not fixed here either:** 16 of 17 coding requests reached the 16,000-token limit, and so did 1 of 20 Dutch requests.
- We have now seen the same 16 of 17 with three sets of weights and two engine versions. For us, 8-bit attention layers are not the solution. A thinking limit is.

## Run 5: Qwen3.8-27B in full 8-bit, new 1Cat

**Setup:** `Qwen/Qwen3.8-27B-FP8` (29 GB), DFlash2, 1CatRT `c961b11`, on C4140-2.

**Why:** to see if less compression gives better answers, and if the endless thinking comes from the 4-bit weights.

| Without thinking, new 1Cat | 4-bit (run 3) | 8-bit | Difference |
|---|---|---|---|
| Dutch, 1 user | 129 t/s | 102 t/s | -21% |
| Code, 1 user | 444 t/s | 366 t/s | -18% |
| 4 users, total | 576 t/s | 524 t/s | -9% |
| 16 users, total | 968 t/s | 966 t/s | none |
| Reading 259,000 tokens | 103 s | 107 s | 4% more time |
| Python / Java | 30 / 28 | 30 / 28 | none |

**What we learned**
- **8-bit did not score better on any of our tests**, and is about 20% slower for one user. For this work, 4-bit costs no quality that we can measure.
- **The endless thinking is not caused by the compression.** With the official 8-bit weights, 16 of 17 coding requests again had no complete answer after 16,000 tokens. That is the same count as with the 4-bit weights, on either engine. All 20 Dutch requests did finish.
- So it is how this model behaves with thinking on, at least for this task, with these settings (temperature 0.6, no repetition penalty, 16,000 tokens). We did not test other settings or more room.

## Run 6: Qwen4-35B-A3B, new 1Cat

**Setup:** `RadixArk/Qwen4-35B-A3B-NVFP4` (44 GB), DFlash2 from `incoai`, INT8 context memory, 1CatRT `c961b11`, on C4140-2. Like Nano, it uses only a small part of itself per token.

| Thinking | Java (30) | Dutch, 1 user | Code, 1 user | 16 users, total |
|---|---|---|---|---|
| none | 29 | 281 t/s, no wait | 775 t/s, no wait | 1,816 t/s |
| capped at 500 | 30 | 279 t/s after 0.6 s | 765 t/s after 1.2 s | 1,472 t/s |
| low | 30 | 277 t/s after 0.5 s | 758 t/s after 7 s | 831 t/s |
| high | 30 | 302 t/s after 1.7 s | **incomplete answer** | 443 t/s |

It read 259,000 tokens in 16 seconds. On paper it is the fastest model with the best scores.

**But its Dutch text is partly broken.** In 25 of 80 Dutch answers we found Chinese characters in the middle of a sentence, and 2 of those never recovered and repeated the same characters until the server cut them off. In the same check, Nano had none in 148 answers; the Qwen3.8 runs had 2 in 481 (`scripts/fair/garbage.py`).

**We looked for the cause** with 48 new Dutch requests per setting (temperature 0.6, 8 at once, no thinking):

| Setting | Answers with Chinese characters | Of which endless repeats | Total speed |
|---|---|---|---|
| DFlash2 from `incoai`, INT8 context memory (as tested) | 10 of 48 | 0 | 1,054 t/s |
| DFlash2 from `RadixArk`, INT8 | 13 of 48 | 0 | 1,058 t/s |
| Built-in MTP-4, INT8 | 6 of 48 | 1 | 1,262 t/s |
| No speculation, INT8 | 10 of 48 | 1 | 1,046 t/s |
| No speculation, FP16 context memory | 9 of 48 | 0 | 1,027 t/s |

It happens with every setting, so speculative decoding and the context memory format are **not** the cause. We first suspected the DFlash2 version because of issue #1938; that was wrong for this problem. What was left: these 4-bit weights, the 1Cat code for this model, or the model itself. Run 7 tests the first one. With 48 requests per setting, the differences between the rows can be chance.

**Our quality tests did not see this.** They check facts and code, not whether the text is clean. We only found it because two answers were cut off for no clear reason. Read the output, not only the score.

## Run 7: Qwen4 in the official 8-bit version

**Setup:** `Qwen/Qwen4-35B-A3B-FP8` (56 GB), same engine, same machine, same 48 Dutch requests as above.

**Why:** we had an older note that advises against the 4-bit version we used, because part of its data for speculation is missing. If the 8-bit version wrote clean Dutch, the 4-bit weights would be the likely cause.

Broken means Chinese characters or an endless repeat; one 4-bit answer had only the repeat.

| Setting (INT8 context memory) | 4-bit: broken answers | 8-bit: broken answers |
|---|---|---|
| No speculation | 11 of 48 | 6 of 48 |
| Built-in MTP-4 | 6 of 48 | 11 of 48 |
| DFlash2 from `incoai` | 10 of 48 | 6 of 48 |
| **Together** | **27 of 144** | **23 of 144** |

**What we learned**
- **The 4-bit weights are not the cause.** 19% against 16% is no real difference.
- What is left is the 1Cat code for this model, or the model itself. We cannot tell them apart without another engine.
- One hint towards the model: the Chinese words usually fit the sentence (`此前` means "before", `重要` means "important"). It looks like switching language, not like random damage. That is our reading, not proof.
- We had decided beforehand to run the full comparison only with at most 2 broken answers of 144, so there are no speed or quality scores for the 8-bit version.
- All of this is with temperature 0.6 and no thinking. We did not try a lower temperature or a system prompt that asks for Dutch only.

## About the second node

Runs 3 and 4 run on the first node, runs 5 and 6 at the same time on a second one (C4140-2), to save time. The nodes have the same four GPUs, clock speed and NVLink layout, but differ in ECC (on / off), driver (580.196 / 580.178) and CPU (Xeon 6138 / 6152). So the second node starts with a **calibration**: the speed test of run 3 without thinking, with the same files. **Result: the second node is equal within 4%** (Dutch 130 against 129 t/s, code 450 against 444, 16 users 1,004 against 968, reading within 2%). Its GPUs do run hotter, 80 to 83 °C under full load.

### What went wrong in these runs

- **Run 4:** the new 1Cat cannot load NVIDIA's weights: it fails on the 4-bit output layer (`failed to convert sharded lm_head 'lm_head.weight' (dtype=U8 ...) to FP16`). This run therefore uses 1Cat 1.5.4, so compare it with run 2.
- **Run 6, first try:** with FP8 context memory and DFlash2, Qwen4 answered single questions, but the server crashed about 17 seconds after starting to work, as soon as several requests came at once (`CUDA error 719`, Xid 43 on three GPUs). INT8 context memory, which 1Cat's own recipe uses, did not crash.

- **Run 6, search for the cause:** four of five settings did not start at first. Each setting makes its own 45 GB copy of the model in RAM and our script did not remove the previous one.

## Mistakes we made, so you don't have to

1. **Comparing thinking with non-thinking.** It made one model look slow and the other careless.
2. **Answer limits that were too tight.** Nano dropped to 19/30 on Java only because it was cut off at 1,500 tokens. With room it scored 29 or 30.
3. **Counting thinking tokens as speed.** A model that thinks for 10,000 tokens looks very fast while the user waits 36 seconds.
4. **The same token room for both models at the edge of the window.** The long text is 188,000 tokens for Nano and 253,000 for Qwen, so prompt plus room did not fit for Qwen and the request failed.
5. **A scorer that was too strict.** It rejected "5.267" (Dutch notation), "4." and "Vier". All models are now scored by one written rule.
6. **An ambiguous question.** One Java question asks for a constant that is defined twice with different values. Nano without thinking lost a point on it, so its 24 could fairly be 25.

7. **Trusting scores without reading the text.** Qwen4 scored highest while 1 in 5 Dutch answers or more had stray Chinese characters. We now scan all answers for that.

## Limits of this test

- One quality run per mode. A difference of one or two points says nothing.
- All models are close to the maximum on most tests, so these tests separate them mainly on speed.
- Our check for broken text only finds Chinese, Japanese and Korean characters and endless repeats, not other language mistakes.
- Speed prompts are short Dutch texts and one coding task. With speculative decoding, speed depends strongly on the kind of text.
- The code answers differ in length per model, so compare tokens per second there, not the time to finish.
- Compare Nano (run 1) with Qwen on the same engine (run 3), not with run 2, if you want to judge the models.

## Repeat it yourself

Scripts are in [scripts/fair](scripts/fair): `fairgen.py` (the thinking modes), `fairproxy.py` (forces one mode on existing tests), `fairspeed.py` (speed), `fair-run*.sh` (the runs) `garbage.py` (finds broken text) and `report.py` (the tables).
