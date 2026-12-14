# Run Journal — Comet 60B on c4140 + c4140-2 (2026-12-09)

Model: MultiverseComputingCAI/Comet_60B_A12B_BF16
(61.1B total / 12.3B active MoE, 22-of-512 routed experts + 1 shared per layer,
hybrid Mamba2(40)/Attention(8), RADIO vision encoder, MTP spec layer;
arch `NemotronH_Omni_Reasoning_V3` → mapped to `nano_nemotron_vl` in the 1Cat-vLLM image)

Engine: 1Cat-vLLM, image `1cat-vllm-rdma:comet` (31.8 GB), **1.6.x era**
(user-confirmed; pip metadata inside the image says 1.5.1 = stale dist-info;
`sm70_profiles/acceleration.py` present = 1.6.x feature; MoE traceback line
numbers match v1.6.1 sources). Repo ~/git/1Cat-vLLM is at v1.6.1+1 (d04898a).
Fallback reference: Qwen3-Coder-30B-A3B (MoE) ran healthy 15h+ on a **1.5.x**
image (`1cat154-rdma:local`) on 4×V100/TP4 → sm_70 MoE itself works;
if the MoE IMA persists on 1.6.x, a 1.5.x-based rebuild is the fallback.
dtype: `half` (FP16 — vLLM hard-rejects `bfloat16` on sm_70)
kv-cache: `fp8_e5m2`, mamba ssm-cache `float32`, mamba-cache-mode `align`
patch: `radio.py` vision-tower dtype cast (bind-mount, md5 03a8eb67f1315c74882b648897fa998e)

Topology: 2 nodes × 4× V100-SXM2-32GB = 256 GB VRAM
Link: 100G RoCE c4140(enp94s0np0, 10.77.77.1) ↔ c4140-2(enp94s0f0np0, 10.77.77.2),
MTU 9000, NCCL allreduce 512 MiB busbw 11.8 GB/s (world=8, verified 2026-12-09)
Model files: 135 files / 122,276,339,768 bytes / manifest md5 431605ea66de545a4993f643b4a99d74 (identical on both nodes)

Goal: serve at the 262K context benchmark convention and run the 43-point battery.

Times below are UTC (docker log time on c4140-2).

## Run overview

| Run | Topology | Parallelism | max-model-len | mm limit | offload | Outcome |
|-----|----------|-------------|---------------|----------|---------|---------|
| R1 | c4140-2 single | TP4+EP | 32K | img16+vid1 | 8 GB | killed after 9 min (completion unverified) |
| R2 | c4140-2 single | TP4+EP | 262K | img16+vid1 | 8 GB | OOM: Triton SSD-warmup during profile_run |
| R3 | c4140-2 single | TP4+EP | 262K | img16+vid1 | 16 GB | OOM: same + cudaErrorIllegalAddress |
| R4 | 2-node | PP2×TP4 | 262K | img16+vid1 | 0 | rejected at config: `NotImplementedError: Pipeline parallelism is not supported` (model class lacks `SupportsPP`, vllm/config/model.py:1210) |
| R5 | 2-node | TP8+EP | 262K | img16+vid1 | 0 | OOM in profile_run (fast, ~10:05) |
| R6 | 2-node | TP8+EP | 160K | img16+vid1 | 0 | OOM: SSD-warmup, 3.9 min into autotune (~10:13) |
| R7 | 2-node | TP8+EP | 128K | img8+vid1 | 0 | OOM: SSD-warmup; plateau 28.4 GB/GPU (~10:29) |
| R8 | 2-node | TP8+EP | 128K | img4+vid0 | 0 | IMA (no OOM): crashed in MoE/fused_moe path, 9.5 min into warmup; plateau 25.2 GB/GPU stable |
| R9 | 2-node | TP8 (no EP) | 128K | img4+vid0 | 0 | IMA (no OOM): identical fused_moe traceback as R8 (~9.6 min warmup, TP3 first) → EP all-to-all ruled out; fault is in the TRITON modular-MoE kernel path itself |
| R10 | 2-node | TP8 (no EP) | 128K | img4+vid0 | 0 | superseded in ~5 min: `VLLM_SM70_AUTO_PROFILE=0` does NOT disable the Flash-V100 0.0.3 compile block (verified in its own log) → replaced by R11 |
| R11 | 2-node | TP8 (no EP) | 128K | img4+vid0 | 0 | IMA (no OOM): same fused_moe path at 11:17:08 (9.3 min after warmup start), both nodes fault in the same second (rank0 TP2 / rank1 TP5) → `TORCH_COMPILE_DISABLE=1` does NOT help; SM70 compile path fully ruled out |
| R12 | 2-node, DISK trees | TP8 (no EP) | 128K | img4+vid0 | 0 | IMA (no OOM) at 13:17:29, ~7.5 min (warm triton cache): **same `modular_kernel.py`/`workspace.py` frames as R8–R11** — the 1Cat 1.5.4 tree contains the SAME modular TRITON MoE kernel generation as 1.6.x (not the older monolithic path); both nodes fault simultaneously (TP lockstep again); TRITON backend auto-selected |
| R13 | 2-node, DISK trees | TP8 (no EP) | 128K | img4+vid0 | 0 | FAST-FAIL (1.5 min, by design): `--moe-backend batched_triton` rejected at backend selection — `kernel does not support ('standard',) activation format` (BatchedTritonExperts requires the pre-batched weight layout; Comet ships standard layout = model property, not configurable). All 4 unquantized backends now ruled out: FlashInfer×2 (sm_70 infeasible), TRITON (IMA), BATCHED_TRITON (activation format). No env switch exists to bypass the shared workspace manager (`VLLM_DEBUG_WORKSPACE` = logging only) |

**Route change R12 (disk):** both images extracted to disk on both nodes
(`/data/vllm-1.5x` 12G, `/data/vllm-1.6x` 20G — `docker export` of
`1cat154-rdma:local` / `1cat-vllm-rdma:comet`); venv re-pointed (pyvenv.cfg home,
bin symlinks, 61 shebangs) so the tree runs self-contained on-host
(torch bundles cudart, triton bundles ptxas — no LD_LIBRARY_PATH needed;
host glibc 2.43 matches the image's). Launcher: `/tmp/comet-disk-node.sh`;
tree prep: `/tmp/prepare-vllm-tree.sh` (idempotent). 1.5.4 verified: all launch
flags present (mamba-cache-mode, limit-mm-per-prompt, moe-backend,
FLASH_ATTN_V100 backend, master-port, …), registry maps
`NemotronH_Super_Omni_Reasoning_V3` → `nano_nemotron_vl` (2 entries, same as
1.6.x), smoke test `import vllm/torch` + CUDA + 4 GPUs OK.

Launch flags (final, R8): see `raw/launch-comet-mn-node.sh`.
Ranks: rank0 = c4140-2 (API on 127.0.0.1:8090), rank1 = c4140 (headless);
master-addr = rank0 IP (10.77.77.2), master-port 29501.

## Findings

1. **The profile_run dummy sequence = max-model-len + mm placeholder tokens.**
   `video: 1` alone adds ~33,936 dummy tokens (160K run: 197,776 = 163,840 + 33,936);
   `image: 16` adds ~1K. The dummy length, not the text window, drives profile memory.
2. **Profile pre-allocation is the memory killer on 8×32GB.**
   Weights = 122.3 GB / 8 = 15.3 GB/GPU. R7 measured plateau 28.4 GB/GPU
   (≈13 GB/GPU of profile pre-allocation) → OOM on the SSD-warmup autotune's
   next small allocation, then cascading `cudaErrorIllegalAddress` + engine death.
   R8 (mm img4+vid0) plateau 25.2 GB/GPU → 5.2 GB under the 30.4 GB budget (0.95 util).
   262K text is not servable on 8×32GB without offload (profile peak exceeds headroom).
3. **PP is not an option**: `nano_nemotron_vl` does not implement `SupportsPP`;
   implementing it for a hybrid Mamba2/Attention MoE is real development work
   (per-stage mamba state partitioning, correctness risk). TP8 is the only 2-node route.
4. **SM70 acceleration profile disabled at TP8**: 1Cat `acceleration.py` contract
   expects `tensor_parallel_size=4` — profile_hardware/dflash2/long_context operators
   are all off under TP8 (perf impact on prefill/decode still to measure).
5. **Warmup is ptxas-JIT bound, not a CPU limit**: 4 `ptxas` processes (one per GPU
   worker) at 100% CPU, ~30–60 s per kernel, new PIDs rolling continuously.
   No docker/cgroup limits exist (cpu.max=max, cpuset = all 80/88 cores) —
   ptxas is inherently single-threaded; more cores cannot speed it up.
   GPU util 0% during compilation is normal.
6. **Triton cache is ephemeral per container** — every cold start re-JIT-compiles all
   Mamba2 kernels. Fix for future runs: persistent `TRITON_CACHE_DIR` bind-mount.
7. **No per-run CPU quota**: both nodes run the containers with unlimited CPU and full
   cpuset — the "limited CPUs busy" observation is the 4-worker × single-threaded-
   ptxas pattern, not a throttle.
8. **R8 cleared the memory wall and exposed a kernel-level bug**: zero OOM in the log,
   memory plateaued at 25.2 GB/GPU (5.2 GB under budget) for ~10 min, then
   `cudaErrorIllegalAddress` in the **MoE path** during `profile_run`
   (traceback: nemotron_h layer → fused_moe/layer.py:1320 → moe_runner
   → unquantized_fused_moe → modular_kernel → workspace.py:110/175, no OOM variant
   anywhere in the log). R2–R7 died in the Mamba2 warmup before reaching MoE,
   so this fault was masked by the OOMs.
9. **R9 (no EP) reproduced the exact same fused_moe IMA** (same frames, ~9.6 min,
   zero OOM) → the cross-node EP all-to-all is ruled out. The backend in use is
   **TRITON** ("Using TRITON Unquantized MoE backend out of potential backends:
   [FlashInfer TRTLLM, FlashInfer CUTLASS, TRITON, BATCHED_TRITON]" — the FlashInfer
   backends are not feasible on sm_70). The fault is in the 1.6.x modular TRITON
   MoE path (or its interaction with the SM70 auto-profile compile policy).
10. **The SM70 auto-profile is a prime suspect**: the image logs
   `SM70 acceleration status: {'profile': 'qwen38_27b_nvfp4_dflash2'...}` — Comet
   (61B hybrid Mamba+MoE, FP16) is being matched onto the dense-Qwen3.8-27B-NVFP4
   contract, and the SM70 Flash-V100 compile policy stays active
   (`mode=VLLM_COMPILE, cudagraph_mode=FULL_AND..., combo_kernels=True`,
   "Extending SM70 ... compile range endpoint to 4097 for CUDA graph capture").
   Operators individually fail their contract checks and disable, but the base
   compile-graph/combo-kernel path is still engaged — untested on this model
   family. R10 sets `VLLM_SM70_AUTO_PROFILE=0` to fall back to stock vLLM
   behavior. If the IMA persists, next levers: BATCHED_TRITON backend
   (bind-mount oracle patch) or a 1.5.x-based image rebuild (v1.5.1 supports
   this architecture — verified: nano_nemotron_vl.py + nemotron_h.py + registry
   entries all present in the v1.5.1 tag).
11. **R11 (compile disabled) still IMA'd, at the same moment** (11:17:08, 9.3 min
   after warmup start, zero OOM) — the SM70 Flash-V100 compile block is fully
   ruled out. Also confirmed: the fault is simultaneous on BOTH nodes
   (rank0 first ERROR = Worker_TP2 11:17:08, rank1 first ERROR = Worker_TP5
   11:17:08) — TP lockstep means the buggy kernel runs on all 8 GPUs at once
   and every rank detects the poisoned context at its next sync. "Crashes on
   c4140-2" was an artifact of where the EngineCore aggregates and logs.
12. **TRITON works on V100** (user's doubt, resolved with evidence): our own
   runs JIT-compiled and executed Triton Mamba2 kernels on the V100s for 9+
   minutes before hitting the MoE path. What V100 lacks is FP8/BF16 hardware
   (hence `--dtype half`), not Triton. In the 1.6.x image TRITON is the only
   unquantized-MoE backend (FlashInfer needs newer arches; `--moe-backend`
   maps only triton/flashinfer_*/aiter — BATCHED_TRITON is reachable only via
   the oracle priority list, i.e. a code patch). The 1.5.x image uses a
   DIFFERENT (older, monolithic) MoE kernel generation — the one q3coder
   ran healthy on — so R12 tests the model against that generation.
13. **R12 disk route, launch attempts 1–5 (no docker):**
    a. attempt 1: `ulimit -l unlimited` fails on c4140 (hard memlock 8 MB, non-root)
       → `|| true` + rank1 via `sudo -E` (nopasswd sudo available on both nodes).
    b. attempt 2: `NemotronH_Omni_Reasoning_V3` not in the 1.5.4 registry
       (only Nano/Super variants) → one-line mapping added in-tree (same as the
       comet image's build patch).
    c. attempts 3–4: host compilers (gcc then g++) can't resolve the image
       `pyconfig.h`'s relative include `<x86_64-linux-gnu/python3.12/pyconfig.h>`
       → first fixed with `CPATH`/`C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH`.
    d. attempt 4 (rank1): CPATH **backfired on c4140** — it puts the image's
       glibc-2.39 dev headers on the search path of c4140's g++ 15.2 / glibc 2.43,
       mixing old+new glibc headers → inductor PCH compile dies in
       `ext/concurrence.h` (`__gthread_cond_t` brace-init vs unsigned int).
       c4140-2 (g++ 13.3, older host glibc) was unaffected — same env, opposite
       outcome. Fix: patch `pyconfig.h` to an **absolute** include
       (`"$TREE/usr/include/x86_64-linux-gnu/python3.12/pyconfig.h"`) and REMOVE
       the CPATH vars entirely. Verified: triton cuda_utils (gcc) +
       inductor-style C++ compile (g++, AVX512) pass on BOTH hosts with zero
       extra include paths.
    e. attempt 5 (current, 13:0x): both ranks up, rank0 reached encoder-cache init
       (131,044-token budget) — first time 1.5.x got past weight loading on this
       model. Next: Mamba2 SSD warmup (ptxas JIT, ~9–10 min cold; persistent
       `$TREE/.triton-cache` will shorten future boots) and the MoE dummy forward —
       the moment of truth for the IMA.
14. **Disk-tree environment recipe (for any future tree):** re-point pyvenv.cfg
    home + bin symlinks + shebangs to the tree root; patch pyconfig.h to an
    absolute include; do NOT export CPATH/C_INCLUDE_PATH/CPLUS_INCLUDE_PATH
    (glibc header mixup on hosts with a glibc newer than the image's);
    persistent `TRITON_CACHE_DIR=$TREE/.triton-cache`; c4140 rank1 needs
    `sudo -E` (memlock). All encoded in `/tmp/prepare-vllm-tree.sh` +
    `/tmp/comet-disk-node.sh` (both nodes).
15. **The 1Cat 1.5.4 tree is NOT a kernel-generation fallback**: its
    `fused_moe` is the same modular architecture as 1.6.x
    (`modular_kernel.py` frames 1817/1594/1388/1118 vs 1816/1593/1387/1117 —
    same code, +1 line offset). q3coder's healthy 15h+ run on 1.5.x proves the
    kernel generation works in general on V100, but Comet (512 experts, FP16,
    128K profile dummy) IMA's in the same `workspace.py _ensure_workspace_size`
    / `get_simultaneous` path on BOTH 1.5.4 (R12, 13:17:29, both nodes same
    second) and 1.6.x (R8–R11). The bug is Comet-specific in the shared
    modular TRITON MoE path, not a 1.6.x regression.
16. **R13 lever: BATCHED_TRITON backend.** In `oracle/unquantized.py`
    (both trees, both nodes): `BATCHED_TRITON` was already a valid CUDA
    backend (`fused_batched_moe.BatchedTritonExperts`), but
    `map_unquantized_backend()` only exposed {triton, flashinfer_trtllm,
    flashinfer_cutlass, aiter} to the `--moe-backend` CLI. One-line mapping
    patch added `"batched_triton"` → now `--moe-backend batched_triton`
    selects it explicitly; `_return_or_raise` runs the per-shape
    `is_supported_config` check at selection time (fast fail within ~1–2 min
    if infeasible).

## Raw data

- `raw/curves/` — GPU memory curves (5 s samples; columns: time, GPU0..GPU3 MiB).
  rank0 = c4140-2 (CET wall clock), rank1 = c4140 (UTC wall clock).
  - `R7-128k-mm81-rank1-gpumem.txt` — full curve of the 28.4 GB plateau run
  - `R8-128k-mm40-rank{0,1}-gpumem.txt` — in-progress run (final copy after completion)
  - (R5/R6 curves were not recorded; R7 rank0 curve was overwritten — plateau
     values 28,388/28,436 MiB recorded from the pre-overwrite analysis)
- `raw/logs/` — full container logs where recoverable:
  - `R7-128k-mm81-rank0-full.log`, `R7-128k-mm81-rank1-full.log`
  - (R5/R6 containers were removed on relaunch; R2/R3 logs lost)
- `raw/launch-comet-mn-node.sh` — final (R8) launch script, both ranks

## Conventions for future runs (journal)

- One directory per model-engagement: `results/<YYYY-MM-DD>-<node(s)>-<model>/`
- `RUNLOG.md` = this file: run overview table (one row per attempt, always append,
  never rewrite history), findings, raw-data index, battery results when done
- `raw/` = raw data per run: curves, logs, launch scripts (reproducibility)
- Result JSONs use the standard naming:
  `<node(s)>-<model>-<quant>-<engine>-<ctx>-<test>.json` (see METHODOLOGY.md)

## Battery

Pending — starts as soon as R8 reaches "Application startup complete".
Planned naming: `c4140+c4140-2-comet-60b-bf16-vllm-tp8-128k-<test>.json`.
Window deviation: 128K instead of the 262K convention (see Finding 2);
sweep sizes 8192/32768/65536/98304/110000, speed sizes 512/4096/32768/65536/110000.
