# 8× V100-32GB over c4140 + c4130-2: testlog (2026-11-26)

Uitvoering van het testplan "LLM-inferentie op 2× C4140" (Sayf, 2026-11-26), met twee afwijkingen in de hardware:
node 2 is **c4130-2** (Dell **C4130**, 128 GB RAM) in plaats van een C4140; node 1 is **c4140** (320 GB RAM).
c4140-2 (4×16 GB) doet niet mee en houdt de scrib-r-productieworkers. ECC-test en burn-in van c4140: **overgeslagen** (besluit Sayf).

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
