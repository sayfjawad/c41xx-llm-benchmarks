#!/usr/bin/env python3
"""Per-layer tensor sizes of a (split) GGUF, split into MoE-expert tensors and the rest.
Used to plan -ot placement for expert offload (DeepSeek-V4.1 GGUF test, 2026-12-17).
Usage: gguf-layer-sizes.py <dir with *.gguf shards>"""
import collections
import glob
import re
import sys

import gguf

d = sys.argv[1]
exps = collections.defaultdict(int)
rest = collections.defaultdict(int)
other = 0
names = collections.Counter()
for f in sorted(glob.glob(f"{d}/*.gguf")):
    r = gguf.GGUFReader(f)
    for t in r.tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", t.name)
        if not m:
            other += int(t.n_bytes)
            continue
        layer, rest_name = int(m.group(1)), m.group(2)
        if "_exps" in rest_name:
            exps[layer] += int(t.n_bytes)
            names[re.sub(r"\.weight$", "", rest_name)] += 1
        else:
            rest[layer] += int(t.n_bytes)
GB = 1e9
print(f"non-layer tensors (embeddings, output, ...): {other / GB:.2f} GB")
print("expert tensor names:", dict(names))
tot_e = tot_r = 0
for layer in sorted(set(exps) | set(rest)):
    tot_e += exps[layer]
    tot_r += rest[layer]
    print(f"blk.{layer:2d}  experts {exps[layer] / GB:6.2f} GB   rest {rest[layer] / GB:5.2f} GB")
print(f"TOTAL experts {tot_e / GB:.1f} GB, rest {tot_r / GB:.1f} GB, other {other / GB:.1f} GB")
