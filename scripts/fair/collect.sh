#!/usr/bin/env bash
# Copy the results of the fair comparison from the test node into the repo, then rebuild the tables.
# repo.json / repo.log / battery.log stay behind on purpose: the Python/Java test uses private code. Only its scores are published.
# Usage: collect.sh <ssh-host>
set -euo pipefail
cd "$(dirname "$0")/../.."; D=results/2026-12-18-fair-c4140; mkdir -p $D
rsync -a --prune-empty-dirs --exclude='.tmp*' --exclude='repo.*' --exclude='battery.log' --include='*/' --include='*.json' --include='progress.log' --include='sweepfix.log' --include='temp.log' --exclude='*' "$1:/data/bench-run/m5-results/fair/" $D/
ssh "$1" 'cd /data/bench-run/m5-results/fair; find . -name repo.json | sort | while read f; do python3 -c "
import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception: sys.exit()
print(json.dumps({\"run\":sys.argv[1][2:-10],**{k:{\"score\":v[\"score\"],\"n\":v[\"n\"],\"missed\":[i*10+j+1 for i,b in enumerate(v[\"batches\"]) for j,o in enumerate(b[\"ok\"]) if not o]} for k,v in d.items()}}))" "$f"; done' > $D/practice-scores.jsonl
python3 scripts/fair/report.py $D > $D/TABLES.md; echo "$D/TABLES.md"
