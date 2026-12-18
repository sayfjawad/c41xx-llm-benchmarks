#!/usr/bin/env bash
# Rerun of tests that were cut off by max_tokens while the model was still reasoning; only the budget changes (8000).
B=/data/bench-run; O=$B/m5-results/nano; R=$O/rerun8000; mkdir -p $R; M=mistral-5-nano; L=$R/progress.log
until grep -q FOLLOWUP-KLAAR $O/answerspeed.log; do sleep 3; done
KEEP_THINKING=1 python3 $B/m5-proxy.py 8094 8093 & P=$!; sleep 1; cd $B/c41xx/scripts
python3 bench_notulen_repeat.py 8094 $M 5 --nothink --out-dir $R > $R/notulen.log 2>&1; tail -3 $R/notulen.log >> $L
BENCH_URL=http://127.0.0.1:8094 REPO_DIR=$B/repo-corpus python3 bench_repo.py $M $R/repo.json >> $L 2>&1
t=$(date +%s); python3 bench_longctx_sweep.py 8094 $M --out-dir $R --sizes 1150000 2>&1 | grep -E 'status|fout|error' >> $L; echo "sweep 1150000 took $(( $(date +%s)-t )) s" >> $L
kill $P; echo RERUN-KLAAR >> $L
