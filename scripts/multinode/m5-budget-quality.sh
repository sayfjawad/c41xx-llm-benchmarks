#!/usr/bin/env bash
# Quality with a thinking cap (effort low + thinking_token_budget), caps 500 and 1000 at the same time.
# The tests keep their own max_tokens. Quality only: speeds are not valid, the two runs share the GPUs.
B=/data/bench-run; O=$B/m5-results/nano/budget; M=mistral-5-nano; mkdir -p $O
run(){ local n=$1 port=$2 R=$O/$1; mkdir -p $R
  THINK_BUDGET=$n MIN_TOK=0 python3 $B/m5-proxy.py $port 8093 & local P=$!; sleep 1
  ( cd $B/c41xx/scripts; BENCH_MAX_TOKENS=8000 OUT_DIR=$R ./run_vllm_battery.sh $M $port nano-cap$n --steps hard,longctx,notulen,tools,knowledge,math > $R/battery.log 2>&1
    python3 summarize_runs.py --results-dir $R nano-cap$n > $R/summary.txt 2>&1 ) & local Q=$!
  ( cd $B/c41xx/scripts; BENCH_URL=http://127.0.0.1:$port REPO_DIR=$B/repo-corpus python3 bench_repo.py $M $R/repo.json > $R/repo.log 2>&1 )
  wait $Q; kill $P; }
run 500 8095 & A=$!; run 1000 8096 & C=$!; wait $A $C
echo BUDGET-KLAAR > $O/done
