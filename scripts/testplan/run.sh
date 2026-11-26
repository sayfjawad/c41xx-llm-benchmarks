#!/bin/bash
# run.sh <seconden> : burn-in in de 1Cat-container + 10s-telemetrie in /data/testplan/<datum>/
set -u
secs=${1:-900}; out=/data/testplan/$(date +%F)/burnin-$(hostname)-$(date +%H%M); mkdir -p $out; cd $out
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,temperature.memory,power.draw,clocks.sm,utilization.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.sw_power_cap --format=csv -l 10 > telemetry.csv & T=$!
docker run --rm --name burnin --gpus all --ipc host -v /data/testplan/burn.py:/burn.py:ro --entrypoint python3 1cat152-rdma:local /burn.py $secs > burn.log 2>&1; rc=$?
kill $T
nvidia-smi -q -d ECC > ecc.txt; dmesg | grep -iE 'xid|mce|hardware error|aer:.*error' > dmesg-errors.txt
echo "rc=$rc" >> burn.log; echo $out
