#!/bin/bash
# Round 4: (A) loss-scaling test of the 3R gain bias, (B) long and causal rollouts, (C) history-based baseline.
# Usage (from /root/work/em_delan/round4):   bash run_round4.sh smoke    (about 10 min)
#                                             nohup bash run_round4.sh all > logs_round4.txt 2>&1 &
set -e
source ~/sos_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
R4=/root/work/em_delan/round4
CODE=/root/work/em_delan
cd "$R4"
for f in exp.py emrhpn.py plant.py rigid.py nets.py ad.py; do test -f "$CODE/$f" || { echo "missing $CODE/$f"; exit 1; }; done
if [ "${1:-all}" = "smoke" ]; then
  python round4.py "$CODE" /tmp/r4smoke all 4 --smoke
  echo "== smoke passed"; exit 0
fi
mkdir -p results
echo "[$(date +%T)] task A start (40 runs)"
python round4.py "$CODE" results A 16
echo "[$(date +%T)] tasks B/C start (80 runs)"
python round4.py "$CODE" results BC 16
echo "[$(date +%T)] all done"
OUT=~/em_delan_round4_results_$(date +%Y%m%d_%H%M).tar.gz
tar czf "$OUT" results logs_round4.txt 2>/dev/null || tar czf "$OUT" results
echo "results: $OUT"
