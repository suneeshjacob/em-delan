#!/bin/bash
# Round 5: SO-101 hardware data only. (E2) QS-DeLaN with a learnable voltage-input filter, (E3) history-based
# network on the hardware, and EM-/QS-DeLaN re-run with the same code. 10 seeds, 3000 iterations, 50 jobs.
# Usage (from /root/work/em_delan/round5):   bash run_round5.sh smoke                 (about 3 min)
#                                             nohup bash run_round5.sh all > logs_round5.txt 2>&1 &
set -e
source ~/sos_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R5=/root/work/em_delan/round5
DATA=/root/work/em_delan/round3/so101/data
cd "$R5"
for f in excite_s1 excite_s2 excite_s3; do test -f "$DATA/$f.npz" || { echo "missing $DATA/$f.npz"; exit 1; }; done
if [ "${1:-all}" = "smoke" ]; then
  (cd code && python round5.py "$DATA" /tmp/r5smoke 1 QSFd,H5 20 && python summarize5.py /tmp/r5smoke 20)
  echo "== smoke passed"; exit 0
fi
mkdir -p results logs
for s in $(seq 1 10); do for g in EMd,QSd QSFd EMk,QSk QSFk H5,H10; do echo "$s $g"; done; done > jobs.txt
echo "[$(date +%T)] start ($(wc -l < jobs.txt) jobs on 16 workers)"
cd code
xargs -a ../jobs.txt -P 16 -L 1 sh -c \
  'python round5.py ../../round3/so101/data ../results $0 $1 > ../logs/r5_s$0_$1.log 2>&1 || echo "FAILED $0 $1"'
python summarize5.py ../results > ../results/round5_summary.txt
cd "$R5"
cat results/round5_summary.txt
echo "[$(date +%T)] all done"
OUT=~/em_delan_round5_results_$(date +%Y%m%d_%H%M).tar.gz
tar czf "$OUT" results logs logs_round5.txt 2>/dev/null || tar czf "$OUT" results logs
echo "results: $OUT"
