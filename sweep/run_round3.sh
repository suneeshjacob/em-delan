#!/bin/bash
# Round 3: (1) back-EMF / viscous-friction sweep on the simulated 2R arm,
#          (2) SO-101 identification, 10 seeds x {3000, 10000} iterations, 7 model variants.
# Run from /root/work/em_delan/round3 inside tmux or with nohup.
set -e
source ~/sos_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R3=/root/work/em_delan/round3
cd "$R3"
CODE=$(dirname "$(grep -l "qs=False" $(find /root/work/em_delan -name emrhpn.py -not -path "*/round3/*") | head -1)")
echo "benchmark code: $CODE"
for f in plant.py rigid.py emrhpn.py ad.py nets.py; do test -f "$CODE/$f" || { echo "missing $CODE/$f"; exit 1; }; done
mkdir -p logs results/sweep results/so101

echo "[$(date +%T)] sweep start"
python sweep/ke_friction_sweep.py "$CODE" results/sweep 3000 16 > logs/sweep.log 2>&1
echo "[$(date +%T)] sweep done"

for it in 3000 10000; do for s in $(seq 1 10); do for g in EM,QS EMd,QSd EMk,QSk BB; do
  echo "$it $s $g"; done; done; done > so101_jobs.txt
cd so101/code
echo "[$(date +%T)] so101 start ($(wc -l < ../../so101_jobs.txt) jobs)"
xargs -a ../../so101_jobs.txt -P 16 -L 1 sh -c \
  'python so101_ident.py ../data ../../results/so101 $0 $1 $2 > ../../logs/so101_it$0_s$1_$2.log 2>&1 || echo "FAILED $0 $1 $2"'
python so101_summary.py ../../results/so101 3000  > ../../results/so101_summary_3000.txt
python so101_summary.py ../../results/so101 10000 > ../../results/so101_summary_10000.txt
cd "$R3"
echo "[$(date +%T)] all done"
OUT=~/em_delan_round3_results_$(date +%Y%m%d_%H%M).tar.gz
tar czf "$OUT" results logs
echo "results: $OUT"
