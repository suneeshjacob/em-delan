#!/bin/bash
# EM-DeLaN simulation study.   Usage:  bash run_hpc.sh STAGE   (NWORK=<processes> to change the parallelism)
#   check    quick test (2-5 min)
#   repro    reproduce every number, table and figure of the draft (seeds 1-5)
#   bias     3R gain-bias study (longer training, wider networks, pitch anchor, more data, oracle gains)
#   seeds    extra seeds (default 6-20) for the main table, anchoring, applications and excitation design
#   collect  pack all results into one small .tar.gz to send back
#   all      repro, bias, seeds, collect in this order
#   check2   quick test of the round-2 code (about 5 min)
#   round2   bias2 (signal-processing test of the 3R gain bias) + iters10k (benchmark at 10,000 iterations) + collect
cd "$(dirname "$0")"
[ -f "$HOME/sos_env.sh" ] && source "$HOME/sos_env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
PY=${PY:-python}
$PY -c "import numpy, scipy, matplotlib" 2>/dev/null || { echo "numpy/scipy/matplotlib not found: run 'source ~/sos_env.sh' or set PY=/path/to/python"; exit 1; }
mkdir -p logs
STAGE=${1:-check}
EXTRA_SEEDS=${EXTRA_SEEDS:-6-20}; export EXTRA_SEEDS

do_repro() {
  $PY -u hpc_jobs.py repro 2>&1 | tee -a logs/stage_repro.log
  $PY analyze_em.py em_paper > logs/analyze_repro.log 2>&1 && echo "tables/figures written to em_paper/"
}
do_bias()  { $PY -u hpc_jobs.py bias 2>&1 | tee -a logs/stage_bias.log; $PY analyze_bias.py | tee logs/analyze_bias.log; }
do_seeds() {
  $PY -u hpc_jobs.py seeds 2>&1 | tee -a logs/stage_seeds.log
  EM_SEEDS="1-5,$EXTRA_SEEDS" $PY analyze_em.py analysis_seeds > logs/analyze_seeds.log 2>&1 && echo "extended-seed tables in analysis_seeds/"
}
do_check2() {
  $PY -u -c "
import os, exp
exp.RESULTS = os.path.join(os.getcwd(), 'results_check'); os.makedirs(exp.RESULTS, exist_ok=True)
for kw in (dict(exact=True), dict(exact=True, gam_oracle=True), dict(h_I=5), dict(iters=60)):
    r = exp.run('3R', 'coupled', 'EM-DeLaN', 'V', 1, ood=False, tag='check2_', **({'iters': 30} | kw))
    print('ok', kw, 'gains', [round(g, 3) for g in r['el_est']['gam']], 'loss', round(r['final_loss'], 4), flush=True)
print('== check2 passed')"
}
do_round2() {
  $PY -u hpc_jobs.py bias2 2>&1 | tee -a logs/stage_bias2.log
  $PY analyze_round2.py > logs/analyze_round2.log 2>&1
  $PY -u hpc_jobs.py iters10k 2>&1 | tee -a logs/stage_iters10k.log
  $PY analyze_round2.py | tee logs/analyze_round2.log
  $PY analyze_bias.py > logs/analyze_bias.log 2>&1
}
do_collect() {
  out="em_delan_results_$(date +%Y%m%d_%H%M).tar.gz"
  tar czf "$out" --ignore-failed-read results results_diag app_results/*.json app_results/2R_coupled_1_traces.npz \
      em_paper/tables em_paper/figures em_paper/facts.json analysis_seeds bias_summary.md bias_summary.json \
      round2_summary.md round2_summary.json logs 2>/dev/null
  echo "send this file back: $(pwd)/$out ($(du -h "$out" | cut -f1))"
}
case "$STAGE" in
  check)   $PY -u hpc_jobs.py check ;;
  repro)   do_repro ;;
  bias)    do_bias ;;
  seeds)   do_seeds ;;
  collect) do_collect ;;
  all)     do_repro; do_bias; do_seeds; do_collect ;;
  check2)  do_check2 ;;
  round2)  do_round2; do_collect ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
