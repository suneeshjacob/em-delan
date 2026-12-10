#!/bin/bash
# Cold/warm back-EMF drift experiment on the SO-101 follower (joints 1-5), about 20 minutes.
# Before starting: the arm must have been unpowered for at least 1 hour (cold motors).
# Usage (from the so101_probe folder):   bash so101_drift.sh /dev/cu.usbmodem5B790187491
# Every step asks for Enter before torque goes on; Ctrl-C stops at any time.
set -e
P=${1:-/dev/cu.usbmodem5B790187491}
S=so101_probe.py
IDS=1,2,3,4,5
cd "$(dirname "$0")"
test -f "$S" || { echo "run this script from the folder that contains $S"; exit 1; }

temps () {   # median temperature per joint over the last 10 s of a run (spurious register spikes are ignored)
python3 - "$1" <<'EOF'
import sys, numpy as np
z = np.load(f"so101_data/{sys.argv[1]}.npz"); t = z["t"]; T = z["temp"][:, :5].astype(float)
m = np.median(T[t > t[-1] - 10], 0)
print(f"   {sys.argv[1]}: median temperature (deg C) joints 1-5 over the last 10 s:", m.astype(int).tolist())
sys.exit(3 if m.max() > 60 else 0)
EOF
}

echo "== Step 0: check the servos (positions, temperatures)"
python3 $S scan --follower $P --ids $IDS
echo
echo "If any joint is outside its limits, the runs below refuse to start."
echo "In that case stop here (Ctrl-C), run:  python3 $S pose --follower $P --ids $IDS  and restart this script."
read -p "Press Enter to continue... "

echo "== Step 1: cold run (same motion as run 1, 66 s)"
python3 $S excite --follower $P --ids $IDS --seed 1 --tag cold_s1
temps cold_s1 || true

echo "== Step 2: warm-up (5 min of motion)"
python3 $S excite --follower $P --ids $IDS --seed 7 --seconds 300 --tag warmup
if ! temps warmup; then
  echo "   a joint is above 60 deg C: stopping here. Lower the arm and let it cool."; exit 1
fi

echo "== Step 3: warm run (same motion as run 1, 66 s); start it right away"
python3 $S excite --follower $P --ids $IDS --seed 1 --tag warm_s1
temps warm_s1 || true

echo "== Step 4: warm stall test (hold each joint firmly when asked, as before)"
python3 $S stall --follower $P --ids $IDS --joints $IDS --out so101_data/warm_stall

echo
echo "Done. Lower the arm before switching off. New files: so101_data/cold_s1.npz, warmup.npz, warm_s1.npz, warm_stall/"
