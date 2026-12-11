#!/usr/bin/env bash
# Wait for the main Square-state sweep (launcher PID $1) to exit, set the matched teacher
# probability from the finished IBRL runs, then start the Q-filter ablation sweep detached.
set -euo pipefail
cd /home/kevinlien/ibrl
while kill -0 "$1" 2>/dev/null; do sleep 60; done
P=$(.venv-jax/bin/python - <<'PY'
import re, glob, numpy as np
v = [float(m.group(1)) for f in glob.glob("exps/reproduce/square_state/ibrl/seed*/train.log")
     for m in re.finditer(r"^\d+: actor/bc_train\s*:\s*([\d.]+)", open(f).read(), re.M)]
print(f"{np.mean(v):.3f}")
PY
)
sed -i -E "s/(random_bc_prob: )[0-9.]+( +# set at launch.*)/\1${P}\2/" scripts/sweeps/square_state_qfilter.yaml
echo "matched random_bc_prob = $P"
grep -n "random_bc_prob" scripts/sweeps/square_state_qfilter.yaml
set -a; source .env; set +a
mkdir -p exps/reproduce
nohup setsid .venv-jax/bin/python scripts/launch_sweep.py --config scripts/sweeps/square_state_qfilter.yaml \
  --run_root exps/reproduce/square_state_qfilter --seed 1 2 3 > exps/reproduce/square_state_qfilter.launcher.log 2>&1 < /dev/null &
echo "ablation launcher pid $!"
