#!/usr/bin/env bash
# Wait for the strong-teacher launcher (PID $1) and the weak BC teacher, then launch the weak-teacher sweep.
cd /home/kevinlien/ibrl
P=exps/reproduce/square_state_teacher/weak/prereq/bc_weak10/progress.json
while kill -0 "$1" 2>/dev/null; do sleep 60; done
until python3 -c "import json,sys; sys.exit(0 if json.load(open('$P')).get('done') else 1)" 2>/dev/null; do sleep 60; done
nohup setsid .venv-jax/bin/python scripts/launch_sweep.py --config scripts/sweeps/square_state_teacher_weak.yaml \
  --run_root exps/reproduce/square_state_teacher/weak --seed 1 2 \
  > exps/reproduce/square_state_teacher/weak.launcher.log 2>&1 &
sleep 5   # setsid forks: $! is the wrapper, look up the real launcher
L=$(pgrep -f "launch_sweep.py --config scripts/sweeps/square_state_teacher_weak.yaml" | head -1)
echo "weak launcher pid $L"
echo "$L" > exps/reproduce/square_state_teacher/weak.launcher.pid
