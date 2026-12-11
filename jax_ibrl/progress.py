"""Lightweight run heartbeat + logging helpers (no torch / wandb)."""
import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np


class Progress:
    """Writes <run_dir>/progress.json at most every `interval` seconds (atomic replace).

    Read by scripts/launch_sweep.py to print the live dashboard."""

    def __init__(self, run_dir: str, total_steps: int, interval: float = 5.0):
        self.path = os.path.join(run_dir, "progress.json")
        self.eval_csv = os.path.join(run_dir, "eval.csv")
        self.total_steps = total_steps
        self.interval = interval
        self.t0 = time.time()
        self._last_write = 0.0
        self._last_step, self._last_t = 0, time.time()
        self.state = {
            "phase": "init", "step": 0, "total_steps": total_steps, "sps": 0.0,
            "last_eval": None, "last_eval_step": None, "best_eval": None, "evals": [],
            "elapsed_sec": 0.0, "pid": os.getpid(), "done": False, "error": None,
        }
        if not os.path.exists(self.eval_csv):
            with open(self.eval_csv, "w", newline="") as f:
                csv.writer(f).writerow(["step", "success_rate", "elapsed_sec"])

    def update(self, step: int, phase: str, force: bool = False, **extra):
        now = time.time()
        if not force and now - self._last_write < self.interval:
            return
        dt = now - self._last_t
        if dt > 0 and step >= self._last_step:
            self.state["sps"] = (step - self._last_step) / dt
        self._last_step, self._last_t = step, now
        self.state.update(step=step, phase=phase, elapsed_sec=now - self.t0, **extra)
        self._write()
        self._last_write = now

    def add_eval(self, step: int, score: float):
        elapsed = time.time() - self.t0
        self.state["evals"].append([step, score])
        self.state["last_eval"], self.state["last_eval_step"] = score, step
        best = self.state["best_eval"]
        self.state["best_eval"] = score if best is None else max(best, score)
        with open(self.eval_csv, "a", newline="") as f:
            csv.writer(f).writerow([step, score, f"{elapsed:.1f}"])
        self.update(step, self.state["phase"], force=True)

    def add_eval_learner(self, step: int, score: float):
        """RL actor alone (no teacher) -> eval_learner.csv; shown by the dashboard as L=..."""
        path = os.path.join(os.path.dirname(self.path), "eval_learner.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["step", "success_rate", "elapsed_sec"])
            w.writerow([step, score, f"{time.time() - self.t0:.1f}"])
        self.state.setdefault("evals_learner", []).append([step, score])
        self.state["last_eval_learner"] = score
        self.update(step, self.state["phase"], force=True)

    def finish(self, error: str = None):
        self.state["done"] = error is None
        self.state["error"] = error
        self.update(self.state["step"], "done" if error is None else "failed", force=True)

    def _write(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.path)


class Tee:
    """sys.stdout -> terminal + train.log (like common_utils.Logger)."""

    def __init__(self, path):
        self.terminal = sys.stdout
        self.log = open(path, "a")

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
        self.log.flush()

    def flush(self):
        self.terminal.flush()


class Stats:
    """Minimal MultiCounter: append scalars, print means, keep history in log.pkl."""

    def __init__(self, run_dir):
        self.vals = defaultdict(list)
        self.history = []
        self.pkl = os.path.join(run_dir, "log.pkl")

    def append(self, metrics: dict):
        for k, v in metrics.items():
            self.vals[k].append(float(v))

    def summary(self, step):
        row = {k: float(np.mean(v)) for k, v in self.vals.items() if v}
        self.history.append(dict(row, step=step))
        with open(self.pkl, "wb") as f:
            pickle.dump(self.history, f)
        width = max([len(k) for k in row] + [1]) + 2
        for k in sorted(row):
            print(f"{step}: {k.ljust(width)}: {row[k]:.4f}")
        self.vals.clear()
        return row
