#!/usr/bin/env python
"""Launch a sweep (prereq jobs + methods x seeds) on one GPU and show a live dashboard.

usage:
  python scripts/launch_sweep.py --config scripts/sweeps/square_pixel.yaml \
      --run_root exps/reproduce/square_pixel --seed 1 2 3

  --seed            seeds to run (default: sweep.seeds in the config)
  --methods         subset of methods (default: all in the config)
  --max_concurrent  override sweep.max_concurrent (total)
  --gpus            physical GPU ids to use (default: sweep.gpus), e.g. --gpus 0 1
  --interval        dashboard refresh seconds (default: sweep.monitor_interval_sec)
  --smoke           tiny budgets for an end-to-end pipeline test
  --dry_run         print the job plan and per-job configs, start nothing

Layout:
  <run_root>/sweep_config.yaml             frozen copy of the config used
  <run_root>/prereq/<name>/                bc / rft_pretrain
  <run_root>/<method>/seed<k>/             job_config.yaml, stdout.log, train.log,
                                           progress.json, eval.csv, best.msgpack, latest.msgpack
  <run_root>/dashboard.log                 every dashboard print
  <run_root>/summary.csv, curves.png       written when the sweep ends (or on Ctrl-C)

Resume: re-running the same command skips finished jobs and restarts unfinished ones
(the old directory is kept as <dir>.incomplete-<timestamp>).
"""
import argparse
import copy
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMOKE = {
    "rl": {"num_train_step": 400, "log_per_step": 200, "num_eval_episode": 4, "eval_num_proc": 2,
           "num_warm_up_episode": 1, "preload_num_data": 5, "pretrain_num_epoch": 1,
           "pretrain_epoch_len": 50},
    "bc": {"num_epoch": 1, "epoch_len": 100, "num_eval_episode": 2, "num_final_eval_episode": 2,
           "eval_num_proc": 2, "num_data": 5},
}


# ----------------------------------------------------------------------------- helpers
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_env_file(path: str) -> dict:
    env = {}
    if not os.path.exists(path):
        return env
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = os.path.expandvars(v.strip().strip('"').strip("'"))
    return env


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return float("nan")


def gpu_stats(phys_index: str) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={phys_index}", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        used, total, util = [x.strip() for x in out.split(",")]
        return f"GPU{phys_index}: {int(used) / 1024:.1f}/{int(total) / 1024:.0f} GB, util {util}%"
    except Exception:
        return f"GPU{phys_index}: n/a"


def fmt_dur(sec) -> str:
    if sec is None or sec != sec or sec == float("inf"):
        return "-"
    return str(timedelta(seconds=int(sec)))


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


# ----------------------------------------------------------------------------- jobs
class Job:
    def __init__(self, name, group, script, args, run_dir, requires):
        self.name, self.group, self.script = name, group, script
        self.args, self.run_dir, self.requires = args, run_dir, requires
        self.proc = None
        self.status = "pending"  # pending | running | done | failed | skipped(done earlier)
        self.start_time = None
        self.end_time = None
        self.returncode = None
        self.prev_sample = None  # (time, step) of the last dashboard sample
        self.window_sps = None
        self.gpu = None

    @property
    def progress(self):
        return read_json(os.path.join(self.run_dir, "progress.json"))

    def finished_before(self) -> bool:
        p = self.progress
        return bool(p and p.get("done"))


def build_jobs(cfg, run_root, seeds, methods, smoke):
    jobs = []
    prereq_dirs = {}
    common = cfg.get("common", {})
    for name, pr in (cfg.get("prereqs") or {}).items():
        args = deep_merge(common, pr["args"]) if pr.get("use_common") else copy.deepcopy(pr["args"])
        args["seed"] = pr.get("seed", 1)
        if smoke:
            args = deep_merge(args, SMOKE["bc" if pr["script"] == "train_bc_jax.py" else "rl"])
        run_dir = os.path.join(run_root, "prereq", name)
        args["save_dir"] = run_dir
        prereq_dirs[name] = run_dir
        jobs.append(Job(f"prereq/{name}", "prereq", pr["script"], args, run_dir, []))

    for seed in seeds:  # interleave methods per seed so partial results stay balanced
        for m in methods:
            mc = cfg["methods"][m]
            args = deep_merge(common, mc["args"])
            if smoke:
                had_pretrain = args.get("pretrain_num_epoch", 0) > 0  # e.g. RFT-state pretrains in-run
                args = deep_merge(args, SMOKE["rl"])
                args["pretrain_num_epoch"] = 1 if had_pretrain else 0
            args["seed"] = seed
            run_dir = os.path.join(run_root, m, f"seed{seed}")
            args["save_dir"] = run_dir
            for k, v in list(args.items()):
                if isinstance(v, str) and "{prereq:" in v:
                    for pname, pdir in prereq_dirs.items():
                        v = v.replace(f"{{prereq:{pname}}}", pdir)
                    args[k] = v
            reqs = [f"prereq/{r}" for r in mc.get("requires", [])]
            jobs.append(Job(f"{m}/seed{seed}", m, mc["script"], args, run_dir, reqs))

    needed = {r for j in jobs if j.group != "prereq" for r in j.requires}
    return [j for j in jobs if j.group != "prereq" or j.name in needed]


# ----------------------------------------------------------------------------- launcher
class Launcher:
    def __init__(self, a):
        self.cfg = yaml.safe_load(open(a.config))
        sw = self.cfg["sweep"]
        self.run_root = os.path.abspath(a.run_root)
        self.seeds = a.seed or sw["seeds"]
        self.methods = a.methods or list(self.cfg["methods"].keys())
        self.interval = a.interval or sw.get("monitor_interval_sec", 30)
        self.min_free = sw.get("min_free_ram_gb_to_start", 0)
        self.python = os.path.join(ROOT, sw.get("python", sys.executable)) if not os.path.isabs(
            sw.get("python", "")) else sw["python"]
        if not os.path.exists(self.python):
            self.python = sys.executable
        self.env = dict(os.environ)
        self.env.update(load_env_file(os.path.join(ROOT, sw.get("env_file", ".env"))))
        self.env["PYTHONPATH"] = ROOT
        self.env["PYTHONUNBUFFERED"] = "1"
        gpus = a.gpus if a.gpus is not None else sw.get("gpus")
        if gpus is None:
            gpus = [self.env.get("CUDA_VISIBLE_DEVICES", "0")]
        self.gpus = [str(g) for g in gpus]
        self.per_gpu = sw.get("max_concurrent_per_gpu", 10**6)
        self.max_conc = a.max_concurrent or sw.get("max_concurrent", len(self.gpus) * self.per_gpu)
        self.jobs = build_jobs(self.cfg, self.run_root, self.seeds, self.methods, a.smoke)
        self.dry_run = a.dry_run
        self.t0 = time.time()
        os.makedirs(self.run_root, exist_ok=True)
        self.dash_log = os.path.join(self.run_root, "dashboard.log")

    # --------------------------------------------------------------- lifecycle
    def prepare(self):
        with open(os.path.join(self.run_root, "sweep_config.yaml"), "w") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False)
        for j in self.jobs:
            if j.finished_before():
                j.status = "done"
                continue
            if os.path.exists(j.run_dir) and os.listdir(j.run_dir):
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                shutil.move(j.run_dir, f"{j.run_dir}.incomplete-{stamp}")
            os.makedirs(j.run_dir, exist_ok=True)
            with open(os.path.join(j.run_dir, "job_config.yaml"), "w") as f:
                yaml.safe_dump(j.args, f, sort_keys=False)

    def deps_ok(self, j):
        st = {x.name: x.status for x in self.jobs}
        if any(st.get(r) == "failed" for r in j.requires):
            j.status = "failed"
            j.returncode = "dep-failed"
            return False
        return all(st.get(r) == "done" for r in j.requires)

    def start(self, j, gpu):
        j.gpu = gpu
        env = dict(self.env)
        env["CUDA_VISIBLE_DEVICES"] = gpu      # torch/jax see only this GPU
        env["MUJOCO_EGL_DEVICE_ID"] = gpu      # EGL rendering on the same physical GPU
        cmd = [self.python, os.path.join(ROOT, j.script), "--config_path",
               os.path.join(j.run_dir, "job_config.yaml")]
        out = open(os.path.join(j.run_dir, "stdout.log"), "a")
        j.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        j.status, j.start_time = "running", time.time()
        self.say(f"started {j.name} on GPU{gpu} (pid {j.proc.pid})")

    def poll(self):
        for j in self.jobs:
            if j.status == "running" and j.proc.poll() is not None:
                j.returncode = j.proc.returncode
                j.end_time = time.time()
                j.status = "done" if (j.returncode == 0 and j.finished_before()) else "failed"
                self.say(f"{j.name} finished: {j.status} (exit {j.returncode})")

    def schedule(self):
        running = sum(j.status == "running" for j in self.jobs)
        for j in self.jobs:
            if running >= self.max_conc:
                break
            if j.status != "pending" or not self.deps_ok(j):
                continue
            if self.min_free and mem_available_gb() < self.min_free and running > 0:
                break
            load = {g: sum(x.status == "running" and x.gpu == g for x in self.jobs) for g in self.gpus}
            free = [g for g in self.gpus if load[g] < self.per_gpu]
            if not free:
                break
            self.start(j, min(free, key=lambda g: (load[g], self.gpus.index(g))))
            running += 1
            time.sleep(2)  # stagger env / CUDA init

    def stop_all(self):
        for j in self.jobs:
            if j.status == "running" and j.proc.poll() is None:
                try:
                    os.killpg(j.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        time.sleep(3)
        for j in self.jobs:
            if j.status == "running" and j.proc.poll() is None:
                try:
                    os.killpg(j.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                j.status = "failed"
                j.returncode = "killed"

    def say(self, msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.dash_log, "a") as f:
            f.write(line + "\n")

    # --------------------------------------------------------------- dashboard
    def dashboard(self):
        now = time.time()
        rows = []
        for j in self.jobs:
            p = j.progress or {}
            step, total = p.get("step", 0), p.get("total_steps", 0)
            if j.status == "running" and p:
                if j.prev_sample and now > j.prev_sample[0] and step >= j.prev_sample[1]:
                    j.window_sps = (step - j.prev_sample[1]) / (now - j.prev_sample[0])
                j.prev_sample = (now, step)
            sps = j.window_sps if j.status == "running" else None
            elapsed = p.get("elapsed_sec")
            avg_sps = step / elapsed if elapsed else None
            eta = (total - step) / avg_sps if (avg_sps and j.status == "running" and step > 0) else None
            last = p.get("last_eval")
            rows.append([
                j.name, f"GPU{j.gpu}" if j.gpu is not None else "-", j.status if j.status != "running" else p.get("phase", "start"),
                f"{step / 1000:.1f}k/{total / 1000:g}k" if total else "-",
                f"{100 * step / total:.0f}%" if total else "-",
                f"{sps:.1f}" if sps is not None else "-",
                f"{avg_sps:.1f}" if avg_sps else "-",
                (f"{last:.2f} @{p.get('last_eval_step', 0) / 1000:.0f}k" if last is not None else "-")
                + (f" L={p['last_eval_learner']:.2f}" if p.get("last_eval_learner") is not None else ""),
                f"{p['best_eval']:.2f}" if p.get("best_eval") is not None else "-",
                fmt_dur(elapsed), fmt_dur(eta),
            ])
        hdr = ["job", "gpu", "status/phase", "step", "%", "SPS(30s)", "SPS(avg)", "eval succ (L=learner only)", "best", "elapsed", "ETA"]
        widths = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
        line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))
        by_method = {}
        for j in self.jobs:
            p = j.progress or {}
            if j.group != "prereq" and p.get("last_eval") is not None:
                by_method.setdefault(j.group, []).append(p["last_eval"])
        by_learner = {}
        for j in self.jobs:
            p = j.progress or {}
            if j.group != "prereq" and p.get("last_eval_learner") is not None:
                by_learner.setdefault(j.group, []).append(p["last_eval_learner"])
        agg = "  ".join(f"{m}: {sum(v) / len(v):.2f}"
                        + (f" L={sum(by_learner[m]) / len(by_learner[m]):.2f}" if m in by_learner else "")
                        + f" (n={len(v)})" for m, v in by_method.items()) or "-"
        out = [
            "=" * len(line(hdr)),
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  sweep elapsed {fmt_dur(now - self.t0)}  |  "
            f"{'  |  '.join(gpu_stats(g) for g in self.gpus)}  |  RAM avail {mem_available_gb():.1f} GB  |  "
            f"running {sum(j.status == 'running' for j in self.jobs)}/{self.max_conc}",
            line(hdr), "-" * len(line(hdr)), *[line(r) for r in rows],
            f"mean latest eval success per method: {agg}",
        ]
        text = "\n".join(out)
        print(text, flush=True)
        with open(self.dash_log, "a") as f:
            f.write(text + "\n")

    # --------------------------------------------------------------- results
    def summarize(self):
        curves = {}
        with open(os.path.join(self.run_root, "summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["job", "status", "final_step", "last_eval", "best_eval", "elapsed_h"])
            for j in self.jobs:
                p = j.progress or {}
                w.writerow([j.name, j.status, p.get("step"), p.get("last_eval"), p.get("best_eval"),
                            f"{(p.get('elapsed_sec') or 0) / 3600:.2f}"])
                if j.group != "prereq" and p.get("evals"):
                    curves.setdefault(j.group, []).append(p["evals"])
        if not curves:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np

            colors = {"ibrl": "#e8253f", "rlpd": "#2e7fc0", "rft": "#5b9a3c"}
            fig, ax = plt.subplots(figsize=(5, 4))
            for m, runs in curves.items():
                n = min(len(r) for r in runs)
                steps = np.array([s for s, _ in runs[0][:n]]) / 1000
                ys = np.array([[v for _, v in r[:n]] for r in runs])
                mu, sd = ys.mean(0), ys.std(0)
                ax.plot(steps, mu, label=f"{m.upper()} (n={len(runs)})", color=colors.get(m))
                ax.fill_between(steps, mu - sd, mu + sd, alpha=0.2, color=colors.get(m))
            ax.axhline(0.33, ls="--", color="gray", label="BC (paper)")
            ax.set_xlabel("Interaction steps (x1000)")
            ax.set_ylabel("Success rate")
            ax.set_ylim(0, 1)
            ax.set_title("Square (pixel) - JAX reproduction")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.run_root, "curves.png"), dpi=150)
            self.say(f"wrote {os.path.join(self.run_root, 'curves.png')}")
        except Exception as e:  # plotting is best-effort
            self.say(f"plot failed: {e}")

    # --------------------------------------------------------------- main loop
    def run(self):
        if not self.dry_run:
            self.prepare()
        else:
            for j in self.jobs:
                j.status = "done" if j.finished_before() else "pending"
        self.say(f"sweep {self.cfg['sweep']['name']}: {len(self.jobs)} jobs, seeds {self.seeds}, "
                 f"methods {self.methods}, max_concurrent {self.max_conc} ({self.per_gpu}/GPU), GPUs {self.gpus}, "
                 f"run_root {self.run_root}")
        for j in self.jobs:
            self.say(f"  {j.name:22s} requires={j.requires or '-'}  status={j.status}  dir={j.run_dir}")
        if self.dry_run:
            for j in self.jobs:
                print(f"\n# {j.name}: {j.script}\n" + yaml.safe_dump(j.args, sort_keys=False))
            return 0
        next_dash = time.time()
        try:
            while True:
                self.poll()
                self.schedule()
                if time.time() >= next_dash:
                    self.dashboard()
                    next_dash = time.time() + self.interval
                if all(j.status in ("done", "failed") for j in self.jobs):
                    break
                time.sleep(1)
        except KeyboardInterrupt:
            self.say("interrupted: stopping all runs (re-run the same command to resume)")
            self.stop_all()
        self.dashboard()
        self.summarize()
        failed = [j.name for j in self.jobs if j.status == "failed"]
        self.say(f"finished. failed: {failed or 'none'}")
        return 1 if failed else 0


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    # Ctrl-C / kill: stop all child runs cleanly (SIGINT is ignored by default when the launcher
    # is started in the background, so install both handlers explicitly)
    signal.signal(signal.SIGINT, _raise_interrupt)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--seed", type=int, nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--max_concurrent", type=int, default=None)
    ap.add_argument("--gpus", nargs="+", default=None, help="physical GPU ids (default: sweep.gpus)")
    ap.add_argument("--interval", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    sys.exit(Launcher(ap.parse_args()).run())


if __name__ == "__main__":
    main()
