"""Multi-process evaluation (port of evaluate/multi_process_eval.py).

Worker processes only import the numpy env (never jax), step their env and send observations to
the main process, which batches them, runs the jitted policy on GPU and sends actions back.
Protocol per seed (same as the torch code): np.random.seed(seed); env.reset(); run until terminal.
Score = success (0/1) per episode. Seeds for one eval: [seed, seed + num_game).
"""
import multiprocessing as mp
from multiprocessing.connection import wait

import numpy as np


def _worker(seeds, env_params, conn):
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    from jax_ibrl.env import NumpyRobosuite

    env = NumpyRobosuite(**env_params)
    results = {}
    for seed in seeds:
        np.random.seed(seed)
        obs = env.reset()
        success = False
        while not env.terminal:
            conn.send(("obs", obs))
            action = conn.recv()
            obs, _, _, success = env.step(action)
        results[seed] = float(success)
    conn.send(("done", results))
    env.close()
    conn.close()


def run_eval_mp(env_params: dict, policy_fn, num_game: int, num_proc: int, seed: int) -> list:
    """policy_fn: dict of batched numpy obs -> numpy actions [B, action_dim] (deterministic)."""
    assert num_game % num_proc == 0, f"{num_game=} must be divisible by {num_proc=}"
    per = num_game // num_proc
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for i in range(num_proc):
        parent, child = ctx.Pipe()
        seeds = list(range(seed + i * per, seed + (i + 1) * per))
        p = ctx.Process(target=_worker, args=(seeds, env_params, child), daemon=True)
        p.start()
        child.close()
        conns.append(parent)
        procs.append(p)

    results: dict = {}
    alive = set(range(num_proc))
    try:
        while alive:
            ready = wait([conns[i] for i in alive])
            idxs, obses = [], []
            for c in ready:
                i = conns.index(c)
                msg, payload = c.recv()
                if msg == "done":
                    results.update(payload)
                    alive.discard(i)
                else:
                    idxs.append(i)
                    obses.append(payload)
            if not idxs:
                continue
            # pad to a fixed batch size (num_proc) so the jitted policy compiles once
            n = len(obses)
            pad = [obses[-1]] * (num_proc - n)
            batch = {k: np.stack([o[k] for o in obses + pad]) for k in obses[0]}
            actions = np.asarray(policy_fn(batch))[:n]
            for i, a in zip(idxs, actions):
                conns[i].send(a)
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
    return [results[s] for s in sorted(results)]
