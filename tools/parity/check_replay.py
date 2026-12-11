"""[torch env] jax_ibrl.replay (numpy) vs common_utils.rela (C++): n-step return, bootstrap,
next-obs index, uniform sampling. usage: .venv/bin/python tools/parity/check_replay.py"""
import numpy as np
import torch
from common_utils import rela
from jax_ibrl.replay import EpisodeBuilder, ReplayBuffer

rng = np.random.default_rng(0)
ok = True
for T, success in [(7, True), (300, False), (2, True), (3, False), (150, True)]:
    rewards = np.zeros(T, np.float32)
    if success:
        rewards[-1] = 1.0
    ep_r = rela.Episode(3, 300, 0.99)
    ep_r.init({})
    b = EpisodeBuilder(3, 0.99)
    for t in range(T):
        o = {"x": torch.tensor([float(t)])}
        ep_r.push_obs(o); b.push_obs({"x": np.array([float(t)], np.float32)})
        ep_r.push_action({"a": torch.zeros(1)}); ep_r.push_reward(float(rewards[t]))
        ep_r.push_terminal(float(t == T - 1)); b.push_step(np.zeros(1), float(rewards[t]))
    tr = ep_r.pop_transition()
    mine = b.pop(success)
    same_r = np.allclose(tr.reward.numpy()[:T], mine.reward, atol=1e-6)
    same_b = np.allclose(tr.bootstrap.numpy()[:T], mine.bootstrap, atol=1e-6)
    ok &= same_r and same_b
    print(f"T={T:3d} success={success}: n-step reward match={same_r}, bootstrap match={same_b}")

    # sampling: next obs index and coverage
    rb = ReplayBuffer(10, 3, seed=0); rb.add(mine)
    s = rb.sample(4000)
    t_idx = s["obs"]["x"][:, 0].astype(int)
    nxt = s["next_obs"]["x"][:, 0].astype(int)
    ok &= bool(np.all(nxt == np.minimum(T - 1, t_idx + 3)))
    if T >= 7:
        counts = np.bincount(t_idx, minlength=T)
        ok &= counts.min() > 0
print("REPLAY PARITY", "PASSED" if ok else "FAILED")
