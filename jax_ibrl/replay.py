"""Numpy episode replay with the exact sampling semantics of common_utils/rela
(SingleStepTransitionReplay + Episode.popTransition), without libtorch.

Per stored episode of length T (T = number of actions):
  obs[t]        observation before action t, t in [0, T)      (final obs is never stored)
  reward[t]     sum_{j<n, t+j<T} gamma^j r[t+j]               (n-step return)
  bootstrap[t]  gamma^n if t < T-n else 0                     (timeouts also treated as terminal)
  next_obs[t] = obs[min(T-1, t+n)]
Sampling: rela draws an episode uniformly, then t uniformly in [0, maxSeqLen) and rejects
t >= T. That is exactly uniform over all stored transitions, which is what we do here.
Capacity: FIFO over episodes (rela pops oldest episodes beyond `capacity`).
"""
from collections import deque

import numpy as np


class Episode:
    __slots__ = ("obs", "action", "reward", "bootstrap", "length", "success")

    def __init__(self, obs: dict, action, reward, bootstrap, success: bool):
        self.obs = obs
        self.action = action
        self.reward = reward
        self.bootstrap = bootstrap
        self.length = len(action)
        self.success = success


class EpisodeBuilder:
    def __init__(self, nstep: int, gamma: float):
        self.nstep = nstep
        self.gamma = gamma
        self.reset()

    def reset(self):
        self.obs: dict = {}
        self.actions: list = []
        self.rewards: list = []

    def push_obs(self, obs: dict):
        for k, v in obs.items():
            self.obs.setdefault(k, []).append(np.asarray(v))

    def push_step(self, action, reward: float):
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.rewards.append(float(reward))

    def pop(self, success: bool) -> Episode:
        T = len(self.actions)
        r = np.asarray(self.rewards, dtype=np.float32)
        acc = np.zeros(T, dtype=np.float32)
        for t in range(T):
            factor, a = 1.0, 0.0
            for j in range(self.nstep):
                if t + j >= T:
                    break
                a += factor * r[t + j]
                factor *= self.gamma
            acc[t] = a
        boot = np.zeros(T, dtype=np.float32)
        boot[: max(T - self.nstep, 0)] = self.gamma**self.nstep
        obs = {k: np.stack(v[:T]) for k, v in self.obs.items()}
        ep = Episode(obs, np.stack(self.actions), acc, boot, success)
        self.reset()
        return ep


class ReplayBuffer:
    """flat=True keeps a concatenated copy of all stored transitions (rebuilt on every episode
    add) so sampling is a vectorised gather. Use it for small observations (state vectors);
    for images the per-sample gather below avoids copying GBs on every add."""

    def __init__(self, capacity: int, nstep: int, seed: int, flat: bool = False):
        self.flat = flat
        self._flat: dict = {}
        self.capacity = capacity
        self.nstep = nstep
        self.episodes: deque = deque()
        self.rng = np.random.default_rng(seed)
        self._lengths = np.zeros(0, dtype=np.int64)
        self._cum = np.zeros(0, dtype=np.int64)
        self.num_added = 0
        self.num_success = 0

    def add(self, ep: Episode):
        self.episodes.append(ep)
        self.num_added += 1
        self.num_success += int(ep.success)
        while len(self.episodes) > self.capacity:
            self.episodes.popleft()
        self._lengths = np.fromiter((e.length for e in self.episodes), dtype=np.int64)
        self._cum = np.cumsum(self._lengths)
        if self.flat:
            self._rebuild_flat()

    def _rebuild_flat(self):
        eps = self.episodes
        starts = np.concatenate([[0], self._cum[:-1]])
        self._flat = {
            "obs": {k: np.concatenate([e.obs[k] for e in eps]) for k in eps[0].obs},
            "action": np.concatenate([e.action for e in eps]),
            "reward": np.concatenate([e.reward for e in eps]),
            "bootstrap": np.concatenate([e.bootstrap for e in eps]),
            # next_obs[t] = obs[min(T-1, t+n)] within the episode
            "next_idx": np.concatenate([
                s + np.minimum(e.length - 1, np.arange(e.length) + self.nstep)
                for s, e in zip(starts, eps)]),
        }

    def size(self) -> int:
        return len(self.episodes)

    def num_transitions(self) -> int:
        return int(self._cum[-1]) if len(self._cum) else 0

    def nbytes(self) -> int:
        tot = 0
        for e in self.episodes:
            tot += sum(v.nbytes for v in e.obs.values()) + e.action.nbytes
        return tot

    def sample(self, batch_size: int) -> dict:
        total = self.num_transitions()
        flat = self.rng.integers(0, total, size=batch_size)
        if self.flat:
            f = self._flat
            nxt = f["next_idx"][flat]
            return {
                "obs": {k: v[flat] for k, v in f["obs"].items()},
                "next_obs": {k: v[nxt] for k, v in f["obs"].items()},
                "action": f["action"][flat],
                "reward": f["reward"][flat],
                "bootstrap": f["bootstrap"][flat],
            }
        ep_idx = np.searchsorted(self._cum, flat, side="right")
        start = np.concatenate([[0], self._cum[:-1]])[ep_idx]
        t_idx = flat - start

        eps = [self.episodes[i] for i in ep_idx]
        keys = eps[0].obs.keys()
        obs, next_obs = {}, {}
        for k in keys:
            obs[k] = np.stack([e.obs[k][t] for e, t in zip(eps, t_idx)])
            next_obs[k] = np.stack(
                [e.obs[k][min(e.length - 1, t + self.nstep)] for e, t in zip(eps, t_idx)]
            )
        return {
            "obs": obs,
            "next_obs": next_obs,
            "action": np.stack([e.action[t] for e, t in zip(eps, t_idx)]),
            "reward": np.array([e.reward[t] for e, t in zip(eps, t_idx)], dtype=np.float32),
            "bootstrap": np.array([e.bootstrap[t] for e, t in zip(eps, t_idx)], dtype=np.float32),
        }


def concat_batches(a: dict, b: dict) -> dict:
    """rl/replay.Batch.merge_batches puts batch1 (bc) first, then batch0 (rl)."""
    out = {}
    for k in a:
        if isinstance(a[k], dict):
            out[k] = {kk: np.concatenate([b[k][kk], a[k][kk]]) for kk in a[k]}
        else:
            out[k] = np.concatenate([b[k], a[k]])
    return out


def load_demos(path: str, num_data: int, camera: str, prop_stack: int, nstep: int, gamma: float,
               reward_scale: float = 1.0, use_state: bool = False, state_stack: int = 1):
    """rl/replay.add_demos_to_replay: returns a list of Episodes built from processed hdf5.

    Images in the hdf5 are CHW (torch); converted to HWC here.
    use_state: obs = {"state": stacked [eef_pos, eef_quat, gripper_qpos, object]} only."""
    import h5py

    from jax_ibrl.env import PROP_KEYS, STATE_KEYS, concat_obs

    if use_state:
        return _load_state_demos(path, num_data, state_stack, nstep, gamma, reward_scale)

    eps = []
    with h5py.File(path, "r") as f:
        n_total = len(f["data"].keys())
        for i in range(n_total):
            if num_data > 0 and i >= num_data:
                break
            g = f[f"data/demo_{i}"]
            actions = np.asarray(g["actions"], dtype=np.float32)
            images = np.asarray(g[f"obs/{camera}_image"])  # [T, 3, H, W]
            images = np.ascontiguousarray(images.transpose(0, 2, 3, 1))
            if "prop" in g["obs"]:
                props = np.asarray(g["obs/prop"], dtype=np.float32)
            else:
                props = np.concatenate([np.asarray(g["obs"][k]) for k in PROP_KEYS], axis=1).astype(np.float32)
            rewards = np.asarray(g["rewards"], dtype=np.float32)
            assert rewards[-1] == 1, "demo must end with success"
            T = rewards.shape[0]
            b = EpisodeBuilder(nstep, gamma)
            for t in range(T):
                b.push_obs({camera: images[t], "prop": concat_obs(t, props, prop_stack)})
                b.push_step(actions[t], float(rewards[t]) * reward_scale)
                if rewards[t] == 1:  # terminal == success for demos
                    break
            eps.append(b.pop(success=True))
    return eps


def _load_state_demos(path, num_data, state_stack, nstep, gamma, reward_scale):
    import h5py

    from jax_ibrl.env import STATE_KEYS, concat_obs

    eps = []
    with h5py.File(path, "r") as f:
        for i in range(len(f["data"].keys())):
            if num_data > 0 and i >= num_data:
                break
            g = f[f"data/demo_{i}"]
            actions = np.asarray(g["actions"], dtype=np.float32)
            states = np.concatenate([np.asarray(g["obs"][k]) for k in STATE_KEYS], axis=1).astype(np.float32)
            rewards = np.asarray(g["rewards"], dtype=np.float32)
            assert rewards[-1] == 1, "demo must end with success"
            b = EpisodeBuilder(nstep, gamma)
            for t in range(rewards.shape[0]):
                b.push_obs({"state": concat_obs(t, states, state_stack)})
                b.push_step(actions[t], float(rewards[t]) * reward_scale)
                if rewards[t] == 1:
                    break
            eps.append(b.pop(success=True))
    return eps
