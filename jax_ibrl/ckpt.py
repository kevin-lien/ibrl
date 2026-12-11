"""Checkpoint helpers: params pytrees <-> msgpack files (flax.serialization)."""
import os

import jax
import numpy as np
from flax import serialization


def save(path: str, tree) -> None:
    tree = jax.tree_util.tree_map(np.asarray, tree)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(serialization.msgpack_serialize(tree))
    os.replace(tmp, path)


def load(path: str):
    with open(path, "rb") as f:
        return serialization.msgpack_restore(f.read())


class TopkSaver:
    """common_utils.TopkSaver(topk=1): keep the best-scoring checkpoint + latest."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.best = None

    def save(self, tree, score: float) -> bool:
        save(os.path.join(self.run_dir, "latest.msgpack"), tree)
        if self.best is None or score >= self.best:  # torch: replaces when perf >= current
            self.best = score
            save(os.path.join(self.run_dir, "best.msgpack"), tree)
            return True
        return False
