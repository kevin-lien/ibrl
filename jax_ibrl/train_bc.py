"""JAX port of train_bc.py for Robomimic: pixel (ResNet18-GN BcPolicy, one camera + prop) or
state (use_state=1: bc/bc_policy.StateBcPolicy MLP on stacked low-dim states, no augmentation).

Torch recipe kept: first `num_data` demos, prop_stack, random-shift aug, Adam lr 1e-4,
grad-norm clip 5, batch 256, num_epoch x epoch_len steps, 50-episode eval after every epoch,
keep the best checkpoint, finally re-evaluate the best checkpoint on 100 episodes (seed 1).
"""
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyrallis
import yaml

from jax_ibrl import ckpt
from jax_ibrl.agent import random_shift, to_device
from jax_ibrl.env import PROP_KEYS, STATE_KEYS, concat_obs
from jax_ibrl.evaluate import run_eval_mp
from jax_ibrl.nets import BcPolicy, MLPPolicy
from jax_ibrl.progress import Progress, Stats, Tee


@dataclass
class StatePolicyConfig:
    """bc/bc_policy.StateBcPolicyConfig"""
    num_layer: int = 3
    hidden_dim: int = 256
    dropout: float = 0.5
    layer_norm: int = 0


@dataclass
class BcConfig:
    seed: int = 1
    path: str = "release/data/robomimic/square/processed_data96.hdf5"
    rl_camera: str = "agentview"
    num_data: int = 50
    prop_stack: int = 3
    task_name: str = "NutAssemblySquare"
    episode_length: int = 300
    image_size: int = 224
    rl_image_size: int = 96
    use_state: int = 0
    state_stack: int = 1
    state_policy: StatePolicyConfig = field(default_factory=StatePolicyConfig)
    # policy
    feat_dim: int = 512
    hidden_dim: int = 1024
    # training
    num_epoch: int = 20
    epoch_len: int = 10000
    batch_size: int = 256
    lr: float = 1e-4
    grad_clip: float = 5.0
    num_eval_episode: int = 50
    num_final_eval_episode: int = 100
    eval_num_proc: int = 10
    save_dir: str = "exps/jax/bc"
    progress_interval_sec: float = 5.0


def load_state_dataset(cfg: BcConfig):
    states, actions = [], []
    with h5py.File(cfg.path, "r") as f:
        for i in range(len(f["data"].keys())):
            if cfg.num_data > 0 and i >= cfg.num_data:
                break
            g = f[f"data/demo_{i}"]
            a = np.asarray(g["actions"], dtype=np.float32)
            st = np.concatenate([np.asarray(g["obs"][k]) for k in STATE_KEYS], axis=1).astype(np.float32)
            for t in range(len(a)):
                states.append(concat_obs(t, st, cfg.state_stack))
                actions.append(a[t])
    data = {"state": np.stack(states), "action": np.stack(actions)}
    print(f"BC state dataset: {cfg.num_data} episodes, {len(actions)} steps, state dim {data['state'].shape[1]}")
    return data


def load_dataset(cfg: BcConfig):
    imgs, props, actions = [], [], []
    with h5py.File(cfg.path, "r") as f:
        for i in range(len(f["data"].keys())):
            if cfg.num_data > 0 and i >= cfg.num_data:
                break
            g = f[f"data/demo_{i}"]
            a = np.asarray(g["actions"], dtype=np.float32)
            im = np.asarray(g[f"obs/{cfg.rl_camera}_image"]).transpose(0, 2, 3, 1)
            p = np.concatenate([np.asarray(g["obs"][k]) for k in PROP_KEYS], axis=1).astype(np.float32)
            assert a.min() >= -1 and a.max() <= 1
            for t in range(len(a)):
                imgs.append(im[t])
                props.append(concat_obs(t, p, cfg.prop_stack))
                actions.append(a[t])
    data = {"img": np.stack(imgs), "prop": np.stack(props), "action": np.stack(actions)}
    print(f"BC dataset: {cfg.num_data} episodes, {len(actions)} steps")
    return data


def main(argv=None):
    cfg = pyrallis.parse(config_class=BcConfig, args=argv)
    os.makedirs(cfg.save_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(cfg.save_dir, "train.log"))
    with open(os.path.join(cfg.save_dir, "cfg.yaml"), "w") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
    print(yaml.safe_dump(asdict(cfg), sort_keys=False))

    progress = Progress(cfg.save_dir, cfg.num_epoch * cfg.epoch_len, cfg.progress_interval_sec)
    try:
        _train(cfg, progress)
        progress.finish()
    except BaseException as e:  # noqa
        progress.finish(error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise


def _train(cfg: BcConfig, progress: Progress):
    np.random.seed(cfg.seed)
    data = load_state_dataset(cfg) if cfg.use_state else load_dataset(cfg)
    rng = np.random.default_rng(cfg.seed)
    action_dim = data["action"].shape[1]
    key = jax.random.PRNGKey(cfg.seed)
    key, k = jax.random.split(key)
    if cfg.use_state:
        sp = cfg.state_policy
        policy = MLPPolicy(action_dim, sp.hidden_dim, sp.num_layer, sp.dropout, sp.layer_norm)
        params = policy.init({"params": k}, jnp.zeros((1, data["state"].shape[1])))["params"]
    else:
        policy = BcPolicy(action_dim, cfg.feat_dim, cfg.hidden_dim)
        params = policy.init(k, jnp.zeros((1, *data["img"].shape[1:]), jnp.uint8),
                             jnp.zeros((1, data["prop"].shape[1])))["params"]
    tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    opt_state = tx.init(params)

    @jax.jit
    def step(params, opt_state, batch, key):
        def loss_fn(p):
            if cfg.use_state:  # [torch] StateBcPolicy.loss: train mode (dropout), no augmentation
                pred = policy.apply({"params": p}, batch["state"], train=True, rngs={"dropout": key})
            else:
                img = random_shift(key, batch["img"])
                pred = policy.apply({"params": p}, img, batch["prop"])
            return jnp.sum((pred - batch["action"]) ** 2, axis=1).mean()

        loss, g = jax.value_and_grad(loss_fn)(params)
        gnorm = optax.global_norm(g)
        u, opt_state = tx.update(g, opt_state, params)
        return optax.apply_updates(params, u), opt_state, loss, gnorm

    env_params = dict(env_name=cfg.task_name, robots=["Panda"], episode_length=cfg.episode_length,
                      image_size=cfg.image_size, rl_image_size=cfg.rl_image_size,
                      rl_cameras=[cfg.rl_camera], prop_stack=cfg.prop_stack,
                      use_state=bool(cfg.use_state), state_stack=cfg.state_stack)
    if cfg.use_state:
        act_state = jax.jit(lambda p, s: policy.apply({"params": p}, s, train=False))
    else:
        act = jax.jit(lambda p, img, prop: policy.apply({"params": p}, img, prop))

    def evaluate(p, seed, n):
        if cfg.use_state:
            fn = lambda b: act_state(p, jnp.asarray(b["state"]))
        else:
            fn = lambda b: act(p, jnp.asarray(b[cfg.rl_camera]), jnp.asarray(b["prop"]))
        return float(np.mean(run_eval_mp(env_params, fn, n, cfg.eval_num_proc, seed)))

    stats = Stats(cfg.save_dir)
    saver = ckpt.TopkSaver(cfg.save_dir)
    n = len(data["action"])
    gstep = 0
    for epoch in range(cfg.num_epoch):
        t0 = time.time()
        for _ in range(cfg.epoch_len):
            idx = rng.integers(0, n, cfg.batch_size)
            batch = to_device({k: v[idx] for k, v in data.items()})
            key, k = jax.random.split(key)
            params, opt_state, loss, gnorm = step(params, opt_state, batch, k)
            gstep += 1
            if gstep % 100 == 0:
                stats.append({"train/loss": float(loss), "train/grad_norm": float(gnorm)})
            progress.update(gstep, f"bc epoch {epoch}")
        train_sec = time.time() - t0
        progress.update(gstep, "eval", force=True)
        score = evaluate(params, seed=epoch * cfg.num_eval_episode + 1, n=cfg.num_eval_episode)
        progress.add_eval(gstep, score)
        saved = saver.save({"params": params}, score)
        stats.append({"score": score, "other/steps_per_sec": cfg.epoch_len / train_sec})
        print(f"[bc epoch {epoch}] score={score:.3f} best={saver.best:.3f} saved={saved}")
        stats.summary(epoch)

    best = ckpt.load(os.path.join(cfg.save_dir, "best.msgpack"))["params"]
    final = evaluate(to_device(best), seed=1, n=cfg.num_final_eval_episode)
    print(f"[bc] best checkpoint re-evaluated on {cfg.num_final_eval_episode} episodes: {final:.3f}")
    with open(os.path.join(cfg.save_dir, "final_eval.yaml"), "w") as f:
        yaml.safe_dump({"best_epoch_score": saver.best, "final_eval_100": final}, f)
