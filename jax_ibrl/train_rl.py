"""JAX port of train_rl.py (Robomimic, pixel or state): IBRL / RLPD / RFT (+ RFT BC-pretraining).

Config field names follow the torch MainConfig so the authors' yaml values map 1:1.
"""
import copy
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import List

import jax
import jax.numpy as jnp
import numpy as np
import pyrallis
import yaml

from jax_ibrl import ckpt
from jax_ibrl.agent import Agent, AgentConfig, add_batch_dim, to_device
from jax_ibrl.env import NumpyRobosuite
from jax_ibrl.evaluate import run_eval_mp
from jax_ibrl.progress import Progress, Stats, Tee
from jax_ibrl.replay import EpisodeBuilder, ReplayBuffer, concat_batches, load_demos
from jax_ibrl.state_agent import StateAgent


@dataclass
class MainConfig:
    seed: int = 1
    # env
    task_name: str = "NutAssemblySquare"
    robots: List[str] = field(default_factory=lambda: ["Panda"])
    episode_length: int = 300
    end_on_success: int = 1
    image_size: int = 224
    rl_image_size: int = 96
    rl_camera: str = "agentview"
    prop_stack: int = 3
    env_reward_scale: float = 1.0
    use_state: int = 0  # 1: low-dim state obs (MLP actor + RED-Q critic), no camera
    state_stack: int = 1
    # agent
    q_agent: AgentConfig = field(default_factory=AgentConfig)
    stddev_max: float = 0.1
    stddev_min: float = 0.1
    stddev_step: int = 500000
    nstep: int = 3
    discount: float = 0.99
    replay_buffer_size: int = 1000
    batch_size: int = 256
    num_critic_update: int = 1
    update_freq: int = 2
    bc_policy: str = ""  # path to bc best.msgpack (IBRL)
    # demos
    mix_rl_rate: float = 1.0  # <1: RLPD-style 50/50 mixing with the demo buffer
    preload_num_data: int = 50
    preload_datapath: str = "release/data/robomimic/square/processed_data96.hdf5"
    freeze_bc_replay: int = 1
    # RFT
    pretrain_only: int = 1
    pretrain_num_epoch: int = 0
    pretrain_epoch_len: int = 10000
    load_pretrained_agent: str = ""
    load_policy_only: int = 1
    add_bc_loss: int = 0
    # schedule / eval
    num_warm_up_episode: int = 50
    num_eval_episode: int = 50
    eval_num_proc: int = 10
    num_train_step: int = 500000
    log_per_step: int = 10000
    # 1: at every eval also evaluate the RL actor ALONE (no teacher / Q filter), same eval seeds;
    #    written to eval_learner.csv and score/learner_score. Ignored for method rl.
    eval_learner_only: int = 0
    # output
    save_dir: str = "exps/jax/run"
    progress_interval_sec: float = 5.0

    def __post_init__(self):
        if self.bc_policy in ("none", "None"):
            self.bc_policy = ""
        if self.load_pretrained_agent in ("none", "None"):
            self.load_pretrained_agent = ""
        self.stddev_min = min(self.stddev_max, self.stddev_min)

    def stddev(self, step):
        mix = np.clip(step / self.stddev_step, 0.0, 1.0)
        return float((1.0 - mix) * self.stddev_max + mix * self.stddev_min)

    @property
    def method(self) -> str:
        if self.q_agent.act_method in ("ibrl", "ibrl_soft", "ibrl_random"):
            return self.q_agent.act_method
        return "rl"

    @property
    def use_bc_replay(self) -> bool:
        return self.mix_rl_rate < 1 or self.add_bc_loss or self.pretrain_num_epoch > 0


class Workspace:
    def __init__(self, cfg: MainConfig):
        self.cfg = cfg
        os.makedirs(cfg.save_dir, exist_ok=True)
        np.random.seed(cfg.seed)
        self.key = jax.random.PRNGKey(cfg.seed)

        self.env_params = dict(
            env_name=cfg.task_name, robots=cfg.robots, episode_length=cfg.episode_length,
            image_size=cfg.image_size, rl_image_size=cfg.rl_image_size,
            rl_cameras=[cfg.rl_camera], prop_stack=cfg.prop_stack,
            use_state=bool(cfg.use_state), state_stack=cfg.state_stack,
        )
        self.train_env = NumpyRobosuite(
            **self.env_params, end_on_success=bool(cfg.end_on_success),
            env_reward_scale=cfg.env_reward_scale)
        self.eval_env_params = dict(self.env_params)

        if cfg.use_state:
            self.agent = StateAgent(cfg.q_agent, self.train_env.state_shape[0], self.train_env.action_dim)
        else:
            self.agent = Agent(cfg.q_agent, cfg.rl_camera, self.train_env.image_shape,
                               self.train_env.prop_shape[0], self.train_env.action_dim)
        self.state = self.agent.init(self._next_key())

        if cfg.load_pretrained_agent:
            print(f"loading pretrained agent from {cfg.load_pretrained_agent}")
            loaded = ckpt.load(cfg.load_pretrained_agent)["params"]
            params = to_device(loaded)
            if cfg.load_policy_only:
                # [torch] keep the freshly initialised critic + critic_target
                params["critic"] = self.state["params"]["critic"]
                params["critic_target"] = self.state["params"]["critic_target"]
            # [torch] ref_agent = deepcopy(agent) after loading
            ref = {k: jax.tree_util.tree_map(jnp.array, params[k]) for k in ("enc", "actor") if k in params}
            self.state = self.agent.new_state(params, ref=ref)

        self.has_bc = bool(cfg.bc_policy)
        if self.has_bc:
            from jax_ibrl.nets import BcPolicy, MLPPolicy

            bc_params = to_device(ckpt.load(cfg.bc_policy)["params"])
            if cfg.use_state:
                # architecture from the BC run's cfg.yaml (state_policy block)
                bc_cfg = yaml.safe_load(open(os.path.join(os.path.dirname(cfg.bc_policy), "cfg.yaml")))
                assert bc_cfg.get("use_state") and bc_cfg["state_stack"] == cfg.state_stack, bc_cfg
                sp = bc_cfg["state_policy"]
                bc_module = MLPPolicy(self.train_env.action_dim, sp["hidden_dim"], sp["num_layer"],
                                      sp["dropout"], sp["layer_norm"])
            else:
                bc_module = BcPolicy(self.train_env.action_dim)
            self.agent.add_bc_policy(bc_module)
            self.state["bc"] = bc_params
            print(f"loaded bc policy from {cfg.bc_policy}")

        # replay
        flat = bool(cfg.use_state)
        self.replay = ReplayBuffer(cfg.replay_buffer_size, cfg.nstep, seed=cfg.seed, flat=flat)
        self.bc_replay = ReplayBuffer(cfg.replay_buffer_size, cfg.nstep, seed=cfg.seed + 1, flat=flat) \
            if cfg.use_bc_replay else None
        if cfg.preload_num_data:
            demos = load_demos(cfg.preload_datapath, cfg.preload_num_data, cfg.rl_camera,
                               cfg.prop_stack, cfg.nstep, cfg.discount, cfg.env_reward_scale,
                               use_state=bool(cfg.use_state), state_stack=cfg.state_stack)
            for ep in demos:
                self.replay.add(ep)
                if self.bc_replay is not None:
                    self.bc_replay.add(ep)
            print(f"loaded {len(demos)} demos, {self.replay.num_transitions()} transitions")
        self.num_warm_up_episode = cfg.num_warm_up_episode + (cfg.preload_num_data if cfg.preload_datapath else 0)

        self.global_step = 0
        self.global_episode = 0
        total = cfg.num_train_step
        if cfg.pretrain_num_epoch > 0 and cfg.pretrain_only:
            total = cfg.pretrain_num_epoch * cfg.pretrain_epoch_len
        self.progress = Progress(cfg.save_dir, total, cfg.progress_interval_sec)
        self.stats = Stats(cfg.save_dir)
        self.saver = ckpt.TopkSaver(cfg.save_dir)

    def _next_key(self):
        self.key, k = jax.random.split(self.key)
        return k

    # ------------------------------------------------------------------ acting
    def _act(self, obs, eval_mode: bool, stddev: float = 0.0):
        action, use_bc = self.agent.act_fn(self.state, to_device(add_batch_dim(obs)), self._next_key(),
                                           stddev, eval_mode=eval_mode, method=self.cfg.method)
        return np.asarray(action[0]), bool(use_bc[0])

    def _policy_fn(self, method: str = None, key=None):
        method = method or self.cfg.method
        state = self.state
        key = self._next_key() if key is None else key
        calls = [0]

        def fn(batch):
            # fresh key per call: ibrl_soft samples rl-vs-bc even in eval mode
            calls[0] += 1
            k = jax.random.fold_in(key, calls[0])
            a, _ = self.agent.act_fn(state, to_device(batch), k, 0.0, eval_mode=True, method=method)
            return a

        return fn

    def eval(self, seed: int, method: str = None, key=None) -> float:
        rs = np.random.get_state()
        scores = run_eval_mp(self.eval_env_params, self._policy_fn(method, key), self.cfg.num_eval_episode,
                             self.cfg.eval_num_proc, seed)
        np.random.set_state(rs)
        return float(np.mean(scores))

    # ------------------------------------------------------------------ warm up
    def warm_up(self):
        builder = EpisodeBuilder(self.cfg.nstep, self.cfg.discount)
        obs = self.train_env.reset()
        builder.push_obs(obs)
        n_ep, tot_r = 0, 0.0
        while True:
            if self.has_bc:
                a = np.asarray(self.agent.bc_act_fn(self.state, to_device(add_batch_dim(obs)))[0])
            elif self.cfg.load_pretrained_agent or self.cfg.pretrain_num_epoch > 0:
                a, _ = self._act(obs, eval_mode=True)
            else:
                a = np.random.uniform(-1.0, 1.0, self.train_env.action_dim).astype(np.float32)
            obs, r, term, succ = self.train_env.step(a)
            builder.push_step(a, r)
            if not term:
                builder.push_obs(obs)
                continue
            self.replay.add(builder.pop(succ))
            n_ep += 1
            tot_r += self.train_env.episode_reward
            self.progress.update(0, f"warmup {self.replay.size()}/{self.num_warm_up_episode}")
            if self.replay.size() >= self.num_warm_up_episode:
                break
            obs = self.train_env.reset()
            builder.push_obs(obs)
        print(f"Warm up done. #episode: {self.replay.size()}, from warmup: {n_ep}, reward: {tot_r}")

    # ------------------------------------------------------------------ train
    def _sample(self):
        cfg = self.cfg
        if cfg.mix_rl_rate < 1:
            rl_bs = int(cfg.batch_size * cfg.mix_rl_rate)
            return concat_batches(self.replay.sample(rl_bs), self.bc_replay.sample(cfg.batch_size - rl_bs))
        return self.replay.sample(cfg.batch_size)

    def train(self):
        cfg = self.cfg
        if self.replay.size() < self.num_warm_up_episode:
            self.warm_up()

        rft = bool(cfg.add_bc_loss)
        builder = EpisodeBuilder(cfg.nstep, cfg.discount)
        obs = self.train_env.reset()
        builder.push_obs(obs)
        timers = {"act": 0.0, "env": 0.0, "train": 0.0, "eval": 0.0}
        t_window = time.time()
        while self.global_step < cfg.num_train_step:
            stddev = cfg.stddev(self.global_step)
            t = time.time()
            action, use_bc = self._act(obs, eval_mode=False, stddev=stddev)
            if self.cfg.method != "rl":
                self.stats.append({"actor/bc_train": float(use_bc)})
            timers["act"] += time.time() - t

            t = time.time()
            obs, reward, terminal, success = self.train_env.step(action)
            timers["env"] += time.time() - t
            builder.push_step(action, reward)
            self.global_step += 1
            if not terminal:
                builder.push_obs(obs)
            else:
                ep = builder.pop(success)
                self.replay.add(ep)
                self.global_episode += 1
                self.stats.append({"score/train_score": float(success),
                                   "data/episode_len": self.train_env.time_step})
                obs = self.train_env.reset()
                builder.push_obs(obs)

            if self.global_step % cfg.log_per_step == 0:
                t = time.time()
                self.log_and_save(timers, time.time() - t_window)
                timers["eval"] += time.time() - t
                timers = {k: 0.0 for k in timers}
                t_window = time.time()

            if self.global_step % cfg.update_freq == 0:
                t = time.time()
                if cfg.use_state:
                    # RED-Q: num_critic_update batches in one jitted call (lax.scan over critic steps)
                    bs = [self._sample() for _ in range(cfg.num_critic_update)]
                    batches = jax.tree_util.tree_map(lambda *x: np.stack(x), *bs)
                    bc_batch = to_device(self.bc_replay.sample(cfg.batch_size)) if rft else None
                    self.state, m = self.agent.update_fn(self.state, to_device(batches), bc_batch,
                                                         self._next_key(), stddev,
                                                         method=self.cfg.method, rft=rft)
                for i in range(0 if cfg.use_state else cfg.num_critic_update):
                    batch = to_device(self._sample())
                    bc_batch = to_device(self.bc_replay.sample(cfg.batch_size)) if rft else None
                    self.state, m = self.agent.update_fn(self.state, batch, bc_batch, self._next_key(),
                                                         stddev, method=self.cfg.method, rft=rft)
                self.stats.append(jax.device_get(m))
                timers["train"] += time.time() - t

            self.progress.update(self.global_step, "train")

    def log_and_save(self, timers, window_sec):
        cfg = self.cfg
        self.progress.update(self.global_step, "eval", force=True)
        eval_seed = (self.global_step // cfg.log_per_step) * cfg.num_eval_episode
        t = time.time()
        score = self.eval(eval_seed)
        eval_sec = time.time() - t
        self.progress.add_eval(self.global_step, score)
        learner = None
        if cfg.eval_learner_only and cfg.method != "rl":
            # own key (not from self.key) so the training RNG stream is unchanged by this extra eval;
            # same eval_seed -> same initial states as the main eval (paired comparison)
            lkey = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 7919), self.global_step)
            t = time.time()
            learner = self.eval(eval_seed, method="rl", key=lkey)
            self.progress.add_eval_learner(self.global_step, learner)
            self.stats.append({"score/learner_score": learner, "time/eval_learner_sec": time.time() - t})
        saved = self.saver.save({"params": self.state["params"]}, score)
        self.stats.append({
            "score/score": score, "other/speed": cfg.log_per_step / max(window_sec, 1e-6),
            "other/episode": self.global_episode, "other/replay": self.replay.size(),
            "other/replay_transitions": self.replay.num_transitions(),
            "other/replay_gb": self.replay.nbytes() / 1e9, "score/num_success": self.replay.num_success,
            "time/act_sec": timers["act"], "time/env_sec": timers["env"],
            "time/train_sec": timers["train"], "time/eval_sec": eval_sec,
        })
        print(f"[{self.global_step}] eval success={score:.3f}"
              + ("" if learner is None else f" learner_only={learner:.3f}") + f" saved_best={saved} "
              f"window={window_sec:.0f}s eval={eval_sec:.0f}s")
        self.stats.summary(self.global_step)

    # ------------------------------------------------------------------ RFT pretraining
    def pretrain_policy(self):
        cfg = self.cfg
        best = None
        for epoch in range(cfg.pretrain_num_epoch):
            losses = []
            for i in range(cfg.pretrain_epoch_len):
                batch = to_device(self.bc_replay.sample(cfg.batch_size))
                self.state, m = self.agent.pretrain_fn(self.state, batch, self._next_key())
                if i % 100 == 0:
                    losses.append(float(m["pretrain/loss"]))
                    self.progress.update(epoch * cfg.pretrain_epoch_len + i, f"pretrain ep{epoch}")
            eval_seed = epoch * cfg.pretrain_epoch_len
            self.progress.update((epoch + 1) * cfg.pretrain_epoch_len, "eval", force=True)
            score = self.eval(eval_seed)
            self.progress.add_eval((epoch + 1) * cfg.pretrain_epoch_len, score)
            saved = self.saver.save({"params": self.state["params"]}, score)
            best = score if best is None else max(best, score)
            print(f"[pretrain epoch {epoch}] loss={np.mean(losses):.4f} score={score:.3f} saved={saved}")


def main(argv=None):
    cfg = pyrallis.parse(config_class=MainConfig, args=argv)
    os.makedirs(cfg.save_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(cfg.save_dir, "train.log"))
    with open(os.path.join(cfg.save_dir, "cfg.yaml"), "w") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
    print(yaml.safe_dump(asdict(cfg), sort_keys=False))
    print(f"jax devices: {jax.devices()}")

    ws = Workspace(cfg)
    try:
        if cfg.pretrain_num_epoch > 0:
            ws.pretrain_policy()
            if not cfg.pretrain_only:
                ws.train()
        else:
            ws.train()
        ws.progress.finish()
    except BaseException as e:  # noqa
        ws.progress.finish(error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise
