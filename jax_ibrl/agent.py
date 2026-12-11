"""JAX port of rl/q_agent.QAgent for pixel observations (ViT encoder + SpatialEmb critic).

Semantics kept from the torch code (see comments marked [torch]):
  * act (env interaction): actor in eval mode (no dropout), encoder without augmentation;
    exploration noise is NOT clipped (clip=None), then clamped to (-1, 1).
  * IBRL action selection uses the *target* critic, both when acting and when bootstrapping.
  * bootstrap: target actor in *train* mode (dropout on), noise clipped at stddev_clip.
  * critic loss trains encoder + critic (separate Adam), next_obs features come from the
    online encoder with augmentation and no gradient.
  * actor loss uses the detached features computed before the encoder step and the critic
    *after* its step.
  * RFT: bc loss on demo batch with features from the updated encoder (augmented, detached);
    dynamic ratio = mean(Q(ref_action) > Q(curr_action)) computed in eval mode without aug.
"""
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_ibrl import nets

CLAMP_EPS = 1e-6


@dataclass
class VitConfig:
    embed_dim: int = 128
    num_heads: int = 4
    depth: int = 1
    embed_style: str = "embed2"


@dataclass
class ActorConfig:
    feature_dim: int = 128
    hidden_dim: int = 1024
    dropout: float = 0.0


@dataclass
class CriticConfig:
    spatial_emb: int = 1024
    hidden_dim: int = 1024


@dataclass
class StateCriticConfig:
    """rl/critic.MultiFcQConfig (state-based RED-Q ensemble)."""
    num_q: int = 10
    num_k: int = 2
    num_layer: int = 3
    hidden_dim: int = 512
    dropout: float = 0.0
    layer_norm: int = 0


@dataclass
class StateActorConfig:
    """rl/actor.FcActorConfig (state-based MLP actor)."""
    num_layer: int = 3
    hidden_dim: int = 512
    dropout: float = 0.5
    layer_norm: int = 0


@dataclass
class AgentConfig:
    lr: float = 1e-4
    critic_target_tau: float = 0.01
    stddev_clip: float = 0.3
    use_prop: int = 1
    act_method: str = "rl"  # rl | ibrl | ibrl_soft | ibrl_random (last two: state only)
    soft_ibrl_beta: float = 10.0
    # ablation "ibrl_random": no Q filter; pick the BC action with this probability, independently
    # of Q, everywhere IBRL would use its Q filter (env interaction, TD bootstrap, evaluation)
    random_bc_prob: float = 0.5
    bc_loss_coef: float = 0.1
    bc_loss_dynamic: int = 0
    vit: VitConfig = field(default_factory=VitConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    # state-based networks (used when MainConfig.use_state=1)
    state_critic: StateCriticConfig = field(default_factory=StateCriticConfig)
    state_actor: StateActorConfig = field(default_factory=StateActorConfig)


def random_shift(key, imgs, pad: int = 4):
    """common_utils/data_aug.RandomShiftsAug: grid_sample at exact pixel centres == integer crop
    of the replicate-padded image. imgs: [B, H, W, C] uint8/float -> float32."""
    b, h, w, c = imgs.shape
    x = jnp.pad(imgs.astype(jnp.float32), ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    shifts = jax.random.randint(key, (b, 2), 0, 2 * pad + 1)

    def crop(img, s):
        return jax.lax.dynamic_slice(img, (s[1], s[0], 0), (h, w, c))

    return jax.vmap(crop)(x, shifts)


def sample_action(key, mu, std, clip: Optional[float]):
    """utils.TruncatedNormal.sample: mu + clip(N(0,std)), clamp with straight-through grad."""
    eps = jax.random.normal(key, mu.shape) * std
    if clip is not None:
        eps = jnp.clip(eps, -clip, clip)
    x = mu + eps
    clamped = jnp.clip(x, -1.0 + CLAMP_EPS, 1.0 - CLAMP_EPS)
    return x + jax.lax.stop_gradient(clamped - x)


def adam(lr):
    # torch.optim.Adam defaults: betas (0.9, 0.999), eps 1e-8, no weight decay
    return optax.adam(lr, b1=0.9, b2=0.999, eps=1e-8)


class Agent:
    def __init__(self, cfg: AgentConfig, camera: str, image_shape, prop_dim: int, action_dim: int):
        self.cfg = cfg
        self.camera = camera
        self.action_dim = action_dim
        v = cfg.vit
        self.encoder = nets.VitEncoder(v.embed_dim, v.num_heads, v.depth, v.embed_style)
        self.actor = nets.Actor(action_dim, cfg.actor.feature_dim, cfg.actor.hidden_dim,
                                cfg.actor.dropout, bool(cfg.use_prop))
        self.critic = nets.Critic(cfg.critic.spatial_emb, cfg.critic.hidden_dim, bool(cfg.use_prop))
        self.bc = None  # set by add_bc_policy
        self.image_shape = tuple(image_shape)
        self.prop_dim = prop_dim
        self.opt = adam(cfg.lr)
        self._jit()

    # ------------------------------------------------------------------ state
    def init(self, key) -> dict:
        k_enc, k_actor, k_critic = jax.random.split(key, 3)
        img = jnp.zeros((1, *self.image_shape), jnp.uint8)
        prop = jnp.zeros((1, self.prop_dim), jnp.float32)
        enc = self.encoder.init(k_enc, img)["params"]
        feat = self.encoder.apply({"params": enc}, img)
        actor = self.actor.init({"params": k_actor}, feat, prop, train=False)["params"]
        critic = self.critic.init(k_critic, feat, prop, jnp.zeros((1, self.action_dim)))["params"]
        params = {
            "enc": enc,
            "actor": actor,
            "critic": critic,
            # [torch] copy.deepcopy at construction
            "actor_target": jax.tree_util.tree_map(jnp.array, actor),
            "critic_target": jax.tree_util.tree_map(jnp.array, critic),
        }
        return self.new_state(params)

    def new_state(self, params: dict, ref: Optional[dict] = None, bc: Optional[dict] = None) -> dict:
        return {
            "params": params,
            "opt": {
                "enc": self.opt.init(params["enc"]),
                "critic": self.opt.init(params["critic"]),
                "actor": self.opt.init(params["actor"]),
            },
            # RFT reference agent (encoder + actor), frozen
            "ref": ref if ref is not None else {"enc": params["enc"], "actor": params["actor"]},
            "bc": bc if bc is not None else {},
        }

    def add_bc_policy(self, bc_module):
        self.bc = bc_module
        self._jit()

    # ------------------------------------------------------------------ pieces
    def _encode(self, enc_params, img):
        return self.encoder.apply({"params": enc_params}, img)

    def _mu(self, actor_params, feat, prop, train, key):
        rngs = {"dropout": key} if train else {}
        return self.actor.apply({"params": actor_params}, feat, prop, train=train, rngs=rngs)

    def _q(self, critic_params, feat, prop, action):
        q1, q2 = self.critic.apply({"params": critic_params}, feat, prop, action)
        return q1, q2

    def _bc_act(self, bc_params, img, prop):
        return self.bc.apply({"params": bc_params}, img, prop)

    def _ibrl_select(self, critic_target, feat, prop, rl_action, bc_action):
        # [torch] _act_ibrl: q = min(q1, q2) of critic_target for both candidates, greedy pick
        q_rl = jnp.minimum(*self._q(critic_target, feat, prop, rl_action))
        q_bc = jnp.minimum(*self._q(critic_target, feat, prop, bc_action))
        use_bc = q_bc > q_rl  # argmax over [rl, bc]; ties -> rl (index 0), same as torch.argmax
        action = jnp.where(use_bc[:, None], bc_action, rl_action)
        return action, use_bc

    # ------------------------------------------------------------------ act
    def _act(self, state, obs, key, stddev, eval_mode: bool, method: str):
        p = state["params"]
        img, prop = obs[self.camera], obs["prop"]
        feat = self._encode(p["enc"], img)
        mu = self._mu(p["actor"], feat, prop, False, None)
        rl_action = mu if eval_mode else sample_action(key, mu, stddev, None)
        if method == "rl":
            return rl_action, jnp.zeros(rl_action.shape[0], bool)
        bc_action = self._bc_act(state["bc"], img, prop)
        return self._ibrl_select(p["critic_target"], feat, prop, rl_action, bc_action)

    def _bc_only(self, state, obs):
        return self._bc_act(state["bc"], obs[self.camera], obs["prop"])

    # ------------------------------------------------------------------ update
    def _update(self, state, batch, bc_batch, key, stddev, method: str, rft: bool):
        cfg = self.cfg
        p = state["params"]
        keys = jax.random.split(key, 10)
        obs, next_obs = batch["obs"], batch["next_obs"]
        img = random_shift(keys[0], obs[self.camera])
        next_img = random_shift(keys[1], next_obs[self.camera])
        metrics = {"data/batch_R": batch["reward"].mean()}

        # ---- target
        next_feat = jax.lax.stop_gradient(self._encode(p["enc"], next_img))
        next_mu = self._mu(p["actor_target"], next_feat, next_obs["prop"], True, keys[2])
        next_rl = sample_action(keys[3], next_mu, stddev, cfg.stddev_clip)
        if method == "ibrl":
            next_bc = self._bc_act(state["bc"], next_obs[self.camera], next_obs["prop"])
            next_action, use_bc = self._ibrl_select(
                p["critic_target"], next_feat, next_obs["prop"], next_rl, next_bc)
            metrics["actor/bootstrap_bc"] = use_bc.mean()
        else:
            next_action = next_rl
        tq = jnp.minimum(*self._q(p["critic_target"], next_feat, next_obs["prop"], next_action))
        target_q = jax.lax.stop_gradient(batch["reward"] + batch["bootstrap"] * tq)

        # ---- critic (+ encoder)
        def critic_loss_fn(enc_c):
            enc, critic = enc_c
            feat = self._encode(enc, img)
            q1, q2 = self._q(critic, feat, obs["prop"], batch["action"])
            loss = jnp.mean((q1 - target_q) ** 2) + jnp.mean((q2 - target_q) ** 2)
            return loss, feat

        (c_loss, feat), (g_enc, g_critic) = jax.value_and_grad(critic_loss_fn, has_aux=True)(
            (p["enc"], p["critic"]))
        u, opt_enc = self.opt.update(g_enc, state["opt"]["enc"], p["enc"])
        enc = optax.apply_updates(p["enc"], u)
        u, opt_critic = self.opt.update(g_critic, state["opt"]["critic"], p["critic"])
        critic = optax.apply_updates(p["critic"], u)
        tau = cfg.critic_target_tau
        critic_target = jax.tree_util.tree_map(lambda a, t: tau * a + (1 - tau) * t, critic, p["critic_target"])
        metrics["train/critic_qt"] = target_q.mean()
        metrics["train/critic_loss"] = c_loss

        # ---- actor
        feat = jax.lax.stop_gradient(feat)  # [torch] obs["feat"].detach(), old-encoder features

        if rft:
            bc_obs = bc_batch["obs"]
            bc_img_aug = random_shift(keys[4], bc_obs[self.camera])
            bc_feat = jax.lax.stop_gradient(self._encode(enc, bc_img_aug))
            if cfg.bc_loss_dynamic:
                ref = state["ref"]
                ref_feat = self._encode(ref["enc"], bc_obs[self.camera])
                ref_action = self._mu(ref["actor"], ref_feat, bc_obs["prop"], False, None)
                cur_feat = self._encode(enc, bc_obs[self.camera])
                cur_action = self._mu(p["actor"], cur_feat, bc_obs["prop"], False, None)
                cur_q = jnp.minimum(*self._q(critic, cur_feat, bc_obs["prop"], cur_action))
                ref_q = jnp.minimum(*self._q(critic, cur_feat, bc_obs["prop"], ref_action))
                ratio = jax.lax.stop_gradient(jnp.mean((ref_q > cur_q).astype(jnp.float32)))
            else:
                ratio = jnp.float32(1.0)

        def actor_loss_fn(actor):
            mu = self._mu(actor, feat, obs["prop"], True, keys[5])
            a = sample_action(keys[6], mu, stddev, cfg.stddev_clip)
            q = jnp.minimum(*self._q(critic, feat, obs["prop"], a))
            actor_loss = -q.mean()
            aux = {"train/actor_loss": actor_loss}
            if not rft:
                return actor_loss, aux
            pred_mu = self._mu(actor, bc_feat, bc_obs["prop"], True, keys[7])
            pred = sample_action(keys[8], pred_mu, 0.0, None)
            bc_loss = jnp.sum((pred - bc_batch["action"]) ** 2, axis=1).mean()
            aux["rft/bc_loss"] = bc_loss
            aux["rft/ratio"] = ratio
            return actor_loss + cfg.bc_loss_coef * ratio * bc_loss, aux

        (_, a_metrics), g_actor = jax.value_and_grad(actor_loss_fn, has_aux=True)(p["actor"])
        u, opt_actor = self.opt.update(g_actor, state["opt"]["actor"], p["actor"])
        actor = optax.apply_updates(p["actor"], u)
        actor_target = jax.tree_util.tree_map(lambda a, t: tau * a + (1 - tau) * t, actor, p["actor_target"])
        metrics.update(a_metrics)

        new_state = dict(state)
        new_state["params"] = {
            "enc": enc, "critic": critic, "actor": actor,
            "critic_target": critic_target, "actor_target": actor_target,
        }
        new_state["opt"] = {"enc": opt_enc, "critic": opt_critic, "actor": opt_actor}
        return new_state, metrics

    # ------------------------------------------------------------------ RFT pretraining
    def _pretrain(self, state, bc_batch, key):
        """[torch] pretrain_actor_with_bc: bc loss trains encoder + actor (targets untouched)."""
        p = state["params"]
        k_aug, k_drop, k_s = jax.random.split(key, 3)
        img = random_shift(k_aug, bc_batch["obs"][self.camera])

        def loss_fn(enc_actor):
            enc, actor = enc_actor
            feat = self._encode(enc, img)
            mu = self._mu(actor, feat, bc_batch["obs"]["prop"], True, k_drop)
            pred = sample_action(k_s, mu, 0.0, None)
            return jnp.sum((pred - bc_batch["action"]) ** 2, axis=1).mean()

        loss, (g_enc, g_actor) = jax.value_and_grad(loss_fn)((p["enc"], p["actor"]))
        u, opt_enc = self.opt.update(g_enc, state["opt"]["enc"], p["enc"])
        u2, opt_actor = self.opt.update(g_actor, state["opt"]["actor"], p["actor"])
        new_state = dict(state)
        new_state["params"] = dict(p, enc=optax.apply_updates(p["enc"], u),
                                   actor=optax.apply_updates(p["actor"], u2))
        new_state["opt"] = dict(state["opt"], enc=opt_enc, actor=opt_actor)
        return new_state, {"pretrain/loss": loss}

    # ------------------------------------------------------------------ jit
    def _jit(self):
        self.act_fn = jax.jit(self._act, static_argnames=("eval_mode", "method"))
        self.bc_act_fn = jax.jit(self._bc_only) if self.bc is not None else None
        self.update_fn = jax.jit(self._update, static_argnames=("method", "rft"))
        self.pretrain_fn = jax.jit(self._pretrain)


def to_device(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree)


def add_batch_dim(obs: dict) -> dict:
    return {k: np.asarray(v)[None] for k, v in obs.items()}
