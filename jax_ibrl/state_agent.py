"""JAX port of rl/q_agent.QAgent for *state* observations (use_state=1): MLP actor + RED-Q
MultiFcQ critic ensemble. Same public interface as agent.Agent (init / new_state /
add_bc_policy / act_fn / bc_act_fn / update_fn / pretrain_fn) so train_rl.py can swap them.

Semantics kept from the torch code ([torch] comments):
  * target / IBRL selection use critic_target.forward_k: a random subset of num_k of the num_q
    heads (one subset per forward_k call, shared by the whole batch), then min over the subset.
  * the actor loss uses min over ALL num_q heads of the online critic.
  * critic loss = mean_batch( sum_heads (q_i - target)^2 ).
  * act_method "ibrl_soft": p = softmax(beta * [Q(rl), Q(bc)]), sample one (also in eval mode);
    "ibrl": greedy argmax (ties -> rl).
  * bootstrap: target actor in train mode (dropout on), noise clipped at stddev_clip,
    bootstrap selection = act_method.
  * num_critic_update (RED-Q UTD): each critic step uses its own batch and soft-updates the
    critic target; the actor is updated once, after the last critic step, on the last batch.
  * RFT: bc loss with actor in train mode; dynamic ratio in eval mode with two independent
    forward_k subsets (ref and curr), like the two torch calls.
"""
from typing import Optional

import jax
import jax.numpy as jnp
import optax

from jax_ibrl import nets
from jax_ibrl.agent import AgentConfig, adam, sample_action


class StateAgent:
    is_state = True

    def __init__(self, cfg: AgentConfig, state_dim: int, action_dim: int):
        assert cfg.state_critic.dropout == 0, "critic dropout not ported (unused in configs)"
        self.cfg = cfg
        self.state_dim = state_dim
        self.action_dim = action_dim
        sa, sc = cfg.state_actor, cfg.state_critic
        self.actor = nets.MLPPolicy(action_dim, sa.hidden_dim, sa.num_layer, sa.dropout, sa.layer_norm)
        self.critic = nets.MultiFcQ(sc.num_q, sc.num_layer, sc.hidden_dim, sc.dropout, sc.layer_norm)
        self.bc = None
        self.opt = adam(cfg.lr)
        self._jit()

    # ------------------------------------------------------------------ state
    def init(self, key) -> dict:
        k_actor, k_critic = jax.random.split(key)
        s = jnp.zeros((1, self.state_dim), jnp.float32)
        a = jnp.zeros((1, self.action_dim), jnp.float32)
        actor = self.actor.init({"params": k_actor}, s, train=False)["params"]
        critic = self.critic.init(k_critic, s, a)["params"]
        params = {
            "actor": actor,
            "critic": critic,
            "actor_target": jax.tree_util.tree_map(jnp.array, actor),
            "critic_target": jax.tree_util.tree_map(jnp.array, critic),
        }
        return self.new_state(params)

    def new_state(self, params: dict, ref: Optional[dict] = None, bc: Optional[dict] = None) -> dict:
        return {
            "params": params,
            "opt": {"critic": self.opt.init(params["critic"]), "actor": self.opt.init(params["actor"])},
            # [torch] ref_agent = deepcopy(agent) right after construction / loading
            "ref": ref if ref is not None else {"actor": params["actor"]},
            "bc": bc if bc is not None else {},
        }

    def add_bc_policy(self, bc_module):
        self.bc = bc_module
        self._jit()

    # ------------------------------------------------------------------ pieces
    def _mu(self, actor_params, s, train: bool, key):
        rngs = {"dropout": key} if train else {}
        return self.actor.apply({"params": actor_params}, s, train=train, rngs=rngs)

    def _qs(self, critic_params, s, a):
        return self.critic.apply({"params": critic_params}, s, a)  # [B, num_q]

    def _subset(self, key):
        sc = self.cfg.state_critic
        if sc.num_k == sc.num_q:
            return jnp.arange(sc.num_q)
        return jax.random.choice(key, sc.num_q, (sc.num_k,), replace=False)

    def _q_k(self, critic_params, s, a, key):
        """[torch] forward_k(...).min(-1): min over a random num_k-subset of the heads."""
        return self._qs(critic_params, s, a)[:, self._subset(key)].min(-1)

    def _bc_act(self, bc_params, s):
        return self.bc.apply({"params": bc_params}, s, train=False)

    def _select(self, critic_target, s, rl_action, bc_action, key, method: str):
        k_sub, k_cat = jax.random.split(key)
        idx = self._subset(k_sub)  # one forward_k call for both candidates
        q_rl = self._qs(critic_target, s, rl_action)[:, idx].min(-1)
        q_bc = self._qs(critic_target, s, bc_action)[:, idx].min(-1)
        if method == "ibrl":
            use_bc = q_bc > q_rl
        elif method == "ibrl_soft":
            logits = self.cfg.soft_ibrl_beta * jnp.stack([q_rl, q_bc], axis=1)
            use_bc = jax.random.categorical(k_cat, logits, axis=1) == 1
        elif method == "ibrl_random":  # ablation: Q filter replaced by a coin flip
            use_bc = jax.random.bernoulli(k_cat, self.cfg.random_bc_prob, (rl_action.shape[0],))
        else:
            raise ValueError(method)
        return jnp.where(use_bc[:, None], bc_action, rl_action), use_bc

    # ------------------------------------------------------------------ act
    def _act(self, state, obs, key, stddev, eval_mode: bool, method: str):
        p = state["params"]
        s = obs["state"]
        k_noise, k_sel = jax.random.split(key)
        mu = self._mu(p["actor"], s, False, None)
        rl_action = mu if eval_mode else sample_action(k_noise, mu, stddev, None)
        if method == "rl":
            return rl_action, jnp.zeros(rl_action.shape[0], bool)
        bc_action = self._bc_act(state["bc"], s)
        return self._select(p["critic_target"], s, rl_action, bc_action, k_sel, method)

    def _bc_only(self, state, obs):
        return self._bc_act(state["bc"], obs["state"])

    # ------------------------------------------------------------------ update
    def _update(self, state, batches, bc_batch, key, stddev, method: str, rft: bool):
        """batches: replay batches stacked on a leading axis of size num_critic_update."""
        cfg = self.cfg
        p = state["params"]
        tau = cfg.critic_target_tau
        n_upd = batches["action"].shape[0]
        k_scan, k_actor = jax.random.split(key)

        def critic_step(carry, xs):
            critic, critic_target, opt_c = carry
            batch, k = xs
            k_drop, k_noise, k_sel, k_tgt = jax.random.split(k, 4)
            s1 = batch["next_obs"]["state"]
            next_mu = self._mu(p["actor_target"], s1, True, k_drop)
            next_rl = sample_action(k_noise, next_mu, stddev, cfg.stddev_clip)
            if method == "rl":
                next_action, use_bc = next_rl, jnp.zeros(next_rl.shape[0], bool)
            else:
                next_bc = self._bc_act(state["bc"], s1)
                next_action, use_bc = self._select(critic_target, s1, next_rl, next_bc, k_sel, method)
            tq = self._q_k(critic_target, s1, next_action, k_tgt)
            target_q = jax.lax.stop_gradient(batch["reward"] + batch["bootstrap"] * tq)

            def loss_fn(c):
                qs = self._qs(c, batch["obs"]["state"], batch["action"])
                return jnp.sum((qs - target_q[:, None]) ** 2, axis=1).mean()

            loss, g = jax.value_and_grad(loss_fn)(critic)
            u, opt_c = self.opt.update(g, opt_c, critic)
            critic = optax.apply_updates(critic, u)
            critic_target = jax.tree_util.tree_map(lambda a, t: tau * a + (1 - tau) * t, critic, critic_target)
            m = {"train/critic_loss": loss, "train/critic_qt": target_q.mean(),
                 "actor/bootstrap_bc": use_bc.mean(), "data/batch_R": batch["reward"].mean()}
            return (critic, critic_target, opt_c), m

        (critic, critic_target, opt_c), cm = jax.lax.scan(
            critic_step, (p["critic"], p["critic_target"], state["opt"]["critic"]),
            (batches, jax.random.split(k_scan, n_upd)))
        metrics = {k: v.mean() for k, v in cm.items()}

        # ---- actor: once, on the last batch, against the updated critic
        s = batches["obs"]["state"][-1]
        ka = jax.random.split(k_actor, 6)

        if rft:
            bs = bc_batch["obs"]["state"]
            if cfg.bc_loss_dynamic:
                ref_action = self._mu(state["ref"]["actor"], bs, False, None)
                cur_action = self._mu(p["actor"], bs, False, None)
                cur_q = self._q_k(critic, bs, cur_action, ka[2])
                ref_q = self._q_k(critic, bs, ref_action, ka[3])
                ratio = jax.lax.stop_gradient(jnp.mean((ref_q > cur_q).astype(jnp.float32)))
            else:
                ratio = jnp.float32(1.0)

        def actor_loss_fn(actor):
            mu = self._mu(actor, s, True, ka[0])
            a = sample_action(ka[1], mu, stddev, cfg.stddev_clip)
            q = self._qs(critic, s, a).min(-1)
            actor_loss = -q.mean()
            aux = {"train/actor_loss": actor_loss}
            if not rft:
                return actor_loss, aux
            pred_mu = self._mu(actor, bs, True, ka[4])
            pred = sample_action(ka[5], pred_mu, 0.0, None)
            bc_loss = jnp.sum((pred - bc_batch["action"]) ** 2, axis=1).mean()
            aux["rft/bc_loss"] = bc_loss
            aux["rft/ratio"] = ratio
            return actor_loss + cfg.bc_loss_coef * ratio * bc_loss, aux

        (_, a_metrics), g_actor = jax.value_and_grad(actor_loss_fn, has_aux=True)(p["actor"])
        u, opt_a = self.opt.update(g_actor, state["opt"]["actor"], p["actor"])
        actor = optax.apply_updates(p["actor"], u)
        actor_target = jax.tree_util.tree_map(lambda a, t: tau * a + (1 - tau) * t, actor, p["actor_target"])
        metrics.update(a_metrics)

        new_state = dict(state)
        new_state["params"] = {"critic": critic, "critic_target": critic_target,
                               "actor": actor, "actor_target": actor_target}
        new_state["opt"] = {"critic": opt_c, "actor": opt_a}
        return new_state, metrics

    # ------------------------------------------------------------------ RFT pretraining
    def _pretrain(self, state, bc_batch, key):
        """[torch] pretrain_actor_with_bc (state): bc loss on the actor only, train mode."""
        p = state["params"]
        k_drop, k_s = jax.random.split(key)

        def loss_fn(actor):
            mu = self._mu(actor, bc_batch["obs"]["state"], True, k_drop)
            pred = sample_action(k_s, mu, 0.0, None)
            return jnp.sum((pred - bc_batch["action"]) ** 2, axis=1).mean()

        loss, g = jax.value_and_grad(loss_fn)(p["actor"])
        u, opt_a = self.opt.update(g, state["opt"]["actor"], p["actor"])
        new_state = dict(state)
        new_state["params"] = dict(p, actor=optax.apply_updates(p["actor"], u))
        new_state["opt"] = dict(state["opt"], actor=opt_a)
        return new_state, {"pretrain/loss": loss}

    # ------------------------------------------------------------------ jit
    def _jit(self):
        self.act_fn = jax.jit(self._act, static_argnames=("eval_mode", "method"))
        self.bc_act_fn = jax.jit(self._bc_only) if self.bc is not None else None
        self.update_fn = jax.jit(self._update, static_argnames=("method", "rft"))
        self.pretrain_fn = jax.jit(self._pretrain)
