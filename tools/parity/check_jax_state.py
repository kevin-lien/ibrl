"""[jax env] Load the torch dump, convert weights into the flax state modules, compare outputs.

usage: .venv-jax/bin/python tools/parity/check_jax_state.py IN.npz
"""
import sys
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from jax_ibrl.nets import MLPPolicy, MultiFcQ
from jax_ibrl.convert import mlp_policy, multi_fc_q

d = dict(np.load(sys.argv[1]))
sd = lambda prefix: {k[len(prefix) + 1:]: v for k, v in d.items() if k.startswith(prefix + "/")}

critic = MultiFcQ(num_q=5, num_layer=3, hidden_dim=1024, dropout=0.0, layer_norm=1)
actor = MLPPolicy(7, 1024, 3, 0.5, 0)
bc = MLPPolicy(7, 1024, 3, 0.5, 0)
pc = multi_fc_q(sd("critic"), num_layer=3, layer_norm=1)
pa = mlp_policy(sd("actor"), num_layer=3, layer_norm=0)
pb = mlp_policy(sd("bc"), num_layer=3, layer_norm=0)

# param tree structure must equal a freshly initialised one
s0, a0 = jnp.zeros((1, 69)), jnp.zeros((1, 7))
for name, mod, p, args in [("critic", critic, pc, (s0, a0)), ("actor", actor, pa, (s0,)), ("bc", bc, pb, (s0,))]:
    ref = mod.init(jax.random.PRNGKey(0), *args)["params"]
    same = jax.tree_util.tree_structure(ref) == jax.tree_util.tree_structure(p) and all(
        x.shape == y.shape for x, y in zip(jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(p)))
    print(f"{name:7s} param tree matches: {same}")
    assert same

s, a, tgt = d["state"], d["action"], d["target"]
qs = critic.apply({"params": pc}, s, a)
mu = actor.apply({"params": pa}, s, train=False)
bca = bc.apply({"params": pb}, s, train=False)
closs = jnp.sum((qs - tgt[:, None]) ** 2, axis=1).mean()
aobj = -critic.apply({"params": pc}, s, mu).min(-1).mean()
qsub = qs[:, jnp.array([1, 3])].min(-1)

ok = True
for name, x, y in [("qs", qs, d["qs"]), ("actor mu", mu, d["mu"]), ("bc action", bca, d["bc_action"]),
                   ("critic loss", closs, d["critic_loss"]), ("actor objective", aobj, d["actor_obj"]),
                   ("forward_k subset min", qsub, d["q_sub"])]:
    x, y = np.asarray(x), np.asarray(y)
    rel = np.abs(x - y).max() / (np.abs(y).max() + 1e-8)
    good = rel < 1e-4
    ok &= good
    print(f"{name:22s} max rel err {rel:.2e}  {'OK' if good else 'FAIL'}")

# init distribution: compare std of freshly initialised flax params against torch
js = []
for seed in range(3):
    c = critic.init(jax.random.PRNGKey(100 + seed), s0, a0)["params"]
    p = actor.init(jax.random.PRNGKey(200 + seed), s0)["params"]
    js.append([c["fc0"]["weights"].std(), c["fc1"]["weights"].std(), c["out"]["weights"].std(),
               np.abs(c["fc0"]["biases"]).max(), p["fc0"]["kernel"].std(), p["fc0"]["bias"].std(),
               p["out"]["kernel"].std()])
js, ts = np.array(js, dtype=np.float64).mean(0), d["init_stats"].mean(0)
names = ["critic fc0 W", "critic fc1 W", "critic out W", "critic |bias|max", "actor fc0 W", "actor fc0 b", "actor out W"]
for n, j, t in zip(names, js, ts):
    good = abs(j - t) <= 0.05 * max(abs(t), 1e-6) + 1e-9
    ok &= good
    print(f"init std {n:17s} jax {j:.5f} torch {t:.5f}  {'OK' if good else 'FAIL'}")
print("STATE PARITY PASSED" if ok else "STATE PARITY FAILED")
sys.exit(0 if ok else 1)
