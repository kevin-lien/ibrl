"""[jax env] Load torch dump, convert weights, run the flax modules, compare.

usage: .venv-jax/bin/python tools/parity/check_jax.py DUMP.npz
"""
import sys
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from jax_ibrl import convert, nets
from jax_ibrl.agent import random_shift

d = dict(np.load(sys.argv[1]))
sd = lambda name: {k[len(f"sd/{name}/"):]: v for k, v in d.items() if k.startswith(f"sd/{name}/")}
img, prop, action = d["in/img_nhwc"], d["in/prop"], d["in/action"]

enc_p = convert.vit_encoder(sd("enc"), prefix="")
actor_p = convert.actor(sd("actor"), prefix="")
critic_p = convert.critic(sd("critic"), prefix="")
bc_p = convert.bc_policy(sd("bc"))

enc, actor, critic, bc = nets.VitEncoder(), nets.Actor(7, dropout=0.5), nets.Critic(), nets.BcPolicy(7)
# structure check: converted trees must match freshly initialised flax trees exactly
k = jax.random.PRNGKey(0)
ref_trees = {
    "enc": enc.init(k, jnp.asarray(img))["params"],
}
feat = enc.apply({"params": enc_p}, jnp.asarray(img))
ref_trees["actor"] = actor.init(k, feat, prop, train=False)["params"]
ref_trees["critic"] = critic.init(k, feat, prop, action)["params"]
ref_trees["bc"] = bc.init(k, jnp.asarray(img), prop)["params"]
ok = True
for name, conv in [("enc", enc_p), ("actor", actor_p), ("critic", critic_p), ("bc", bc_p)]:
    s1 = jax.tree_util.tree_map(lambda x: tuple(np.shape(x)), ref_trees[name])
    s2 = jax.tree_util.tree_map(lambda x: tuple(np.shape(x)), conv)
    same = s1 == s2
    ok &= same
    print(f"[tree] {name:6s} structure+shapes match torch conversion: {same}")

mu = actor.apply({"params": actor_p}, feat, prop, train=False)
q1, q2 = critic.apply({"params": critic_p}, feat, prop, action)
bca = bc.apply({"params": bc_p}, jnp.asarray(img), prop)
tgt = d["in/target"]
closs = jnp.mean((q1 - tgt) ** 2) + jnp.mean((q2 - tgt) ** 2)
a = jnp.clip(mu, -1 + 1e-6, 1 - 1e-6)
aloss = -jnp.minimum(*critic.apply({"params": critic_p}, feat, prop, a)).mean()

def cmp(name, x, y, tol):
    err = float(np.max(np.abs(np.asarray(x) - y)) / (np.max(np.abs(y)) + 1e-8))
    good = err < tol
    print(f"[out]  {name:12s} max rel err = {err:.2e}  {'OK' if good else 'FAIL'}")
    return good

ok &= cmp("vit feat", feat, d["out/feat"], 1e-4)
ok &= cmp("actor mu", mu, d["out/mu"], 1e-4)
ok &= cmp("critic q1", q1, d["out/q1"], 1e-4)
ok &= cmp("critic q2", q2, d["out/q2"], 1e-4)
ok &= cmp("bc action", bca, d["out/bc"], 1e-4)
ok &= cmp("critic loss", closs, d["out/critic_loss"], 1e-4)
ok &= cmp("actor loss", aloss, d["out/actor_loss"], 1e-4)

# augmentation: output is an integer crop of the edge-padded image, shifts uniform in [0, 8]
x = jnp.asarray(np.random.default_rng(0).integers(0, 256, (512, 96, 96, 3)), jnp.uint8)
y = random_shift(jax.random.PRNGKey(1), x)
pad = np.pad(np.asarray(x, np.float32), ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
found = []
for i in range(64):
    for sy in range(9):
        for sx in range(9):
            if np.array_equal(pad[i, sy:sy + 96, sx:sx + 96], np.asarray(y[i])):
                found.append((sy, sx)); break
        else:
            continue
        break
aug_ok = len(found) == 64
print(f"[aug]  64/64 samples are exact integer crops: {aug_ok}; torch grid_sample vs crop max err {float(d['aug/max_err_vs_integer_crop']):.4f}")
ok &= aug_ok
print("PARITY", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
