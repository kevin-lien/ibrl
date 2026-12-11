"""Time one RL update of the full Square config, split into replay sampling / host->device / GPU.
usage: .venv-jax/bin/python tools/profile_update.py [ibrl|rlpd|rft]"""
import sys, time
import jax, numpy as np
from jax_ibrl.agent import Agent, AgentConfig, ActorConfig, to_device
from jax_ibrl.nets import BcPolicy
from jax_ibrl.replay import ReplayBuffer, load_demos, concat_batches

method = sys.argv[1] if len(sys.argv) > 1 else "ibrl"
cfg = AgentConfig(act_method="ibrl" if method == "ibrl" else "rl",
                  actor=ActorConfig(dropout=0.5 if method == "ibrl" else 0.0), bc_loss_dynamic=1)
agent = Agent(cfg, "agentview", (96, 96, 3), 27, 7)
state = agent.init(jax.random.PRNGKey(0))
if method == "ibrl":
    bc = BcPolicy(7)
    agent.add_bc_policy(bc)
    state["bc"] = bc.init(jax.random.PRNGKey(1), np.zeros((1, 96, 96, 3), np.uint8), np.zeros((1, 27)))["params"]
rb = ReplayBuffer(1000, 3, 0); demo = ReplayBuffer(1000, 3, 1)
for ep in load_demos("release/data/robomimic/square/processed_data96.hdf5", 50, "agentview", 3, 3, 0.99):
    rb.add(ep); demo.add(ep)
rft = method == "rft"
def sample():
    if method == "rlpd":
        return concat_batches(rb.sample(128), demo.sample(128))
    return rb.sample(256)
m = "ibrl" if method == "ibrl" else "rl"
key = jax.random.PRNGKey(2)
ts, td, tg = [], [], []
for i in range(60):
    t0 = time.perf_counter(); b = sample(); bb = demo.sample(256) if rft else None
    t1 = time.perf_counter(); b = to_device(b); bb = to_device(bb) if rft else None
    jax.block_until_ready(b); t2 = time.perf_counter()
    state, met = agent.update_fn(state, b, bb, key, 0.1, method=m, rft=rft)
    jax.block_until_ready(met); t3 = time.perf_counter()
    if i >= 10:
        ts.append(t1 - t0); td.append(t2 - t1); tg.append(t3 - t2)
obs = {"agentview": np.zeros((1, 96, 96, 3), np.uint8), "prop": np.zeros((1, 27), np.float32)}
for _ in range(5): jax.block_until_ready(agent.act_fn(state, obs, key, 0.1, eval_mode=False, method=m))
t = time.perf_counter()
for _ in range(100): jax.block_until_ready(agent.act_fn(state, obs, key, 0.1, eval_mode=False, method=m))
ta = (time.perf_counter() - t) / 100
print(f"{method}: sample {1e3*np.mean(ts):.1f} ms | host->gpu {1e3*np.mean(td):.1f} ms | "
      f"gpu update {1e3*np.mean(tg):.1f} ms | act(batch1) {1e3*ta:.1f} ms")
