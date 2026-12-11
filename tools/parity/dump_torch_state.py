"""[torch env] State-based modules with the Square-state configs: dump weights / inputs /
outputs (and init statistics) to an npz for tools/parity/check_jax_state.py.

usage: .venv/bin/python tools/parity/dump_torch_state.py OUT.npz
"""
import sys
import numpy as np
import torch

from rl.actor import FcActor, FcActorConfig
from rl.critic import MultiFcQ, MultiFcQConfig
from bc.bc_policy import StateBcPolicy, StateBcPolicyConfig

torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
B, S, A = 16, 69, 7
out = {}

# square_state_{ibrl,rlpd,rft}.yaml + square_state.yaml (bc)
critic = MultiFcQ([S], A, MultiFcQConfig(num_q=5, layer_norm=1, hidden_dim=1024)).to(dev).eval()
actor = FcActor([S], A, FcActorConfig(hidden_dim=1024, dropout=0.5)).to(dev).eval()
bc = StateBcPolicy([S], A, StateBcPolicyConfig(hidden_dim=1024, dropout=0.5, num_layer=3)).to(dev).eval()

for name, m in [("critic", critic), ("actor", actor), ("bc", bc)]:
    for k, v in m.state_dict().items():
        out[f"{name}/{k}"] = v.detach().cpu().numpy()

state = torch.randn(B, S, device=dev)
action = torch.rand(B, A, device=dev) * 2 - 1
target = torch.randn(B, device=dev)
with torch.no_grad():
    qs = critic(state, action)                                    # [B, 5]
    mu = actor({"state": state}, 0.1).mean                        # eval mode
    bc_a = bc.act({"state": state}, cpu=False)
    # critic loss exactly as QAgent.update_critic (state branch)
    closs = torch.nn.functional.mse_loss(qs, target.unsqueeze(1).repeat(1, qs.size(1)), reduction="none").sum(1).mean(0)
    # actor objective with deterministic action (noise-free part of _compute_actor_loss)
    aloss = -critic(state, mu).min(-1)[0].mean()
    # forward_k with a fixed subset
    q_sub = qs[:, [1, 3]].min(-1)[0]
out.update(state=state.cpu().numpy(), action=action.cpu().numpy(), target=target.cpu().numpy(),
           qs=qs.cpu().numpy(), mu=mu.cpu().numpy(), bc_action=bc_a.cpu().numpy(),
           critic_loss=closs.cpu().numpy(), actor_obj=aloss.cpu().numpy(), q_sub=q_sub.cpu().numpy())

# init statistics from fresh modules with other seeds (distribution check, not values)
stats = []
for seed in range(3):
    torch.manual_seed(100 + seed)
    c = MultiFcQ([S], A, MultiFcQConfig(num_q=5, layer_norm=1, hidden_dim=1024))
    a = FcActor([S], A, FcActorConfig(hidden_dim=1024, dropout=0.5))
    stats.append([c.net[0].weights.std().item(), c.net[3].weights.std().item(), c.net[9].weights.std().item(),
                  c.net[0].biases.abs().max().item(), a.net[0].weight.std().item(), a.net[0].bias.std().item(),
                  a.net[9].weight.std().item()])
out["init_stats"] = np.array(stats)
np.savez(sys.argv[1], **out)
print("dumped", len(out), "arrays")
