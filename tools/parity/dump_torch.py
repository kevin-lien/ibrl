"""[torch env] Build the authors' modules with the Square configs, run fixed inputs, dump
weights / inputs / outputs to an npz for tools/parity/check_jax.py.

usage: .venv/bin/python tools/parity/dump_torch.py OUT.npz
"""
import sys
import numpy as np
import torch

from networks.encoder import VitEncoder, VitEncoderConfig
from rl.actor import Actor, ActorConfig
from rl.critic import Critic, CriticConfig
from bc.bc_policy import BcPolicy, BcPolicyConfig
from common_utils.py.data_aug import RandomShiftsAug

torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
B, P = 8, 27
out = {}

vit_cfg = VitEncoderConfig(embed_style="embed2", depth=1)
enc = VitEncoder([3, 96, 96], vit_cfg).to(dev).eval()
actor = Actor(enc.repr_dim, enc.patch_repr_dim, P, 7, ActorConfig(dropout=0.5, hidden_dim=1024, feature_dim=128)).to(dev).eval()
critic = Critic(enc.repr_dim, enc.patch_repr_dim, P, 7, CriticConfig(spatial_emb=1024, hidden_dim=1024)).to(dev).eval()
bc_cfg = BcPolicyConfig(use_prop=1)
bc = BcPolicy([3, 96, 96], [P], 7, ["agentview"], bc_cfg).to(dev).eval()

img = torch.randint(0, 256, (B, 3, 96, 96), dtype=torch.uint8, device=dev)
prop = torch.randn(B, P, device=dev)
action = torch.rand(B, 7, device=dev) * 2 - 1
with torch.no_grad():
    feat = enc(img.float(), flatten=False)
    mu = actor({"feat": feat, "prop": prop}, 0.1).mean
    q1, q2 = critic(feat, prop, action)
    bc_a = bc({"agentview": img, "prop": prop})

for name, m in [("enc", enc), ("actor", actor), ("critic", critic), ("bc", bc)]:
    for k, v in m.state_dict().items():
        out[f"sd/{name}/{k}"] = v.detach().cpu().numpy()
out.update({"in/img_nhwc": img.permute(0, 2, 3, 1).cpu().numpy(), "in/prop": prop.cpu().numpy(),
            "in/action": action.cpu().numpy(), "out/feat": feat.cpu().numpy(), "out/mu": mu.cpu().numpy(),
            "out/q1": q1.cpu().numpy(), "out/q2": q2.cpu().numpy(), "out/bc": bc_a.cpu().numpy()})

# random-shift aug: dump inputs + the integer shift that the torch op applied (recovered by matching)
aug = RandomShiftsAug(pad=4)
x = torch.randint(0, 256, (4, 3, 96, 96), device=dev).float()
y = aug(x)
padded = torch.nn.functional.pad(x, (4, 4, 4, 4), "replicate")
best = []
for i in range(4):
    errs = [((padded[i, :, sy:sy + 96, sx:sx + 96] - y[i]).abs().max().item(), sx, sy) for sy in range(9) for sx in range(9)]
    best.append(min(errs))
out["aug/max_err_vs_integer_crop"] = np.array(max(e for e, _, _ in best))

# critic / actor loss values at fixed inputs (no dropout, std=0 -> deterministic)
with torch.no_grad():
    target = torch.randn(B, device=dev)
    loss = torch.nn.functional.mse_loss(q1, target) + torch.nn.functional.mse_loss(q2, target)
    a = torch.clamp(mu, -1 + 1e-6, 1 - 1e-6)
    aloss = -torch.min(*critic(feat, prop, a)).mean()
out.update({"in/target": target.cpu().numpy(), "out/critic_loss": loss.cpu().numpy(), "out/actor_loss": aloss.cpu().numpy()})
np.savez(sys.argv[1], **out)
print("dumped", len(out), "arrays; aug integer-crop max err:", float(out["aug/max_err_vs_integer_crop"]))
