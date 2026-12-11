"""Convert torch state_dicts (as flat numpy dicts) into the flax param trees of jax_ibrl.nets.

No torch import: the torch side saves `{name: np.ndarray}` (tools/parity/dump_torch.py).
"""
import numpy as np


def _lin(sd, p):
    return {"kernel": sd[f"{p}.weight"].T, "bias": sd[f"{p}.bias"]}


def _ln(sd, p):
    return {"scale": sd[f"{p}.weight"], "bias": sd[f"{p}.bias"]}


def _conv(sd, p, bias=True):
    out = {"kernel": np.transpose(sd[f"{p}.weight"], (2, 3, 1, 0))}  # OIHW -> HWIO
    if bias:
        out["bias"] = sd[f"{p}.bias"]
    return out


def vit_encoder(sd, prefix="encoder.", depth=1):
    v = f"{prefix}vit."
    t = {
        "embed_conv0": _conv(sd, f"{v}patch_embed.embed.0"),
        "embed_conv1": _conv(sd, f"{v}patch_embed.embed.3"),
        "pos_embed": sd[f"{v}pos_embed"],
        "LayerNorm_0": _ln(sd, f"{v}norm"),
    }
    for i in range(depth):
        l = f"{v}net.{i}."
        t[f"layer{i}"] = {
            "LayerNorm_0": _ln(sd, f"{l}layer_norm1"),
            "mha": {"qkv_proj": _lin(sd, f"{l}mha.qkv_proj"), "out_proj": _lin(sd, f"{l}mha.out_proj")},
            "LayerNorm_1": _ln(sd, f"{l}layer_norm2"),
            "linear1": _lin(sd, f"{l}linear1"),
            "linear2": _lin(sd, f"{l}linear2"),
        }
    return {"vit": t}


def actor(sd, prefix="actor."):
    return {
        "compress": _lin(sd, f"{prefix}compress.0"),
        "LayerNorm_0": _ln(sd, f"{prefix}compress.1"),
        "policy0": _lin(sd, f"{prefix}policy.0"),
        "LayerNorm_1": _ln(sd, f"{prefix}policy.1"),
        "policy1": _lin(sd, f"{prefix}policy.4"),
        "LayerNorm_2": _ln(sd, f"{prefix}policy.5"),
        "policy_out": _lin(sd, f"{prefix}policy.8"),
    }


def _spatial_q(sd, p):
    return {
        "input_proj": _lin(sd, f"{p}input_proj.0"),
        "LayerNorm_0": _ln(sd, f"{p}input_proj.1"),
        "weight": sd[f"{p}weight"],
        "q0": _lin(sd, f"{p}q.0"),
        "LayerNorm_1": _ln(sd, f"{p}q.1"),
        "q1": _lin(sd, f"{p}q.3"),
        "LayerNorm_2": _ln(sd, f"{p}q.4"),
        "q_out": _lin(sd, f"{p}q.6"),
    }


def critic(sd, prefix="critic."):
    return {"q1": _spatial_q(sd, f"{prefix}q1."), "q2": _spatial_q(sd, f"{prefix}q2.")}


def _gn(sd, p):
    return {"GroupNorm_0": _ln(sd, p)}


def bc_policy(sd, layers=(2, 2, 2, 2)):
    n = "encoder.encoders.0.nets."
    res = {"stem_conv": _conv(sd, f"{n}init_downsample.0", bias=False),
           "stem_norm": _gn(sd, f"{n}init_downsample.1")}
    for li, nb in enumerate(layers):
        for b in range(nb):
            p = f"{n}layer{li + 1}.{b}."
            blk = {"conv1": _conv(sd, f"{p}conv1", False), "bn1": _gn(sd, f"{p}bn1"),
                   "conv2": _conv(sd, f"{p}conv2", False), "bn2": _gn(sd, f"{p}bn2")}
            if f"{p}downsample.0.weight" in sd:
                blk["ds_conv"] = _conv(sd, f"{p}downsample.0", False)
                blk["ds_norm"] = _gn(sd, f"{p}downsample.1")
            res[f"layer{li + 1}_{b}"] = blk
    return {
        "resnet": res,
        "compress": _lin(sd, "encoder.compress_streams.0.0"),
        "LayerNorm_0": _ln(sd, "encoder.compress_streams.0.1"),
        "policy0": _lin(sd, "policy.0"),
        "LayerNorm_1": _ln(sd, "policy.1"),
        "policy_out": _lin(sd, "policy.3"),
    }


# ---------------------------------------------------------------- state-based modules
def mlp_policy(sd, num_layer=3, layer_norm=0, prefix="net."):
    """rl/actor.FcActor / bc/bc_policy.StateBcPolicy (build_fc) -> nets.MLPPolicy.
    torch Sequential per layer: Linear, [LN], Dropout, ReLU; then Linear, Tanh."""
    t, idx = {}, 0
    for i in range(num_layer):
        t[f"fc{i}"] = _lin(sd, f"{prefix}{idx}")
        idx += 1
        if layer_norm == 1 or (layer_norm == 2 and i == num_layer - 1):
            t[f"ln{i}"] = _ln(sd, f"{prefix}{idx}")
            idx += 1
        idx += 2  # Dropout, ReLU
    t["out"] = _lin(sd, f"{prefix}{idx}")
    return t


def multi_fc_q(sd, num_layer=3, layer_norm=1, dropout=0.0, prefix="net."):
    """rl/critic.MultiFcQ -> nets.MultiFcQ. Sequential per layer: _MultiLinear, [LN], [Dropout], ReLU."""
    t, idx = {}, 0
    for i in range(num_layer):
        t[f"fc{i}"] = {"weights": sd[f"{prefix}{idx}.weights"], "biases": sd[f"{prefix}{idx}.biases"]}
        idx += 1
        if layer_norm == 1:
            t[f"ln{i}"] = _ln(sd, f"{prefix}{idx}")
            idx += 1
        if dropout > 0:
            idx += 1
        idx += 1  # ReLU
    t["out"] = {"weights": sd[f"{prefix}{idx}.weights"], "biases": sd[f"{prefix}{idx}.biases"]}
    return t
