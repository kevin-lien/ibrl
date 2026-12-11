"""Flax ports of the torch networks used for Robomimic pixel tasks.

Each module mirrors one torch module (layer order, init distribution, LayerNorm eps, exact GELU)
so that converted torch weights give the same outputs (see tools/parity/).

torch module                          -> flax module here
networks/min_vit.MinVit(embed2)       -> MinVit
networks/encoder.VitEncoder           -> VitEncoder
rl/actor.Actor (spatial_emb=0)        -> Actor
rl/critic.SpatialEmbQNet / Critic     -> SpatialEmbQNet / Critic (q1, q2)
networks/resnet.ResNet (gnn, default) -> ResNet
bc/bc_policy.BcPolicy (1 camera)      -> BcPolicy

Images are NHWC here (torch: NCHW). Where torch flattens NCHW features we transpose back to NCHW
before flattening, so Linear weights convert 1:1.
"""
from typing import Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np

LN_EPS = 1e-5  # torch default (flax default is 1e-6)


# ---------------------------------------------------------------- initializers matching torch
def torch_default_kernel(key, shape, dtype=jnp.float32):
    """nn.Linear / nn.Conv2d default: kaiming_uniform(a=sqrt(5)) == U(-1/sqrt(fan_in), +)."""
    fan_in = int(np.prod(shape[:-1]))
    bound = 1.0 / np.sqrt(fan_in)
    return jax.random.uniform(key, shape, dtype, -bound, bound)


def torch_default_bias(fan_in):
    bound = 1.0 / np.sqrt(fan_in)

    def init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, -bound, bound)

    return init


def trunc_normal_02(key, shape, dtype=jnp.float32):
    # torch trunc_normal_(std=0.02, a=-2, b=2): bounds are absolute (=100 std) -> plain normal
    return 0.02 * jax.random.normal(key, shape, dtype)


orthogonal = nn.initializers.orthogonal(scale=1.0)
zeros = nn.initializers.zeros


class Linear(nn.Module):
    features: int
    init: str = "torch"  # torch | orth | trunc02

    @nn.compact
    def __call__(self, x):
        fan_in = x.shape[-1]
        if self.init == "torch":
            k_init, b_init = torch_default_kernel, torch_default_bias(fan_in)
        elif self.init == "orth":
            k_init, b_init = orthogonal, zeros
        elif self.init == "trunc02":
            k_init, b_init = trunc_normal_02, zeros
        else:
            raise ValueError(self.init)
        kernel = self.param("kernel", k_init, (fan_in, self.features))
        bias = self.param("bias", b_init, (self.features,))
        return x @ kernel + bias


def layer_norm():
    return nn.LayerNorm(epsilon=LN_EPS)


class Conv(nn.Module):
    """torch-style Conv2d on NHWC input (VALID or symmetric integer padding)."""

    features: int
    kernel: int
    stride: int
    padding: int = 0
    use_bias: bool = True
    init: str = "torch"  # torch | kaiming_fan_out

    @nn.compact
    def __call__(self, x):
        in_ch = x.shape[-1]
        shape = (self.kernel, self.kernel, in_ch, self.features)
        if self.init == "torch":
            k_init = torch_default_kernel
        elif self.init == "kaiming_fan_out":
            # torch kaiming_normal_(fan_out, relu); jax "normal" is untruncated (truncated is "truncated_normal")
            k_init = nn.initializers.variance_scaling(2.0, "fan_out", "normal")
        else:
            raise ValueError(self.init)
        kernel = self.param("kernel", k_init, shape)
        pad = [(self.padding, self.padding)] * 2
        y = jax.lax.conv_general_dilated(
            x, kernel, (self.stride, self.stride), pad, dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        if self.use_bias:
            fan_in = in_ch * self.kernel * self.kernel
            bias = self.param("bias", torch_default_bias(fan_in), (self.features,))
            y = y + bias
        return y


# ---------------------------------------------------------------- ViT encoder (RL)
class MultiHeadAttention(nn.Module):
    embed_dim: int
    num_head: int

    @nn.compact
    def __call__(self, x):
        b, t, _ = x.shape
        h, d = self.num_head, self.embed_dim // self.num_head
        qkv = Linear(3 * self.embed_dim, init="trunc02", name="qkv_proj")(x)
        # torch: "b t (k h d) -> b k h t d"
        qkv = qkv.reshape(b, t, 3, h, d).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = jnp.einsum("bhtd,bhsd->bhts", q, k) / np.sqrt(d)
        attn = jax.nn.softmax(attn, axis=-1)
        out = jnp.einsum("bhts,bhsd->bhtd", attn, v)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, h * d)
        return Linear(self.embed_dim, init="trunc02", name="out_proj")(out)


class TransformerLayer(nn.Module):
    embed_dim: int
    num_head: int

    @nn.compact
    def __call__(self, x):
        x = x + MultiHeadAttention(self.embed_dim, self.num_head, name="mha")(
            layer_norm()(x)  # layer_norm1
        )
        y = layer_norm()(x)  # layer_norm2
        y = Linear(4 * self.embed_dim, init="trunc02", name="linear1")(y)
        y = nn.gelu(y, approximate=False)
        y = Linear(self.embed_dim, init="trunc02", name="linear2")(y)
        return x + y


class MinVit(nn.Module):
    embed_dim: int = 128
    num_head: int = 4
    depth: int = 1
    embed_style: str = "embed2"

    @nn.compact
    def __call__(self, x):
        # x: [B, H, W, 3] float
        if self.embed_style == "embed2":
            y = Conv(self.embed_dim, 8, 4, name="embed_conv0")(x)
            y = nn.relu(y)
            y = Conv(self.embed_dim, 3, 2, name="embed_conv1")(y)
        elif self.embed_style == "embed1":
            y = Conv(self.embed_dim, 8, 8, name="embed_conv0")(x)
        else:
            raise ValueError(self.embed_style)
        b, hh, ww, c = y.shape
        y = y.reshape(b, hh * ww, c)  # == "b c h w -> b (h w) c"
        pos = self.param("pos_embed", trunc_normal_02, (1, hh * ww, c))
        y = y + pos
        for i in range(self.depth):
            y = TransformerLayer(self.embed_dim, self.num_head, name=f"layer{i}")(y)
        return layer_norm()(y)  # final norm


class VitEncoder(nn.Module):
    embed_dim: int = 128
    num_head: int = 4
    depth: int = 1
    embed_style: str = "embed2"

    @nn.compact
    def __call__(self, obs_uint8_or_float):
        x = obs_uint8_or_float.astype(jnp.float32) / 255.0 - 0.5
        return MinVit(self.embed_dim, self.num_head, self.depth, self.embed_style, name="vit")(x)


# ---------------------------------------------------------------- RL actor / critic
class Actor(nn.Module):
    """rl/actor.Actor with spatial_emb=0 (the config used for Robomimic pixel)."""

    action_dim: int
    feature_dim: int = 128
    hidden_dim: int = 1024
    dropout: float = 0.0
    use_prop: bool = True

    @nn.compact
    def __call__(self, feat, prop, train: bool):
        # feat: [B, num_patch, patch_dim] -> flatten
        x = feat.reshape(feat.shape[0], -1)
        x = Linear(self.feature_dim, init="orth", name="compress")(x)
        x = layer_norm()(x)
        x = nn.Dropout(self.dropout, deterministic=not train)(x)
        x = nn.relu(x)
        if self.use_prop:
            x = jnp.concatenate([x, prop], axis=-1)
        for i in range(2):
            x = Linear(self.hidden_dim, init="orth", name=f"policy{i}")(x)
            x = layer_norm()(x)
            x = nn.Dropout(self.dropout, deterministic=not train)(x)
            x = nn.relu(x)
        x = Linear(self.action_dim, init="orth", name="policy_out")(x)
        return jnp.tanh(x)  # mu


class SpatialEmbQNet(nn.Module):
    emb_dim: int = 1024
    hidden_dim: int = 1024
    use_prop: bool = True

    @nn.compact
    def __call__(self, feat, prop, action):
        # fuse_patch=1: [B, P, D] -> [B, D, P]
        x = jnp.swapaxes(feat, 1, 2)
        n = x.shape[1]
        parts = [x, jnp.broadcast_to(action[:, None, :], (x.shape[0], n, action.shape[-1]))]
        if self.use_prop:
            parts.append(jnp.broadcast_to(prop[:, None, :], (x.shape[0], n, prop.shape[-1])))
        x = jnp.concatenate(parts, axis=-1)
        y = Linear(self.emb_dim, init="torch", name="input_proj")(x)
        y = nn.relu(layer_norm()(y))
        weight = self.param("weight", nn.initializers.normal(1.0), (1, n, self.emb_dim))
        z = (weight * y).sum(1)
        z = jnp.concatenate([z, prop, action] if self.use_prop else [z, action], axis=-1)
        z = nn.relu(layer_norm()(Linear(self.hidden_dim, init="orth", name="q0")(z)))
        z = nn.relu(layer_norm()(Linear(self.hidden_dim, init="orth", name="q1")(z)))
        return Linear(1, init="orth", name="q_out")(z)[..., 0]


class Critic(nn.Module):
    emb_dim: int = 1024
    hidden_dim: int = 1024
    use_prop: bool = True

    @nn.compact
    def __call__(self, feat, prop, action):
        q1 = SpatialEmbQNet(self.emb_dim, self.hidden_dim, self.use_prop, name="q1")(feat, prop, action)
        q2 = SpatialEmbQNet(self.emb_dim, self.hidden_dim, self.use_prop, name="q2")(feat, prop, action)
        return q1, q2


# ---------------------------------------------------------------- BC policy (ResNet18, GroupNorm)
class GroupNormPerChannel(nn.Module):
    """torch nn.GroupNorm(num_groups=C, num_channels=C), eps 1e-5."""

    @nn.compact
    def __call__(self, x):
        c = x.shape[-1]
        return nn.GroupNorm(num_groups=c, epsilon=LN_EPS)(x)


def max_pool_torch(x, k=3, s=2, p=1):
    return nn.max_pool(x, (k, k), strides=(s, s), padding=((p, p), (p, p)))


class BasicBlock(nn.Module):
    planes: int
    stride: int = 1
    downsample: bool = False

    @nn.compact
    def __call__(self, x):
        identity = x
        out = Conv(self.planes, 3, self.stride, 1, use_bias=False, init="kaiming_fan_out", name="conv1")(x)
        out = nn.relu(GroupNormPerChannel(name="bn1")(out))
        out = Conv(self.planes, 3, 1, 1, use_bias=False, init="kaiming_fan_out", name="conv2")(out)
        out = GroupNormPerChannel(name="bn2")(out)
        if self.downsample:
            identity = Conv(self.planes, 1, self.stride, 0, use_bias=False, init="kaiming_fan_out", name="ds_conv")(x)
            identity = GroupNormPerChannel(name="ds_norm")(identity)
        return nn.relu(out + identity)


class ResNet(nn.Module):
    layers: Sequence[int] = (2, 2, 2, 2)

    @nn.compact
    def __call__(self, x):
        x = Conv(64, 4, 2, 0, use_bias=False, init="kaiming_fan_out", name="stem_conv")(x)
        x = nn.relu(GroupNormPerChannel(name="stem_norm")(x))
        x = max_pool_torch(x)
        inplanes = 64
        for li, (planes, n) in enumerate(zip((64, 128, 256, 512), self.layers)):
            stride = 1 if li == 0 else 2
            for bi in range(n):
                s = stride if bi == 0 else 1
                ds = bi == 0 and (s != 1 or inplanes != planes)
                x = BasicBlock(planes, s, ds, name=f"layer{li + 1}_{bi}")(x)
                inplanes = planes
        return x


class BcPolicy(nn.Module):
    """bc/bc_policy.BcPolicy for one camera, use_prop, fuse=cat, num_layer=1, dropout 0."""

    action_dim: int
    feat_dim: int = 512
    hidden_dim: int = 1024
    use_prop: bool = True

    @nn.compact
    def __call__(self, image, prop):
        x = image.astype(jnp.float32) / 255.0 - 0.5
        h = ResNet(name="resnet")(x)
        h = jnp.transpose(h, (0, 3, 1, 2)).reshape(h.shape[0], -1)  # torch NCHW flatten order
        h = Linear(self.feat_dim, init="torch", name="compress")(h)
        h = nn.relu(layer_norm()(h))
        if self.use_prop:
            h = jnp.concatenate([h, prop], axis=-1)
        h = Linear(self.hidden_dim, init="torch", name="policy0")(h)
        h = nn.relu(layer_norm()(h))
        return jnp.tanh(Linear(self.action_dim, init="torch", name="policy_out")(h))


# ================================================================ state-based (Robomimic state)
class MLPPolicy(nn.Module):
    """rl/actor.build_fc / bc/bc_policy.StateBcPolicy:
    [Linear -> (LN) -> Dropout -> ReLU] x num_layer -> Linear -> tanh. torch default init.
    Used for rl/actor.FcActor (orth=0) and the state BC policy (same layer stack)."""

    action_dim: int
    hidden_dim: int = 512
    num_layer: int = 3
    dropout: float = 0.5
    layer_norm: int = 0

    @nn.compact
    def __call__(self, state, train: bool = False):
        x = state
        for i in range(self.num_layer):
            x = Linear(self.hidden_dim, init="torch", name=f"fc{i}")(x)
            if self.layer_norm == 1 or (self.layer_norm == 2 and i == self.num_layer - 1):
                x = nn.LayerNorm(epsilon=LN_EPS, name=f"ln{i}")(x)
            x = nn.Dropout(self.dropout, deterministic=not train)(x)
            x = nn.relu(x)
        x = Linear(self.action_dim, init="torch", name="out")(x)
        return jnp.tanh(x)


class MultiLinear(nn.Module):
    """rl/critic._MultiLinear: weights [num_net, in, out] (kaiming_uniform a=sqrt(5) per net ->
    U(-1/sqrt(in), 1/sqrt(in))), bias of shape [1, num_net, 1] (one scalar per net!), zeros."""

    features: int
    num_net: int

    @nn.compact
    def __call__(self, x):
        if x.ndim == 2:
            x = jnp.broadcast_to(x[:, None, :], (x.shape[0], self.num_net, x.shape[-1]))
        in_dim = x.shape[-1]
        bound = 1.0 / np.sqrt(in_dim)
        w = self.param("weights", lambda k, s: jax.random.uniform(k, s, jnp.float32, -bound, bound),
                       (self.num_net, in_dim, self.features))
        b = self.param("biases", zeros, (1, self.num_net, 1))
        return jnp.einsum("bni,nio->bno", x, w) + b


class MultiFcQ(nn.Module):
    """rl/critic.MultiFcQ (append_action=0, orth=0): RED-Q ensemble, returns [batch, num_q].
    The LayerNorm after each MultiLinear is ONE LayerNorm shared by all ensemble members
    (torch applies nn.LayerNorm(hidden) to a [b, num_q, hidden] tensor)."""

    num_q: int = 10
    num_layer: int = 3
    hidden_dim: int = 512
    dropout: float = 0.0
    layer_norm: int = 0

    @nn.compact
    def __call__(self, state, action, train: bool = False):
        x = jnp.concatenate([state, action], axis=-1)
        for i in range(self.num_layer):
            x = MultiLinear(self.hidden_dim, self.num_q, name=f"fc{i}")(x)
            if self.layer_norm == 1:
                x = nn.LayerNorm(epsilon=LN_EPS, name=f"ln{i}")(x)
            if self.dropout > 0:
                x = nn.Dropout(self.dropout, deterministic=not train)(x)
            x = nn.relu(x)
        x = MultiLinear(1, self.num_q, name="out")(x)
        return x[..., 0]
