# vision simba
# Kim et al. - https://arxiv.org/abs/2608.07870
# Trumpp et al. - https://arxiv.org/abs/2503.05546
# Liu et al. - https://arxiv.org/abs/1807.03247

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn, cat, stack
from torch.nn import Conv2d, Identity, Linear, MaxPool2d, Module, ModuleList, Parameter, Sequential

from einops import rearrange, reduce, repeat
from torch_einops_utils import maybe, pack_with_inverse
from torch_einops_utils.shape import shape

from x_mlps_pytorch.norms import LayerNorm, RMSNorm

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def is_power_of_two(n):
    return n >= 1 and (n & (n - 1)) == 0

def logit(p):
    assert 0. < p < 1.
    return math.log(p / (1. - p))

def l2norm(t, dim = -1, eps = 1e-8):
    return F.normalize(t, p = 2, dim = dim, eps = eps)

def resize_spatial(x, spatial_shape):
    if x.shape[-3:-1] == spatial_shape:
        return x

    x, unpack = pack_with_inverse(x, '* h w c')
    x = rearrange(x, 'b h w c -> b c h w')
    x = F.adaptive_avg_pool2d(x, spatial_shape)
    return unpack(rearrange(x, 'b c h w -> b h w c'))

def infer_spatial_shape(image_size, layers):
    h, w = pair(image_size)

    for layer in layers:
        if isinstance(layer, Conv2d):
            (kh, kw), (sh, sw), (ph, pw) = layer.kernel_size, layer.stride, layer.padding
            h = (h + 2 * ph - kh) // sh + 1
            w = (w + 2 * pw - kw) // sw + 1

        elif isinstance(layer, MaxPool2d):
            h, w = h // layer.stride, w // layer.stride

    return (h, w)

# modules

class AppendCoords(Module):
    # CoordConv - concat normalized (x, y) grids in [-1, 1]

    def forward(self, x):
        b, h, w = shape(x, '[b] _ [h] [w]')
        kw = dict(device = x.device, dtype = x.dtype)

        xs = torch.linspace(-1., 1., w, **kw) if w > 1 else torch.zeros(1, **kw)
        ys = torch.linspace(-1., 1., h, **kw) if h > 1 else torch.zeros(1, **kw)

        coords = repeat(stack(torch.meshgrid(xs, ys, indexing = 'xy')), 'c h w -> b c h w', b = b)
        return cat((x, coords), dim = 1)

class NormedLinear(Module):
    # row-normalized linear so pooled and spatial branches share scale

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.weight = Parameter(l2norm(torch.randn(dim_out, dim_in)))

    def forward(self, x):
        return F.linear(x, l2norm(self.weight))

def SimbaBlock(dim, expansion_factor = 2., norm_fn = LayerNorm, activation = nn.SiLU(), bias = True):
    dim_hidden = int(dim * expansion_factor)

    return Sequential(
        norm_fn(dim),
        Linear(dim, dim_hidden, bias = bias),
        activation,
        Linear(dim_hidden, dim, bias = bias)
    )

class InterpolatedSpatialPool(Module):
    # generalizes Impoola GAP - interpolates per dim between unpooled spatial (0) and global avg pool (1)

    def __init__(
        self,
        dim,
        dim_out = None,
        spatial_shape: int | tuple[int, int] | None = None,
        *,
        pool_weight: float | None = None,
        init_pool_weight = 0.5,
        dynamic_gate = True,
        channels_last = True,
        bias = True,
        final_activation: Module | None = None
    ):
        super().__init__()
        assert not exists(pool_weight) or 0. <= pool_weight <= 1.

        dim_out = default(dim_out, dim)
        spatial_shape = maybe(pair)(spatial_shape)

        self.channels_last = channels_last
        self.spatial_shape = spatial_shape
        self.pool_weight = pool_weight

        # 1x1 grid has no spatial extent, collapse to pure GAP

        use_pool = (pool_weight != 0.) or (spatial_shape == (1, 1))
        use_spatial = (pool_weight != 1.) and (spatial_shape != (1, 1))

        self.to_pool = NormedLinear(dim, dim_out) if use_pool else None
        self.to_spatial = None

        if use_spatial:
            assert exists(spatial_shape), 'spatial_shape must be given unless pool_weight == 1.'
            h, w = spatial_shape
            self.to_spatial = NormedLinear(h * w * dim, dim_out)

        # gate in (0, 1): 0 = unpooled spatial, 1 = Impoola GAP

        self.to_gate = None
        self.pool_gate = None

        if use_pool and use_spatial and not exists(pool_weight):
            init_bias = logit(init_pool_weight)

            if dynamic_gate:
                proj = Linear(dim, dim_out)
                nn.init.zeros_(proj.weight)
                nn.init.constant_(proj.bias, init_bias)

                self.to_gate = Sequential(
                    RMSNorm(dim, elementwise_affine = False) if dim > 1 else Identity(),
                    proj,
                    nn.Sigmoid()
                )
            else:
                self.pool_gate = Parameter(torch.full((dim_out,), init_bias))

        # shared output affine after blending

        self.scale = Parameter(torch.ones(dim_out))
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None
        self.final_activation = default(final_activation, Identity())

    def forward(self, x, return_gate = False):
        if not self.channels_last:
            x = rearrange(x, '... c h w -> ... h w c')

        # pure Impoola GAP

        if not exists(self.to_spatial):
            out = self.to_pool(reduce(x, '... h w c -> ... c', 'mean'))
            gate = torch.ones_like(out) if return_gate else None

        # pure unpooled spatial

        elif not exists(self.to_pool):
            spatial = resize_spatial(x, self.spatial_shape)
            out = self.to_spatial(rearrange(spatial, '... h w c -> ... (h w c)'))
            gate = torch.zeros_like(out) if return_gate else None

        # orthogonal split: global mean (Impoola) vs zero-mean spatial contrast (unpooled)

        else:
            pooled = reduce(x, '... h w c -> ... c', 'mean')
            spatial = resize_spatial(x, self.spatial_shape)
            spatial = spatial - reduce(spatial, '... h w c -> ... 1 1 c', 'mean')

            pool_out = self.to_pool(pooled)
            spatial_out = self.to_spatial(rearrange(spatial, '... h w c -> ... (h w c)'))

            if exists(self.to_gate):
                gate = self.to_gate(pooled)
            elif exists(self.pool_gate):
                gate = self.pool_gate.sigmoid()
            else:
                gate = torch.full_like(pool_out, self.pool_weight) if return_gate else self.pool_weight

            out = spatial_out.lerp(pool_out, gate)

        out = out * self.scale

        if exists(self.bias):
            out = out + self.bias

        out = self.final_activation(out)
        return (out, gate) if return_gate else out

# main class

class VisionSimba(Module):
    # early spatial reduction stem + channels-last pre-norm pointwise residual blocks

    def __init__(
        self,
        dim = 32,
        *,
        channels = 3,
        dim_out = None,
        depth = 2,
        expansion_factor = 2.,
        dim_proj = None,
        image_size: int | tuple[int, int] | None = None,
        grid_size: int | tuple[int, int] | None = None,
        downsample_factor = 4,
        stem_kernel_size = 3,
        coord_conv = False,
        pool_weight: float | None = None,
        pool_kwargs: dict = dict(),
        activation = nn.SiLU(),
        use_rmsnorm = False,
        bias = True
    ):
        super().__init__()
        assert is_power_of_two(downsample_factor), 'downsample_factor must be a power of 2'

        norm_fn = RMSNorm if use_rmsnorm else LayerNorm
        dim_proj = default(dim_proj, max(2, dim // 2))
        assert dim > 1 and dim_proj > 1

        self.channels = channels

        # early spatial reduction stem

        in_channels = channels + (2 if coord_conv else 0)
        stride = 2 if downsample_factor >= 2 else 1
        padding = (stem_kernel_size - 1) // 2 if stride == 2 else stem_kernel_size // 2

        stem = [AppendCoords()] if coord_conv else []
        stem.extend([
            Conv2d(in_channels, dim, stem_kernel_size, stride = stride, padding = padding, bias = bias),
            activation
        ])

        remaining = downsample_factor // stride

        if remaining >= 2:
            stem.append(MaxPool2d(2, stride = 2))
            remaining //= 2

        while remaining >= 2:
            stem.extend([
                Conv2d(dim, dim, 3, stride = 2, padding = 1, bias = bias),
                activation
            ])
            remaining //= 2

        self.stem = Sequential(*stem)
        self.stem_norm = norm_fn(dim)

        # channels-last 1x1 pointwise residual blocks

        self.blocks = ModuleList([
            SimbaBlock(dim, expansion_factor = expansion_factor, norm_fn = norm_fn, activation = activation, bias = bias)
            for _ in range(depth)
        ])

        self.proj = Sequential(
            norm_fn(dim),
            Linear(dim, dim_proj, bias = bias),
            norm_fn(dim_proj),
            activation
        )

        # optional generalized Impoola readout

        self.pool = None

        if exists(dim_out):
            spatial_shape = default(
                maybe(pair)(grid_size),
                maybe(infer_spatial_shape)(image_size, stem)
            )

            assert not exists(spatial_shape) or min(spatial_shape) >= 1, 'image_size too small for downsample_factor'

            self.pool = InterpolatedSpatialPool(
                dim = dim_proj,
                dim_out = dim_out,
                spatial_shape = spatial_shape,
                pool_weight = pool_weight,
                channels_last = True,
                bias = bias,
                **pool_kwargs
            )

    def forward(self, images, return_gate = False):
        shape(images, '... c h w', c = self.channels)

        x, unpack = pack_with_inverse(images, '* c h w')

        x = self.stem(x)
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.stem_norm(x)

        for block in self.blocks:
            x = x + block(x)

        x = self.proj(x)

        if not exists(self.pool):
            assert not return_gate, 'return_gate requires dim_out to be set'
            return unpack(rearrange(x, 'b h w c -> b c h w'), '* c h w')

        if not return_gate:
            return unpack(self.pool(x), '* d')

        out, gate = self.pool(x, return_gate = True)
        out = unpack(out, '* d')
        gate = unpack(gate, '* d') if gate.ndim > 1 else gate

        return out, gate
