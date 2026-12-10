# vision simba
# Kim et al. - https://arxiv.org/abs/2608.07870
# Trumpp et al. - https://arxiv.org/abs/2503.05546
# Liu et al. - https://arxiv.org/abs/1807.03247

from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import nn, cat, is_tensor, stack
from torch.nn import Conv2d, Identity, Linear, MaxPool2d, Module, ModuleList, Parameter, Sequential

import einx
from einops import einsum, rearrange, reduce, repeat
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

def all_equal(arr):
    return len(set(arr)) == 1

def is_power_of_two(n):
    return n >= 1 and (n & (n - 1)) == 0

def logit(p):
    assert 0. < p < 1.
    return math.log(p / (1. - p))

def l2norm(t, dim = -1, eps = 1e-8):
    return F.normalize(t, p = 2, dim = dim, eps = eps)

def apply_film(x, film):
    if not exists(film):
        return x

    gamma, beta = film.unbind(dim = -2)
    pattern = 'b v h w d, v d -> b v h w d' if film.ndim == 3 else 'b h w d, d -> b h w d'

    x = einx.multiply(pattern, x, gamma + 1.)
    return einx.add(pattern, x, beta)

def forward_normed_block(block, x, film = None):
    if not exists(film):
        return block(x)

    norm, *rest = block
    x = apply_film(norm(x), film)

    for fn in rest:
        x = fn(x)

    return x

def cast_view_sizes(size, num_views):
    is_single = not exists(size) or isinstance(size, int) or (
        isinstance(size, tuple) and len(size) == 2 and all(isinstance(s, int) for s in size)
    )
    if is_single:
        return (maybe(pair)(size),) * num_views

    assert len(size) == num_views, f'expected {num_views} sizes, got {len(size)}'
    return tuple(maybe(pair)(s) for s in size)

def resolve_pool_weight(pool_weight, is_multiview):
    if not exists(pool_weight):
        return 0. if is_multiview else None

    if pool_weight == 'learned':
        return None

    assert isinstance(pool_weight, (int, float)) and not isinstance(pool_weight, bool) and 0. <= pool_weight <= 1., \
        f"pool_weight must be None, 'learned', or a float in [0, 1], got {pool_weight!r}"

    return float(pool_weight)

def resolve_spatial_shape(image_sizes, grid_sizes, stem, pool_weight):
    if pool_weight == 1.:
        return None

    if all_equal(grid_sizes) and exists(grid_sizes[0]):
        return grid_sizes[0]

    assert all_equal(image_sizes) and all_equal(grid_sizes), \
        'shared parameters across views with different image sizes require a common grid_size or pool_weight = 1.'

    return default(grid_sizes[0], maybe(infer_spatial_shape)(image_sizes[0], stem))

def reduce_views(views, mode, is_feature_map = False, view_attn = None):
    view_dim = -4 if is_feature_map else -2

    if callable(mode):
        return mode(views.unbind(dim = view_dim) if is_tensor(views) else views)

    if not is_tensor(views):
        same_shape = all_equal(v.shape for v in views)

        if mode == 'stack' and not same_shape:
            return views

        assert same_shape, f"combine_views = '{mode}' requires matching output shapes across views"
        views = stack(views, dim = view_dim)

    if mode == 'stack':
        return views

    if mode == 'attn':
        return view_attn(views)

    suffix = 'c h w' if is_feature_map else 'd'

    if mode == 'concat':
        out_suffix = '(v c) h w' if is_feature_map else '(v d)'
        return rearrange(views, f'... v {suffix} -> ... {out_suffix}')

    return reduce(views, f'... v {suffix} -> ... {suffix}', mode)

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

class ViewAttentionPool(Module):
    # learned attention weights over views: (... v d) -> (... d), initialized to uniform mean

    def __init__(self, dim, num_views):
        super().__init__()
        self.norm = RMSNorm(dim, elementwise_affine = False) if dim > 1 else Identity()
        self.to_logits = Linear(dim, 1, bias = False)
        nn.init.zeros_(self.to_logits.weight)
        self.view_bias = Parameter(torch.zeros(num_views))

    def attn_weights(self, x):
        logits = rearrange(self.to_logits(self.norm(x)), '... v 1 -> ... v')
        logits = einx.add('... v, v -> ... v', logits, self.view_bias)
        return logits.softmax(dim = -1)

    def forward(self, x):
        return einsum(x, self.attn_weights(x), '... v d, ... v -> ... d')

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
    # optionally encodes multiple views via separate encoders or shared parameters + view embedding

    def __init__(
        self,
        dim = 32,
        *,
        channels: int | tuple[int, ...] | list[int] = 3,
        dim_out = None,
        depth = 2,
        expansion_factor = 2.,
        dim_proj = None,
        image_size: int | tuple[int, int] | list | tuple | None = None,
        grid_size: int | tuple[int, int] | list | tuple | None = None,
        downsample_factor = 4,
        stem_kernel_size = 3,
        coord_conv = False,
        pool_weight: float | Literal['learned'] | None = None,
        pool_kwargs: dict = dict(),
        activation = nn.SiLU(),
        use_rmsnorm = False,
        bias = True,
        num_views: int | None = None,
        share_params = False,
        view_embed_mode: Literal['add', 'film', 'none'] | None = 'add',
        view_embed_init_std = 1e-2,
        combine_views: Literal['mean', 'sum', 'concat', 'attn', 'stack'] | Callable | None = None
    ):
        super().__init__()

        # multi-view config

        num_views = default(num_views, 1 if isinstance(channels, int) else len(channels))
        view_channels = (channels,) * num_views if isinstance(channels, int) else tuple(channels)
        assert num_views >= 1 and len(view_channels) == num_views and all(isinstance(c, int) and c > 0 for c in view_channels)

        view_embed_mode = default(view_embed_mode, 'none')
        combine_views = default(combine_views, 'mean' if exists(dim_out) else 'stack')
        assert view_embed_mode in ('add', 'film', 'none')
        assert callable(combine_views) or combine_views in ('mean', 'sum', 'concat', 'attn', 'stack')
        assert not (combine_views == 'attn' and not exists(dim_out)), "combine_views = 'attn' requires dim_out"

        is_multiview = num_views > 1
        pool_weight = resolve_pool_weight(pool_weight, is_multiview)

        self.num_views = num_views
        self.view_channels = view_channels
        self.channels = view_channels[0] if all_equal(view_channels) else view_channels
        self.share_params = share_params if is_multiview else False
        self.combine_views = combine_views
        self.has_pool = exists(dim_out)
        self.pool_weight = pool_weight if self.has_pool else None
        self.dim_out = dim_out
        if is_multiview and combine_views == 'concat' and exists(dim_out):
            self.dim_out = dim_out * num_views
        elif is_multiview and callable(combine_views):
            self.dim_out = None
        self.view_attn = ViewAttentionPool(dim_out, num_views) if (is_multiview and combine_views == 'attn') else None

        view_image_sizes = cast_view_sizes(image_size, num_views)
        view_grid_sizes = cast_view_sizes(grid_size, num_views)

        # separate encoders per view

        if is_multiview and not share_params:
            shared = dict(
                dim = dim, dim_out = dim_out, depth = depth, expansion_factor = expansion_factor,
                dim_proj = dim_proj, downsample_factor = downsample_factor, stem_kernel_size = stem_kernel_size,
                coord_conv = coord_conv, pool_weight = pool_weight, use_rmsnorm = use_rmsnorm, bias = bias
            )
            self.encoders = ModuleList([
                VisionSimba(
                    channels = ch, image_size = img_sz, grid_size = grid_sz,
                    pool_kwargs = deepcopy(pool_kwargs), activation = deepcopy(activation), **shared
                )
                for ch, img_sz, grid_sz in zip(view_channels, view_image_sizes, view_grid_sizes)
            ])
            return

        self.encoders = None
        assert all_equal(view_channels), 'cannot share parameters across views with different channel counts'
        assert is_power_of_two(downsample_factor), 'downsample_factor must be a power of 2'

        norm_fn = RMSNorm if use_rmsnorm else LayerNorm
        dim_proj = default(dim_proj, max(2, dim // 2))
        assert dim > 1 and dim_proj > 1

        # early spatial reduction stem

        in_channels = self.channels + (2 if coord_conv else 0)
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

        # optional view conditioning when sharing parameters across views

        self.view_embed = None
        self.view_film = None

        if self.share_params:
            if view_embed_mode == 'add':
                self.view_embed = Parameter(torch.randn(num_views, dim) * view_embed_init_std)
            elif view_embed_mode == 'film':
                film = torch.zeros(depth + 2, num_views, 2, dim)
                film[..., 1, :].normal_(std = view_embed_init_std)
                self.view_film = Parameter(film)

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

        if not exists(dim_out):
            return

        spatial_shape = resolve_spatial_shape(view_image_sizes, view_grid_sizes, stem, pool_weight)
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

    def _parse_views(self, images):
        if is_tensor(images):
            assert all_equal(self.view_channels), 'views with different channel counts must be passed as a list or tuple'
            shape(images, '... v c h w', v = self.num_views, c = self.channels)
            return images

        assert isinstance(images, (list, tuple)) and len(images) == self.num_views, f'expected {self.num_views} views'
        batch_shape = images[0].shape[:-3]

        for img, c in zip(images, self.view_channels):
            shape(img, '... c h w', c = c)
            assert img.shape[:-3] == batch_shape, 'expected matching leading dims across views'

        return tuple(images)

    def _combine(self, views):
        return reduce_views(views, self.combine_views, is_feature_map = not self.has_pool, view_attn = self.view_attn)

    def _combine_per_view(self, encoded, return_gate):
        if not return_gate:
            return self._combine(encoded)

        outs, gates = zip(*encoded)
        return self._combine(outs), stack(gates, dim = -2)

    def _encode(self, images, view_idx: int | None = None, return_gate = False):
        batched_views = self.share_params and not exists(view_idx)

        x, unpack = pack_with_inverse(images, '* c h w')
        x = rearrange(self.stem(x), 'b c h w -> b h w c')

        if batched_views:
            x = rearrange(x, '(b v) h w c -> b v h w c', v = self.num_views)

        films = [None] * (len(self.blocks) + 2)

        if exists(self.view_film):
            films = self.view_film[:, view_idx] if exists(view_idx) else self.view_film

        stem_film, *block_films, proj_film = films
        x = apply_film(self.stem_norm(x), stem_film)

        if exists(self.view_embed):
            pattern = 'b h w d, d -> b h w d' if exists(view_idx) else 'b v h w d, v d -> b v h w d'
            emb = self.view_embed[view_idx] if exists(view_idx) else self.view_embed
            x = einx.add(pattern, x, emb)

        for block, film in zip(self.blocks, block_films):
            x = x + forward_normed_block(block, x, film)

        x = forward_normed_block(self.proj, x, proj_film)

        if batched_views:
            x = rearrange(x, 'b v h w c -> (b v) h w c')

        if not exists(self.pool):
            return unpack(rearrange(x, 'b h w c -> b c h w'), '* c h w')

        if not return_gate:
            return unpack(self.pool(x), '* d')

        out, gate = self.pool(x, return_gate = True)
        out = unpack(out, '* d')

        if gate.ndim > 1:
            return out, unpack(gate, '* d')

        if batched_views:
            return out, repeat(gate, 'd -> v d', v = self.num_views)

        return out, gate

    def forward(self, images, return_gate = False):
        assert self.has_pool or not return_gate, 'return_gate requires dim_out to be set'

        # single view

        if self.num_views == 1:
            if isinstance(images, (list, tuple)):
                assert len(images) == 1
                images = images[0]

            shape(images, '... c h w', c = self.channels)
            return self._encode(images, return_gate = return_gate)

        # multi-view

        views = self._parse_views(images)

        # separate encoders per view

        if exists(self.encoders):
            if is_tensor(views):
                views = views.unbind(dim = -4)

            encoded = tuple(enc(img, return_gate = return_gate) for enc, img in zip(self.encoders, views))
            return self._combine_per_view(encoded, return_gate)

        # shared parameters (batched when resolutions match)

        if not is_tensor(views) and all_equal(img.shape[-2:] for img in views):
            views = stack(views, dim = -4)

        if is_tensor(views):
            if not return_gate:
                return self._combine(self._encode(views))

            out, gate = self._encode(views, return_gate = True)
            return self._combine(out), gate

        encoded = tuple(self._encode(img, view_idx = i, return_gate = return_gate) for i, img in enumerate(views))
        return self._combine_per_view(encoded, return_gate)
