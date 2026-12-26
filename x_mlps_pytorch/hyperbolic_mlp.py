# hyperbolic mlp
# Klein et al. - https://arxiv.org/abs/2512.14202

from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import nn, cat, is_tensor, Tensor
from torch.nn import Identity, Linear, Module, ModuleList, Parameter

from einops import einsum, rearrange, reduce
from torch_einops_utils import cast_tensor, trainable_parameters

from x_mlps_pytorch.norms import RMSNorm
from x_mlps_pytorch import mps_hyperbolic as mps_kernels
from x_mlps_pytorch import triton_hyperbolic as triton_kernels
from x_mlps_pytorch.mps_hyperbolic import is_mps_hyperbolic_available
from x_mlps_pytorch.triton_hyperbolic import is_triton_hyperbolic_available

__all__ = (
    'is_mps_hyperbolic_available',
    'is_triton_hyperbolic_available',
    'clip_space_norm',
    'expmap0',
    'logmap0',
    'lorentz_to_poincare',
    'poincare_to_lorentz',
    'lorentz_distance',
    'lorentz_lerp',
    'lorentz_hyperplane_inner',
    'antipodal_minkowski_sim',
    'hyperbolic_feature_scaling',
    'lorentz_linear',
    'antipodal_linear',
    'Curvature',
    'HyperbolicFeatureScaling',
    'LorentzLinear',
    'LorentzMLR',
    'GeodesicAntipodalLinear',
    'Residual',
    'HyperbolicResidual',
    'HyperbolicMLP',
    'create_hyperbolic_mlp'
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def is_scalar(v: float | Tensor | None) -> bool:
    return not is_tensor(v) or v.numel() == 1

def same_dtype(*tensors: Tensor | None) -> bool:
    dtypes = {t.dtype for t in tensors if exists(t)}
    return len(dtypes) == 1

def resolve_kernels(
    use_fused_kernel: bool,
    primary: tuple[Tensor | None, ...],
    *,
    scalars: tuple[float | Tensor | None, ...] = (),
    extra: tuple[float | Tensor | None, ...] = ()
):
    if not use_fused_kernel or not same_dtype(*primary):
        return None

    if not all(is_scalar(v) for v in scalars):
        return None

    ref = next((t for t in primary if exists(t)), None)

    if not exists(ref):
        return None

    all_args = (*primary, *scalars, *extra)

    if ref.is_cuda and triton_kernels.can_use(*all_args):
        return triton_kernels

    if ref.device.type == 'mps' and mps_kernels.can_use(*all_args):
        return mps_kernels

    return None

def logit(prob: float) -> float:
    assert 0. < prob < 1., 'probability must be in (0, 1)'
    return math.log(prob / (1. - prob))

def inv_softplus(value: float, threshold: float = 20.) -> float:
    return value if value > threshold else (value + math.log(-math.expm1(-value)))

def cast_like(value: float | Tensor, ref: Tensor) -> Tensor:
    return cast_tensor(value, device = ref.device, dtype = ref.dtype)

def promote_fp32(*tensors: Tensor) -> tuple[torch.dtype, tuple[Tensor, ...]]:
    orig_dtype = tensors[0].dtype

    if orig_dtype not in (torch.float16, torch.bfloat16):
        return orig_dtype, tensors

    return orig_dtype, tuple(tensor.float() for tensor in tensors)

def sum_sq(tensor: Tensor) -> Tensor:
    return reduce(tensor.square(), '... dim -> ... 1', 'sum')

def clamp_scaled_sq(scaled_sq: Tensor, max_val: float) -> tuple[Tensor, Tensor]:
    max_sq = max_val * max_val
    is_clamped = scaled_sq > max_sq
    safe_sq = torch.where(is_clamped, scaled_sq, torch.ones_like(scaled_sq))
    scale = torch.where(is_clamped, max_val / safe_sq.sqrt(), torch.ones_like(scaled_sq))
    return scaled_sq.clamp(max = max_sq), scale

def orthogonal_linear(
    dim_in: int,
    dim_out: int,
    bias: bool = True,
    gain: float = math.sqrt(2.)
) -> Linear:
    layer = Linear(dim_in, dim_out, bias = bias)
    nn.init.orthogonal_(layer.weight, gain = gain)

    if exists(layer.bias):
        nn.init.zeros_(layer.bias)

    return layer

# analytic trig (smooth at zero)

def eval_near_zero(
    squared: Tensor,
    coeffs: tuple[float, ...],
    exact_fn: Callable[[Tensor], Tensor],
    threshold: float = 1e-4
) -> Tensor:
    near_zero = squared < threshold
    safe_root = torch.where(near_zero, torch.ones_like(squared), squared).sqrt()

    taylor = coeffs[-1]
    for coeff in reversed(coeffs[:-1]):
        taylor = taylor * squared + coeff

    return torch.where(near_zero, taylor, exact_fn(safe_root))

def cosh_sqrt(squared: Tensor, threshold: float = 1e-4) -> Tensor:
    return eval_near_zero(
        squared,
        (1., 1. / 2., 1. / 24., 1. / 720.),
        torch.cosh,
        threshold = threshold
    )

def sinh_over_sqrt(squared: Tensor, threshold: float = 1e-4) -> Tensor:
    return eval_near_zero(
        squared,
        (1., 1. / 6., 1. / 120., 1. / 5040.),
        lambda root: root.sinh() / root,
        threshold = threshold
    )

def asinh_over_sqrt(squared: Tensor, threshold: float = 1e-4) -> Tensor:
    return eval_near_zero(
        squared,
        (1., -1. / 6., 3. / 40., -5. / 112.),
        lambda root: root.asinh() / root,
        threshold = threshold
    )

# lorentz primitives (spatial coords, smooth down to zero curvature)

def clip_space_norm(
    spatial: Tensor,
    max_norm: float | None,
    eps: float = 1e-8,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    if not exists(max_norm):
        return spatial

    kernels = resolve_kernels(use_fused_kernel, (spatial,))

    if exists(kernels):
        return kernels.clip_space_norm(spatial, max_norm, eps = eps)

    orig_dtype, (spatial,) = promote_fp32(spatial)
    norm = sum_sq(spatial).add(eps * eps).sqrt()
    out = spatial * (max_norm / norm).clamp(max = 1.)
    return out.to(orig_dtype)

def expmap0(
    tangent: Tensor,
    curvature: float | Tensor = 1.,
    max_norm: float | None = 15.,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (tangent,), scalars = (curvature,))

    if exists(kernels):
        return kernels.expmap0(tangent, curvature = curvature, max_norm = max_norm)

    orig_dtype, (tangent,) = promote_fp32(tangent)
    curvature = cast_like(curvature, tangent)
    scaled_sq = curvature * sum_sq(tangent)

    if exists(max_norm):
        scaled_sq, scale = clamp_scaled_sq(scaled_sq, max_norm)
        tangent = tangent * scale

    return (sinh_over_sqrt(scaled_sq) * tangent).to(orig_dtype)

def logmap0(
    point: Tensor,
    curvature: float | Tensor = 1.,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (point,), scalars = (curvature,))

    if exists(kernels):
        return kernels.logmap0(point, curvature = curvature)

    orig_dtype, (point,) = promote_fp32(point)
    curvature = cast_like(curvature, point)
    return (asinh_over_sqrt(curvature * sum_sq(point)) * point).to(orig_dtype)

def lorentz_to_poincare(
    point: Tensor,
    curvature: float | Tensor = 1.,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (point,), scalars = (curvature,))

    if exists(kernels):
        return kernels.lorentz_to_poincare(point, curvature = curvature)

    orig_dtype, (point,) = promote_fp32(point)
    curvature = cast_like(curvature, point)
    point_time = (1. + curvature * sum_sq(point)).sqrt()
    return (point / (1. + point_time)).to(orig_dtype)

def poincare_to_lorentz(
    poincare: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (poincare,), scalars = (curvature,))

    if exists(kernels):
        return kernels.poincare_to_lorentz(poincare, curvature = curvature, eps = eps)

    orig_dtype, (poincare,) = promote_fp32(poincare)
    curvature = cast_like(curvature, poincare)
    scaled_sq = (curvature * sum_sq(poincare)).clamp(max = 1. - eps)
    return ((2. * poincare) / (1. - scaled_sq)).to(orig_dtype)

def minkowski_hyp_term(
    first_sq: Tensor,
    second_sq: Tensor,
    curvature: float | Tensor
) -> Tensor:
    first_time = (1. + curvature * first_sq).sqrt()
    second_time = (1. + curvature * second_sq).sqrt()
    return (first_sq + second_sq + curvature * first_sq * second_sq) / (1. + first_time * second_time)

def lorentz_sq_to_geodesic(
    chord_sq: Tensor,
    curvature: float | Tensor,
    eps: float = 1e-6
) -> Tensor:
    safe_sq = chord_sq.clamp(min = 0.) + eps
    return safe_sq.sqrt() * asinh_over_sqrt(0.25 * curvature * safe_sq)

def lorentz_chord_sq(
    first: Tensor,
    second: Tensor,
    curvature: float | Tensor
) -> Tensor:
    inner = reduce(first * second, '... dim -> ... 1', 'sum')
    hyp = minkowski_hyp_term(sum_sq(first), sum_sq(second), curvature)
    return (2. * (hyp - inner)).clamp(min = 0.)

def lorentz_distance(
    first: Tensor,
    second: Tensor,
    curvature: float | Tensor = 1.,
    keepdim: bool = False,
    eps: float = 1e-6,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (first, second), scalars = (curvature,))

    if exists(kernels):
        return kernels.lorentz_distance(
            first,
            second,
            curvature = curvature,
            keepdim = keepdim,
            eps = eps
        )

    orig_dtype, (first, second) = promote_fp32(first, second)
    curvature = cast_like(curvature, first)
    chord_sq = lorentz_chord_sq(first, second, curvature)
    dist = lorentz_sq_to_geodesic(chord_sq, curvature, eps).to(orig_dtype)

    if keepdim:
        return dist

    return rearrange(dist, '... 1 -> ...')

def lorentz_hyperplane_inner(
    point: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    curvature: Tensor,
    max_angle: float = 10.,
    eps: float = 1e-8
) -> tuple[Tensor, Tensor]:
    weight_norm = reduce(weight.square(), 'out dim -> out', 'sum').add(eps * eps).sqrt()

    if not exists(bias):
        return F.linear(point, weight), weight_norm

    angle_sq, bias_scale = clamp_scaled_sq(curvature * bias.square(), max_angle)
    effective_bias = bias * bias_scale

    hyperplane_space = weight * rearrange(cosh_sqrt(angle_sq), 'out -> out 1')
    hyperplane_time = weight_norm * effective_bias * sinh_over_sqrt(angle_sq)
    point_time = (1. + curvature * sum_sq(point)).sqrt()

    return F.linear(point, hyperplane_space) + point_time * hyperplane_time, weight_norm

# geodesic antipodal (nGPT-pytorch / hGPT)

def can_broadcast_pairwise_curvature(
    queries: Tensor,
    keys: Tensor,
    curvature: float | Tensor
) -> bool:
    if is_scalar(curvature):
        return True

    if keys.ndim < 3:
        return False

    prefix = queries.shape[:-2]
    curv_shape = curvature.shape

    if curvature.ndim == len(prefix) + 2 and curv_shape[-2:] == (1, 1):
        curv_shape = curv_shape[:-2]

    if len(curv_shape) > len(prefix):
        return False

    padded = (1,) * (len(prefix) - len(curv_shape)) + curv_shape
    return all(a in (1, b) for a, b in zip(padded, prefix))

def antipodal_minkowski_sim(
    queries: Tensor,
    keys: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    if can_broadcast_pairwise_curvature(queries, keys, curvature):
        kernels = resolve_kernels(use_fused_kernel, (queries, keys), extra = (curvature,))

        if exists(kernels):
            return kernels.antipodal_minkowski_sim(
                queries,
                keys,
                curvature = curvature,
                eps = eps
            )

    orig_dtype, (queries, keys) = promote_fp32(queries, keys)
    curvature = cast_like(curvature, queries)

    queries_sq = sum_sq(queries)

    if keys.ndim == 2:
        keys_sq = reduce(keys.square(), 'out dim -> out', 'sum')
        inner = F.linear(queries, keys)
    else:
        keys_sq = rearrange(sum_sq(keys), '... j 1 -> ... 1 j')
        inner = einsum(queries, keys, '... i dim, ... j dim -> ... i j')

    two_hyp = 2. * minkowski_hyp_term(queries_sq, keys_sq, curvature)
    two_inner = 2. * inner

    dist_antipodal = lorentz_sq_to_geodesic(two_hyp + two_inner, curvature, eps)
    dist_direct = lorentz_sq_to_geodesic(two_hyp - two_inner, curvature, eps)
    return (dist_antipodal - dist_direct).to(orig_dtype)

def lorentz_lerp(
    start: Tensor,
    end: Tensor,
    weight: float | Tensor,
    curvature: float | Tensor = 1.,
    *,
    use_fused_kernel: bool = True
) -> Tensor:
    kernels = resolve_kernels(use_fused_kernel, (start, end), scalars = (weight, curvature))

    if exists(kernels):
        return kernels.lorentz_lerp(start, end, weight, curvature = curvature)

    orig_dtype, (start, end) = promote_fp32(start, end)
    weight = cast_like(weight, start)
    curvature = cast_like(curvature, start)

    interpolated = start.lerp(end, weight)
    chord_sq = lorentz_chord_sq(start, end, curvature)
    weight_prod = (weight * (1. - weight)).clamp(min = 0.)
    denom = (1. + curvature * weight_prod * chord_sq).sqrt()

    return (interpolated / denom).to(orig_dtype)

# composite functional ops (shared by modules and kernel double-backward)

def hyperbolic_feature_scaling(
    features: Tensor,
    scale_logit: Tensor,
    curvature: float | Tensor = 1.,
    *,
    atanh_alpha: float,
    eps: float = 1e-5,
    min_curvature: float = 1e-4,
    apply_expmap: bool = False,
    max_norm: float | None = 15.,
    use_fused_kernel: bool = True
) -> Tensor:
    assert min_curvature > 0., 'min_curvature must be positive'

    kernels = resolve_kernels(
        use_fused_kernel,
        (features,),
        scalars = (scale_logit, curvature)
    )

    if exists(kernels):
        return kernels.feature_scaling(
            features,
            scale_logit,
            curvature,
            atanh_alpha = atanh_alpha,
            eps = eps,
            min_curvature = min_curvature,
            apply_expmap = apply_expmap,
            max_norm = max_norm
        )

    orig_dtype, (features,) = promote_fp32(features)
    curvature = cast_like(curvature, features)

    normed = F.rms_norm(features, features.shape[-1:], eps = eps)
    bounded = normed.tanh() * (features.shape[-1] ** -0.5)

    max_radius = atanh_alpha / curvature.clamp(min = min_curvature).sqrt()
    scaled = max_radius * scale_logit.to(features.dtype).sigmoid() * bounded

    if apply_expmap:
        out = expmap0(scaled, curvature, max_norm = max_norm, use_fused_kernel = use_fused_kernel)
    else:
        out = scaled

    return out.to(orig_dtype)

def lorentz_linear(
    point: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    curvature: float | Tensor = 1.,
    *,
    is_mlr: bool = False,
    rescale_output: bool = False,
    min_curvature: float = 1e-4,
    max_angle: float = 10.,
    max_norm: float | None = None,
    eps: float = 1e-8,
    use_fused_kernel: bool = True
) -> Tensor:
    if rescale_output:
        assert min_curvature > 0., 'min_curvature must be positive when rescale_output = True'

    kernels = resolve_kernels(
        use_fused_kernel,
        (point, weight, bias),
        scalars = (curvature,)
    )

    if exists(kernels):
        out = kernels.lorentz_linear(
            point,
            weight,
            bias,
            curvature,
            is_mlr = is_mlr,
            max_angle = max_angle,
            max_norm = max_norm,
            eps = eps
        )

        if rescale_output:
            orig_dtype, (out,) = promote_fp32(out)
            curv = cast_like(curvature, out)
            out = (out * (curv.clamp(min = min_curvature) * point.shape[-1]).sqrt()).to(orig_dtype)

        return out

    orig_dtype, (point, weight) = promote_fp32(point, weight)
    bias = bias.to(point.dtype) if exists(bias) else None
    curvature = cast_like(curvature, point)

    inner, weight_norm = lorentz_hyperplane_inner(
        point,
        weight,
        bias,
        curvature,
        max_angle = max_angle,
        eps = eps
    )

    if is_mlr:
        out = inner * asinh_over_sqrt(curvature * (inner / weight_norm).square())
    else:
        out = clip_space_norm(inner, max_norm, eps = eps, use_fused_kernel = use_fused_kernel)

    if rescale_output:
        out = out * (curvature.clamp(min = min_curvature) * point.shape[-1]).sqrt()

    return out.to(orig_dtype)

def antipodal_linear(
    point: Tensor,
    weight: Tensor,
    curvature: float | Tensor = 1.,
    *,
    scale: Tensor | None = None,
    bias: Tensor | None = None,
    input_scale: float = 1.,
    base_out_scale: float = 1.,
    apply_curvature_scale: bool = False,
    eps: float = 1e-6,
    use_fused_kernel: bool = True
) -> Tensor:
    if weight.ndim == 2:
        kernels = resolve_kernels(
            use_fused_kernel,
            (point, weight, scale, bias),
            scalars = (curvature,)
        )

        if exists(kernels):
            return kernels.antipodal_linear(
                point,
                weight,
                curvature,
                scale = scale,
                bias = bias,
                input_scale = input_scale,
                base_out_scale = base_out_scale,
                apply_curvature_scale = apply_curvature_scale,
                eps = eps
            )

    orig_dtype, (point, weight) = promote_fp32(point, weight)
    curvature = cast_like(curvature, point)

    out = antipodal_minkowski_sim(
        point * input_scale,
        weight,
        curvature,
        eps = eps,
        use_fused_kernel = use_fused_kernel
    )

    out_scale = base_out_scale * (1. + 0.5 * curvature).sqrt() if apply_curvature_scale else base_out_scale
    out = out * out_scale

    if exists(scale):
        out = out * scale.to(point.dtype)

    if exists(bias):
        out = out + bias.to(point.dtype)

    return out.to(orig_dtype)

# curvature

class Curvature(Module):
    def __init__(
        self,
        init: float = 0.1,
        *,
        learnable: bool = True,
        num_layers: int | None = None,
        min_curvature: float = 0.,
        max_curvature: float = 10.,
        eps: float = 1e-5
    ):
        super().__init__()
        assert init >= 0., 'curvature must be non-negative'

        self.learnable = learnable
        self.min_curvature = float(min_curvature)
        self.max_curvature = float(max_curvature)

        param_shape = (num_layers,) if exists(num_layers) else ()

        if learnable:
            assert 0. <= min_curvature <= init <= max_curvature
            init_raw = inv_softplus(max(float(init), eps))
            self.raw_curvature = Parameter(torch.full(param_shape, init_raw))
        else:
            self.register_buffer('fixed_curvature', torch.full(param_shape, float(init)))

    def forward(self) -> Tensor:
        if not self.learnable:
            return self.fixed_curvature

        return F.softplus(self.raw_curvature).clamp(
            min = self.min_curvature,
            max = self.max_curvature
        )

# layers

class HyperbolicFeatureScaling(Module):
    # bounded feature scaling (Klein et al. prop 4.2, eq 10)

    def __init__(
        self,
        dim: int,
        alpha: float = 0.95,
        eps: float = 1e-5,
        min_curvature: float = 1e-4,
        max_norm: float | None = 15.,
        use_fused_kernel: bool = True
    ):
        super().__init__()
        assert 0. < alpha < 1., 'alpha must be in (0, 1)'
        assert min_curvature > 0., 'min_curvature must be positive'

        self.atanh_alpha = math.atanh(alpha)
        self.eps = eps
        self.min_curvature = min_curvature
        self.max_norm = max_norm
        self.use_fused_kernel = use_fused_kernel
        self.scale_logit = Parameter(torch.tensor(0.))

    def forward(
        self,
        features: Tensor,
        curvature: float | Tensor = 1.,
        *,
        apply_expmap: bool = False,
        max_norm: float | None = None
    ) -> Tensor:
        return hyperbolic_feature_scaling(
            features,
            self.scale_logit,
            curvature,
            atanh_alpha = self.atanh_alpha,
            eps = self.eps,
            min_curvature = self.min_curvature,
            apply_expmap = apply_expmap,
            max_norm = default(max_norm, self.max_norm),
            use_fused_kernel = self.use_fused_kernel
        )

class LorentzLinear(Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        bias: bool = True,
        init_gain: float = 1.,
        max_angle: float = 10.,
        max_norm: float | None = 1e3,
        eps: float = 1e-8,
        use_fused_kernel: bool = True
    ):
        super().__init__()
        self.weight = Parameter(torch.randn(dim_out, dim_in) * (init_gain / math.sqrt(dim_in)))
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None
        self.max_angle = max_angle
        self.max_norm = max_norm
        self.eps = eps
        self.use_fused_kernel = use_fused_kernel

    def forward(
        self,
        point: Tensor,
        curvature: float | Tensor = 1.
    ) -> Tensor:
        return lorentz_linear(
            point,
            self.weight,
            self.bias,
            curvature,
            is_mlr = False,
            max_angle = self.max_angle,
            max_norm = self.max_norm,
            eps = self.eps,
            use_fused_kernel = self.use_fused_kernel
        )

class LorentzMLR(LorentzLinear):
    # hyperboloid mlr (Klein et al. eq 26)

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        rescale_output: bool = False,
        min_curvature: float = 1e-4,
        **kwargs
    ):
        super().__init__(dim_in, dim_out, max_norm = None, **kwargs)
        self.rescale_output = rescale_output
        self.min_curvature = min_curvature

    def forward(
        self,
        point: Tensor,
        curvature: float | Tensor = 1.
    ) -> Tensor:
        return lorentz_linear(
            point,
            self.weight,
            self.bias,
            curvature,
            is_mlr = True,
            rescale_output = self.rescale_output,
            min_curvature = self.min_curvature,
            max_angle = self.max_angle,
            eps = self.eps,
            use_fused_kernel = self.use_fused_kernel
        )

class GeodesicAntipodalLinear(Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        bias: bool = True,
        learnable_scale: bool = False,
        init_scale: float = 1.,
        apply_curvature_scale: bool = True,
        eps: float = 1e-6,
        use_fused_kernel: bool = True
    ):
        super().__init__()
        self.eps = eps
        self.input_scale = dim_in ** -0.5
        self.base_out_scale = math.sqrt(dim_in / 2.)
        self.apply_curvature_scale = apply_curvature_scale
        self.use_fused_kernel = use_fused_kernel

        weight_std = (dim_in ** -0.5) * (1. if learnable_scale else float(init_scale))
        self.weight = Parameter(torch.randn(dim_out, dim_in) * weight_std)
        self.scale = Parameter(torch.full((dim_out,), float(init_scale))) if learnable_scale else None
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None

    def forward(
        self,
        point: Tensor,
        curvature: float | Tensor = 1.
    ) -> Tensor:
        return antipodal_linear(
            point,
            self.weight,
            curvature,
            scale = self.scale,
            bias = self.bias,
            input_scale = self.input_scale,
            base_out_scale = self.base_out_scale,
            apply_curvature_scale = self.apply_curvature_scale,
            eps = self.eps,
            use_fused_kernel = self.use_fused_kernel
        )

class Residual(Module):
    def forward(self, residual: Tensor, out: Tensor, curvature: Tensor) -> Tensor:
        return residual + out

class HyperbolicResidual(Module):
    def __init__(
        self,
        init_alpha: float = 0.25,
        use_fused_kernel: bool = True
    ):
        super().__init__()
        self.raw_alpha = Parameter(torch.tensor(logit(init_alpha)))
        self.use_fused_kernel = use_fused_kernel

    def forward(self, residual: Tensor, out: Tensor, curvature: Tensor) -> Tensor:
        return lorentz_lerp(
            residual,
            out,
            self.raw_alpha.sigmoid(),
            curvature = curvature,
            use_fused_kernel = self.use_fused_kernel
        )

# main class

class HyperbolicMLP(Module):
    # hyper++ hyperbolic mlp with learnable curvature and optional geodesic antipodal mode

    def __init__(
        self,
        *dims: int,
        activation: Module | Callable = nn.SiLU(),
        mode: Literal['hyperplane', 'antipodal'] = 'hyperplane',
        hybrid: bool = False,
        bias: bool = True,
        curvature: float = 0.1,
        learnable_curvature: bool = True,
        per_layer_curvature: bool = False,
        min_curvature: float | None = None,
        max_curvature: float = 10.,
        feature_scaling: bool = True,
        scaling_alpha: float = 0.95,
        residual: bool = False,
        residual_init_alpha: float = 0.25,
        use_rmsnorm: bool = False,
        output_init_scale: float = 1.,
        max_angle: float = 10.,
        max_norm: float | None = 1e3,
        expmap_max_norm: float | None = 15.,
        eps: float | None = None,
        norm_eps: float = 1e-5,
        curvature_eps: float = 1e-5,
        activate_last: bool = False,
        squeeze_out: bool = False,
        use_fused_kernel: bool = True
    ):
        super().__init__()
        assert len(dims) > 1, 'must have more than 1 dimension'
        assert mode in ('hyperplane', 'antipodal'), f'unknown mode {mode!r}'
        assert not (hybrid and mode != 'hyperplane'), 'hybrid mode requires mode = hyperplane'

        if squeeze_out:
            assert dims[-1] == 1, 'last dimension must be 1 to squeeze out'

        dim_in_out = tuple(zip(dims[:-1], dims[1:]))
        num_layers = len(dim_in_out)
        use_feature_scaling = feature_scaling and mode == 'hyperplane' and num_layers > 1
        min_curvature = default(min_curvature, 1e-4 if use_feature_scaling else 0.)

        if use_feature_scaling:
            assert min_curvature > 0., 'min_curvature must be positive when feature_scaling = True'

        if use_feature_scaling and not learnable_curvature:
            assert curvature > 0., 'curvature must be positive when feature_scaling = True'

        layer_eps = default(eps, 1e-6 if mode == 'antipodal' else 1e-8)

        self.dims = dims
        self.mode = mode
        self.hybrid = hybrid
        self.per_layer_curvature = per_layer_curvature
        self.max_norm = max_norm
        self.eps = layer_eps
        self.squeeze_out = squeeze_out
        self.use_fused_kernel = use_fused_kernel

        self.curvature_mod = Curvature(
            init = curvature,
            learnable = learnable_curvature,
            num_layers = num_layers if per_layer_curvature else None,
            min_curvature = min_curvature,
            max_curvature = max_curvature,
            eps = curvature_eps
        )

        self.feature_scaling = (
            HyperbolicFeatureScaling(
                dims[-2],
                alpha = scaling_alpha,
                eps = norm_eps,
                min_curvature = min_curvature,
                max_norm = expmap_max_norm,
                use_fused_kernel = use_fused_kernel
            )
            if use_feature_scaling else None
        )

        self.layers = ModuleList([])

        for layer_index, (dim_in, dim_out) in enumerate(dim_in_out, start = 1):
            is_last = layer_index == num_layers
            is_penultimate = layer_index == num_layers - 1

            use_residual = residual and not is_last and dim_in == dim_out
            use_norm = use_rmsnorm and not is_last and dim_in > 1 and (use_residual or layer_index > 1)
            skip_activation = (is_penultimate and use_feature_scaling) or (is_last and not activate_last)

            if mode == 'antipodal':
                layer = GeodesicAntipodalLinear(
                    dim_in,
                    dim_out,
                    bias = bias,
                    init_scale = output_init_scale if is_last else 1.,
                    eps = layer_eps,
                    use_fused_kernel = use_fused_kernel
                )
            elif is_last:
                layer = LorentzMLR(
                    dim_in,
                    dim_out,
                    bias = bias,
                    init_gain = output_init_scale,
                    rescale_output = use_feature_scaling,
                    min_curvature = min_curvature,
                    max_angle = max_angle,
                    eps = layer_eps,
                    use_fused_kernel = use_fused_kernel
                )
            elif hybrid:
                layer = orthogonal_linear(dim_in, dim_out, bias = bias)
            else:
                layer = LorentzLinear(
                    dim_in,
                    dim_out,
                    bias = bias,
                    max_angle = max_angle,
                    max_norm = None,
                    eps = layer_eps,
                    use_fused_kernel = use_fused_kernel
                )

            if skip_activation:
                layer_act = Identity()
            elif isinstance(activation, Module):
                layer_act = deepcopy(activation)
            else:
                layer_act = activation

            norm = RMSNorm(dim_in, eps = norm_eps, elementwise_affine = False) if use_norm else Identity()

            residual_fn = None

            if use_residual:
                residual_fn = (
                    Residual()
                    if hybrid
                    else HyperbolicResidual(residual_init_alpha, use_fused_kernel = use_fused_kernel)
                )

            self.layers.append(ModuleList([norm, layer, layer_act, residual_fn]))

    @property
    def curvature(self) -> Tensor:
        return self.curvature_mod()

    def curvature_parameters(self) -> list[Parameter]:
        return trainable_parameters(self.curvature_mod)

    def forward(self, x: Tensor | list[Tensor] | tuple[Tensor, ...]) -> Tensor:
        if isinstance(x, (list, tuple)):
            x = cat(x, dim = -1)

        curvature = self.curvature_mod()
        curvatures = curvature.unbind(0) if self.per_layer_curvature else (curvature,) * len(self.layers)
        last_index = len(self.layers) - 1

        for layer_index, ((norm, layer, activation, residual_fn), layer_curvature) in enumerate(zip(self.layers, curvatures)):
            is_last = layer_index == last_index
            hidden = norm(x)

            if is_last and exists(self.feature_scaling):
                hidden = self.feature_scaling(hidden, layer_curvature, apply_expmap = True)
            elif self.mode == 'hyperplane' and not self.hybrid:
                hidden = clip_space_norm(
                    hidden,
                    self.max_norm,
                    eps = self.eps,
                    use_fused_kernel = self.use_fused_kernel
                )

            out = layer(hidden) if (self.hybrid and not is_last) else layer(hidden, layer_curvature)
            out = activation(out)

            if exists(residual_fn):
                x = residual_fn(x, out, layer_curvature)
            else:
                x = out

        if self.squeeze_out:
            x = rearrange(x, '... 1 -> ...')

        return x

# factory function

def create_hyperbolic_mlp(
    dim: int,
    depth: int,
    *,
    dim_in: int | None = None,
    dim_out: int | None = None,
    bias: bool = True,
    squeeze_out: bool = False,
    **mlp_kwargs
):
    no_depth = depth == 0
    requires_proj_in_out = exists(dim_in) or exists(dim_out)

    if no_depth and not requires_proj_in_out:
        assert not squeeze_out, 'squeeze_out requires dim_out = 1'
        return Identity()

    if no_depth:
        dims = (default(dim_in, dim), default(dim_out, dim))
    else:
        dims = (dim,) * (depth + 1)

        if exists(dim_in):
            dims = (dim_in, *dims)

        if exists(dim_out):
            dims = (*dims, dim_out)

    return HyperbolicMLP(
        *dims,
        bias = bias,
        squeeze_out = squeeze_out,
        **mlp_kwargs
    )
