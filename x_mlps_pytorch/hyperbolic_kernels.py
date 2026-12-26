from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
from torch import Tensor, is_tensor

from einops import rearrange

# constants

RADIAL_CLIP_NORM           = 0
RADIAL_EXPMAP0             = 1
RADIAL_LOGMAP0             = 2
RADIAL_LORENTZ_TO_POINCARE = 3
RADIAL_POINCARE_TO_LORENTZ = 4

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def is_empty(arr):
    return len(arr) == 0

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()

@lru_cache(maxsize = 16)
def dummy_buf(device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.empty(1, device = device, dtype = dtype)

# scalar spec for passing float or 0d/1d tensor scalars into fused kernels

@dataclass(frozen = True)
class ScalarSpec:
    tensor: Tensor | None
    scalar: float
    buf: Tensor
    is_tensor: bool
    shape: torch.Size | None
    dtype: torch.dtype

    @property
    def flag(self) -> float:
        return 1. if self.is_tensor else 0.

    def restore_grad(self, grad: Tensor) -> Tensor:
        return grad.reshape(self.shape).to(self.dtype)

def prep_scalar(value: float | Tensor) -> tuple[Tensor | None, float]:
    if is_tensor(value):
        return value, 0.

    return None, float(value)

def scalar_spec(
    tensor: Tensor | None,
    scalar: float,
    device: torch.device
) -> ScalarSpec:
    if exists(tensor):
        buf = rearrange(tensor.float().contiguous(), '... -> (...)')
        return ScalarSpec(
            tensor = tensor,
            scalar = 0.,
            buf = buf,
            is_tensor = True,
            shape = tensor.shape,
            dtype = tensor.dtype
        )

    return ScalarSpec(
        tensor = None,
        scalar = scalar,
        buf = dummy_buf(device),
        is_tensor = False,
        shape = None,
        dtype = torch.float32
    )

# tensor utilities shared across backends

def batched_mm(a: Tensor, b: Tensor) -> Tensor:
    if a.shape[0] == 1:
        return rearrange(torch.mm(a[0], b[0]), 'm n -> 1 m n')

    return torch.bmm(a, b)

def reduce_partials(buf: Tensor, dim: int) -> Tensor:
    if buf.shape[dim] == 1:
        return buf.select(dim, 0).contiguous()

    return buf.sum(dim = dim).contiguous()

def broadcast_pairwise_curvature(
    curvature: float | Tensor,
    prefix: tuple[int, ...]
) -> tuple[Tensor | None, float, bool]:
    if not is_tensor(curvature):
        return None, float(curvature), False

    if curvature.numel() == 1:
        return curvature, 0., False

    if curvature.ndim == len(prefix) + 2 and curvature.shape[-2:] == (1, 1):
        curvature = rearrange(curvature, '... 1 1 -> ...')

    expanded = curvature.expand(*prefix)
    flat = rearrange(expanded, '... -> (...)')
    return flat, 0., True

# double-backward vjp fallback for fused kernels (when create_graph = True)

def double_backward_vjp(
    ref_fn: Callable[..., Tensor],
    grad_out: Tensor,
    inputs: tuple[Tensor | None, ...],
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    active_slots = []
    active_tensors = []
    ref_inputs = []

    for slot, tensor in enumerate(inputs):
        if exists(tensor) and needs_input_grad[slot]:
            # view_as isolates aliased inputs (e.g. lorentz_lerp(x, x, w)) so autograd tracks each slot separately

            isolated = tensor.view_as(tensor)
            ref_inputs.append(isolated)
            active_slots.append(slot)
            active_tensors.append(isolated)
        else:
            ref_inputs.append(tensor)

    grads_out: list[Tensor | None] = [None] * len(needs_input_grad)

    if is_empty(active_tensors):
        return tuple(grads_out)

    out = ref_fn(*ref_inputs)

    grads = torch.autograd.grad(
        out,
        tuple(active_tensors),
        grad_out,
        create_graph = True,
        allow_unused = True
    )

    for slot, grad in zip(active_slots, grads):
        grads_out[slot] = grad

    return tuple(grads_out)

def radial_double_backward(
    x: Tensor,
    curvature: Tensor | None,
    curvature_scalar: float,
    mode: int,
    max_norm: float,
    eps: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    eff_max_norm = None if max_norm < 0. else max_norm

    def run_ref(x_in: Tensor, curv_in: Tensor | None) -> Tensor:
        curv = default(curv_in, curvature_scalar)

        if mode == RADIAL_CLIP_NORM:
            return ref.clip_space_norm(x_in, max_norm, eps = eps, use_fused_kernel = False)

        if mode == RADIAL_EXPMAP0:
            return ref.expmap0(x_in, curv, max_norm = eff_max_norm, use_fused_kernel = False)

        if mode == RADIAL_LOGMAP0:
            return ref.logmap0(x_in, curv, use_fused_kernel = False)

        if mode == RADIAL_LORENTZ_TO_POINCARE:
            return ref.lorentz_to_poincare(x_in, curv, use_fused_kernel = False)

        return ref.poincare_to_lorentz(x_in, curv, eps = eps, use_fused_kernel = False)

    return double_backward_vjp(run_ref, grad_out, (x, curvature), needs_input_grad)

def feature_scaling_double_backward(
    x: Tensor,
    scale_logit: Tensor,
    curvature: Tensor | None,
    curvature_scalar: float,
    atanh_alpha: float,
    eps: float,
    min_curvature: float,
    apply_expmap: bool,
    max_norm: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    eff_max_norm = None if max_norm < 0. else max_norm

    def run_ref(x_in: Tensor, logit_in: Tensor, curv_in: Tensor | None) -> Tensor:
        return ref.hyperbolic_feature_scaling(
            x_in,
            logit_in,
            default(curv_in, curvature_scalar),
            atanh_alpha = atanh_alpha,
            eps = eps,
            min_curvature = min_curvature,
            apply_expmap = apply_expmap,
            max_norm = eff_max_norm,
            use_fused_kernel = False
        )

    return double_backward_vjp(run_ref, grad_out, (x, scale_logit, curvature), needs_input_grad)

def lorentz_lerp_double_backward(
    start: Tensor,
    end: Tensor,
    weight: Tensor | None,
    curvature: Tensor | None,
    weight_scalar: float,
    curvature_scalar: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    def run_ref(
        start_in: Tensor,
        end_in: Tensor,
        weight_in: Tensor | None,
        curv_in: Tensor | None
    ) -> Tensor:
        return ref.lorentz_lerp(
            start_in,
            end_in,
            default(weight_in, weight_scalar),
            default(curv_in, curvature_scalar),
            use_fused_kernel = False
        )

    return double_backward_vjp(run_ref, grad_out, (start, end, weight, curvature), needs_input_grad)

def lorentz_dist_double_backward(
    first: Tensor,
    second: Tensor,
    curvature: Tensor | None,
    curvature_scalar: float,
    eps: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    def run_ref(first_in: Tensor, second_in: Tensor, curv_in: Tensor | None) -> Tensor:
        return ref.lorentz_distance(
            first_in,
            second_in,
            default(curv_in, curvature_scalar),
            keepdim = False,
            eps = eps,
            use_fused_kernel = False
        )

    return double_backward_vjp(run_ref, grad_out, (first, second, curvature), needs_input_grad)

def lorentz_linear_double_backward(
    point: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    curvature: Tensor | None,
    curvature_scalar: float,
    is_mlr: bool,
    max_angle: float,
    eps: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    def run_ref(
        point_in: Tensor,
        weight_in: Tensor,
        bias_in: Tensor | None,
        curv_in: Tensor | None
    ) -> Tensor:
        return ref.lorentz_linear(
            point_in,
            weight_in,
            bias_in,
            default(curv_in, curvature_scalar),
            is_mlr = is_mlr,
            max_angle = max_angle,
            max_norm = None,
            eps = eps,
            use_fused_kernel = False
        )

    return double_backward_vjp(run_ref, grad_out, (point, weight, bias, curvature), needs_input_grad)

def antipodal_double_backward(
    queries: Tensor,
    keys: Tensor,
    scale: Tensor | None,
    bias: Tensor | None,
    curvature: Tensor | None,
    curvature_scalar: float,
    curvature_per_batch: bool,
    input_scale: float,
    base_out_scale: float,
    apply_curvature_scale: bool,
    eps: float,
    grad_out: Tensor,
    needs_input_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    from x_mlps_pytorch import hyperbolic_mlp as ref

    def run_ref(
        queries_in: Tensor,
        keys_in: Tensor,
        scale_in: Tensor | None,
        bias_in: Tensor | None,
        curv_in: Tensor | None
    ) -> Tensor:
        curv = default(curv_in, curvature_scalar)

        if curvature_per_batch and is_tensor(curv):
            curv = rearrange(curv, '... -> (...) 1 1')

        return ref.antipodal_linear(
            queries_in,
            keys_in,
            curv,
            scale = scale_in,
            bias = bias_in,
            input_scale = input_scale,
            base_out_scale = base_out_scale,
            apply_curvature_scale = apply_curvature_scale,
            eps = eps,
            use_fused_kernel = False
        )

    return double_backward_vjp(run_ref, grad_out, (queries, keys, scale, bias, curvature), needs_input_grad)
