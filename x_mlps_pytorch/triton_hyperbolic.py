from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, is_tensor
from torch.autograd import Function

from einops import rearrange
from torch_einops_utils import pack_with_inverse
from torch_einops_utils.shape import shape

from x_mlps_pytorch.hyperbolic_kernels import (
    RADIAL_CLIP_NORM,
    RADIAL_EXPMAP0,
    RADIAL_LOGMAP0,
    RADIAL_LORENTZ_TO_POINCARE,
    RADIAL_POINCARE_TO_LORENTZ,
    antipodal_double_backward,
    batched_mm,
    broadcast_pairwise_curvature,
    ceil_div,
    dummy_buf,
    exists,
    feature_scaling_double_backward,
    lorentz_dist_double_backward,
    lorentz_lerp_double_backward,
    lorentz_linear_double_backward,
    next_pow2,
    prep_scalar,
    radial_double_backward,
    scalar_spec
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    libdevice = None

    TRITON_AVAILABLE = False

# fused cuda / triton kernels for hyperbolic mlp

# constants

TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# helpers

def is_triton_hyperbolic_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()

def can_use_triton_hyperbolic(*tensors: Tensor | float | None) -> bool:
    if not is_triton_hyperbolic_available():
        return False

    has_tensor = False

    for t in tensors:
        if not is_tensor(t):
            continue

        if not t.is_cuda or t.numel() == 0 or t.dtype not in TRITON_DTYPES:
            return False

        has_tensor = True

    return has_tensor

def row_tile_config(dim: int) -> tuple[int, int, bool]:
    if dim <= 4096:
        block_d = max(16, next_pow2(dim))
        block_m = max(1, min(32, 1024 // block_d))
        return block_m, block_d, True

    return 1, 1024, False

# triton kernels

if TRITON_AVAILABLE:

    _RADIAL_CLIP_NORM           = tl.constexpr(RADIAL_CLIP_NORM)
    _RADIAL_EXPMAP0             = tl.constexpr(RADIAL_EXPMAP0)
    _RADIAL_LOGMAP0             = tl.constexpr(RADIAL_LOGMAP0)
    _RADIAL_LORENTZ_TO_POINCARE = tl.constexpr(RADIAL_LORENTZ_TO_POINCARE)
    _RADIAL_POINCARE_TO_LORENTZ = tl.constexpr(RADIAL_POINCARE_TO_LORENTZ)

    # analytic hyperboloid math (smooth at zero)

    @triton.jit
    def _cosh_sqrt(u):
        near = u < 1e-4
        safe_u = tl.where(near, 1.0, u)
        poly = 1.0 + u * (0.5 + u * ((1.0 / 24.0) + u * (1.0 / 720.0)))
        return tl.where(near, poly, libdevice.cosh(tl.sqrt(safe_u)))

    @triton.jit
    def _sinh_over_sqrt(u):
        near = u < 1e-4
        safe_u = tl.where(near, 1.0, u)
        r = tl.sqrt(safe_u)
        poly = 1.0 + u * ((1.0 / 6.0) + u * ((1.0 / 120.0) + u * (1.0 / 5040.0)))
        return tl.where(near, poly, libdevice.sinh(r) / r)

    @triton.jit
    def _sinh_over_sqrt_deriv(u):
        near = u < 0.2
        safe_u = tl.where(near, 1.0, u)
        r = tl.sqrt(safe_u)
        poly = (1.0 / 6.0) + u * (
            (1.0 / 60.0) + u * (
                (1.0 / 1680.0) + u * (
                    (1.0 / 90720.0) + u * (1.0 / 7983360.0)
                )
            )
        )
        return tl.where(near, poly, (libdevice.cosh(r) - libdevice.sinh(r) / r) / (2.0 * safe_u))

    @triton.jit
    def _asinh_over_sqrt(u):
        near = u < 1e-4
        safe_u = tl.where(near, 1.0, u)
        r = tl.sqrt(safe_u)
        poly = 1.0 + u * ((-1.0 / 6.0) + u * ((3.0 / 40.0) + u * (-5.0 / 112.0)))
        return tl.where(near, poly, libdevice.asinh(r) / r)

    @triton.jit
    def _asinh_over_sqrt_deriv(u, a_val, inv_r):
        near = u < 0.1
        safe_u = tl.where(near, 1.0, u)
        poly = (-1.0 / 6.0) + u * (
            (3.0 / 20.0) + u * (
                (-15.0 / 112.0) + u * (
                    (35.0 / 288.0) + u * (
                        (-315.0 / 2816.0) + u * (693.0 / 6656.0)
                    )
                )
            )
        )
        return tl.where(near, poly, (inv_r - a_val) / (2.0 * safe_u))

    @triton.jit
    def _minkowski_hyp(x_sq, y_sq, u_x, u_y, c):
        return (x_sq + y_sq + c * x_sq * y_sq) / (1.0 + u_x * u_y)

    @triton.jit
    def _minkowski_dhyp_dc(x_sq, y_sq, u_x, u_y):
        diff = x_sq - y_sq
        sum_u = u_x + u_y
        return -(diff * diff) / (2.0 * u_x * u_y * sum_u * sum_u)

    @triton.jit
    def _clamped_angle_stats(bias, c, max_angle):
        raw_angle_sq = c * bias * bias
        max_angle_sq = max_angle * max_angle
        clamped = raw_angle_sq > max_angle_sq
        safe_angle_sq = tl.where(clamped, raw_angle_sq, 1.0)
        angle_sq = tl.where(clamped, max_angle_sq, raw_angle_sq)
        eff_bias = tl.where(clamped, bias * (max_angle * libdevice.rsqrt(safe_angle_sq)), bias)
        return clamped, angle_sq, eff_bias

    @triton.jit
    def _feature_scaling_expmap_bwd(c, gamma, sb, gb, max_norm):
        u = c * (gamma * gamma) * sb
        clamped = (max_norm > 0.0) & (u > max_norm * max_norm)

        safe_u = tl.where(clamped, u, 1.0)
        safe_c = tl.where(clamped, c, 1.0)
        safe_sb = tl.where(clamped, sb, 1.0)

        k_clamped = gamma * libdevice.sinh(max_norm) * libdevice.rsqrt(safe_u)
        u_free = tl.where(clamped, 0.0, u)
        gp = _sinh_over_sqrt_deriv(u_free)
        g3 = gamma * gamma * gamma

        k_scale = tl.where(clamped, k_clamped, gamma * _sinh_over_sqrt(u_free))
        d_gamma = tl.where(clamped, 0.0, gb * _cosh_sqrt(u_free))
        dc_exp  = tl.where(clamped, gb * (-0.5 * k_clamped / safe_c), gb * g3 * sb * gp)
        b_coeff = tl.where(clamped, -gb * k_clamped / safe_sb, 2.0 * gb * g3 * c * gp)
        return k_scale, b_coeff, d_gamma, dc_exp

    @triton.jit
    def _lorentz_lerp_bwd_coeffs(sa, sb, ab, ga, gb, w, c):
        one_minus_w = 1.0 - w
        wp_raw = w * one_minus_w
        w_prod = tl.maximum(wp_raw, 0.0)

        ua = tl.sqrt(1.0 + c * sa)
        ub = tl.sqrt(1.0 + c * sb)
        raw_chord = 2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab)
        chord = tl.maximum(raw_chord, 0.0)
        inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)

        q = -0.5 * (one_minus_w * ga + w * gb) * inv_den * inv_den * inv_den
        g_hyp = tl.where(raw_chord > 0.0, 2.0 * q * c * w_prod, 0.0)
        w_clamp_grad = tl.where(wp_raw > 0.0, q * c * chord * (1.0 - 2.0 * w), 0.0)
        dw = inv_den * (gb - ga) + w_clamp_grad
        dc = q * w_prod * chord + g_hyp * _minkowski_dhyp_dc(sa, sb, ua, ub)

        return (
            one_minus_w * inv_den,
            g_hyp * (ub / ua),
            w * inv_den,
            g_hyp * (ua / ub),
            -g_hyp,
            dw,
            dc
        )

    @triton.jit
    def _lorentz_dist_bwd_coeffs(g, sa, sb, ab, c, eps):
        ua = tl.sqrt(1.0 + c * sa)
        ub = tl.sqrt(1.0 + c * sb)
        raw = 2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab)
        safe_sq = tl.maximum(raw, 0.0) + eps
        dist_l = tl.sqrt(safe_sq)
        u = 0.25 * c * safe_sq
        inv_r = libdevice.rsqrt(1.0 + u)

        slope = tl.where(raw > 0.0, g * inv_r / dist_l, 0.0)
        ap = _asinh_over_sqrt(u)
        d_hyp = slope * _minkowski_dhyp_dc(sa, sb, ua, ub)
        d_asinh = g * 0.25 * dist_l * dist_l * dist_l * _asinh_over_sqrt_deriv(u, ap, inv_r)
        dc = d_hyp + d_asinh

        return slope, slope * (ub / ua), slope * (ua / ub), dc

    @triton.jit
    def _antipodal_score(
        dot,
        x_sq,
        y_sq,
        u_x,
        u_y,
        c,
        eps,
        input_scale,
        base_out_scale,
        APPLY_CURV_SCALE: tl.constexpr
    ):
        two_hyp = 2.0 * _minkowski_hyp(x_sq, y_sq, u_x, u_y, c)
        two_dot = 2.0 * (dot * input_scale)

        sp = tl.maximum(two_hyp + two_dot, 0.0) + eps
        sm = tl.maximum(two_hyp - two_dot, 0.0) + eps
        sim = tl.sqrt(sp) * _asinh_over_sqrt(0.25 * c * sp) - tl.sqrt(sm) * _asinh_over_sqrt(0.25 * c * sm)

        mult = (base_out_scale * tl.sqrt(1.0 + 0.5 * c)) if APPLY_CURV_SCALE else base_out_scale
        return sim * mult

    @triton.jit
    def _radial_eval(s, c, max_norm, eps, MODE: tl.constexpr):
        if MODE == _RADIAL_CLIP_NORM:
            s_eps = s + eps * eps
            r = tl.sqrt(s_eps)
            clamped = r > max_norm
            alpha = tl.where(clamped, max_norm / r, 1.0)
            return alpha, tl.where(clamped, -0.5 * alpha / s_eps, 0.0), tl.zeros_like(s)

        if MODE == _RADIAL_EXPMAP0:
            u = c * s
            clamped = (max_norm > 0.0) & (u > max_norm * max_norm)
            safe_u = tl.where(clamped, u, 1.0)
            safe_s = tl.where(clamped, s, 1.0)
            safe_c = tl.where(clamped, c, 1.0)

            alpha_clamped = libdevice.sinh(max_norm) * libdevice.rsqrt(safe_u)
            u_free = tl.where(clamped, 0.0, u)
            gp = _sinh_over_sqrt_deriv(u_free)

            return (
                tl.where(clamped, alpha_clamped, _sinh_over_sqrt(u_free)),
                tl.where(clamped, -0.5 * alpha_clamped / safe_s, c * gp),
                tl.where(clamped, -0.5 * alpha_clamped / safe_c, s * gp)
            )

        if MODE == _RADIAL_LOGMAP0:
            u = c * s
            alpha = _asinh_over_sqrt(u)
            ap = _asinh_over_sqrt_deriv(u, alpha, libdevice.rsqrt(1.0 + u))
            return alpha, c * ap, s * ap

        if MODE == _RADIAL_LORENTZ_TO_POINCARE:
            t = tl.sqrt(1.0 + c * s)
            alpha = 1.0 / (1.0 + t)
            d = -0.5 * alpha * alpha / t
            return alpha, c * d, s * d

        u = c * s
        free = u < (1.0 - eps)
        alpha = 2.0 / tl.where(free, 1.0 - u, eps)
        d = tl.where(free, 0.5 * alpha * alpha, 0.0)
        return alpha, c * d, s * d

    # 1. unified radial primitives

    @triton.jit
    def _radial_fwd_kernel(
        x_ptr,
        c_ptr,
        out_ptr,
        num_rows,
        dim,
        c_scalar,
        max_norm,
        eps,
        MODE: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = (offs_m[:, None] < num_rows) & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            alpha, _, _ = _radial_eval(tl.sum(x * x, axis = 1), c, max_norm, eps, MODE)
            tl.store(out_ptr + ptrs, (alpha[:, None] * x).to(out_ptr.dtype.element_ty), mask = mask)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sq_sum = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                sq_sum += tl.sum(x * x, axis = 0)

            alpha, _, _ = _radial_eval(sq_sum, c, max_norm, eps, MODE)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                tl.store(out_ptr + base + offs_d, (alpha * x).to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _radial_bwd_kernel(
        grad_out_ptr,
        x_ptr,
        c_ptr,
        grad_x_ptr,
        dc_ptr,
        num_rows,
        dim,
        c_scalar,
        max_norm,
        eps,
        MODE: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            g = tl.load(grad_out_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            gx_dot = tl.sum(g * x, axis = 1)
            alpha, da_ds, da_dc = _radial_eval(tl.sum(x * x, axis = 1), c, max_norm, eps, MODE)

            grad_x = alpha[:, None] * g + (2.0 * da_ds * gx_dot)[:, None] * x
            tl.store(grad_x_ptr + ptrs, grad_x.to(grad_x_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, da_dc * gx_dot, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sq_sum = tl.zeros((), dtype = tl.float32)
            gx_dot = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                sq_sum += tl.sum(x * x, axis = 0)
                gx_dot += tl.sum(g * x, axis = 0)

            alpha, da_ds, da_dc = _radial_eval(sq_sum, c, max_norm, eps, MODE)
            x_coeff = 2.0 * da_ds * gx_dot

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                grad_x = alpha * g + x_coeff * x
                tl.store(grad_x_ptr + base + offs_d, grad_x.to(grad_x_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, da_dc * gx_dot)

    # 2. fused hyperbolic feature scaling (+ optional expmap0)

    @triton.jit
    def _feature_scaling_fwd_kernel(
        x_ptr,
        logit_ptr,
        c_ptr,
        out_ptr,
        num_rows,
        dim,
        c_scalar,
        atanh_alpha,
        eps,
        min_curvature,
        max_norm,
        DO_EXPMAP: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        sig = 1.0 / (1.0 + tl.exp(-tl.load(logit_ptr).to(tl.float32)))
        gamma = (atanh_alpha * libdevice.rsqrt(tl.maximum(c, min_curvature))) * sig
        inv_d = 1.0 / dim
        inv_sqrt_d = libdevice.rsqrt(dim.to(tl.float32))

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = (offs_m[:, None] < num_rows) & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            inv_rms = libdevice.rsqrt(tl.sum(x * x, axis = 1) * inv_d + eps)
            b = tl.where(mask, libdevice.tanh(x * inv_rms[:, None]) * inv_sqrt_d, 0.0)

            if DO_EXPMAP:
                sb = tl.sum(b * b, axis = 1)
                alpha, _, _ = _radial_eval(sb * (gamma * gamma), c, max_norm, 0.0, _RADIAL_EXPMAP0)
                scale = (gamma * alpha)[:, None]
            else:
                scale = gamma

            tl.store(out_ptr + ptrs, (scale * b).to(out_ptr.dtype.element_ty), mask = mask)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sx = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                sx += tl.sum(x * x, axis = 0)

            inv_rms = libdevice.rsqrt(sx * inv_d + eps)
            scale = gamma

            if DO_EXPMAP:
                sb = tl.zeros((), dtype = tl.float32)

                for start in range(0, dim, BLOCK_D):
                    offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                    mask = offs_d < dim
                    x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                    b = tl.where(mask, libdevice.tanh(x * inv_rms) * inv_sqrt_d, 0.0)
                    sb += tl.sum(b * b, axis = 0)

                alpha, _, _ = _radial_eval(sb * (gamma * gamma), c, max_norm, 0.0, _RADIAL_EXPMAP0)
                scale = gamma * alpha

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = libdevice.tanh(x * inv_rms) * inv_sqrt_d
                tl.store(out_ptr + base + offs_d, (scale * b).to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _feature_scaling_bwd_kernel(
        grad_out_ptr,
        x_ptr,
        logit_ptr,
        c_ptr,
        grad_x_ptr,
        dlogit_ptr,
        dc_ptr,
        num_rows,
        dim,
        c_scalar,
        atanh_alpha,
        eps,
        min_curvature,
        max_norm,
        DO_EXPMAP: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        NEED_LOGIT: tl.constexpr,
        NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        sig = 1.0 / (1.0 + tl.exp(-tl.load(logit_ptr).to(tl.float32)))
        gamma = (atanh_alpha * libdevice.rsqrt(tl.maximum(c, min_curvature))) * sig
        inv_d = 1.0 / dim
        inv_sqrt_d = libdevice.rsqrt(dim.to(tl.float32))

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            g = tl.load(grad_out_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            inv_rms = libdevice.rsqrt(tl.sum(x * x, axis = 1) * inv_d + eps)
            z = x * inv_rms[:, None]
            th = tl.where(mask, libdevice.tanh(z), 0.0)
            b = th * inv_sqrt_d
            gb = tl.sum(g * b, axis = 1)

            if DO_EXPMAP:
                sb = tl.sum(b * b, axis = 1)
                k_scale, b_coeff, d_gamma, dc_exp = _feature_scaling_expmap_bwd(c, gamma, sb, gb, max_norm)
            else:
                k_scale = tl.full([BLOCK_M], gamma, dtype = tl.float32)
                b_coeff = tl.zeros([BLOCK_M], dtype = tl.float32)
                d_gamma = gb
                dc_exp = tl.zeros([BLOCK_M], dtype = tl.float32)

            dz = (k_scale[:, None] * g + b_coeff[:, None] * b) * inv_sqrt_d * (1.0 - th * th)
            q_mean = tl.sum(dz * z, axis = 1) * inv_d
            grad_x = inv_rms[:, None] * (dz - q_mean[:, None] * z)
            tl.store(grad_x_ptr + ptrs, grad_x.to(grad_x_ptr.dtype.element_ty), mask = mask)

            if NEED_LOGIT:
                dlogit = tl.sum(tl.where(mask_m, d_gamma * gamma * (1.0 - sig), 0.0), axis = 0)
                tl.store(dlogit_ptr + pid, dlogit)

            if NEED_C:
                dc_scale = tl.where(c > min_curvature, d_gamma * (-0.5 * gamma / tl.maximum(c, min_curvature)), 0.0)
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, dc_exp + dc_scale, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sx = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                sx += tl.sum(x * x, axis = 0)

            inv_rms = libdevice.rsqrt(sx * inv_d + eps)
            sb = tl.zeros((), dtype = tl.float32)
            gb = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.where(mask, libdevice.tanh(x * inv_rms) * inv_sqrt_d, 0.0)
                sb += tl.sum(b * b, axis = 0)
                gb += tl.sum(g * b, axis = 0)

            if DO_EXPMAP:
                k_scale, b_coeff, d_gamma, dc_exp = _feature_scaling_expmap_bwd(c, gamma, sb, gb, max_norm)
            else:
                k_scale = gamma
                b_coeff = 0.0
                d_gamma = gb
                dc_exp = 0.0

            q = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                z = x * inv_rms
                th = tl.where(mask, libdevice.tanh(z), 0.0)
                dz = (k_scale * g + b_coeff * (th * inv_sqrt_d)) * inv_sqrt_d * (1.0 - th * th)
                q += tl.sum(tl.where(mask, dz * z, 0.0), axis = 0)

            q_mean = q * inv_d

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                z = x * inv_rms
                th = libdevice.tanh(z)
                dz = (k_scale * g + b_coeff * (th * inv_sqrt_d)) * inv_sqrt_d * (1.0 - th * th)
                grad_x = inv_rms * (dz - q_mean * z)
                tl.store(grad_x_ptr + base + offs_d, grad_x.to(grad_x_ptr.dtype.element_ty), mask = mask)

            if NEED_LOGIT:
                tl.store(dlogit_ptr + pid, d_gamma * gamma * (1.0 - sig))

            if NEED_C:
                dc_scale = tl.where(c > min_curvature, d_gamma * (-0.5 * gamma / tl.maximum(c, min_curvature)), 0.0)
                tl.store(dc_ptr + pid, dc_exp + dc_scale)

    # 3. fused lorentz_lerp & lorentz_distance

    @triton.jit
    def _lorentz_lerp_fwd_kernel(
        a_ptr,
        b_ptr,
        w_ptr,
        c_ptr,
        out_ptr,
        num_rows,
        dim,
        w_scalar,
        c_scalar,
        W_IS_TENSOR: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        w = tl.load(w_ptr).to(tl.float32) if W_IS_TENSOR else w_scalar
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        one_minus_w = 1.0 - w
        w_prod = tl.maximum(w * one_minus_w, 0.0)

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = (offs_m[:, None] < num_rows) & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            sa = tl.sum(a * a, axis = 1)
            sb = tl.sum(b * b, axis = 1)
            ab = tl.sum(a * b, axis = 1)

            ua = tl.sqrt(1.0 + c * sa)
            ub = tl.sqrt(1.0 + c * sb)
            chord = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab), 0.0)
            inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)

            out = (one_minus_w * inv_den)[:, None] * a + (w * inv_den)[:, None] * b
            tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sa = tl.zeros((), dtype = tl.float32)
            sb = tl.zeros((), dtype = tl.float32)
            ab = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                sa += tl.sum(a * a, axis = 0)
                sb += tl.sum(b * b, axis = 0)
                ab += tl.sum(a * b, axis = 0)

            ua = tl.sqrt(1.0 + c * sa)
            ub = tl.sqrt(1.0 + c * sb)
            chord = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab), 0.0)
            inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)
            coeff_a = one_minus_w * inv_den
            coeff_b = w * inv_den

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                out = coeff_a * a + coeff_b * b
                tl.store(out_ptr + base + offs_d, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _lorentz_lerp_bwd_kernel(
        grad_out_ptr,
        a_ptr,
        b_ptr,
        w_ptr,
        c_ptr,
        grad_a_ptr,
        grad_b_ptr,
        dw_ptr,
        dc_ptr,
        num_rows,
        dim,
        w_scalar,
        c_scalar,
        W_IS_TENSOR: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        NEED_A: tl.constexpr,
        NEED_B: tl.constexpr,
        NEED_W: tl.constexpr,
        NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        w = tl.load(w_ptr).to(tl.float32) if W_IS_TENSOR else w_scalar
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            g = tl.load(grad_out_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            fa_g, fa_a, fb_g, fb_b, g_ab, dw, dc = _lorentz_lerp_bwd_coeffs(
                tl.sum(a * a, axis = 1),
                tl.sum(b * b, axis = 1),
                tl.sum(a * b, axis = 1),
                tl.sum(g * a, axis = 1),
                tl.sum(g * b, axis = 1),
                w,
                c
            )

            if NEED_A:
                grad_a = fa_g[:, None] * g + fa_a[:, None] * a + g_ab[:, None] * b
                tl.store(grad_a_ptr + ptrs, grad_a.to(grad_a_ptr.dtype.element_ty), mask = mask)

            if NEED_B:
                grad_b = fb_g[:, None] * g + fb_b[:, None] * b + g_ab[:, None] * a
                tl.store(grad_b_ptr + ptrs, grad_b.to(grad_b_ptr.dtype.element_ty), mask = mask)

            if NEED_W:
                tl.store(dw_ptr + pid, tl.sum(tl.where(mask_m, dw, 0.0), axis = 0))

            if NEED_C:
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, dc, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sa = tl.zeros((), dtype = tl.float32)
            sb = tl.zeros((), dtype = tl.float32)
            ab = tl.zeros((), dtype = tl.float32)
            ga = tl.zeros((), dtype = tl.float32)
            gb = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                sa += tl.sum(a * a, axis = 0)
                sb += tl.sum(b * b, axis = 0)
                ab += tl.sum(a * b, axis = 0)
                ga += tl.sum(g * a, axis = 0)
                gb += tl.sum(g * b, axis = 0)

            fa_g, fa_a, fb_g, fb_b, g_ab, dw, dc = _lorentz_lerp_bwd_coeffs(sa, sb, ab, ga, gb, w, c)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(grad_out_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)

                if NEED_A:
                    grad_a = fa_g * g + fa_a * a + g_ab * b
                    tl.store(grad_a_ptr + base + offs_d, grad_a.to(grad_a_ptr.dtype.element_ty), mask = mask)

                if NEED_B:
                    grad_b = fb_g * g + fb_b * b + g_ab * a
                    tl.store(grad_b_ptr + base + offs_d, grad_b.to(grad_b_ptr.dtype.element_ty), mask = mask)

            if NEED_W:
                tl.store(dw_ptr + pid, dw)

            if NEED_C:
                tl.store(dc_ptr + pid, dc)

    @triton.jit
    def _lorentz_dist_fwd_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        out_ptr,
        num_rows,
        dim,
        c_scalar,
        eps,
        C_IS_TENSOR: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            sa = tl.sum(a * a, axis = 1)
            sb = tl.sum(b * b, axis = 1)
            ab = tl.sum(a * b, axis = 1)

            ua = tl.sqrt(1.0 + c * sa)
            ub = tl.sqrt(1.0 + c * sb)
            safe_sq = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab), 0.0) + eps
            dist = tl.sqrt(safe_sq) * _asinh_over_sqrt(0.25 * c * safe_sq)
            tl.store(out_ptr + offs_m, dist.to(out_ptr.dtype.element_ty), mask = mask_m)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sa = tl.zeros((), dtype = tl.float32)
            sb = tl.zeros((), dtype = tl.float32)
            ab = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                sa += tl.sum(a * a, axis = 0)
                sb += tl.sum(b * b, axis = 0)
                ab += tl.sum(a * b, axis = 0)

            ua = tl.sqrt(1.0 + c * sa)
            ub = tl.sqrt(1.0 + c * sb)
            safe_sq = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab), 0.0) + eps
            dist = tl.sqrt(safe_sq) * _asinh_over_sqrt(0.25 * c * safe_sq)
            tl.store(out_ptr + row, dist.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _lorentz_dist_bwd_kernel(
        grad_out_ptr,
        a_ptr,
        b_ptr,
        c_ptr,
        grad_a_ptr,
        grad_b_ptr,
        dc_ptr,
        num_rows,
        dim,
        c_scalar,
        eps,
        C_IS_TENSOR: tl.constexpr,
        NEED_A: tl.constexpr,
        NEED_B: tl.constexpr,
        NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            g = tl.load(grad_out_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32)
            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            slope, coeff_a, coeff_b, dc = _lorentz_dist_bwd_coeffs(
                g,
                tl.sum(a * a, axis = 1),
                tl.sum(b * b, axis = 1),
                tl.sum(a * b, axis = 1),
                c,
                eps
            )

            if NEED_A:
                grad_a = coeff_a[:, None] * a - slope[:, None] * b
                tl.store(grad_a_ptr + ptrs, grad_a.to(grad_a_ptr.dtype.element_ty), mask = mask)

            if NEED_B:
                grad_b = coeff_b[:, None] * b - slope[:, None] * a
                tl.store(grad_b_ptr + ptrs, grad_b.to(grad_b_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, dc, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            g = tl.load(grad_out_ptr + row).to(tl.float32)
            sa = tl.zeros((), dtype = tl.float32)
            sb = tl.zeros((), dtype = tl.float32)
            ab = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                sa += tl.sum(a * a, axis = 0)
                sb += tl.sum(b * b, axis = 0)
                ab += tl.sum(a * b, axis = 0)

            slope, coeff_a, coeff_b, dc = _lorentz_dist_bwd_coeffs(g, sa, sb, ab, c, eps)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)

                if NEED_A:
                    grad_a = coeff_a * a - slope * b
                    tl.store(grad_a_ptr + base + offs_d, grad_a.to(grad_a_ptr.dtype.element_ty), mask = mask)

                if NEED_B:
                    grad_b = coeff_b * b - slope * a
                    tl.store(grad_b_ptr + base + offs_d, grad_b.to(grad_b_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, dc)

    # 4. row norm/time & add_scaled_row helpers

    @triton.jit
    def _row_sq_time_kernel(
        x_ptr,
        c_ptr,
        sq_ptr,
        u_ptr,
        num_rows,
        dim,
        rows_per_batch,
        c_scalar,
        scale_sq,
        C_IS_TENSOR: tl.constexpr,
        C_PER_BATCH: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)

            x = tl.load(x_ptr + offs_m[:, None] * dim + offs_d[None, :], mask = mask, other = 0.0).to(tl.float32)
            sq_sum = tl.sum(x * x, axis = 1) * scale_sq

            if C_IS_TENSOR:
                if C_PER_BATCH:
                    c = tl.load(c_ptr + (offs_m // rows_per_batch), mask = mask_m, other = 0.0).to(tl.float32)
                else:
                    c = tl.load(c_ptr).to(tl.float32)
            else:
                c = c_scalar

            tl.store(sq_ptr + offs_m, sq_sum, mask = mask_m)
            tl.store(u_ptr + offs_m, tl.sqrt(1.0 + c * sq_sum), mask = mask_m)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return

            base = row * dim
            sq_sum = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                sq_sum += tl.sum(x * x, axis = 0)

            sq_sum = sq_sum * scale_sq
            c_idx = (row // rows_per_batch) if C_PER_BATCH else 0
            c = tl.load(c_ptr + c_idx).to(tl.float32) if C_IS_TENSOR else c_scalar

            tl.store(sq_ptr + row, sq_sum)
            tl.store(u_ptr + row, tl.sqrt(1.0 + c * sq_sum))

    @triton.jit
    def _add_scaled_row_kernel(
        dst_ptr,
        src_ptr,
        coeff_ptr,
        u_ptr,
        scale_ptr,
        num_rows,
        dim,
        scale_scalar,
        SCALE_IS_TENSOR: tl.constexpr,
        DIV_U: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_d = (tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        mask_m = offs_m < num_rows
        mask = mask_m[:, None] & (offs_d[None, :] < dim)
        ptrs = offs_m[:, None] * dim + offs_d[None, :]

        mult = tl.load(scale_ptr).to(tl.float32) if SCALE_IS_TENSOR else scale_scalar
        coeff = tl.load(coeff_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32) * mult

        if DIV_U:
            coeff = coeff / tl.load(u_ptr + offs_m, mask = mask_m, other = 1.0).to(tl.float32)

        dst = tl.load(dst_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        src = tl.load(src_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        tl.store(dst_ptr + ptrs, (dst + coeff[:, None] * src).to(dst_ptr.dtype.element_ty), mask = mask)

    # 5. fused lorentz linear & lorentz mlr

    @triton.jit
    def _hyperplane_weight_stats_kernel(
        w_ptr,
        b_ptr,
        c_ptr,
        wn_ptr,
        ch_ptr,
        ht_ptr,
        dim_out,
        dim_in,
        c_scalar,
        max_angle,
        eps,
        HAS_BIAS: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_o = (pid * BLOCK_O + tl.arange(0, BLOCK_O)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_o = offs_o < dim_out
            mask = mask_o[:, None] & (offs_d[None, :] < dim_in)

            w = tl.load(w_ptr + offs_o[:, None] * dim_in + offs_d[None, :], mask = mask, other = 0.0).to(tl.float32)
            weight_norm = tl.sqrt(tl.sum(w * w, axis = 1) + eps * eps)
            tl.store(wn_ptr + offs_o, weight_norm, mask = mask_o)

            if HAS_BIAS:
                b = tl.load(b_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                _, angle_sq, eff_bias = _clamped_angle_stats(b, c, max_angle)
                tl.store(ch_ptr + offs_o, _cosh_sqrt(angle_sq), mask = mask_o)
                tl.store(ht_ptr + offs_o, weight_norm * eff_bias * _sinh_over_sqrt(angle_sq), mask = mask_o)
        else:
            out_idx = pid.to(tl.int64)
            if out_idx >= dim_out:
                return

            base = out_idx * dim_in
            w_sq = tl.zeros((), dtype = tl.float32)

            for start in range(0, dim_in, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                w = tl.load(w_ptr + base + offs_d, mask = offs_d < dim_in, other = 0.0).to(tl.float32)
                w_sq += tl.sum(w * w, axis = 0)

            weight_norm = tl.sqrt(w_sq + eps * eps)
            tl.store(wn_ptr + out_idx, weight_norm)

            if HAS_BIAS:
                b = tl.load(b_ptr + out_idx).to(tl.float32)
                _, angle_sq, eff_bias = _clamped_angle_stats(b, c, max_angle)
                tl.store(ch_ptr + out_idx, _cosh_sqrt(angle_sq))
                tl.store(ht_ptr + out_idx, weight_norm * eff_bias * _sinh_over_sqrt(angle_sq))

    @triton.jit
    def _lorentz_linear_fwd_kernel(
        dot_ptr,
        tx_ptr,
        wn_ptr,
        ch_ptr,
        ht_ptr,
        c_ptr,
        out_ptr,
        inner_ptr,
        M,
        N,
        c_scalar,
        HAS_BIAS: tl.constexpr,
        IS_MLR: tl.constexpr,
        SAVE_INNER: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = offs_m[:, None] * N + offs_n[None, :]

        inner = tl.load(dot_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

        if HAS_BIAS:
            tx = tl.load(tx_ptr + offs_m, mask = mask_m, other = 1.0).to(tl.float32)[:, None]
            ch = tl.load(ch_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
            ht = tl.load(ht_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
            inner = inner * ch + tx * ht

        if SAVE_INNER:
            tl.store(inner_ptr + ptrs, inner, mask = mask)

        out = inner

        if IS_MLR:
            c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
            weight_norm = tl.load(wn_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
            v = inner / weight_norm
            out = inner * _asinh_over_sqrt(c * v * v)

        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _lorentz_linear_bwd_kernel(
        grad_out_ptr,
        inner_ptr,
        tx_ptr,
        wn_ptr,
        ch_ptr,
        ht_ptr,
        c_ptr,
        gdot_ptr,
        gtx_ptr,
        ght_ptr,
        gwn_ptr,
        dc_ptr,
        M,
        N,
        tiles_n,
        c_scalar,
        HAS_BIAS: tl.constexpr,
        IS_MLR: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        NEED_C: tl.constexpr,
        WANT_TX: tl.constexpr,
        WANT_HT: tl.constexpr,
        WANT_WN: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = offs_m[:, None] * N + offs_n[None, :]

        grad_out = tl.load(grad_out_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        g_inner = grad_out

        if IS_MLR:
            c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
            inner = tl.load(inner_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            wn_vec = tl.load(wn_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)
            v = inner / wn_vec[None, :]
            v2 = v * v
            u = c * v2
            inv_r = libdevice.rsqrt(1.0 + u)
            g_inner = grad_out * inv_r

            if WANT_WN or NEED_C:
                deriv = _asinh_over_sqrt_deriv(u, _asinh_over_sqrt(u), inv_r)
                term = tl.where(mask, grad_out * inner * deriv * v2, 0.0)

                if NEED_C:
                    tl.store(dc_ptr + pid_m * tiles_n + pid_n, tl.sum(term))

                if WANT_WN:
                    gwn_tile = tl.sum(term, axis = 0) * (-2.0 * c / wn_vec)
                    tl.atomic_add(gwn_ptr + offs_n, gwn_tile, mask = mask_n)

        if HAS_BIAS:
            ch = tl.load(ch_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
            gdot = g_inner * ch
        else:
            gdot = g_inner

        tl.store(gdot_ptr + ptrs, gdot.to(gdot_ptr.dtype.element_ty), mask = mask)

        if WANT_TX:
            ht = tl.load(ht_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
            tl.atomic_add(gtx_ptr + offs_m, tl.sum(tl.where(mask, g_inner * ht, 0.0), axis = 1), mask = mask_m)

        if WANT_HT:
            tx = tl.load(tx_ptr + offs_m, mask = mask_m, other = 1.0).to(tl.float32)[:, None]
            tl.atomic_add(ght_ptr + offs_n, tl.sum(tl.where(mask, g_inner * tx, 0.0), axis = 0), mask = mask_n)

    @triton.jit
    def _lorentz_weight_finalize_kernel(
        gw_ptr,
        w_ptr,
        b_ptr,
        wn_ptr,
        ch_ptr,
        ght_ptr,
        gwn_ptr,
        c_ptr,
        gb_ptr,
        dc_ptr,
        dim_out,
        dim_in,
        c_scalar,
        max_angle,
        HAS_BIAS: tl.constexpr,
        C_IS_TENSOR: tl.constexpr,
        NEED_W: tl.constexpr,
        NEED_B: tl.constexpr,
        NEED_C: tl.constexpr,
        HAS_GWN: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_o = (pid * BLOCK_O + tl.arange(0, BLOCK_O)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_o = offs_o < dim_out
            mask = mask_o[:, None] & (offs_d[None, :] < dim_in)
            ptrs = offs_o[:, None] * dim_in + offs_d[None, :]

            weight_norm = tl.load(wn_ptr + offs_o, mask = mask_o, other = 1.0).to(tl.float32)
            if HAS_GWN:
                g_wn = tl.load(gwn_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
            else:
                g_wn = tl.zeros([BLOCK_O], dtype = tl.float32)

            gw = tl.load(gw_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            w = tl.load(w_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            if HAS_BIAS:
                b = tl.load(b_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                ch = tl.load(ch_ptr + offs_o, mask = mask_o, other = 1.0).to(tl.float32)
                g_ht = tl.load(ght_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                clamped, angle_sq, eff_bias = _clamped_angle_stats(b, c, max_angle)
                sh_over = _sinh_over_sqrt(angle_sq)
                g_wn = g_wn + g_ht * eff_bias * sh_over

                if NEED_B or NEED_C:
                    g_ch = tl.sum(gw * w, axis = 1) / ch
                    g_u = 0.5 * g_ch * sh_over + g_ht * weight_norm * eff_bias * _sinh_over_sqrt_deriv(angle_sq)

                    if NEED_B:
                        gb = tl.where(clamped, 0.0, g_ht * weight_norm * sh_over + g_u * (2.0 * c * b))
                        tl.store(gb_ptr + offs_o, gb.to(gb_ptr.dtype.element_ty), mask = mask_o)

                    if NEED_C:
                        safe_c = tl.where(clamped, c, 1.0)
                        dc_clamped = g_ht * weight_norm * sh_over * (-0.5 * eff_bias / safe_c)
                        dc = tl.where(clamped, dc_clamped, g_u * (b * b))
                        tl.store(dc_ptr + pid, tl.sum(tl.where(mask_o, dc, 0.0), axis = 0))

            if NEED_W:
                updated_gw = gw + (g_wn / weight_norm)[:, None] * w
                tl.store(gw_ptr + ptrs, updated_gw.to(gw_ptr.dtype.element_ty), mask = mask)
        else:
            out_idx = pid.to(tl.int64)
            if out_idx >= dim_out:
                return

            base = out_idx * dim_in
            weight_norm = tl.load(wn_ptr + out_idx).to(tl.float32)
            g_wn = tl.load(gwn_ptr + out_idx).to(tl.float32) if HAS_GWN else 0.0

            if HAS_BIAS:
                b = tl.load(b_ptr + out_idx).to(tl.float32)
                ch = tl.load(ch_ptr + out_idx).to(tl.float32)
                g_ht = tl.load(ght_ptr + out_idx).to(tl.float32)
                clamped, angle_sq, eff_bias = _clamped_angle_stats(b, c, max_angle)
                sh_over = _sinh_over_sqrt(angle_sq)
                g_wn = g_wn + g_ht * eff_bias * sh_over

                if NEED_B or NEED_C:
                    dot_ww = tl.zeros((), dtype = tl.float32)

                    for start in range(0, dim_in, BLOCK_D):
                        offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                        mask = offs_d < dim_in
                        gw_blk = tl.load(gw_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                        w_blk = tl.load(w_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                        dot_ww += tl.sum(gw_blk * w_blk, axis = 0)

                    g_u = 0.5 * (dot_ww / ch) * sh_over + g_ht * weight_norm * eff_bias * _sinh_over_sqrt_deriv(angle_sq)

                    if NEED_B:
                        gb = tl.where(clamped, 0.0, g_ht * weight_norm * sh_over + g_u * (2.0 * c * b))
                        tl.store(gb_ptr + out_idx, gb.to(gb_ptr.dtype.element_ty))

                    if NEED_C:
                        safe_c = tl.where(clamped, c, 1.0)
                        dc_clamped = g_ht * weight_norm * sh_over * (-0.5 * eff_bias / safe_c)
                        dc = tl.where(clamped, dc_clamped, g_u * (b * b))
                        tl.store(dc_ptr + pid, dc)

            if NEED_W:
                coeff = g_wn / weight_norm

                for start in range(0, dim_in, BLOCK_D):
                    offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                    mask = offs_d < dim_in
                    gw = tl.load(gw_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                    w = tl.load(w_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                    tl.store(gw_ptr + base + offs_d, (gw + coeff * w).to(gw_ptr.dtype.element_ty), mask = mask)

    # 6. fused geodesic antipodal linear & antipodal minkowski sim

    @triton.jit
    def _antipodal_mm_fwd_kernel(
        x_ptr,
        y_ptr,
        x_sq_ptr,
        y_sq_ptr,
        u_x_ptr,
        u_y_ptr,
        c_ptr,
        scale_ptr,
        bias_ptr,
        out_ptr,
        dot_ptr,
        M,
        N,
        K,
        c_scalar,
        eps,
        input_scale,
        base_out_scale,
        C_IS_TENSOR: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_CURV_SCALE: tl.constexpr,
        SAVE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)

        for k in range(0, K, BLOCK_K):
            k_offs = k + offs_k
            mask_k = k_offs[None, :] < K
            a = tl.load(x_ptr + offs_m[:, None] * K + k_offs[None, :], mask = mask_m[:, None] & mask_k, other = 0.0)
            b = tl.load(y_ptr + offs_n[:, None] * K + k_offs[None, :], mask = mask_n[:, None] & mask_k, other = 0.0)
            acc = tl.dot(a, tl.trans(b), acc)

        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = offs_m[:, None] * N + offs_n[None, :]

        if SAVE_DOT:
            tl.store(dot_ptr + ptrs, acc, mask = mask)

        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        x_sq = tl.load(x_sq_ptr + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + offs_n, mask = mask_n, other = 0.0)[None, :]
        u_x  = tl.load(u_x_ptr + offs_m, mask = mask_m, other = 1.0)[:, None]
        u_y  = tl.load(u_y_ptr + offs_n, mask = mask_n, other = 1.0)[None, :]

        out = _antipodal_score(acc, x_sq, y_sq, u_x, u_y, c, eps, input_scale, base_out_scale, APPLY_CURV_SCALE)

        if HAS_SCALE:
            out = out * tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]

        if HAS_BIAS:
            out = out + tl.load(bias_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]

        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _antipodal_epilogue_fwd_kernel(
        dot_ptr,
        x_sq_ptr,
        y_sq_ptr,
        u_x_ptr,
        u_y_ptr,
        c_ptr,
        scale_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        c_scalar,
        eps,
        input_scale,
        base_out_scale,
        C_IS_TENSOR: tl.constexpr,
        C_PER_BATCH: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_CURV_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        pid_b = tl.program_id(2).to(tl.int64)
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = (pid_b * M + offs_m[:, None]) * N + offs_n[None, :]

        c = tl.load(c_ptr + (pid_b if C_PER_BATCH else 0)).to(tl.float32) if C_IS_TENSOR else c_scalar
        dot = tl.load(dot_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]
        u_x  = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
        u_y  = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]

        out = _antipodal_score(dot, x_sq, y_sq, u_x, u_y, c, eps, input_scale, base_out_scale, APPLY_CURV_SCALE)

        if HAS_SCALE:
            out = out * tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]

        if HAS_BIAS:
            out = out + tl.load(bias_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]

        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _antipodal_bwd_kernel(
        grad_out_ptr,
        dot_ptr,
        x_sq_ptr,
        y_sq_ptr,
        u_x_ptr,
        u_y_ptr,
        c_ptr,
        scale_ptr,
        gdot_ptr,
        cx_ptr,
        cy_ptr,
        gscale_ptr,
        gbias_ptr,
        dc_ptr,
        M,
        N,
        tiles_m,
        tiles_n,
        c_scalar,
        eps,
        input_scale,
        base_out_scale,
        C_IS_TENSOR: tl.constexpr,
        C_PER_BATCH: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        APPLY_CURV_SCALE: tl.constexpr,
        NEED_X: tl.constexpr,
        NEED_Y: tl.constexpr,
        NEED_SCALE: tl.constexpr,
        NEED_BIAS: tl.constexpr,
        NEED_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = (pid_b * M + offs_m[:, None]) * N + offs_n[None, :]

        c = tl.load(c_ptr + (pid_b if C_PER_BATCH else 0)).to(tl.float32) if C_IS_TENSOR else c_scalar
        grad_out = tl.load(grad_out_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        dot = tl.load(dot_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32) * input_scale

        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]
        u_x  = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
        u_y  = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]

        two_hyp = 2.0 * _minkowski_hyp(x_sq, y_sq, u_x, u_y, c)
        two_dot = 2.0 * dot
        raw_p = two_hyp + two_dot
        raw_m = two_hyp - two_dot

        sp = tl.maximum(raw_p, 0.0) + eps
        sm = tl.maximum(raw_m, 0.0) + eps
        dp = tl.sqrt(sp)
        dm = tl.sqrt(sm)
        up = 0.25 * c * sp
        um = 0.25 * c * sm
        inv_rp = libdevice.rsqrt(1.0 + up)
        inv_rm = libdevice.rsqrt(1.0 + um)

        mult = (base_out_scale * tl.sqrt(1.0 + 0.5 * c)) if APPLY_CURV_SCALE else base_out_scale
        sc = tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :] if HAS_SCALE else 1.0
        g_sim = grad_out * sc * mult

        gp = tl.where(raw_p > 0.0, inv_rp / dp, 0.0)
        gm = tl.where(raw_m > 0.0, inv_rm / dm, 0.0)
        g_hyp = tl.where(mask, g_sim * (gp - gm), 0.0)

        gdot = g_sim * (gp + gm) * input_scale
        tl.store(gdot_ptr + ptrs, gdot.to(gdot_ptr.dtype.element_ty), mask = mask)

        if NEED_X:
            tl.atomic_add(cx_ptr + pid_b * M + offs_m, tl.sum(g_hyp * u_y, axis = 1), mask = mask_m)

        if NEED_Y:
            tl.atomic_add(cy_ptr + pid_b * N + offs_n, tl.sum(g_hyp * u_x, axis = 0), mask = mask_n)

        if NEED_BIAS:
            tl.atomic_add(gbias_ptr + offs_n, tl.sum(tl.where(mask, grad_out, 0.0), axis = 0), mask = mask_n)

        if NEED_SCALE or NEED_C:
            ap = _asinh_over_sqrt(up)
            am = _asinh_over_sqrt(um)

            if NEED_SCALE or (NEED_C and APPLY_CURV_SCALE):
                sim = dp * ap - dm * am

                if NEED_SCALE:
                    gscale_tile = tl.sum(tl.where(mask, grad_out * mult * sim, 0.0), axis = 0)
                    tl.atomic_add(gscale_ptr + offs_n, gscale_tile, mask = mask_n)

            if NEED_C:
                d_pos = dp * dp * dp * _asinh_over_sqrt_deriv(up, ap, inv_rp)
                d_neg = dm * dm * dm * _asinh_over_sqrt_deriv(um, am, inv_rm)
                dd_dc = 0.25 * (d_pos - d_neg)
                dc_tile = g_hyp * _minkowski_dhyp_dc(x_sq, y_sq, u_x, u_y) + g_sim * dd_dc

                if APPLY_CURV_SCALE:
                    dc_tile = dc_tile + g_sim * sim * (0.25 / (1.0 + 0.5 * c))

                tile_idx = (pid_b * tiles_m + pid_m) * tiles_n + pid_n
                tl.store(dc_ptr + tile_idx, tl.sum(tl.where(mask, dc_tile, 0.0)))

# autograd functions

class _TritonRadialFn(Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        curvature: Tensor | None,
        curvature_scalar: float,
        mode: int,
        max_norm: float,
        eps: float
    ):
        x_flat, unpack = pack_with_inverse(x.contiguous(), '* d')
        num_rows, dim = shape(x_flat, 'n d')
        block_m, block_d, single_pass = row_tile_config(dim)

        curv_spec = scalar_spec(curvature, curvature_scalar, x_flat.device)
        out_flat = torch.empty_like(x_flat)

        _radial_fwd_kernel[(ceil_div(num_rows, block_m),)](
            x_flat,
            curv_spec.buf,
            out_flat,
            num_rows,
            dim,
            curv_spec.scalar,
            max_norm,
            eps,
            MODE = mode,
            C_IS_TENSOR = curv_spec.is_tensor,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        ctx.save_for_backward(x, curvature, curv_spec.buf)
        ctx.unpack = unpack
        ctx.curv_spec = curv_spec
        ctx.mode = mode
        ctx.max_norm = max_norm
        ctx.eps = eps

        return unpack(out_flat)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, curvature, curv_buf = ctx.saved_tensors

        if torch.is_grad_enabled():
            return radial_double_backward(
                x,
                curvature,
                ctx.curv_spec.scalar,
                ctx.mode,
                ctx.max_norm,
                ctx.eps,
                grad_out,
                ctx.needs_input_grad
            )

        x_flat, _ = pack_with_inverse(x.contiguous(), '* d')
        grad_out_flat, _ = pack_with_inverse(grad_out.contiguous(), '* d')
        num_rows, dim = shape(x_flat, 'n d')
        device = x_flat.device
        block_m, block_d, single_pass = row_tile_config(dim)

        need_x, need_c_in = ctx.needs_input_grad[:2]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_x_flat = torch.empty_like(x_flat)
        num_blocks = ceil_div(num_rows, block_m)
        dc_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        _radial_bwd_kernel[(num_blocks,)](
            grad_out_flat,
            x_flat,
            curv_buf,
            grad_x_flat,
            dc_blocks,
            num_rows,
            dim,
            ctx.curv_spec.scalar,
            ctx.max_norm,
            ctx.eps,
            MODE = ctx.mode,
            C_IS_TENSOR = ctx.curv_spec.is_tensor,
            NEED_C = need_c,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        grad_x = ctx.unpack(grad_x_flat) if need_x else None
        grad_c = ctx.curv_spec.restore_grad(dc_blocks.sum()) if need_c else None

        return grad_x, grad_c, None, None, None, None

class _TritonFeatureScalingFn(Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        scale_logit: Tensor,
        curvature: Tensor | None,
        curvature_scalar: float,
        atanh_alpha: float,
        eps: float,
        min_curvature: float,
        apply_expmap: bool,
        max_norm: float
    ):
        x_flat, unpack = pack_with_inverse(x.contiguous(), '* d')
        num_rows, dim = shape(x_flat, 'n d')
        device = x_flat.device
        block_m, block_d, single_pass = row_tile_config(dim)

        logit_spec = scalar_spec(scale_logit, 0., device)
        curv_spec = scalar_spec(curvature, curvature_scalar, device)
        out_flat = torch.empty_like(x_flat)

        _feature_scaling_fwd_kernel[(ceil_div(num_rows, block_m),)](
            x_flat,
            logit_spec.buf,
            curv_spec.buf,
            out_flat,
            num_rows,
            dim,
            curv_spec.scalar,
            atanh_alpha,
            eps,
            min_curvature,
            max_norm,
            DO_EXPMAP = apply_expmap,
            C_IS_TENSOR = curv_spec.is_tensor,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        ctx.save_for_backward(x, scale_logit, curvature, logit_spec.buf, curv_spec.buf)
        ctx.unpack = unpack
        ctx.logit_spec = logit_spec
        ctx.curv_spec = curv_spec
        ctx.atanh_alpha = atanh_alpha
        ctx.eps = eps
        ctx.min_curvature = min_curvature
        ctx.apply_expmap = apply_expmap
        ctx.max_norm = max_norm

        return unpack(out_flat)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, scale_logit, curvature, logit_buf, curv_buf = ctx.saved_tensors

        if torch.is_grad_enabled():
            return feature_scaling_double_backward(
                x,
                scale_logit,
                curvature,
                ctx.curv_spec.scalar,
                ctx.atanh_alpha,
                ctx.eps,
                ctx.min_curvature,
                ctx.apply_expmap,
                ctx.max_norm,
                grad_out,
                ctx.needs_input_grad
            )

        x_flat, _ = pack_with_inverse(x.contiguous(), '* d')
        grad_out_flat, _ = pack_with_inverse(grad_out.contiguous(), '* d')
        num_rows, dim = shape(x_flat, 'n d')
        device = x_flat.device
        block_m, block_d, single_pass = row_tile_config(dim)

        need_x, need_logit, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_x_flat = torch.empty_like(x_flat)
        num_blocks = ceil_div(num_rows, block_m)
        dlogit_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_logit else dummy_buf(device)
        dc_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        _feature_scaling_bwd_kernel[(num_blocks,)](
            grad_out_flat,
            x_flat,
            logit_buf,
            curv_buf,
            grad_x_flat,
            dlogit_blocks,
            dc_blocks,
            num_rows,
            dim,
            ctx.curv_spec.scalar,
            ctx.atanh_alpha,
            ctx.eps,
            ctx.min_curvature,
            ctx.max_norm,
            DO_EXPMAP = ctx.apply_expmap,
            C_IS_TENSOR = ctx.curv_spec.is_tensor,
            NEED_LOGIT = need_logit,
            NEED_C = need_c,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        grad_x = ctx.unpack(grad_x_flat) if need_x else None
        grad_logit = ctx.logit_spec.restore_grad(dlogit_blocks.sum()) if need_logit else None
        grad_c = ctx.curv_spec.restore_grad(dc_blocks.sum()) if need_c else None

        return grad_x, grad_logit, grad_c, None, None, None, None, None, None

class _TritonLorentzLerpFn(Function):
    @staticmethod
    def forward(
        ctx,
        start: Tensor,
        end: Tensor,
        weight: Tensor | None,
        curvature: Tensor | None,
        weight_scalar: float,
        curvature_scalar: float
    ):
        start_flat, unpack = pack_with_inverse(start.contiguous(), '* d')
        end_flat, _ = pack_with_inverse(end.contiguous(), '* d')
        num_rows, dim = shape(start_flat, 'n d')
        device = start_flat.device
        block_m, block_d, single_pass = row_tile_config(dim)

        weight_spec = scalar_spec(weight, weight_scalar, device)
        curv_spec = scalar_spec(curvature, curvature_scalar, device)
        out_flat = torch.empty_like(start_flat)

        _lorentz_lerp_fwd_kernel[(ceil_div(num_rows, block_m),)](
            start_flat,
            end_flat,
            weight_spec.buf,
            curv_spec.buf,
            out_flat,
            num_rows,
            dim,
            weight_spec.scalar,
            curv_spec.scalar,
            W_IS_TENSOR = weight_spec.is_tensor,
            C_IS_TENSOR = curv_spec.is_tensor,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        ctx.save_for_backward(start, end, weight, curvature, weight_spec.buf, curv_spec.buf)
        ctx.unpack = unpack
        ctx.weight_spec = weight_spec
        ctx.curv_spec = curv_spec

        return unpack(out_flat)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        start, end, weight, curvature, weight_buf, curv_buf = ctx.saved_tensors

        if torch.is_grad_enabled():
            return lorentz_lerp_double_backward(
                start,
                end,
                weight,
                curvature,
                ctx.weight_spec.scalar,
                ctx.curv_spec.scalar,
                grad_out,
                ctx.needs_input_grad
            )

        start_flat, _ = pack_with_inverse(start.contiguous(), '* d')
        end_flat, _ = pack_with_inverse(end.contiguous(), '* d')
        grad_out_flat, _ = pack_with_inverse(grad_out.contiguous(), '* d')
        num_rows, dim = shape(start_flat, 'n d')
        device = start_flat.device
        dtype = start_flat.dtype
        block_m, block_d, single_pass = row_tile_config(dim)

        need_start, need_end, need_w_in, need_c_in = ctx.needs_input_grad[:4]
        need_w = ctx.weight_spec.is_tensor and need_w_in
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_start_flat = torch.empty_like(start_flat) if need_start else dummy_buf(device, dtype)
        grad_end_flat = torch.empty_like(end_flat) if need_end else dummy_buf(device, dtype)
        num_blocks = ceil_div(num_rows, block_m)
        dw_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_w else dummy_buf(device)
        dc_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        _lorentz_lerp_bwd_kernel[(num_blocks,)](
            grad_out_flat,
            start_flat,
            end_flat,
            weight_buf,
            curv_buf,
            grad_start_flat,
            grad_end_flat,
            dw_blocks,
            dc_blocks,
            num_rows,
            dim,
            ctx.weight_spec.scalar,
            ctx.curv_spec.scalar,
            W_IS_TENSOR = ctx.weight_spec.is_tensor,
            C_IS_TENSOR = ctx.curv_spec.is_tensor,
            NEED_A = need_start,
            NEED_B = need_end,
            NEED_W = need_w,
            NEED_C = need_c,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        grad_start = ctx.unpack(grad_start_flat) if need_start else None
        grad_end = ctx.unpack(grad_end_flat) if need_end else None
        grad_w = ctx.weight_spec.restore_grad(dw_blocks.sum()) if need_w else None
        grad_c = ctx.curv_spec.restore_grad(dc_blocks.sum()) if need_c else None

        return grad_start, grad_end, grad_w, grad_c, None, None

class _TritonLorentzDistFn(Function):
    @staticmethod
    def forward(
        ctx,
        first: Tensor,
        second: Tensor,
        curvature: Tensor | None,
        curvature_scalar: float,
        eps: float
    ):
        first_flat, unpack = pack_with_inverse(first.contiguous(), '* d')
        second_flat, _ = pack_with_inverse(second.contiguous(), '* d')
        num_rows, dim = shape(first_flat, 'n d')
        block_m, block_d, single_pass = row_tile_config(dim)

        curv_spec = scalar_spec(curvature, curvature_scalar, first_flat.device)
        out = first_flat.new_empty(num_rows)

        _lorentz_dist_fwd_kernel[(ceil_div(num_rows, block_m),)](
            first_flat,
            second_flat,
            curv_spec.buf,
            out,
            num_rows,
            dim,
            curv_spec.scalar,
            eps,
            C_IS_TENSOR = curv_spec.is_tensor,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        ctx.save_for_backward(first, second, curvature, curv_spec.buf)
        ctx.unpack = unpack
        ctx.curv_spec = curv_spec
        ctx.eps = eps

        return unpack(out, '*')

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        first, second, curvature, curv_buf = ctx.saved_tensors

        if torch.is_grad_enabled():
            return lorentz_dist_double_backward(
                first,
                second,
                curvature,
                ctx.curv_spec.scalar,
                ctx.eps,
                grad_out,
                ctx.needs_input_grad
            )

        first_flat, _ = pack_with_inverse(first.contiguous(), '* d')
        second_flat, _ = pack_with_inverse(second.contiguous(), '* d')
        grad_out_flat = rearrange(grad_out.contiguous(), '... -> (...)')
        num_rows, dim = shape(first_flat, 'n d')
        device = first_flat.device
        dtype = first_flat.dtype
        block_m, block_d, single_pass = row_tile_config(dim)

        need_first, need_second, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_first_flat = torch.empty_like(first_flat) if need_first else dummy_buf(device, dtype)
        grad_second_flat = torch.empty_like(second_flat) if need_second else dummy_buf(device, dtype)
        num_blocks = ceil_div(num_rows, block_m)
        dc_blocks = torch.empty(num_blocks, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        _lorentz_dist_bwd_kernel[(num_blocks,)](
            grad_out_flat,
            first_flat,
            second_flat,
            curv_buf,
            grad_first_flat,
            grad_second_flat,
            dc_blocks,
            num_rows,
            dim,
            ctx.curv_spec.scalar,
            ctx.eps,
            C_IS_TENSOR = ctx.curv_spec.is_tensor,
            NEED_A = need_first,
            NEED_B = need_second,
            NEED_C = need_c,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        grad_first = ctx.unpack(grad_first_flat) if need_first else None
        grad_second = ctx.unpack(grad_second_flat) if need_second else None
        grad_c = ctx.curv_spec.restore_grad(dc_blocks.sum()) if need_c else None

        return grad_first, grad_second, grad_c, None, None

class _TritonLorentzLinearFn(Function):
    @staticmethod
    def forward(
        ctx,
        point: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        curvature: Tensor | None,
        curvature_scalar: float,
        is_mlr: bool,
        max_angle: float,
        eps: float
    ):
        x_flat, unpack = pack_with_inverse(point.contiguous(), '* d')
        weight_c = weight.contiguous()
        num_rows, dim_in = shape(x_flat, 'n d')
        dim_out = weight_c.shape[0]
        device = x_flat.device
        dtype = x_flat.dtype

        has_bias = exists(bias)
        bias_c = bias.contiguous() if has_bias else dummy_buf(device, dtype)
        curv_spec = scalar_spec(curvature, curvature_scalar, device)
        block_m, block_d, single_pass = row_tile_config(dim_in)

        if has_bias:
            x_sq = torch.empty(num_rows, device = device, dtype = torch.float32)
            t_x = torch.empty(num_rows, device = device, dtype = torch.float32)

            _row_sq_time_kernel[(ceil_div(num_rows, block_m),)](
                x_flat,
                curv_spec.buf,
                x_sq,
                t_x,
                num_rows,
                dim_in,
                num_rows,
                curv_spec.scalar,
                1.0,
                C_IS_TENSOR = curv_spec.is_tensor,
                C_PER_BATCH = False,
                SINGLE_PASS = single_pass,
                BLOCK_M = block_m,
                BLOCK_D = block_d
            )
        else:
            x_sq = dummy_buf(device)
            t_x = dummy_buf(device)

        weight_norm = torch.empty(dim_out, device = device, dtype = torch.float32)
        cosh_angle = torch.empty(dim_out, device = device, dtype = torch.float32) if has_bias else dummy_buf(device)
        hyperplane_time = torch.empty(dim_out, device = device, dtype = torch.float32) if has_bias else dummy_buf(device)

        _hyperplane_weight_stats_kernel[(ceil_div(dim_out, block_m),)](
            weight_c,
            bias_c,
            curv_spec.buf,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            dim_out,
            dim_in,
            curv_spec.scalar,
            max_angle,
            eps,
            HAS_BIAS = has_bias,
            C_IS_TENSOR = curv_spec.is_tensor,
            SINGLE_PASS = single_pass,
            BLOCK_O = block_m,
            BLOCK_D = block_d
        )

        dot = torch.mm(x_flat, weight_c.t())
        save_inner = is_mlr and any(ctx.needs_input_grad)
        inner_buf = torch.empty((num_rows, dim_out), device = device, dtype = torch.float32) if save_inner else dummy_buf(device)

        # updates dot in-place with hyperplane inner / mlr output

        _lorentz_linear_fwd_kernel[(ceil_div(num_rows, 64), ceil_div(dim_out, 64))](
            dot,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_spec.buf,
            dot,
            inner_buf,
            num_rows,
            dim_out,
            curv_spec.scalar,
            HAS_BIAS = has_bias,
            IS_MLR = is_mlr,
            SAVE_INNER = save_inner,
            C_IS_TENSOR = curv_spec.is_tensor,
            BLOCK_M = 64,
            BLOCK_N = 64
        )

        ctx.save_for_backward(
            point,
            weight,
            bias,
            curvature,
            x_sq,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_spec.buf,
            inner_buf
        )
        ctx.unpack = unpack
        ctx.has_bias = has_bias
        ctx.is_mlr = is_mlr
        ctx.curv_spec = curv_spec
        ctx.max_angle = max_angle
        ctx.eps = eps

        return unpack(dot, '* d')

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (
            point,
            weight,
            bias,
            curvature,
            x_sq,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_buf,
            inner_buf
        ) = ctx.saved_tensors

        if torch.is_grad_enabled():
            return lorentz_linear_double_backward(
                point,
                weight,
                bias,
                curvature,
                ctx.curv_spec.scalar,
                ctx.is_mlr,
                ctx.max_angle,
                ctx.eps,
                grad_out,
                ctx.needs_input_grad
            )

        x_flat, _ = pack_with_inverse(point.contiguous(), '* d')
        grad_out_flat, _ = pack_with_inverse(grad_out.contiguous(), '* d')
        weight_c = weight.contiguous()
        num_rows, dim_in = shape(x_flat, 'n d')
        dim_out = weight_c.shape[0]
        device = x_flat.device
        dtype = x_flat.dtype

        bias_c = bias.contiguous() if ctx.has_bias else dummy_buf(device, dtype)

        need_x, need_w, need_b_in, need_c_in = ctx.needs_input_grad[:4]
        need_b = ctx.has_bias and need_b_in
        need_c = ctx.curv_spec.is_tensor and need_c_in
        need_mlr_c = ctx.is_mlr and need_c

        want_tx = ctx.has_bias and (need_x or need_c)
        want_ht = ctx.has_bias and (need_w or need_b or need_c)
        want_wn = ctx.is_mlr and need_w

        gdot = torch.empty_like(grad_out_flat)
        gtx = torch.zeros(num_rows, device = device, dtype = torch.float32) if want_tx else dummy_buf(device)
        ght = torch.zeros(dim_out, device = device, dtype = torch.float32) if want_ht else dummy_buf(device)
        gwn = torch.zeros(dim_out, device = device, dtype = torch.float32) if want_wn else dummy_buf(device)

        tiles_m = ceil_div(num_rows, 64)
        tiles_n = ceil_div(dim_out, 64)
        dc_mlr = torch.empty(tiles_m * tiles_n, device = device, dtype = torch.float32) if need_mlr_c else dummy_buf(device)

        _lorentz_linear_bwd_kernel[(tiles_m, tiles_n)](
            grad_out_flat,
            inner_buf,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_buf,
            gdot,
            gtx,
            ght,
            gwn,
            dc_mlr,
            num_rows,
            dim_out,
            tiles_n,
            ctx.curv_spec.scalar,
            HAS_BIAS = ctx.has_bias,
            IS_MLR = ctx.is_mlr,
            C_IS_TENSOR = ctx.curv_spec.is_tensor,
            NEED_C = need_mlr_c,
            WANT_TX = want_tx,
            WANT_HT = want_ht,
            WANT_WN = want_wn,
            BLOCK_M = 64,
            BLOCK_N = 64
        )

        grad_x = None

        if need_x:
            grad_x_flat = torch.mm(gdot, weight_c)

            if ctx.has_bias:
                _add_scaled_row_kernel[(ceil_div(num_rows, 32), ceil_div(dim_in, 64))](
                    grad_x_flat,
                    x_flat,
                    gtx,
                    t_x,
                    curv_buf,
                    num_rows,
                    dim_in,
                    ctx.curv_spec.scalar,
                    SCALE_IS_TENSOR = ctx.curv_spec.is_tensor,
                    DIV_U = True,
                    BLOCK_M = 32,
                    BLOCK_D = 64
                )

            grad_x = ctx.unpack(grad_x_flat)

        grad_w = None
        grad_b = None
        dc_bias = None

        if need_w or (ctx.has_bias and (need_b or need_c)):
            grad_w_flat = torch.mm(gdot.t(), x_flat)

            if ctx.has_bias or want_wn:
                need_bias_c = ctx.has_bias and need_c
                block_o, block_d, single_pass = row_tile_config(dim_in)
                num_o_blocks = ceil_div(dim_out, block_o)

                grad_b_buf = torch.empty(dim_out, device = device, dtype = dtype) if need_b else dummy_buf(device, dtype)
                dc_b_blocks = (
                    torch.empty(num_o_blocks, device = device, dtype = torch.float32)
                    if need_bias_c else dummy_buf(device)
                )

                _lorentz_weight_finalize_kernel[(num_o_blocks,)](
                    grad_w_flat,
                    weight_c,
                    bias_c,
                    weight_norm,
                    cosh_angle,
                    ght,
                    gwn,
                    curv_buf,
                    grad_b_buf,
                    dc_b_blocks,
                    dim_out,
                    dim_in,
                    ctx.curv_spec.scalar,
                    ctx.max_angle,
                    HAS_BIAS = ctx.has_bias,
                    C_IS_TENSOR = ctx.curv_spec.is_tensor,
                    NEED_W = need_w,
                    NEED_B = need_b,
                    NEED_C = need_bias_c,
                    HAS_GWN = want_wn,
                    SINGLE_PASS = single_pass,
                    BLOCK_O = block_o,
                    BLOCK_D = block_d
                )

                if need_b:
                    grad_b = grad_b_buf

                if need_bias_c:
                    dc_bias = dc_b_blocks.sum()

            if need_w:
                grad_w = grad_w_flat

        grad_c = None

        if need_c:
            total_c = dc_mlr.sum() if ctx.is_mlr else torch.zeros((), device = device, dtype = torch.float32)

            if ctx.has_bias:
                if exists(dc_bias):
                    total_c = total_c + dc_bias

                total_c = total_c + (0.5 * gtx * x_sq / t_x).sum()

            grad_c = ctx.curv_spec.restore_grad(total_c)

        return grad_x, grad_w, grad_b, grad_c, None, None, None, None

class _TritonAntipodalFn(Function):
    @staticmethod
    def forward(
        ctx,
        queries_3d: Tensor,
        keys_3d: Tensor,
        scale: Tensor | None,
        bias: Tensor | None,
        curvature: Tensor | None,
        curvature_scalar: float,
        curvature_per_batch: bool,
        input_scale: float,
        base_out_scale: float,
        apply_curvature_scale: bool,
        eps: float
    ):
        orig_dtype = queries_3d.dtype
        batch, m, dim = shape(queries_3d, 'b m d')
        n = keys_3d.shape[1]
        device = queries_3d.device

        queries_c = queries_3d.contiguous()
        keys_c = keys_3d.contiguous()

        curv_is_tensor = exists(curvature)
        curv_buf = rearrange(curvature.float().contiguous(), '... -> (...)') if curv_is_tensor else dummy_buf(device)

        has_scale = exists(scale)
        has_bias = exists(bias)
        scale_buf = scale.contiguous() if has_scale else dummy_buf(device, orig_dtype)
        bias_buf = bias.contiguous() if has_bias else dummy_buf(device, orig_dtype)

        block_m, block_d, single_pass = row_tile_config(dim)

        x_sq = torch.empty((batch, m), device = device, dtype = torch.float32)
        u_x = torch.empty((batch, m), device = device, dtype = torch.float32)

        _row_sq_time_kernel[(ceil_div(batch * m, block_m),)](
            queries_c,
            curv_buf,
            x_sq,
            u_x,
            batch * m,
            dim,
            m,
            curvature_scalar,
            input_scale * input_scale,
            C_IS_TENSOR = curv_is_tensor,
            C_PER_BATCH = curvature_per_batch,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        y_sq = torch.empty((batch, n), device = device, dtype = torch.float32)
        u_y = torch.empty((batch, n), device = device, dtype = torch.float32)

        _row_sq_time_kernel[(ceil_div(batch * n, block_m),)](
            keys_c,
            curv_buf,
            y_sq,
            u_y,
            batch * n,
            dim,
            n,
            curvature_scalar,
            1.0,
            C_IS_TENSOR = curv_is_tensor,
            C_PER_BATCH = curvature_per_batch,
            SINGLE_PASS = single_pass,
            BLOCK_M = block_m,
            BLOCK_D = block_d
        )

        save_dot = any(ctx.needs_input_grad)
        use_fused_tc_mm = (
            orig_dtype in (torch.float16, torch.bfloat16)
            and batch == 1
            and m >= 16
            and n >= 16
            and dim >= 16
        )

        out = torch.empty((batch, m, n), device = device, dtype = orig_dtype)

        if use_fused_tc_mm:
            dot = torch.empty((1, m, n), device = device, dtype = torch.float32) if save_dot else dummy_buf(device)

            _antipodal_mm_fwd_kernel[(ceil_div(m, 64), ceil_div(n, 64))](
                queries_c,
                keys_c,
                x_sq,
                y_sq,
                u_x,
                u_y,
                curv_buf,
                scale_buf,
                bias_buf,
                out,
                dot,
                m,
                n,
                dim,
                curvature_scalar,
                eps,
                input_scale,
                base_out_scale,
                C_IS_TENSOR = curv_is_tensor,
                HAS_SCALE = has_scale,
                HAS_BIAS = has_bias,
                APPLY_CURV_SCALE = apply_curvature_scale,
                SAVE_DOT = save_dot,
                BLOCK_M = 64,
                BLOCK_N = 64,
                BLOCK_K = 64 if dim >= 64 else 32,
                num_warps = 4,
                num_stages = 4
            )
        else:
            queries_f32 = queries_c.float() if orig_dtype != torch.float32 else queries_c
            keys_f32 = keys_c.float() if orig_dtype != torch.float32 else keys_c
            dot = batched_mm(queries_f32, keys_f32.mT).contiguous()

            _antipodal_epilogue_fwd_kernel[(ceil_div(m, 64), ceil_div(n, 64), batch)](
                dot,
                x_sq,
                y_sq,
                u_x,
                u_y,
                curv_buf,
                scale_buf,
                bias_buf,
                out,
                m,
                n,
                curvature_scalar,
                eps,
                input_scale,
                base_out_scale,
                C_IS_TENSOR = curv_is_tensor,
                C_PER_BATCH = curvature_per_batch,
                HAS_SCALE = has_scale,
                HAS_BIAS = has_bias,
                APPLY_CURV_SCALE = apply_curvature_scale,
                BLOCK_M = 64,
                BLOCK_N = 64
            )

        ctx.save_for_backward(
            queries_3d,
            keys_3d,
            scale,
            bias,
            curvature,
            dot,
            x_sq,
            y_sq,
            u_x,
            u_y,
            curv_buf
        )
        ctx.orig_dtype = orig_dtype
        ctx.use_tc_bwd = use_fused_tc_mm
        ctx.has_scale = has_scale
        ctx.has_bias = has_bias
        ctx.curv_is_tensor = curv_is_tensor
        ctx.curvature_per_batch = curvature_per_batch
        ctx.curv_shape = curvature.shape if curv_is_tensor else None
        ctx.curv_dtype = curvature.dtype if curv_is_tensor else torch.float32
        ctx.curvature_scalar = curvature_scalar
        ctx.input_scale = input_scale
        ctx.base_out_scale = base_out_scale
        ctx.apply_curvature_scale = apply_curvature_scale
        ctx.eps = eps

        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (
            queries_3d,
            keys_3d,
            scale,
            bias,
            curvature,
            dot,
            x_sq,
            y_sq,
            u_x,
            u_y,
            curv_buf
        ) = ctx.saved_tensors

        if torch.is_grad_enabled():
            return antipodal_double_backward(
                queries_3d,
                keys_3d,
                scale,
                bias,
                curvature,
                ctx.curvature_scalar,
                ctx.curvature_per_batch,
                ctx.input_scale,
                ctx.base_out_scale,
                ctx.apply_curvature_scale,
                ctx.eps,
                grad_out,
                ctx.needs_input_grad
            )

        device = queries_3d.device
        use_orig = ctx.use_tc_bwd or ctx.orig_dtype == torch.float32
        queries_bwd = queries_3d.contiguous() if use_orig else queries_3d.float().contiguous()
        keys_bwd = keys_3d.contiguous() if use_orig else keys_3d.float().contiguous()
        scale_buf = scale.contiguous() if ctx.has_scale else dummy_buf(device, ctx.orig_dtype)

        batch, m, dim = shape(queries_bwd, 'b m d')
        n = keys_bwd.shape[1]

        need_x, need_y, need_scale_in, need_bias_in, need_c_in = ctx.needs_input_grad[:5]
        need_scale = ctx.has_scale and need_scale_in
        need_bias = ctx.has_bias and need_bias_in
        need_c = ctx.curv_is_tensor and need_c_in

        gdot_dtype = ctx.orig_dtype if ctx.use_tc_bwd else torch.float32
        gdot = torch.empty((batch, m, n), device = device, dtype = gdot_dtype)

        alloc_f32 = dict(device = device, dtype = torch.float32)

        cx = torch.zeros((batch, m), **alloc_f32) if need_x else dummy_buf(device)
        cy = torch.zeros((batch, n), **alloc_f32) if need_y else dummy_buf(device)
        gscale = torch.zeros(n, **alloc_f32) if need_scale else dummy_buf(device)
        gbias = torch.zeros(n, **alloc_f32) if need_bias else dummy_buf(device)

        tiles_m = ceil_div(m, 32)
        tiles_n = ceil_div(n, 32)
        dc_tiles = torch.empty((batch, tiles_m * tiles_n), **alloc_f32) if need_c else dummy_buf(device)

        _antipodal_bwd_kernel[(tiles_m, tiles_n, batch)](
            grad_out.contiguous(),
            dot,
            x_sq,
            y_sq,
            u_x,
            u_y,
            curv_buf,
            scale_buf,
            gdot,
            cx,
            cy,
            gscale,
            gbias,
            dc_tiles,
            m,
            n,
            tiles_m,
            tiles_n,
            ctx.curvature_scalar,
            ctx.eps,
            ctx.input_scale,
            ctx.base_out_scale,
            C_IS_TENSOR = ctx.curv_is_tensor,
            C_PER_BATCH = ctx.curvature_per_batch,
            HAS_SCALE = ctx.has_scale,
            APPLY_CURV_SCALE = ctx.apply_curvature_scale,
            NEED_X = need_x,
            NEED_Y = need_y,
            NEED_SCALE = need_scale,
            NEED_BIAS = need_bias,
            NEED_C = need_c,
            BLOCK_M = 32,
            BLOCK_N = 32,
            num_warps = 4
        )

        dummy_scale = dummy_buf(device)
        grad_x = None

        if need_x:
            grad_x_buf = batched_mm(gdot, keys_bwd).contiguous()

            _add_scaled_row_kernel[(ceil_div(batch * m, 32), ceil_div(dim, 64))](
                grad_x_buf,
                queries_bwd,
                cx,
                u_x,
                dummy_scale,
                batch * m,
                dim,
                ctx.input_scale * ctx.input_scale,
                SCALE_IS_TENSOR = False,
                DIV_U = True,
                BLOCK_M = 32,
                BLOCK_D = 64
            )

            grad_x = grad_x_buf.to(ctx.orig_dtype) if grad_x_buf.dtype != ctx.orig_dtype else grad_x_buf

        grad_y = None

        if need_y:
            grad_y_buf = batched_mm(gdot.mT, queries_bwd).contiguous()

            _add_scaled_row_kernel[(ceil_div(batch * n, 32), ceil_div(dim, 64))](
                grad_y_buf,
                keys_bwd,
                cy,
                u_y,
                dummy_scale,
                batch * n,
                dim,
                1.0,
                SCALE_IS_TENSOR = False,
                DIV_U = True,
                BLOCK_M = 32,
                BLOCK_D = 64
            )

            grad_y = grad_y_buf.to(ctx.orig_dtype) if grad_y_buf.dtype != ctx.orig_dtype else grad_y_buf

        grad_scale = gscale.to(ctx.orig_dtype) if need_scale else None
        grad_bias = gbias.to(ctx.orig_dtype) if need_bias else None

        grad_c = None

        if need_c:
            reduced_c = dc_tiles.sum(dim = -1) if ctx.curvature_per_batch else dc_tiles.sum()
            grad_c = reduced_c.reshape(ctx.curv_shape).to(ctx.curv_dtype)

        return grad_x, grad_y, grad_scale, grad_bias, grad_c, None, None, None, None, None, None

# public api

def triton_clip_space_norm(
    spatial: Tensor,
    max_norm: float,
    eps: float = 1e-8
) -> Tensor:
    return _TritonRadialFn.apply(
        spatial,
        None,
        0.,
        RADIAL_CLIP_NORM,
        float(max_norm),
        float(eps)
    )

def triton_expmap0(
    tangent: Tensor,
    curvature: float | Tensor = 1.,
    max_norm: float | None = 15.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    max_norm_val = float(max_norm) if exists(max_norm) else -1.
    return _TritonRadialFn.apply(tangent, curv, curv_scalar, RADIAL_EXPMAP0, max_norm_val, 0.)

def triton_logmap0(
    point: Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _TritonRadialFn.apply(point, curv, curv_scalar, RADIAL_LOGMAP0, -1., 0.)

def triton_lorentz_to_poincare(
    point: Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _TritonRadialFn.apply(point, curv, curv_scalar, RADIAL_LORENTZ_TO_POINCARE, -1., 0.)

def triton_poincare_to_lorentz(
    poincare: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _TritonRadialFn.apply(poincare, curv, curv_scalar, RADIAL_POINCARE_TO_LORENTZ, -1., float(eps))

def triton_feature_scaling(
    features: Tensor,
    scale_logit: Tensor,
    curvature: float | Tensor = 1.,
    *,
    atanh_alpha: float,
    eps: float = 1e-5,
    min_curvature: float = 1e-4,
    apply_expmap: bool = False,
    max_norm: float | None = 15.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    max_norm_val = float(max_norm) if exists(max_norm) else -1.
    return _TritonFeatureScalingFn.apply(
        features,
        scale_logit,
        curv,
        curv_scalar,
        float(atanh_alpha),
        float(eps),
        float(min_curvature),
        bool(apply_expmap),
        max_norm_val
    )

def triton_lorentz_lerp(
    start: Tensor,
    end: Tensor,
    weight: float | Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    if start.shape != end.shape:
        start, end = torch.broadcast_tensors(start, end)

    w, w_scalar = prep_scalar(weight)
    curv, curv_scalar = prep_scalar(curvature)
    return _TritonLorentzLerpFn.apply(start, end, w, curv, w_scalar, curv_scalar)

def triton_lorentz_distance(
    first: Tensor,
    second: Tensor,
    curvature: float | Tensor = 1.,
    keepdim: bool = False,
    eps: float = 1e-6
) -> Tensor:
    if first.shape != second.shape:
        first, second = torch.broadcast_tensors(first, second)

    curv, curv_scalar = prep_scalar(curvature)
    dist = _TritonLorentzDistFn.apply(first, second, curv, curv_scalar, float(eps))

    if keepdim:
        return rearrange(dist, '... -> ... 1')

    return dist

def triton_lorentz_linear(
    point: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    curvature: float | Tensor = 1.,
    *,
    is_mlr: bool = False,
    max_angle: float = 10.,
    max_norm: float | None = None,
    eps: float = 1e-8
) -> Tensor:
    if not exists(bias) and not is_mlr:
        out = F.linear(point, weight)
        return triton_clip_space_norm(out, max_norm, eps = eps) if exists(max_norm) else out

    curv, curv_scalar = prep_scalar(curvature)
    out = _TritonLorentzLinearFn.apply(
        point,
        weight,
        bias,
        curv,
        curv_scalar,
        bool(is_mlr),
        float(max_angle),
        float(eps)
    )

    if not is_mlr and exists(max_norm):
        return triton_clip_space_norm(out, max_norm, eps = eps)

    return out

def triton_antipodal_linear(
    point: Tensor,
    weight: Tensor,
    curvature: float | Tensor = 1.,
    *,
    scale: Tensor | None = None,
    bias: Tensor | None = None,
    input_scale: float = 1.,
    base_out_scale: float = 1.,
    apply_curvature_scale: bool = False,
    eps: float = 1e-6
) -> Tensor:
    point_flat, unpack = pack_with_inverse(point, '* d')
    point_3d = rearrange(point_flat, 'm d -> 1 m d')
    weight_3d = rearrange(weight, 'n d -> 1 n d')

    curv, curv_scalar = prep_scalar(curvature)

    out_3d = _TritonAntipodalFn.apply(
        point_3d,
        weight_3d,
        scale,
        bias,
        curv,
        curv_scalar,
        False,
        float(input_scale),
        float(base_out_scale),
        bool(apply_curvature_scale),
        float(eps)
    )

    out_flat = rearrange(out_3d, '1 m n -> m n')
    return unpack(out_flat, '* n')

def triton_antipodal_minkowski_sim(
    queries: Tensor,
    keys: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6
) -> Tensor:
    if keys.ndim == 2:
        return triton_antipodal_linear(queries, keys, curvature, eps = eps)

    prefix = queries.shape[:-2]
    j, dim = keys.shape[-2:]

    queries_3d, unpack = pack_with_inverse(queries, '* i d')
    keys_3d, _ = pack_with_inverse(keys.expand(*prefix, j, dim), '* j d')
    curv, curv_scalar, curv_per_batch = broadcast_pairwise_curvature(curvature, prefix)

    out_3d = _TritonAntipodalFn.apply(
        queries_3d,
        keys_3d,
        None,
        None,
        curv,
        curv_scalar,
        curv_per_batch,
        1.,
        1.,
        False,
        float(eps)
    )

    return unpack(out_3d, '* i j')

# uniform backend aliases for hyperbolic_mlp dispatch

can_use                 = can_use_triton_hyperbolic
clip_space_norm         = triton_clip_space_norm
expmap0                 = triton_expmap0
logmap0                 = triton_logmap0
lorentz_to_poincare     = triton_lorentz_to_poincare
poincare_to_lorentz     = triton_poincare_to_lorentz
feature_scaling         = triton_feature_scaling
lorentz_lerp            = triton_lorentz_lerp
lorentz_distance        = triton_lorentz_distance
lorentz_linear          = triton_lorentz_linear
antipodal_linear        = triton_antipodal_linear
antipodal_minkowski_sim = triton_antipodal_minkowski_sim
