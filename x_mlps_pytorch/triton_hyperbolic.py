from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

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

TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

RADIAL_CLIP_NORM           = 0
RADIAL_EXPMAP0             = 1
RADIAL_LOGMAP0             = 2
RADIAL_LORENTZ_TO_POINCARE = 3
RADIAL_POINCARE_TO_LORENTZ = 4

# helpers

def exists(v):
    return v is not None

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b

def next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()

def is_triton_hyperbolic_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()

def can_use_triton_hyperbolic(*tensors: Tensor | float | None) -> bool:
    if not is_triton_hyperbolic_available():
        return False

    has_tensor = False
    for t in tensors:
        if not torch.is_tensor(t):
            continue
        if not t.is_cuda or t.numel() == 0 or t.dtype not in TRITON_DTYPES:
            return False
        has_tensor = True

    return has_tensor

def _row_tile_cfg(dim: int) -> tuple[int, int, bool]:
    if dim <= 4096:
        block_d = max(16, next_pow2(dim))
        block_m = max(1, min(32, 1024 // block_d))
        return block_m, block_d, True
    return 1, 1024, False

@lru_cache(maxsize = 8)
def _dummy_buf(device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.empty(1, device = device, dtype = dtype)

@dataclass(frozen = True)
class _ScalarSpec:
    tensor: Tensor | None
    scalar: float
    buf: Tensor
    is_tensor: bool
    shape: torch.Size | None
    dtype: torch.dtype

    def restore_grad(self, grad: Tensor) -> Tensor:
        return grad.reshape(self.shape).to(self.dtype)

def _prep_scalar(val: float | Tensor) -> tuple[Tensor | None, float]:
    return (val, 0.) if torch.is_tensor(val) else (None, float(val))

def _scalar_spec(t: Tensor | None, scalar: float, device: torch.device) -> _ScalarSpec:
    if exists(t):
        return _ScalarSpec(t, 0., t.float().contiguous().reshape(1), True, t.shape, t.dtype)
    return _ScalarSpec(None, scalar, _dummy_buf(device), False, None, torch.float32)

def _batched_mm(a: Tensor, b: Tensor) -> Tensor:
    return torch.mm(a[0], b[0]).unsqueeze(0) if a.shape[0] == 1 else torch.bmm(a, b)

def _broadcast_pairwise_curv(c: float | Tensor, prefix: tuple[int, ...], batch: int) -> tuple[Tensor | None, float, bool]:
    if not torch.is_tensor(c):
        return None, float(c), False
    if c.numel() == 1:
        return c, 0., False
    if c.ndim == len(prefix) + 2 and c.shape[-2:] == (1, 1):
        c = c.squeeze(-1).squeeze(-1)
    return c.expand(*prefix).reshape(batch), 0., True

# triton kernels

if TRITON_AVAILABLE:

    _RADIAL_CLIP_NORM           = tl.constexpr(RADIAL_CLIP_NORM)
    _RADIAL_EXPMAP0             = tl.constexpr(RADIAL_EXPMAP0)
    _RADIAL_LOGMAP0             = tl.constexpr(RADIAL_LOGMAP0)
    _RADIAL_LORENTZ_TO_POINCARE = tl.constexpr(RADIAL_LORENTZ_TO_POINCARE)
    _RADIAL_POINCARE_TO_LORENTZ = tl.constexpr(RADIAL_POINCARE_TO_LORENTZ)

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
        poly = (1.0 / 6.0) + u * ((1.0 / 60.0) + u * ((1.0 / 1680.0) + u * ((1.0 / 90720.0) + u * (1.0 / 7983360.0))))
        return tl.where(near, poly, (libdevice.cosh(r) - libdevice.sinh(r) / r) / (2.0 * safe_u))

    @triton.jit
    def _asinh_over_sqrt(u):
        near = u < 1e-4
        safe_u = tl.where(near, 1.0, u)
        r = tl.sqrt(safe_u)
        poly = 1.0 + u * ((-1.0 / 6.0) + u * ((3.0 / 40.0) + u * (-5.0 / 112.0)))
        return tl.where(near, poly, libdevice.asinh(r) / r)

    @triton.jit
    def _asinh_over_sqrt_deriv_from(u, a_val, inv_r):
        near = u < 0.1
        safe_u = tl.where(near, 1.0, u)
        poly = (-1.0 / 6.0) + u * ((3.0 / 20.0) + u * ((-15.0 / 112.0) + u * ((35.0 / 288.0) + u * ((-315.0 / 2816.0) + u * (693.0 / 6656.0)))))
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
    def _clamped_angle_stats(b, c, max_angle):
        raw_a2 = c * b * b
        max_a2 = max_angle * max_angle
        clamped = raw_a2 > max_a2
        safe_a2 = tl.where(clamped, raw_a2, 1.0)
        a2 = tl.where(clamped, max_a2, raw_a2)
        eff_b = tl.where(clamped, b * (max_angle * libdevice.rsqrt(safe_a2)), b)
        return clamped, a2, eff_b

    @triton.jit
    def _feature_scaling_expmap_bwd(c, gamma, sb, gb, max_norm):
        u = c * (gamma * gamma) * sb
        clamped = (max_norm > 0.0) & (u > max_norm * max_norm)
        safe_u, safe_c, safe_sb = tl.where(clamped, u, 1.0), tl.where(clamped, c, 1.0), tl.where(clamped, sb, 1.0)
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
        omw = 1.0 - w
        wp_raw = w * omw
        w_prod = tl.maximum(wp_raw, 0.0)
        ua, ub = tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb)
        raw_chord = 2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab)
        chord = tl.maximum(raw_chord, 0.0)
        inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)

        q = -0.5 * (omw * ga + w * gb) * inv_den * inv_den * inv_den
        g_hyp = tl.where(raw_chord > 0.0, 2.0 * q * c * w_prod, 0.0)
        dw = inv_den * (gb - ga) + tl.where(wp_raw >= 0.0, q * c * chord * (1.0 - 2.0 * w), 0.0)
        dc = q * w_prod * chord + g_hyp * _minkowski_dhyp_dc(sa, sb, ua, ub)
        return omw * inv_den, g_hyp * (ub / ua), w * inv_den, g_hyp * (ua / ub), -g_hyp, dw, dc

    @triton.jit
    def _lorentz_dist_bwd_coeffs(g, sa, sb, ab, c, eps):
        ua, ub = tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb)
        raw = 2.0 * (_minkowski_hyp(sa, sb, ua, ub, c) - ab)
        safe_sq = tl.maximum(raw, 0.0) + eps
        d_l = tl.sqrt(safe_sq)
        u = 0.25 * c * safe_sq
        inv_r = libdevice.rsqrt(1.0 + u)
        slope = tl.where(raw > 0.0, g * inv_r / d_l, 0.0)
        ap = _asinh_over_sqrt(u)
        dc = slope * _minkowski_dhyp_dc(sa, sb, ua, ub) + g * 0.25 * d_l * d_l * d_l * _asinh_over_sqrt_deriv_from(u, ap, inv_r)
        return slope, slope * (ub / ua), slope * (ua / ub), dc

    @triton.jit
    def _antipodal_score(dot, x_sq, y_sq, u_x, u_y, c, eps, in_scale, base_out_scale, APPLY_CURV_SCALE: tl.constexpr):
        two_hyp = 2.0 * _minkowski_hyp(x_sq, y_sq, u_x, u_y, c)
        two_dot = 2.0 * (dot * in_scale)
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
            safe_u, safe_s, safe_c = tl.where(clamped, u, 1.0), tl.where(clamped, s, 1.0), tl.where(clamped, c, 1.0)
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
            ap = _asinh_over_sqrt_deriv_from(u, alpha, libdevice.rsqrt(1.0 + u))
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
        x_ptr, c_ptr, out_ptr, num_rows, dim, c_scalar, max_norm, eps,
        MODE: tl.constexpr, C_IS_TENSOR: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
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
            s = tl.zeros((), dtype = tl.float32)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                s += tl.sum(x * x, axis = 0)
            alpha, _, _ = _radial_eval(s, c, max_norm, eps, MODE)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                tl.store(out_ptr + base + offs_d, (alpha * x).to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _radial_bwd_kernel(
        go_ptr, x_ptr, c_ptr, gx_ptr, dc_ptr, num_rows, dim, c_scalar, max_norm, eps,
        MODE: tl.constexpr, C_IS_TENSOR: tl.constexpr, NEED_C: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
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
            g = tl.load(go_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            gx_dot = tl.sum(g * x, axis = 1)
            alpha, da_ds, da_dc = _radial_eval(tl.sum(x * x, axis = 1), c, max_norm, eps, MODE)
            gx = alpha[:, None] * g + (2.0 * da_ds * gx_dot)[:, None] * x
            tl.store(gx_ptr + ptrs, gx.to(gx_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, da_dc * gx_dot, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return
            base = row * dim
            s, gx_dot = tl.zeros((), dtype = tl.float32), tl.zeros((), dtype = tl.float32)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                s += tl.sum(x * x, axis = 0)
                gx_dot += tl.sum(g * x, axis = 0)

            alpha, da_ds, da_dc = _radial_eval(s, c, max_norm, eps, MODE)
            x_coeff = 2.0 * da_ds * gx_dot
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                tl.store(gx_ptr + base + offs_d, (alpha * g + x_coeff * x).to(gx_ptr.dtype.element_ty), mask = mask)

            if NEED_C:
                tl.store(dc_ptr + pid, da_dc * gx_dot)

    # 2. fused hyperbolic feature scaling (+ optional expmap0)

    @triton.jit
    def _feature_scaling_fwd_kernel(
        x_ptr, logit_ptr, c_ptr, out_ptr, num_rows, dim, c_scalar, atanh_alpha, eps, max_norm,
        DO_EXPMAP: tl.constexpr, C_IS_TENSOR: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        sig = 1.0 / (1.0 + tl.exp(-tl.load(logit_ptr).to(tl.float32)))
        gamma = (atanh_alpha * libdevice.rsqrt(tl.maximum(c, 1e-4))) * sig
        inv_d, inv_sqrt_d = 1.0 / dim, libdevice.rsqrt(dim.to(tl.float32))

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = (offs_m[:, None] < num_rows) & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            inv_rms = libdevice.rsqrt(tl.sum(x * x, axis = 1) * inv_d + eps)
            b = tl.where(mask, libdevice.tanh(x * inv_rms[:, None]) * inv_sqrt_d, 0.0)
            if DO_EXPMAP:
                alpha, _, _ = _radial_eval(tl.sum(b * b, axis = 1) * (gamma * gamma), c, max_norm, 0.0, _RADIAL_EXPMAP0)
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
        go_ptr, x_ptr, logit_ptr, c_ptr, gx_ptr, dlogit_ptr, dc_ptr,
        num_rows, dim, c_scalar, atanh_alpha, eps, max_norm,
        DO_EXPMAP: tl.constexpr, C_IS_TENSOR: tl.constexpr, NEED_LOGIT: tl.constexpr,
        NEED_C: tl.constexpr, SINGLE_PASS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        sig = 1.0 / (1.0 + tl.exp(-tl.load(logit_ptr).to(tl.float32)))
        gamma = (atanh_alpha * libdevice.rsqrt(tl.maximum(c, 1e-4))) * sig
        inv_d, inv_sqrt_d = 1.0 / dim, libdevice.rsqrt(dim.to(tl.float32))

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            x = tl.load(x_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            g = tl.load(go_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            inv_rms = libdevice.rsqrt(tl.sum(x * x, axis = 1) * inv_d + eps)
            z = x * inv_rms[:, None]
            th = tl.where(mask, libdevice.tanh(z), 0.0)
            b = th * inv_sqrt_d
            gb = tl.sum(g * b, axis = 1)

            if DO_EXPMAP:
                k_scale, b_coeff, d_gamma, dc_exp = _feature_scaling_expmap_bwd(c, gamma, tl.sum(b * b, axis = 1), gb, max_norm)
            else:
                k_scale = tl.full([BLOCK_M], gamma, dtype = tl.float32)
                b_coeff, d_gamma, dc_exp = tl.zeros([BLOCK_M], dtype = tl.float32), gb, tl.zeros([BLOCK_M], dtype = tl.float32)

            dz = (k_scale[:, None] * g + b_coeff[:, None] * b) * inv_sqrt_d * (1.0 - th * th)
            q_mean = tl.sum(dz * z, axis = 1) * inv_d
            tl.store(gx_ptr + ptrs, (inv_rms[:, None] * (dz - q_mean[:, None] * z)).to(gx_ptr.dtype.element_ty), mask = mask)

            if NEED_LOGIT:
                tl.store(dlogit_ptr + pid, tl.sum(tl.where(mask_m, d_gamma * gamma * (1.0 - sig), 0.0), axis = 0))
            if NEED_C:
                dc_scale = tl.where(c > 1e-4, d_gamma * (-0.5 * gamma / tl.maximum(c, 1e-4)), 0.0)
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

            sb, gb = tl.zeros((), dtype = tl.float32), tl.zeros((), dtype = tl.float32)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.where(mask, libdevice.tanh(x * inv_rms) * inv_sqrt_d, 0.0)
                sb += tl.sum(b * b, axis = 0)
                gb += tl.sum(g * b, axis = 0)

            if DO_EXPMAP:
                k_scale, b_coeff, d_gamma, dc_exp = _feature_scaling_expmap_bwd(c, gamma, sb, gb, max_norm)
            else:
                k_scale, b_coeff, d_gamma, dc_exp = gamma, 0.0, gb, 0.0

            q = tl.zeros((), dtype = tl.float32)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                z = x * inv_rms
                th = tl.where(mask, libdevice.tanh(z), 0.0)
                dz = (k_scale * g + b_coeff * (th * inv_sqrt_d)) * inv_sqrt_d * (1.0 - th * th)
                q += tl.sum(tl.where(mask, dz * z, 0.0), axis = 0)
            q_mean = q * inv_d

            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                x = tl.load(x_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                z = x * inv_rms
                th = libdevice.tanh(z)
                dz = (k_scale * g + b_coeff * (th * inv_sqrt_d)) * inv_sqrt_d * (1.0 - th * th)
                tl.store(gx_ptr + base + offs_d, (inv_rms * (dz - q_mean * z)).to(gx_ptr.dtype.element_ty), mask = mask)

            if NEED_LOGIT:
                tl.store(dlogit_ptr + pid, d_gamma * gamma * (1.0 - sig))
            if NEED_C:
                dc_scale = tl.where(c > 1e-4, d_gamma * (-0.5 * gamma / tl.maximum(c, 1e-4)), 0.0)
                tl.store(dc_ptr + pid, dc_exp + dc_scale)

    # 3. fused lorentz_lerp & lorentz_distance

    @triton.jit
    def _lorentz_lerp_fwd_kernel(
        a_ptr, b_ptr, w_ptr, c_ptr, out_ptr, num_rows, dim, w_scalar, c_scalar,
        W_IS_TENSOR: tl.constexpr, C_IS_TENSOR: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        w = tl.load(w_ptr).to(tl.float32) if W_IS_TENSOR else w_scalar
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
        omw = 1.0 - w
        w_prod = tl.maximum(w * omw, 0.0)

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = (offs_m[:, None] < num_rows) & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            sa, sb, ab = tl.sum(a * a, axis = 1), tl.sum(b * b, axis = 1), tl.sum(a * b, axis = 1)
            chord = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb), c) - ab), 0.0)
            inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)
            out = (omw * inv_den)[:, None] * a + (w * inv_den)[:, None] * b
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
            chord = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb), c) - ab), 0.0)
            inv_den = libdevice.rsqrt(1.0 + c * w_prod * chord)
            ca, cb = omw * inv_den, w * inv_den
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                tl.store(out_ptr + base + offs_d, (ca * a + cb * b).to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _lorentz_lerp_bwd_kernel(
        go_ptr, a_ptr, b_ptr, w_ptr, c_ptr, ga_ptr, gb_ptr, dw_ptr, dc_ptr,
        num_rows, dim, w_scalar, c_scalar,
        W_IS_TENSOR: tl.constexpr, C_IS_TENSOR: tl.constexpr, NEED_A: tl.constexpr,
        NEED_B: tl.constexpr, NEED_W: tl.constexpr, NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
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
            g = tl.load(go_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            fa_g, fa_a, fb_g, fb_b, g_ab, dw, dc = _lorentz_lerp_bwd_coeffs(
                tl.sum(a * a, axis = 1), tl.sum(b * b, axis = 1), tl.sum(a * b, axis = 1),
                tl.sum(g * a, axis = 1), tl.sum(g * b, axis = 1), w, c
            )
            if NEED_A:
                tl.store(ga_ptr + ptrs, (fa_g[:, None] * g + fa_a[:, None] * a + g_ab[:, None] * b).to(ga_ptr.dtype.element_ty), mask = mask)
            if NEED_B:
                tl.store(gb_ptr + ptrs, (fb_g[:, None] * g + fb_b[:, None] * b + g_ab[:, None] * a).to(gb_ptr.dtype.element_ty), mask = mask)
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
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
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
                g = tl.load(go_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                if NEED_A:
                    tl.store(ga_ptr + base + offs_d, (fa_g * g + fa_a * a + g_ab * b).to(ga_ptr.dtype.element_ty), mask = mask)
                if NEED_B:
                    tl.store(gb_ptr + base + offs_d, (fb_g * g + fb_b * b + g_ab * a).to(gb_ptr.dtype.element_ty), mask = mask)
            if NEED_W:
                tl.store(dw_ptr + pid, dw)
            if NEED_C:
                tl.store(dc_ptr + pid, dc)

    @triton.jit
    def _lorentz_dist_fwd_kernel(
        a_ptr, b_ptr, c_ptr, out_ptr, num_rows, dim, c_scalar, eps,
        C_IS_TENSOR: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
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
            sa, sb, ab = tl.sum(a * a, axis = 1), tl.sum(b * b, axis = 1), tl.sum(a * b, axis = 1)
            safe_sq = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb), c) - ab), 0.0) + eps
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
            safe_sq = tl.maximum(2.0 * (_minkowski_hyp(sa, sb, tl.sqrt(1.0 + c * sa), tl.sqrt(1.0 + c * sb), c) - ab), 0.0) + eps
            tl.store(out_ptr + row, (tl.sqrt(safe_sq) * _asinh_over_sqrt(0.25 * c * safe_sq)).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _lorentz_dist_bwd_kernel(
        go_ptr, a_ptr, b_ptr, c_ptr, ga_ptr, gb_ptr, dc_ptr, num_rows, dim, c_scalar, eps,
        C_IS_TENSOR: tl.constexpr, NEED_A: tl.constexpr, NEED_B: tl.constexpr, NEED_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            ptrs = offs_m[:, None] * dim + offs_d[None, :]

            g = tl.load(go_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32)
            a = tl.load(a_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            b = tl.load(b_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            slope, ca_a, cb_b, dc = _lorentz_dist_bwd_coeffs(g, tl.sum(a * a, axis = 1), tl.sum(b * b, axis = 1), tl.sum(a * b, axis = 1), c, eps)

            if NEED_A:
                tl.store(ga_ptr + ptrs, (ca_a[:, None] * a - slope[:, None] * b).to(ga_ptr.dtype.element_ty), mask = mask)
            if NEED_B:
                tl.store(gb_ptr + ptrs, (cb_b[:, None] * b - slope[:, None] * a).to(gb_ptr.dtype.element_ty), mask = mask)
            if NEED_C:
                tl.store(dc_ptr + pid, tl.sum(tl.where(mask_m, dc, 0.0), axis = 0))
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return
            base = row * dim
            g = tl.load(go_ptr + row).to(tl.float32)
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

            slope, ca_a, cb_b, dc = _lorentz_dist_bwd_coeffs(g, sa, sb, ab, c, eps)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                mask = offs_d < dim
                a = tl.load(a_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                b = tl.load(b_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                if NEED_A:
                    tl.store(ga_ptr + base + offs_d, (ca_a * a - slope * b).to(ga_ptr.dtype.element_ty), mask = mask)
                if NEED_B:
                    tl.store(gb_ptr + base + offs_d, (cb_b * b - slope * a).to(gb_ptr.dtype.element_ty), mask = mask)
            if NEED_C:
                tl.store(dc_ptr + pid, dc)

    # 4. row norm/time & add_scaled_row helpers

    @triton.jit
    def _row_sq_time_kernel(
        x_ptr, c_ptr, sq_ptr, u_ptr, num_rows, dim, rows_per_b, c_scalar, scale_sq,
        C_IS_TENSOR: tl.constexpr, C_PER_BATCH: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)

        if SINGLE_PASS:
            offs_m = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_m = offs_m < num_rows
            mask = mask_m[:, None] & (offs_d[None, :] < dim)
            x = tl.load(x_ptr + offs_m[:, None] * dim + offs_d[None, :], mask = mask, other = 0.0).to(tl.float32)
            s = tl.sum(x * x, axis = 1) * scale_sq
            if C_IS_TENSOR:
                c = tl.load(c_ptr + (offs_m // rows_per_b), mask = mask_m, other = 0.0).to(tl.float32) if C_PER_BATCH else tl.load(c_ptr).to(tl.float32)
            else:
                c = c_scalar
            tl.store(sq_ptr + offs_m, s, mask = mask_m)
            tl.store(u_ptr + offs_m, tl.sqrt(1.0 + c * s), mask = mask_m)
        else:
            row = pid.to(tl.int64)
            if row >= num_rows:
                return
            base = row * dim
            s = tl.zeros((), dtype = tl.float32)
            for start in range(0, dim, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                x = tl.load(x_ptr + base + offs_d, mask = offs_d < dim, other = 0.0).to(tl.float32)
                s += tl.sum(x * x, axis = 0)
            s = s * scale_sq
            c = tl.load(c_ptr + (row // rows_per_b if C_PER_BATCH else 0)).to(tl.float32) if C_IS_TENSOR else c_scalar
            tl.store(sq_ptr + row, s)
            tl.store(u_ptr + row, tl.sqrt(1.0 + c * s))

    @triton.jit
    def _add_scaled_row_kernel(
        dst_ptr, src_ptr, coeff_ptr, u_ptr, scale_ptr, num_rows, dim, scale_scalar,
        SCALE_IS_TENSOR: tl.constexpr, DIV_U: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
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
        w_ptr, b_ptr, c_ptr, wn_ptr, ch_ptr, ht_ptr, dim_out, dim_in, c_scalar, max_angle, eps,
        HAS_BIAS: tl.constexpr, C_IS_TENSOR: tl.constexpr, SINGLE_PASS: tl.constexpr,
        BLOCK_O: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_o = (pid * BLOCK_O + tl.arange(0, BLOCK_O)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_o = offs_o < dim_out
            w = tl.load(w_ptr + offs_o[:, None] * dim_in + offs_d[None, :], mask = mask_o[:, None] & (offs_d[None, :] < dim_in), other = 0.0).to(tl.float32)
            wn = tl.sqrt(tl.sum(w * w, axis = 1) + eps * eps)
            tl.store(wn_ptr + offs_o, wn, mask = mask_o)
            if HAS_BIAS:
                b = tl.load(b_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                _, a2, eff_b = _clamped_angle_stats(b, c, max_angle)
                tl.store(ch_ptr + offs_o, _cosh_sqrt(a2), mask = mask_o)
                tl.store(ht_ptr + offs_o, wn * eff_b * _sinh_over_sqrt(a2), mask = mask_o)
        else:
            o = pid.to(tl.int64)
            if o >= dim_out:
                return
            base = o * dim_in
            w_sq = tl.zeros((), dtype = tl.float32)
            for start in range(0, dim_in, BLOCK_D):
                offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                w = tl.load(w_ptr + base + offs_d, mask = offs_d < dim_in, other = 0.0).to(tl.float32)
                w_sq += tl.sum(w * w, axis = 0)
            wn = tl.sqrt(w_sq + eps * eps)
            tl.store(wn_ptr + o, wn)
            if HAS_BIAS:
                _, a2, eff_b = _clamped_angle_stats(tl.load(b_ptr + o).to(tl.float32), c, max_angle)
                tl.store(ch_ptr + o, _cosh_sqrt(a2))
                tl.store(ht_ptr + o, wn * eff_b * _sinh_over_sqrt(a2))

    @triton.jit
    def _lorentz_linear_fwd_kernel(
        dot_ptr, tx_ptr, wn_ptr, ch_ptr, ht_ptr, c_ptr, out_ptr, inner_ptr, M, N, c_scalar,
        HAS_BIAS: tl.constexpr, IS_MLR: tl.constexpr, SAVE_INNER: tl.constexpr,
        C_IS_TENSOR: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m, mask_n = offs_m < M, offs_n < N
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
            v = inner / tl.load(wn_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
            out = inner * _asinh_over_sqrt(c * v * v)

        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _lorentz_linear_bwd_kernel(
        go_ptr, inner_ptr, tx_ptr, wn_ptr, ch_ptr, ht_ptr, c_ptr,
        gdot_ptr, gtx_ptr, ght_ptr, gwn_ptr, dc_ptr, M, N, tiles_n, c_scalar,
        HAS_BIAS: tl.constexpr, IS_MLR: tl.constexpr, C_IS_TENSOR: tl.constexpr,
        NEED_C: tl.constexpr, WANT_TX: tl.constexpr, WANT_HT: tl.constexpr, WANT_WN: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m, mask_n = offs_m < M, offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = offs_m[:, None] * N + offs_n[None, :]

        go = tl.load(go_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        g_in = go

        if IS_MLR:
            c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar
            inner = tl.load(inner_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            wn_vec = tl.load(wn_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)
            v = inner / wn_vec[None, :]
            v2 = v * v
            u = c * v2
            inv_r = libdevice.rsqrt(1.0 + u)
            g_in = go * inv_r

            if WANT_WN or NEED_C:
                term = tl.where(mask, go * inner * _asinh_over_sqrt_deriv_from(u, _asinh_over_sqrt(u), inv_r) * v2, 0.0)
                if NEED_C:
                    tl.store(dc_ptr + pid_m * tiles_n + pid_n, tl.sum(term))
                if WANT_WN:
                    tl.atomic_add(gwn_ptr + offs_n, tl.sum(term, axis = 0) * (-2.0 * c / wn_vec), mask = mask_n)

        gdot = g_in * tl.load(ch_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :] if HAS_BIAS else g_in
        tl.store(gdot_ptr + ptrs, gdot.to(gdot_ptr.dtype.element_ty), mask = mask)

        if WANT_TX:
            ht = tl.load(ht_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
            tl.atomic_add(gtx_ptr + offs_m, tl.sum(tl.where(mask, g_in * ht, 0.0), axis = 1), mask = mask_m)
        if WANT_HT:
            tx = tl.load(tx_ptr + offs_m, mask = mask_m, other = 1.0).to(tl.float32)[:, None]
            tl.atomic_add(ght_ptr + offs_n, tl.sum(tl.where(mask, g_in * tx, 0.0), axis = 0), mask = mask_n)

    @triton.jit
    def _lorentz_weight_finalize_kernel(
        gw_ptr, w_ptr, b_ptr, wn_ptr, ch_ptr, ght_ptr, gwn_ptr, c_ptr, gb_ptr, dc_ptr,
        dim_out, dim_in, c_scalar, max_angle,
        HAS_BIAS: tl.constexpr, C_IS_TENSOR: tl.constexpr, NEED_W: tl.constexpr,
        NEED_B: tl.constexpr, NEED_C: tl.constexpr, HAS_GWN: tl.constexpr,
        SINGLE_PASS: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid = tl.program_id(0)
        c = tl.load(c_ptr).to(tl.float32) if C_IS_TENSOR else c_scalar

        if SINGLE_PASS:
            offs_o = (pid * BLOCK_O + tl.arange(0, BLOCK_O)).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_o = offs_o < dim_out
            mask = mask_o[:, None] & (offs_d[None, :] < dim_in)
            ptrs = offs_o[:, None] * dim_in + offs_d[None, :]

            wn = tl.load(wn_ptr + offs_o, mask = mask_o, other = 1.0).to(tl.float32)
            g_wn = tl.load(gwn_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32) if HAS_GWN else tl.zeros([BLOCK_O], dtype = tl.float32)
            gw = tl.load(gw_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
            w = tl.load(w_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)

            if HAS_BIAS:
                b = tl.load(b_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                ch = tl.load(ch_ptr + offs_o, mask = mask_o, other = 1.0).to(tl.float32)
                g_ht = tl.load(ght_ptr + offs_o, mask = mask_o, other = 0.0).to(tl.float32)
                clamped, a2, eff_b = _clamped_angle_stats(b, c, max_angle)
                sh_over = _sinh_over_sqrt(a2)
                g_wn = g_wn + g_ht * eff_b * sh_over

                if NEED_B or NEED_C:
                    g_u = 0.5 * (tl.sum(gw * w, axis = 1) / ch) * sh_over + g_ht * wn * eff_b * _sinh_over_sqrt_deriv(a2)
                    if NEED_B:
                        gb = tl.where(clamped, 0.0, g_ht * wn * sh_over + g_u * (2.0 * c * b))
                        tl.store(gb_ptr + offs_o, gb.to(gb_ptr.dtype.element_ty), mask = mask_o)
                    if NEED_C:
                        dc = tl.where(clamped, g_ht * wn * sh_over * (-0.5 * eff_b / tl.where(clamped, c, 1.0)), g_u * (b * b))
                        tl.store(dc_ptr + pid, tl.sum(tl.where(mask_o, dc, 0.0), axis = 0))

            if NEED_W:
                tl.store(gw_ptr + ptrs, (gw + (g_wn / wn)[:, None] * w).to(gw_ptr.dtype.element_ty), mask = mask)
        else:
            o = pid.to(tl.int64)
            if o >= dim_out:
                return
            base = o * dim_in
            wn = tl.load(wn_ptr + o).to(tl.float32)
            g_wn = tl.load(gwn_ptr + o).to(tl.float32) if HAS_GWN else 0.0

            if HAS_BIAS:
                b = tl.load(b_ptr + o).to(tl.float32)
                ch = tl.load(ch_ptr + o).to(tl.float32)
                g_ht = tl.load(ght_ptr + o).to(tl.float32)
                clamped, a2, eff_b = _clamped_angle_stats(b, c, max_angle)
                sh_over = _sinh_over_sqrt(a2)
                g_wn = g_wn + g_ht * eff_b * sh_over

                if NEED_B or NEED_C:
                    dot_ww = tl.zeros((), dtype = tl.float32)
                    for start in range(0, dim_in, BLOCK_D):
                        offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                        mask = offs_d < dim_in
                        dot_ww += tl.sum(
                            tl.load(gw_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                            * tl.load(w_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32),
                            axis = 0
                        )
                    g_u = 0.5 * (dot_ww / ch) * sh_over + g_ht * wn * eff_b * _sinh_over_sqrt_deriv(a2)
                    if NEED_B:
                        tl.store(gb_ptr + o, tl.where(clamped, 0.0, g_ht * wn * sh_over + g_u * (2.0 * c * b)).to(gb_ptr.dtype.element_ty))
                    if NEED_C:
                        tl.store(dc_ptr + pid, tl.where(clamped, g_ht * wn * sh_over * (-0.5 * eff_b / tl.where(clamped, c, 1.0)), g_u * (b * b)))

            if NEED_W:
                coeff = g_wn / wn
                for start in range(0, dim_in, BLOCK_D):
                    offs_d = (start + tl.arange(0, BLOCK_D)).to(tl.int64)
                    mask = offs_d < dim_in
                    gw = tl.load(gw_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                    w = tl.load(w_ptr + base + offs_d, mask = mask, other = 0.0).to(tl.float32)
                    tl.store(gw_ptr + base + offs_d, (gw + coeff * w).to(gw_ptr.dtype.element_ty), mask = mask)

    # 6. fused geodesic antipodal linear & antipodal minkowski sim

    @triton.jit
    def _antipodal_mm_fwd_kernel(
        x_ptr, y_ptr, x_sq_ptr, y_sq_ptr, u_x_ptr, u_y_ptr, c_ptr,
        scale_ptr, bias_ptr, out_ptr, dot_ptr, M, N, K, c_scalar, eps, in_scale, base_out_scale,
        C_IS_TENSOR: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_BIAS: tl.constexpr,
        APPLY_CURV_SCALE: tl.constexpr, SAVE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m, mask_n = offs_m < M, offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        for k in range(0, K, BLOCK_K):
            k_offs = k + offs_k
            a = tl.load(x_ptr + offs_m[:, None] * K + k_offs[None, :], mask = mask_m[:, None] & (k_offs[None, :] < K), other = 0.0)
            b = tl.load(y_ptr + offs_n[:, None] * K + k_offs[None, :], mask = mask_n[:, None] & (k_offs[None, :] < K), other = 0.0)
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

        out = _antipodal_score(acc, x_sq, y_sq, u_x, u_y, c, eps, in_scale, base_out_scale, APPLY_CURV_SCALE)
        if HAS_SCALE:
            out = out * tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
        if HAS_BIAS:
            out = out + tl.load(bias_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _antipodal_epilogue_fwd_kernel(
        dot_ptr, x_sq_ptr, y_sq_ptr, u_x_ptr, u_y_ptr, c_ptr,
        scale_ptr, bias_ptr, out_ptr, M, N, c_scalar, eps, in_scale, base_out_scale,
        C_IS_TENSOR: tl.constexpr, C_PER_BATCH: tl.constexpr, HAS_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr, APPLY_CURV_SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_b = tl.program_id(2).to(tl.int64)
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m, mask_n = offs_m < M, offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = (pid_b * M + offs_m[:, None]) * N + offs_n[None, :]

        c = tl.load(c_ptr + (pid_b if C_PER_BATCH else 0)).to(tl.float32) if C_IS_TENSOR else c_scalar
        dot = tl.load(dot_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]
        u_x  = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
        u_y  = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]

        out = _antipodal_score(dot, x_sq, y_sq, u_x, u_y, c, eps, in_scale, base_out_scale, APPLY_CURV_SCALE)
        if HAS_SCALE:
            out = out * tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :]
        if HAS_BIAS:
            out = out + tl.load(bias_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit
    def _antipodal_bwd_kernel(
        go_ptr, dot_ptr, x_sq_ptr, y_sq_ptr, u_x_ptr, u_y_ptr, c_ptr, scale_ptr,
        gdot_ptr, cx_ptr, cy_ptr, gscale_ptr, gbias_ptr, dc_ptr,
        M, N, tiles_m, tiles_n, c_scalar, eps, in_scale, base_out_scale,
        C_IS_TENSOR: tl.constexpr, C_PER_BATCH: tl.constexpr, HAS_SCALE: tl.constexpr,
        APPLY_CURV_SCALE: tl.constexpr, NEED_X: tl.constexpr, NEED_Y: tl.constexpr,
        NEED_SCALE: tl.constexpr, NEED_BIAS: tl.constexpr, NEED_C: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m, pid_n, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m, mask_n = offs_m < M, offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        ptrs = (pid_b * M + offs_m[:, None]) * N + offs_n[None, :]

        c = tl.load(c_ptr + (pid_b if C_PER_BATCH else 0)).to(tl.float32) if C_IS_TENSOR else c_scalar
        go = tl.load(go_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32)
        dot = tl.load(dot_ptr + ptrs, mask = mask, other = 0.0).to(tl.float32) * in_scale
        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]
        u_x  = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
        u_y  = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]

        two_hyp = 2.0 * _minkowski_hyp(x_sq, y_sq, u_x, u_y, c)
        two_dot = 2.0 * dot
        raw_p, raw_m = two_hyp + two_dot, two_hyp - two_dot
        sp, sm = tl.maximum(raw_p, 0.0) + eps, tl.maximum(raw_m, 0.0) + eps
        dp, dm = tl.sqrt(sp), tl.sqrt(sm)
        up, um = 0.25 * c * sp, 0.25 * c * sm
        inv_rp, inv_rm = libdevice.rsqrt(1.0 + up), libdevice.rsqrt(1.0 + um)

        mult = (base_out_scale * tl.sqrt(1.0 + 0.5 * c)) if APPLY_CURV_SCALE else base_out_scale
        sc = tl.load(scale_ptr + offs_n, mask = mask_n, other = 1.0).to(tl.float32)[None, :] if HAS_SCALE else 1.0
        g_sim = go * sc * mult

        gp = tl.where(raw_p > 0.0, inv_rp / dp, 0.0)
        gm = tl.where(raw_m > 0.0, inv_rm / dm, 0.0)
        g_hyp = tl.where(mask, g_sim * (gp - gm), 0.0)
        tl.store(gdot_ptr + ptrs, (g_sim * (gp + gm) * in_scale).to(gdot_ptr.dtype.element_ty), mask = mask)

        if NEED_X:
            tl.atomic_add(cx_ptr + pid_b * M + offs_m, tl.sum(g_hyp * u_y, axis = 1), mask = mask_m)
        if NEED_Y:
            tl.atomic_add(cy_ptr + pid_b * N + offs_n, tl.sum(g_hyp * u_x, axis = 0), mask = mask_n)
        if NEED_BIAS:
            tl.atomic_add(gbias_ptr + offs_n, tl.sum(tl.where(mask, go, 0.0), axis = 0), mask = mask_n)

        if NEED_SCALE or NEED_C:
            ap, am = _asinh_over_sqrt(up), _asinh_over_sqrt(um)
            if NEED_SCALE or (NEED_C and APPLY_CURV_SCALE):
                sim = dp * ap - dm * am
                if NEED_SCALE:
                    tl.atomic_add(gscale_ptr + offs_n, tl.sum(tl.where(mask, go * mult * sim, 0.0), axis = 0), mask = mask_n)

            if NEED_C:
                dd_dc = 0.25 * (dp * dp * dp * _asinh_over_sqrt_deriv_from(up, ap, inv_rp) - dm * dm * dm * _asinh_over_sqrt_deriv_from(um, am, inv_rm))
                dc_tile = g_hyp * _minkowski_dhyp_dc(x_sq, y_sq, u_x, u_y) + g_sim * dd_dc
                if APPLY_CURV_SCALE:
                    dc_tile = dc_tile + g_sim * sim * (0.25 / (1.0 + 0.5 * c))
                tl.store(dc_ptr + (pid_b * tiles_m + pid_m) * tiles_n + pid_n, tl.sum(tl.where(mask, dc_tile, 0.0)))

# autograd functions

class _TritonRadialFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, curv: Tensor | None, curv_scalar: float, mode: int, max_norm: float, eps: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        num_rows, dim = x_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)
        c_spec = _scalar_spec(curv, curv_scalar, x_2d.device)
        out_2d = torch.empty_like(x_2d)

        _radial_fwd_kernel[(ceil_div(num_rows, block_m),)](
            x_2d, c_spec.buf, out_2d, num_rows, dim, c_spec.scalar, max_norm, eps,
            MODE = mode, C_IS_TENSOR = c_spec.is_tensor, SINGLE_PASS = single_pass,
            BLOCK_M = block_m, BLOCK_D = block_d
        )

        ctx.save_for_backward(x_2d, c_spec.buf)
        ctx.orig_shape, ctx.c_spec, ctx.mode, ctx.max_norm, ctx.eps = orig_shape, c_spec, mode, max_norm, eps
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, c_buf = ctx.saved_tensors
        num_rows, dim = x_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)
        need_x, need_c_in = ctx.needs_input_grad[:2]
        need_c = ctx.c_spec.is_tensor and need_c_in

        grad_x_2d = torch.empty_like(x_2d)
        num_blocks = ceil_div(num_rows, block_m)
        dc_blocks = torch.empty(num_blocks, device = x_2d.device, dtype = torch.float32) if need_c else _dummy_buf(x_2d.device)

        _radial_bwd_kernel[(num_blocks,)](
            grad_out.contiguous().view(-1, dim), x_2d, c_buf, grad_x_2d, dc_blocks,
            num_rows, dim, ctx.c_spec.scalar, ctx.max_norm, ctx.eps,
            MODE = ctx.mode, C_IS_TENSOR = ctx.c_spec.is_tensor, NEED_C = need_c,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        grad_x = grad_x_2d.view(ctx.orig_shape) if need_x else None
        grad_c = ctx.c_spec.restore_grad(dc_blocks.sum()) if need_c else None
        return grad_x, grad_c, None, None, None, None

class _TritonFeatureScalingFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, scale_logit: Tensor, curv: Tensor | None, curv_scalar: float, atanh_alpha: float, eps: float, do_expmap: bool, max_norm: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        num_rows, dim = x_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)

        logit_spec = _scalar_spec(scale_logit, 0., x_2d.device)
        c_spec = _scalar_spec(curv, curv_scalar, x_2d.device)
        out_2d = torch.empty_like(x_2d)

        _feature_scaling_fwd_kernel[(ceil_div(num_rows, block_m),)](
            x_2d, logit_spec.buf, c_spec.buf, out_2d, num_rows, dim, c_spec.scalar, atanh_alpha, eps, max_norm,
            DO_EXPMAP = do_expmap, C_IS_TENSOR = c_spec.is_tensor, SINGLE_PASS = single_pass,
            BLOCK_M = block_m, BLOCK_D = block_d
        )

        ctx.save_for_backward(x_2d, logit_spec.buf, c_spec.buf)
        ctx.orig_shape, ctx.logit_spec, ctx.c_spec = orig_shape, logit_spec, c_spec
        ctx.atanh_alpha, ctx.eps, ctx.do_expmap, ctx.max_norm = atanh_alpha, eps, do_expmap, max_norm
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, logit_buf, c_buf = ctx.saved_tensors
        num_rows, dim = x_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)
        need_x, need_logit, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.c_spec.is_tensor and need_c_in

        grad_x_2d = torch.empty_like(x_2d)
        num_blocks = ceil_div(num_rows, block_m)
        dl_blocks = torch.empty(num_blocks, device = x_2d.device, dtype = torch.float32) if need_logit else _dummy_buf(x_2d.device)
        dc_blocks = torch.empty(num_blocks, device = x_2d.device, dtype = torch.float32) if need_c else _dummy_buf(x_2d.device)

        _feature_scaling_bwd_kernel[(num_blocks,)](
            grad_out.contiguous().view(-1, dim), x_2d, logit_buf, c_buf, grad_x_2d, dl_blocks, dc_blocks,
            num_rows, dim, ctx.c_spec.scalar, ctx.atanh_alpha, ctx.eps, ctx.max_norm,
            DO_EXPMAP = ctx.do_expmap, C_IS_TENSOR = ctx.c_spec.is_tensor,
            NEED_LOGIT = need_logit, NEED_C = need_c,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        grad_x = grad_x_2d.view(ctx.orig_shape) if need_x else None
        grad_logit = ctx.logit_spec.restore_grad(dl_blocks.sum()) if need_logit else None
        grad_c = ctx.c_spec.restore_grad(dc_blocks.sum()) if need_c else None
        return grad_x, grad_logit, grad_c, None, None, None, None, None

class _TritonLorentzLerpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, w: Tensor | None, w_scalar: float, curv: Tensor | None, curv_scalar: float):
        orig_shape = a.shape
        dim = orig_shape[-1]
        a_2d, b_2d = a.contiguous().view(-1, dim), b.contiguous().view(-1, dim)
        num_rows = a_2d.shape[0]
        block_m, block_d, single_pass = _row_tile_cfg(dim)

        w_spec, c_spec = _scalar_spec(w, w_scalar, a_2d.device), _scalar_spec(curv, curv_scalar, a_2d.device)
        out_2d = torch.empty_like(a_2d)

        _lorentz_lerp_fwd_kernel[(ceil_div(num_rows, block_m),)](
            a_2d, b_2d, w_spec.buf, c_spec.buf, out_2d, num_rows, dim, w_spec.scalar, c_spec.scalar,
            W_IS_TENSOR = w_spec.is_tensor, C_IS_TENSOR = c_spec.is_tensor,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        ctx.save_for_backward(a_2d, b_2d, w_spec.buf, c_spec.buf)
        ctx.orig_shape, ctx.w_spec, ctx.c_spec = orig_shape, w_spec, c_spec
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a_2d, b_2d, w_buf, c_buf = ctx.saved_tensors
        num_rows, dim = a_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)
        need_a, need_b, need_w_in, _, need_c_in, _ = ctx.needs_input_grad
        need_w, need_c = ctx.w_spec.is_tensor and need_w_in, ctx.c_spec.is_tensor and need_c_in

        grad_a_2d = torch.empty_like(a_2d) if need_a else _dummy_buf(a_2d.device, a_2d.dtype)
        grad_b_2d = torch.empty_like(b_2d) if need_b else _dummy_buf(a_2d.device, b_2d.dtype)
        num_blocks = ceil_div(num_rows, block_m)
        dw_blocks = torch.empty(num_blocks, device = a_2d.device, dtype = torch.float32) if need_w else _dummy_buf(a_2d.device)
        dc_blocks = torch.empty(num_blocks, device = a_2d.device, dtype = torch.float32) if need_c else _dummy_buf(a_2d.device)

        _lorentz_lerp_bwd_kernel[(num_blocks,)](
            grad_out.contiguous().view(-1, dim), a_2d, b_2d, w_buf, c_buf, grad_a_2d, grad_b_2d, dw_blocks, dc_blocks,
            num_rows, dim, ctx.w_spec.scalar, ctx.c_spec.scalar,
            W_IS_TENSOR = ctx.w_spec.is_tensor, C_IS_TENSOR = ctx.c_spec.is_tensor,
            NEED_A = need_a, NEED_B = need_b, NEED_W = need_w, NEED_C = need_c,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        grad_a = grad_a_2d.view(ctx.orig_shape) if need_a else None
        grad_b = grad_b_2d.view(ctx.orig_shape) if need_b else None
        grad_w = ctx.w_spec.restore_grad(dw_blocks.sum()) if need_w else None
        grad_c = ctx.c_spec.restore_grad(dc_blocks.sum()) if need_c else None
        return grad_a, grad_b, grad_w, None, grad_c, None

class _TritonLorentzDistFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, curv: Tensor | None, curv_scalar: float, eps: float):
        orig_shape = a.shape
        dim = orig_shape[-1]
        a_2d, b_2d = a.contiguous().view(-1, dim), b.contiguous().view(-1, dim)
        num_rows = a_2d.shape[0]
        block_m, block_d, single_pass = _row_tile_cfg(dim)

        c_spec = _scalar_spec(curv, curv_scalar, a_2d.device)
        out = a_2d.new_empty(num_rows)

        _lorentz_dist_fwd_kernel[(ceil_div(num_rows, block_m),)](
            a_2d, b_2d, c_spec.buf, out, num_rows, dim, c_spec.scalar, eps,
            C_IS_TENSOR = c_spec.is_tensor, SINGLE_PASS = single_pass,
            BLOCK_M = block_m, BLOCK_D = block_d
        )

        ctx.save_for_backward(a_2d, b_2d, c_spec.buf)
        ctx.orig_shape, ctx.c_spec, ctx.eps = orig_shape, c_spec, eps
        return out.view(*orig_shape[:-1])

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a_2d, b_2d, c_buf = ctx.saved_tensors
        num_rows, dim = a_2d.shape
        block_m, block_d, single_pass = _row_tile_cfg(dim)
        need_a, need_b, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.c_spec.is_tensor and need_c_in

        grad_a_2d = torch.empty_like(a_2d) if need_a else _dummy_buf(a_2d.device, a_2d.dtype)
        grad_b_2d = torch.empty_like(b_2d) if need_b else _dummy_buf(a_2d.device, b_2d.dtype)
        num_blocks = ceil_div(num_rows, block_m)
        dc_blocks = torch.empty(num_blocks, device = a_2d.device, dtype = torch.float32) if need_c else _dummy_buf(a_2d.device)

        _lorentz_dist_bwd_kernel[(num_blocks,)](
            grad_out.contiguous().view(-1), a_2d, b_2d, c_buf, grad_a_2d, grad_b_2d, dc_blocks,
            num_rows, dim, ctx.c_spec.scalar, ctx.eps,
            C_IS_TENSOR = ctx.c_spec.is_tensor, NEED_A = need_a, NEED_B = need_b, NEED_C = need_c,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        grad_a = grad_a_2d.view(ctx.orig_shape) if need_a else None
        grad_b = grad_b_2d.view(ctx.orig_shape) if need_b else None
        grad_c = ctx.c_spec.restore_grad(dc_blocks.sum()) if need_c else None
        return grad_a, grad_b, grad_c, None, None

class _TritonLorentzLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, point: Tensor, weight: Tensor, bias: Tensor | None, curv: Tensor | None, curv_scalar: float, is_mlr: bool, max_angle: float, eps: float):
        orig_shape = point.shape
        dim_in, dim_out = orig_shape[-1], weight.shape[0]
        x_2d, w_2d = point.contiguous().view(-1, dim_in), weight.contiguous()
        has_bias = exists(bias)
        num_rows, dev = x_2d.shape[0], x_2d.device
        b_1d = bias.contiguous() if has_bias else _dummy_buf(dev, x_2d.dtype)

        c_spec = _scalar_spec(curv, curv_scalar, dev)
        block_m, block_d, single_pass = _row_tile_cfg(dim_in)

        if has_bias:
            x_sq, t_x = torch.empty(num_rows, device = dev, dtype = torch.float32), torch.empty(num_rows, device = dev, dtype = torch.float32)
            _row_sq_time_kernel[(ceil_div(num_rows, block_m),)](
                x_2d, c_spec.buf, x_sq, t_x, num_rows, dim_in, num_rows, c_spec.scalar, 1.0,
                C_IS_TENSOR = c_spec.is_tensor, C_PER_BATCH = False,
                SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
            )
        else:
            x_sq = t_x = _dummy_buf(dev)

        w_norm = torch.empty(dim_out, device = dev, dtype = torch.float32)
        ch = torch.empty(dim_out, device = dev, dtype = torch.float32) if has_bias else _dummy_buf(dev)
        ht = torch.empty(dim_out, device = dev, dtype = torch.float32) if has_bias else _dummy_buf(dev)
        _hyperplane_weight_stats_kernel[(ceil_div(dim_out, block_m),)](
            w_2d, b_1d, c_spec.buf, w_norm, ch, ht, dim_out, dim_in, c_spec.scalar, max_angle, eps,
            HAS_BIAS = has_bias, C_IS_TENSOR = c_spec.is_tensor,
            SINGLE_PASS = single_pass, BLOCK_O = block_m, BLOCK_D = block_d
        )

        dot = torch.mm(x_2d, w_2d.t())
        save_inner = is_mlr and any(ctx.needs_input_grad)
        inner_buf = torch.empty((num_rows, dim_out), device = dev, dtype = torch.float32) if save_inner else _dummy_buf(dev)

        _lorentz_linear_fwd_kernel[(ceil_div(num_rows, 64), ceil_div(dim_out, 64))](
            dot, t_x, w_norm, ch, ht, c_spec.buf, dot, inner_buf, num_rows, dim_out, c_spec.scalar,
            HAS_BIAS = has_bias, IS_MLR = is_mlr, SAVE_INNER = save_inner,
            C_IS_TENSOR = c_spec.is_tensor, BLOCK_M = 64, BLOCK_N = 64
        )

        ctx.save_for_backward(x_2d, w_2d, b_1d, x_sq, t_x, w_norm, ch, ht, c_spec.buf, inner_buf)
        ctx.orig_shape, ctx.has_bias, ctx.is_mlr, ctx.c_spec, ctx.max_angle = orig_shape, has_bias, is_mlr, c_spec, max_angle
        return dot.view(*orig_shape[:-1], dim_out)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, w_2d, b_1d, x_sq, t_x, w_norm, ch, ht, c_buf, inner_buf = ctx.saved_tensors
        num_rows, dim_in = x_2d.shape
        dim_out, dev = w_2d.shape[0], x_2d.device

        need_x, need_w, need_b_in, need_c_in = ctx.needs_input_grad[:4]
        need_b = ctx.has_bias and need_b_in
        need_c = ctx.c_spec.is_tensor and need_c_in
        want_tx = ctx.has_bias and (need_x or need_c)
        want_ht = ctx.has_bias and (need_w or need_b or need_c)
        want_wn = ctx.is_mlr and need_w

        grad_out_2d = grad_out.contiguous().view(num_rows, dim_out)
        gdot = torch.empty_like(grad_out_2d)
        gtx = torch.zeros(num_rows, device = dev, dtype = torch.float32) if want_tx else _dummy_buf(dev)
        ght = torch.zeros(dim_out, device = dev, dtype = torch.float32) if want_ht else _dummy_buf(dev)
        gwn = torch.zeros(dim_out, device = dev, dtype = torch.float32) if want_wn else _dummy_buf(dev)

        tiles_m, tiles_n = ceil_div(num_rows, 64), ceil_div(dim_out, 64)
        dc_mlr = torch.empty(tiles_m * tiles_n, device = dev, dtype = torch.float32) if (ctx.is_mlr and need_c) else _dummy_buf(dev)

        _lorentz_linear_bwd_kernel[(tiles_m, tiles_n)](
            grad_out_2d, inner_buf, t_x, w_norm, ch, ht, c_buf, gdot, gtx, ght, gwn, dc_mlr,
            num_rows, dim_out, tiles_n, ctx.c_spec.scalar,
            HAS_BIAS = ctx.has_bias, IS_MLR = ctx.is_mlr, C_IS_TENSOR = ctx.c_spec.is_tensor,
            NEED_C = (ctx.is_mlr and need_c), WANT_TX = want_tx, WANT_HT = want_ht, WANT_WN = want_wn,
            BLOCK_M = 64, BLOCK_N = 64
        )

        grad_x = None
        if need_x:
            grad_x_2d = torch.mm(gdot, w_2d)
            if ctx.has_bias:
                _add_scaled_row_kernel[(ceil_div(num_rows, 32), ceil_div(dim_in, 64))](
                    grad_x_2d, x_2d, gtx, t_x, c_buf, num_rows, dim_in, ctx.c_spec.scalar,
                    SCALE_IS_TENSOR = ctx.c_spec.is_tensor, DIV_U = True, BLOCK_M = 32, BLOCK_D = 64
                )
            grad_x = grad_x_2d.view(ctx.orig_shape)

        grad_w = grad_b = dc_bias = None
        if need_w or (ctx.has_bias and (need_b or need_c)):
            grad_w_2d = torch.mm(gdot.t(), x_2d)
            if ctx.has_bias or want_wn:
                block_o, block_d, single_pass = _row_tile_cfg(dim_in)
                num_o_blocks = ceil_div(dim_out, block_o)
                grad_b_1d = torch.empty(dim_out, device = dev, dtype = x_2d.dtype) if need_b else _dummy_buf(dev, x_2d.dtype)
                dc_b_blocks = torch.empty(num_o_blocks, device = dev, dtype = torch.float32) if (ctx.has_bias and need_c) else _dummy_buf(dev)

                _lorentz_weight_finalize_kernel[(num_o_blocks,)](
                    grad_w_2d, w_2d, b_1d, w_norm, ch, ght, gwn, c_buf, grad_b_1d, dc_b_blocks,
                    dim_out, dim_in, ctx.c_spec.scalar, ctx.max_angle,
                    HAS_BIAS = ctx.has_bias, C_IS_TENSOR = ctx.c_spec.is_tensor,
                    NEED_W = need_w, NEED_B = need_b, NEED_C = (ctx.has_bias and need_c),
                    HAS_GWN = want_wn, SINGLE_PASS = single_pass, BLOCK_O = block_o, BLOCK_D = block_d
                )
                if need_b:
                    grad_b = grad_b_1d
                if ctx.has_bias and need_c:
                    dc_bias = dc_b_blocks.sum()
            if need_w:
                grad_w = grad_w_2d

        grad_c = None
        if need_c:
            total_c = dc_mlr.sum() if ctx.is_mlr else torch.zeros((), device = dev, dtype = torch.float32)
            if ctx.has_bias:
                if exists(dc_bias):
                    total_c = total_c + dc_bias
                total_c = total_c + (0.5 * gtx * x_sq / t_x).sum()
            grad_c = ctx.c_spec.restore_grad(total_c)

        return grad_x, grad_w, grad_b, grad_c, None, None, None, None

class _TritonAntipodalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_3d: Tensor, y_3d: Tensor, scale: Tensor | None, bias: Tensor | None, curv: Tensor | None, curv_scalar: float, c_per_batch: bool, input_scale: float, base_out_scale: float, apply_curv_scale: bool, eps: float):
        orig_dtype = x_3d.dtype
        batch, m, dim = x_3d.shape
        n, dev = y_3d.shape[1], x_3d.device

        x_c, y_c = x_3d.contiguous(), y_3d.contiguous()
        c_is_t = exists(curv)
        c_buf = curv.float().contiguous().view(-1) if c_is_t else _dummy_buf(dev)
        has_scale, has_bias = exists(scale), exists(bias)
        scale_buf = scale.contiguous() if has_scale else _dummy_buf(dev, orig_dtype)
        bias_buf = bias.contiguous() if has_bias else _dummy_buf(dev, orig_dtype)
        block_m, block_d, single_pass = _row_tile_cfg(dim)

        x_sq, u_x = torch.empty((batch, m), device = dev, dtype = torch.float32), torch.empty((batch, m), device = dev, dtype = torch.float32)
        _row_sq_time_kernel[(ceil_div(batch * m, block_m),)](
            x_c, c_buf, x_sq, u_x, batch * m, dim, m, curv_scalar, input_scale * input_scale,
            C_IS_TENSOR = c_is_t, C_PER_BATCH = c_per_batch,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        y_sq, u_y = torch.empty((batch, n), device = dev, dtype = torch.float32), torch.empty((batch, n), device = dev, dtype = torch.float32)
        _row_sq_time_kernel[(ceil_div(batch * n, block_m),)](
            y_c, c_buf, y_sq, u_y, batch * n, dim, n, curv_scalar, 1.0,
            C_IS_TENSOR = c_is_t, C_PER_BATCH = c_per_batch,
            SINGLE_PASS = single_pass, BLOCK_M = block_m, BLOCK_D = block_d
        )

        save_dot = any(ctx.needs_input_grad)
        use_fused_tc_mm = orig_dtype in (torch.float16, torch.bfloat16) and batch == 1 and m >= 16 and n >= 16 and dim >= 16
        out = torch.empty((batch, m, n), device = dev, dtype = orig_dtype)

        if use_fused_tc_mm:
            dot = torch.empty((1, m, n), device = dev, dtype = torch.float32) if save_dot else _dummy_buf(dev)
            _antipodal_mm_fwd_kernel[(ceil_div(m, 64), ceil_div(n, 64))](
                x_c, y_c, x_sq, y_sq, u_x, u_y, c_buf, scale_buf, bias_buf, out, dot,
                m, n, dim, curv_scalar, eps, input_scale, base_out_scale,
                C_IS_TENSOR = c_is_t, HAS_SCALE = has_scale, HAS_BIAS = has_bias,
                APPLY_CURV_SCALE = apply_curv_scale, SAVE_DOT = save_dot,
                BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64 if dim >= 64 else 32,
                num_warps = 4, num_stages = 4
            )
            x_saved, y_saved = x_c, y_c
        else:
            x_f = x_c.float() if orig_dtype != torch.float32 else x_c
            y_f = y_c.float() if orig_dtype != torch.float32 else y_c
            dot = _batched_mm(x_f, y_f.mT).contiguous()
            _antipodal_epilogue_fwd_kernel[(ceil_div(m, 64), ceil_div(n, 64), batch)](
                dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf, bias_buf, out,
                m, n, curv_scalar, eps, input_scale, base_out_scale,
                C_IS_TENSOR = c_is_t, C_PER_BATCH = c_per_batch,
                HAS_SCALE = has_scale, HAS_BIAS = has_bias, APPLY_CURV_SCALE = apply_curv_scale,
                BLOCK_M = 64, BLOCK_N = 64
            )
            x_saved, y_saved = x_f, y_f

        ctx.save_for_backward(x_saved, y_saved, dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf)
        ctx.orig_dtype, ctx.use_tc_bwd, ctx.has_scale, ctx.has_bias = orig_dtype, use_fused_tc_mm, has_scale, has_bias
        ctx.c_is_t, ctx.c_per_batch = c_is_t, c_per_batch
        ctx.c_shape = curv.shape if c_is_t else None
        ctx.c_dtype = curv.dtype if c_is_t else torch.float32
        ctx.curv_scalar, ctx.input_scale, ctx.base_out_scale, ctx.apply_curv_scale, ctx.eps = curv_scalar, input_scale, base_out_scale, apply_curv_scale, eps
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_s, y_s, dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf = ctx.saved_tensors
        batch, m, dim = x_s.shape
        n, dev = y_s.shape[1], x_s.device

        need_x, need_y, need_scale_in, need_bias_in, need_c_in = ctx.needs_input_grad[:5]
        need_scale, need_bias, need_c = ctx.has_scale and need_scale_in, ctx.has_bias and need_bias_in, ctx.c_is_t and need_c_in

        gdot = torch.empty((batch, m, n), device = dev, dtype = ctx.orig_dtype if ctx.use_tc_bwd else torch.float32)
        cx = torch.zeros((batch, m), device = dev, dtype = torch.float32) if need_x else _dummy_buf(dev)
        cy = torch.zeros((batch, n), device = dev, dtype = torch.float32) if need_y else _dummy_buf(dev)
        gscale = torch.zeros(n, device = dev, dtype = torch.float32) if need_scale else _dummy_buf(dev)
        gbias = torch.zeros(n, device = dev, dtype = torch.float32) if need_bias else _dummy_buf(dev)

        tiles_m, tiles_n = ceil_div(m, 32), ceil_div(n, 32)
        dc_tiles = torch.empty((batch, tiles_m * tiles_n), device = dev, dtype = torch.float32) if need_c else _dummy_buf(dev)

        _antipodal_bwd_kernel[(tiles_m, tiles_n, batch)](
            grad_out.contiguous().view(batch, m, n), dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf,
            gdot, cx, cy, gscale, gbias, dc_tiles,
            m, n, tiles_m, tiles_n, ctx.curv_scalar, ctx.eps, ctx.input_scale, ctx.base_out_scale,
            C_IS_TENSOR = ctx.c_is_t, C_PER_BATCH = ctx.c_per_batch,
            HAS_SCALE = ctx.has_scale, APPLY_CURV_SCALE = ctx.apply_curv_scale,
            NEED_X = need_x, NEED_Y = need_y, NEED_SCALE = need_scale, NEED_BIAS = need_bias, NEED_C = need_c,
            BLOCK_M = 32, BLOCK_N = 32, num_warps = 4
        )

        dummy_s = _dummy_buf(dev)
        grad_x = grad_y = None
        if need_x:
            gx = _batched_mm(gdot, y_s).contiguous()
            _add_scaled_row_kernel[(ceil_div(batch * m, 32), ceil_div(dim, 64))](
                gx, x_s, cx, u_x, dummy_s, batch * m, dim, ctx.input_scale * ctx.input_scale,
                SCALE_IS_TENSOR = False, DIV_U = True, BLOCK_M = 32, BLOCK_D = 64
            )
            grad_x = gx.to(ctx.orig_dtype) if gx.dtype != ctx.orig_dtype else gx

        if need_y:
            gy = _batched_mm(gdot.mT, x_s).contiguous()
            _add_scaled_row_kernel[(ceil_div(batch * n, 32), ceil_div(dim, 64))](
                gy, y_s, cy, u_y, dummy_s, batch * n, dim, 1.0,
                SCALE_IS_TENSOR = False, DIV_U = True, BLOCK_M = 32, BLOCK_D = 64
            )
            grad_y = gy.to(ctx.orig_dtype) if gy.dtype != ctx.orig_dtype else gy

        grad_scale = gscale.to(ctx.orig_dtype) if need_scale else None
        grad_bias = gbias.to(ctx.orig_dtype) if need_bias else None
        grad_c = (dc_tiles.sum(dim = -1) if ctx.c_per_batch else dc_tiles.sum()).reshape(ctx.c_shape).to(ctx.c_dtype) if need_c else None
        return grad_x, grad_y, grad_scale, grad_bias, grad_c, None, None, None, None, None, None

# public api

def triton_clip_space_norm(spatial: Tensor, max_norm: float, eps: float = 1e-8) -> Tensor:
    return _TritonRadialFn.apply(spatial, None, 0., RADIAL_CLIP_NORM, float(max_norm), float(eps))

def triton_expmap0(tangent: Tensor, curvature: float | Tensor = 1., max_norm: float | None = 15.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonRadialFn.apply(tangent, curv, curv_scalar, RADIAL_EXPMAP0, float(max_norm) if exists(max_norm) else -1., 0.)

def triton_logmap0(point: Tensor, curvature: float | Tensor = 1.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonRadialFn.apply(point, curv, curv_scalar, RADIAL_LOGMAP0, -1., 0.)

def triton_lorentz_to_poincare(point: Tensor, curvature: float | Tensor = 1.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonRadialFn.apply(point, curv, curv_scalar, RADIAL_LORENTZ_TO_POINCARE, -1., 0.)

def triton_poincare_to_lorentz(poincare: Tensor, curvature: float | Tensor = 1., eps: float = 1e-6) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonRadialFn.apply(poincare, curv, curv_scalar, RADIAL_POINCARE_TO_LORENTZ, -1., float(eps))

def triton_feature_scaling(
    features: Tensor,
    scale_logit: Tensor,
    curvature: float | Tensor = 1.,
    *,
    atanh_alpha: float,
    eps: float = 1e-5,
    apply_expmap: bool = False,
    max_norm: float | None = 15.
) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonFeatureScalingFn.apply(
        features, scale_logit, curv, curv_scalar,
        float(atanh_alpha), float(eps), bool(apply_expmap),
        float(max_norm) if exists(max_norm) else -1.
    )

def triton_lorentz_lerp(start: Tensor, end: Tensor, weight: float | Tensor, curvature: float | Tensor = 1.) -> Tensor:
    if start.shape != end.shape:
        start, end = torch.broadcast_tensors(start, end)
    w, w_scalar = _prep_scalar(weight)
    curv, curv_scalar = _prep_scalar(curvature)
    return _TritonLorentzLerpFn.apply(start, end, w, w_scalar, curv, curv_scalar)

def triton_lorentz_distance(first: Tensor, second: Tensor, curvature: float | Tensor = 1., keepdim: bool = False, eps: float = 1e-6) -> Tensor:
    if first.shape != second.shape:
        first, second = torch.broadcast_tensors(first, second)
    curv, curv_scalar = _prep_scalar(curvature)
    dist = _TritonLorentzDistFn.apply(first, second, curv, curv_scalar, float(eps))
    return dist.unsqueeze(-1) if keepdim else dist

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
        out = torch.nn.functional.linear(point, weight)
        return triton_clip_space_norm(out, max_norm, eps = eps) if exists(max_norm) else out

    curv, curv_scalar = _prep_scalar(curvature)
    out = _TritonLorentzLinearFn.apply(point, weight, bias, curv, curv_scalar, bool(is_mlr), float(max_angle), float(eps))
    return triton_clip_space_norm(out, max_norm, eps = eps) if (not is_mlr and exists(max_norm)) else out

def triton_antipodal_linear(
    point: Tensor,
    weight: Tensor,
    curvature: float | Tensor = 1.,
    *,
    scale: Tensor | None = None,
    bias: Tensor | None = None,
    input_scale: float = 1.,
    base_out_scale: float = 1.,
    apply_curv_scale: bool = False,
    eps: float = 1e-6
) -> Tensor:
    orig_shape = point.shape
    curv, curv_scalar = _prep_scalar(curvature)
    out = _TritonAntipodalFn.apply(
        point.reshape(1, -1, orig_shape[-1]), weight.unsqueeze(0), scale, bias, curv, curv_scalar, False,
        float(input_scale), float(base_out_scale), bool(apply_curv_scale), float(eps)
    )
    return out.reshape(*orig_shape[:-1], weight.shape[0])

def triton_antipodal_minkowski_sim(queries: Tensor, keys: Tensor, curvature: float | Tensor = 1., eps: float = 1e-6) -> Tensor:
    if keys.ndim == 2:
        return triton_antipodal_linear(queries, keys, curvature, eps = eps)

    prefix = queries.shape[:-2]
    batch = math.prod(prefix)
    i, dim = queries.shape[-2:]
    j = keys.shape[-2]
    curv, curv_scalar, c_per_batch = _broadcast_pairwise_curv(curvature, prefix, batch)

    out = _TritonAntipodalFn.apply(
        queries.reshape(batch, i, dim), keys.expand(*prefix, j, dim).reshape(batch, j, dim),
        None, None, curv, curv_scalar, c_per_batch, 1., 1., False, float(eps)
    )
    return out.reshape(*prefix, i, j)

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
