from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

# native apple silicon (metal / mps) fused kernels for hyperbolic mlp

DTYPE_TO_MSL = {
    torch.float16:  'half',
    torch.bfloat16: 'bfloat',
    torch.float32:  'float',
}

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

def is_mps_hyperbolic_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def can_use_mps_hyperbolic(*tensors: Tensor | float | None) -> bool:
    if not is_mps_hyperbolic_available():
        return False

    has_tensor = False
    for t in tensors:
        if not torch.is_tensor(t):
            continue
        if t.device.type != 'mps' or t.numel() == 0 or t.dtype not in DTYPE_TO_MSL:
            return False
        has_tensor = True

    return has_tensor

def select_tg_size(dim: int) -> int:
    if dim <= 128:
        return 32
    if dim <= 256:
        return 64
    if dim <= 512:
        return 128
    return 256

@lru_cache(maxsize = 4)
def _dummy_buf(dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.empty(1, dtype = dtype, device = 'mps')

@dataclass(frozen = True)
class _ScalarSpec:
    tensor: Tensor | None
    scalar: float
    buf: Tensor
    is_tensor: float
    shape: torch.Size | None
    dtype: torch.dtype

    def restore_grad(self, grad: Tensor) -> Tensor:
        return grad.reshape(self.shape).to(self.dtype)

def _prep_scalar(val: float | Tensor) -> tuple[Tensor | None, float]:
    return (val, 0.) if torch.is_tensor(val) else (None, float(val))

def _scalar_spec(t: Tensor | None, scalar: float) -> _ScalarSpec:
    if exists(t):
        return _ScalarSpec(t, 0., t.float().contiguous().reshape(1), 1., t.shape, t.dtype)
    return _ScalarSpec(None, scalar, _dummy_buf(), 0., None, torch.float32)

def _batched_mm(a: Tensor, b: Tensor) -> Tensor:
    return torch.mm(a[0], b[0]).unsqueeze(0) if a.shape[0] == 1 else torch.bmm(a, b)

def _reduce_partials(buf: Tensor, dim: int) -> Tensor:
    return (buf.squeeze(dim) if buf.shape[dim] == 1 else buf.sum(dim = dim)).contiguous()

def _broadcast_pairwise_curv(c: float | Tensor, prefix: tuple[int, ...], batch: int) -> tuple[Tensor | None, float, bool]:
    if not torch.is_tensor(c):
        return None, float(c), False
    if c.numel() == 1:
        return c, 0., False
    if c.ndim == len(prefix) + 2 and c.shape[-2:] == (1, 1):
        c = c.squeeze(-1).squeeze(-1)
    return c.expand(*prefix).reshape(batch), 0., True

# metal shaders

def build_hyperbolic_metal_source(msl_type: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

#define RADIAL_CLIP_NORM           0u
#define RADIAL_EXPMAP0             1u
#define RADIAL_LOGMAP0             2u
#define RADIAL_LORENTZ_TO_POINCARE 3u
#define RADIAL_POINCARE_TO_LORENTZ 4u

// analytic hyperboloid math (smooth at zero)

inline float cosh_sqrt_f(float u) {{
    if (u < 1e-4f) return 1.0f + u * (0.5f + u * ((1.0f / 24.0f) + u * (1.0f / 720.0f)));
    return cosh(sqrt(u));
}}

inline float sinh_over_sqrt_f(float u) {{
    if (u < 1e-4f) return 1.0f + u * ((1.0f / 6.0f) + u * ((1.0f / 120.0f) + u * (1.0f / 5040.0f)));
    float r = sqrt(u);
    return sinh(r) / r;
}}

inline float sinh_over_sqrt_deriv_f(float u) {{
    if (u < 0.2f) {{
        return (1.0f / 6.0f) + u * ((1.0f / 60.0f) + u * ((1.0f / 1680.0f) + u * ((1.0f / 90720.0f) + u * (1.0f / 7983360.0f))));
    }}
    float r = sqrt(u);
    return (cosh(r) - sinh(r) / r) / (2.0f * u);
}}

inline float asinh_over_sqrt_f(float u) {{
    if (u < 1e-4f) return 1.0f + u * ((-1.0f / 6.0f) + u * ((3.0f / 40.0f) + u * (-5.0f / 112.0f)));
    float r = sqrt(u);
    return asinh(r) / r;
}}

inline float asinh_over_sqrt_deriv_from_f(float u, float a_val, float inv_r) {{
    if (u < 0.1f) {{
        return (-1.0f / 6.0f) + u * ((3.0f / 20.0f) + u * ((-15.0f / 112.0f) + u * ((35.0f / 288.0f) + u * ((-315.0f / 2816.0f) + u * (693.0f / 6656.0f)))));
    }}
    return (inv_r - a_val) / (2.0f * u);
}}

inline float minkowski_hyp_f(float x_sq, float y_sq, float u_x, float u_y, float c) {{
    return (x_sq + y_sq + c * x_sq * y_sq) / (1.0f + u_x * u_y);
}}

inline float minkowski_dhyp_dc_f(float x_sq, float y_sq, float u_x, float u_y) {{
    float diff = x_sq - y_sq;
    float sum_u = u_x + u_y;
    return -(diff * diff) / (2.0f * u_x * u_y * sum_u * sum_u);
}}

inline float load_scalar(device const float* buf, float fallback, float is_tensor) {{
    return (is_tensor > 0.5f) ? buf[0] : fallback;
}}

// simd & threadgroup reduction helpers

template <uint K>
inline void tg_sum_n(thread float (&v)[K], threadgroup float (&s)[K][8], uint tg_size, uint sg, uint lane) {{
    for (uint i = 0u; i < K; ++i) v[i] = simd_sum(v[i]);
    if (tg_size <= 32u) return;
    uint num_sgs = (tg_size + 31u) >> 5u;
    if (lane == 0u) {{
        for (uint i = 0u; i < K; ++i) s[i][sg] = v[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        for (uint i = 0u; i < K; ++i) {{
            float t = simd_sum(lane < num_sgs ? s[i][lane] : 0.0f);
            if (lane == 0u) s[i][0] = t;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < K; ++i) v[i] = s[i][0];
}}

inline float tg_sum_f(float v, threadgroup float* scratch, uint tg_size, uint sg, uint lane) {{
    v = simd_sum(v);
    if (tg_size <= 32u) return v;
    uint num_sgs = (tg_size + 31u) >> 5u;
    if (lane == 0u) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        float total = simd_sum(lane < num_sgs ? scratch[lane] : 0.0f);
        if (lane == 0u) scratch[0] = total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}}

inline float half_simd_sum_f(float v) {{
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}}

inline void flush_col_partials(
    thread const float (&acc)[4],
    device float* part_buf,
    threadgroup float (&s_col)[16][16],
    ulong col_base,
    ulong N,
    ulong row_tile_off,
    uint tx,
    uint ty
) {{
    for (uint k = 0u; k < 4u; ++k) {{
        s_col[ty][tx] = acc[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong col = col_base + (ulong)(k * 16u);
        if (ty == 0u && col < N) {{
            float sum = 0.0f;
            for (uint i = 0u; i < 16u; ++i) sum += s_col[i][tx];
            part_buf[row_tile_off + col] = sum;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}

inline void flush_tile_scalar(
    float val,
    device float* out_buf,
    threadgroup float (&s_c)[8],
    ulong tile_idx,
    uint sg,
    uint lane
) {{
    float sc = simd_sum(val);
    if (lane == 0u) s_c[sg] = sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        float total = simd_sum(lane < 8u ? s_c[lane] : 0.0f);
        if (lane == 0u) out_buf[tile_idx] = total;
    }}
}}

// 1. unified radial primitives

inline void radial_eval(uint mode, float s, float c, float max_norm, float eps, thread float& alpha, thread float& da_ds, thread float& da_dc) {{
    alpha = 1.0f; da_ds = 0.0f; da_dc = 0.0f;

    if (mode == RADIAL_CLIP_NORM) {{
        float s_eps = s + eps * eps;
        float r = sqrt(s_eps);
        if (r > max_norm) {{
            alpha = max_norm / r;
            da_ds = -0.5f * alpha / s_eps;
        }}
    }} else if (mode == RADIAL_EXPMAP0) {{
        float u = c * s;
        if (max_norm > 0.0f && u > max_norm * max_norm) {{
            alpha = sinh(max_norm) * rsqrt(u);
            da_ds = -0.5f * alpha / s;
            da_dc = -0.5f * alpha / c;
        }} else {{
            alpha = sinh_over_sqrt_f(u);
            float gp = sinh_over_sqrt_deriv_f(u);
            da_ds = c * gp; da_dc = s * gp;
        }}
    }} else if (mode == RADIAL_LOGMAP0) {{
        float u = c * s;
        alpha = asinh_over_sqrt_f(u);
        float ap = asinh_over_sqrt_deriv_from_f(u, alpha, rsqrt(1.0f + u));
        da_ds = c * ap; da_dc = s * ap;
    }} else if (mode == RADIAL_LORENTZ_TO_POINCARE) {{
        float t = sqrt(1.0f + c * s);
        alpha = 1.0f / (1.0f + t);
        float d = -0.5f * alpha * alpha / t;
        da_ds = c * d; da_dc = s * d;
    }} else {{
        float u = c * s;
        if (u < 1.0f - eps) {{
            alpha = 2.0f / (1.0f - u);
            float d = 0.5f * alpha * alpha;
            da_ds = c * d; da_dc = s * d;
        }} else {{
            alpha = 2.0f / eps;
        }}
    }}
}}

kernel void radial_fwd(
    device const {msl_type}* x_buf   [[buffer(0)]],
    device const float*      c_buf   [[buffer(1)]],
    device {msl_type}*       out_buf [[buffer(2)]],
    constant ulong4&         dims    [[buffer(3)]],
    constant float4&         params  [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float c = load_scalar(c_buf, params.x, params.w);
    ulong base = row * D;
    threadgroup float scratch[8];

    float xr[4];
    float s = 0.0f;
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float v = (float)x_buf[base + d];
            xr[k] = v; s += v * v;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float v = (float)x_buf[base + d];
            s += v * v;
        }}
    }}

    s = tg_sum_f(s, scratch, tg_size, sg, lane);
    float alpha, da_ds, da_dc;
    radial_eval((uint)dims.z, s, c, params.y, params.z, alpha, da_ds, da_dc);

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(alpha * xr[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            out_buf[base + d] = ({msl_type})(alpha * (float)x_buf[base + d]);
        }}
    }}
}}

kernel void radial_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const {msl_type}* x_buf        [[buffer(1)]],
    device const float*      c_buf        [[buffer(2)]],
    device {msl_type}*       grad_x_buf   [[buffer(3)]],
    device float*            dc_rows_buf  [[buffer(4)]],
    constant ulong4&         dims         [[buffer(5)]],
    constant float4&         params       [[buffer(6)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float c = load_scalar(c_buf, params.x, params.w);
    ulong base = row * D;
    threadgroup float scratch[2][8];

    float xr[4], gr[4];
    float acc[2] = {{0.0f, 0.0f}};
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float xv = (float)x_buf[base + d], gv = (float)grad_out_buf[base + d];
            xr[k] = xv; gr[k] = gv;
            acc[0] += xv * xv; acc[1] += gv * xv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float xv = (float)x_buf[base + d], gv = (float)grad_out_buf[base + d];
            acc[0] += xv * xv; acc[1] += gv * xv;
        }}
    }}

    tg_sum_n<2>(acc, scratch, tg_size, sg, lane);
    float alpha, da_ds, da_dc;
    radial_eval((uint)dims.z, acc[0], c, params.y, params.z, alpha, da_ds, da_dc);
    float x_coeff = 2.0f * da_ds * acc[1];

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            grad_x_buf[base + d] = ({msl_type})(alpha * gr[k] + x_coeff * xr[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            grad_x_buf[base + d] = ({msl_type})(alpha * (float)grad_out_buf[base + d] + x_coeff * (float)x_buf[base + d]);
        }}
    }}

    if (dims.w && tid == 0u) dc_rows_buf[row] = da_dc * acc[1];
}}

// 2. fused hyperbolic feature scaling (+ optional expmap0)

inline void feature_scaling_expmap_bwd_eval(
    float c, float gamma, float sb, float gb, float max_norm,
    thread float& k_scale, thread float& b_coeff, thread float& d_gamma, thread float& dc_exp
) {{
    float u = c * gamma * gamma * sb;
    if (max_norm > 0.0f && u > max_norm * max_norm) {{
        k_scale = gamma * sinh(max_norm) * rsqrt(u);
        d_gamma = 0.0f;
        dc_exp = gb * (-0.5f * k_scale / c);
        b_coeff = -gb * k_scale / sb;
    }} else {{
        float gp = sinh_over_sqrt_deriv_f(u);
        float g3 = gamma * gamma * gamma;
        k_scale = gamma * sinh_over_sqrt_f(u);
        d_gamma = gb * cosh_sqrt_f(u);
        dc_exp = gb * g3 * sb * gp;
        b_coeff = 2.0f * gb * g3 * c * gp;
    }}
}}

kernel void feature_scaling_fwd(
    device const {msl_type}* x_buf     [[buffer(0)]],
    device const float*      logit_buf [[buffer(1)]],
    device const float*      c_buf     [[buffer(2)]],
    device {msl_type}*       out_buf   [[buffer(3)]],
    constant ulong4&         dims      [[buffer(4)]],
    constant float4&         params    [[buffer(5)]],
    constant float4&         extra     [[buffer(6)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float c = load_scalar(c_buf, params.x, params.w);
    float inv_d = 1.0f / (float)D, inv_sqrt_d = rsqrt((float)D);
    float sig = 1.0f / (1.0f + exp(-logit_buf[0]));
    float gamma = (params.y * rsqrt(max(c, 1e-4f))) * sig;

    ulong base = row * D;
    threadgroup float scratch[8];

    float xr[4], br[4];
    float sx = 0.0f;
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float v = (float)x_buf[base + d];
            xr[k] = v; sx += v * v;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float v = (float)x_buf[base + d];
            sx += v * v;
        }}
    }}

    sx = tg_sum_f(sx, scratch, tg_size, sg, lane);
    float inv_rms = rsqrt(sx * inv_d + params.z);

    float sb = 0.0f;
    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float b = tanh(xr[k] * inv_rms) * inv_sqrt_d;
            br[k] = b; sb += b * b;
        }}
    }} else if (dims.z) {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float b = tanh((float)x_buf[base + d] * inv_rms) * inv_sqrt_d;
            sb += b * b;
        }}
    }}

    float scale = gamma;
    if (dims.z) {{
        sb = tg_sum_f(sb, scratch, tg_size, sg, lane);
        float alpha, da_ds, da_dc;
        radial_eval(RADIAL_EXPMAP0, sb * gamma * gamma, c, extra.x, 0.0f, alpha, da_ds, da_dc);
        scale = gamma * alpha;
    }}

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(scale * br[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float b = tanh((float)x_buf[base + d] * inv_rms) * inv_sqrt_d;
            out_buf[base + d] = ({msl_type})(scale * b);
        }}
    }}
}}

kernel void feature_scaling_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const {msl_type}* x_buf        [[buffer(1)]],
    device const float*      logit_buf    [[buffer(2)]],
    device const float*      c_buf        [[buffer(3)]],
    device {msl_type}*       grad_x_buf   [[buffer(4)]],
    device float*            dlogit_rows  [[buffer(5)]],
    device float*            dc_rows      [[buffer(6)]],
    constant ulong4&         dims         [[buffer(7)]],
    constant float4&         params       [[buffer(8)]],
    constant float4&         extra        [[buffer(9)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    uint do_expmap = (uint)dims.z;
    uint flags = (uint)dims.w;
    float c = load_scalar(c_buf, params.x, params.w);
    float inv_d = 1.0f / (float)D, inv_sqrt_d = rsqrt((float)D);
    float sig = 1.0f / (1.0f + exp(-logit_buf[0]));
    float gamma = (params.y * rsqrt(max(c, 1e-4f))) * sig;

    ulong base = row * D;
    threadgroup float scratch[2][8];

    float xr[4], gr[4], zr[4], tr[4], dzr[4];
    float sx = 0.0f;
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float xv = (float)x_buf[base + d];
            xr[k] = xv; gr[k] = (float)grad_out_buf[base + d]; sx += xv * xv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float xv = (float)x_buf[base + d];
            sx += xv * xv;
        }}
    }}

    sx = tg_sum_f(sx, scratch[0], tg_size, sg, lane);
    float inv_rms = rsqrt(sx * inv_d + params.z);

    float acc[2] = {{0.0f, 0.0f}};
    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float z = xr[k] * inv_rms, th = tanh(z), b = th * inv_sqrt_d;
            zr[k] = z; tr[k] = th;
            acc[0] += b * b; acc[1] += gr[k] * b;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float b = tanh((float)x_buf[base + d] * inv_rms) * inv_sqrt_d;
            acc[0] += b * b; acc[1] += (float)grad_out_buf[base + d] * b;
        }}
    }}

    if (do_expmap) tg_sum_n<2>(acc, scratch, tg_size, sg, lane);
    else           acc[1] = tg_sum_f(acc[1], scratch[0], tg_size, sg, lane);

    float k_scale = gamma, b_coeff = 0.0f, d_gamma = acc[1], dc_exp = 0.0f;
    if (do_expmap) {{
        feature_scaling_expmap_bwd_eval(c, gamma, acc[0], acc[1], extra.x, k_scale, b_coeff, d_gamma, dc_exp);
    }}

    float q = 0.0f;
    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float th = tr[k];
            float db = k_scale * gr[k] + b_coeff * (th * inv_sqrt_d);
            float dz = db * inv_sqrt_d * (1.0f - th * th);
            dzr[k] = dz; q += dz * zr[k];
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float z = (float)x_buf[base + d] * inv_rms, th = tanh(z);
            float db = k_scale * (float)grad_out_buf[base + d] + b_coeff * (th * inv_sqrt_d);
            q += db * inv_sqrt_d * (1.0f - th * th) * z;
        }}
    }}

    float q_mean = tg_sum_f(q, scratch[0], tg_size, sg, lane) * inv_d;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            grad_x_buf[base + d] = ({msl_type})(inv_rms * (dzr[k] - q_mean * zr[k]));
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float z = (float)x_buf[base + d] * inv_rms, th = tanh(z);
            float db = k_scale * (float)grad_out_buf[base + d] + b_coeff * (th * inv_sqrt_d);
            float dz = db * inv_sqrt_d * (1.0f - th * th);
            grad_x_buf[base + d] = ({msl_type})(inv_rms * (dz - q_mean * z));
        }}
    }}

    if (tid == 0u) {{
        if (flags & 1u) dlogit_rows[row] = d_gamma * gamma * (1.0f - sig);
        if (flags & 2u) {{
            float dc_scale = (c > 1e-4f) ? (d_gamma * (-0.5f * gamma / c)) : 0.0f;
            dc_rows[row] = dc_exp + dc_scale;
        }}
    }}
}}

// 3. fused lorentz_lerp & lorentz_distance

kernel void lorentz_lerp_fwd(
    device const {msl_type}* a_buf   [[buffer(0)]],
    device const {msl_type}* b_buf   [[buffer(1)]],
    device const float*      w_buf   [[buffer(2)]],
    device const float*      c_buf   [[buffer(3)]],
    device {msl_type}*       out_buf [[buffer(4)]],
    constant ulong4&         dims    [[buffer(5)]],
    constant float4&         params  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float w = load_scalar(w_buf, params.x, params.z);
    float c = load_scalar(c_buf, params.y, params.w);
    float omw = 1.0f - w, w_prod = max(w * omw, 0.0f);

    ulong base = row * D;
    threadgroup float scratch[3][8];

    float ar[4], br[4];
    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float av = (float)a_buf[base + d], bv = (float)b_buf[base + d];
            ar[k] = av; br[k] = bv;
            acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d], bv = (float)b_buf[base + d];
            acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv;
        }}
    }}

    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);
    float ua = sqrt(1.0f + c * acc[0]), ub = sqrt(1.0f + c * acc[1]);
    float chord = max(2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]), 0.0f);
    float inv_den = rsqrt(1.0f + c * w_prod * chord);
    float ca = omw * inv_den, cb = w * inv_den;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(ca * ar[k] + cb * br[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            out_buf[base + d] = ({msl_type})(ca * (float)a_buf[base + d] + cb * (float)b_buf[base + d]);
        }}
    }}
}}

kernel void lorentz_lerp_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const {msl_type}* a_buf        [[buffer(1)]],
    device const {msl_type}* b_buf        [[buffer(2)]],
    device const float*      w_buf        [[buffer(3)]],
    device const float*      c_buf        [[buffer(4)]],
    device {msl_type}*       grad_a_buf   [[buffer(5)]],
    device {msl_type}*       grad_b_buf   [[buffer(6)]],
    device float*            dw_rows_buf  [[buffer(7)]],
    device float*            dc_rows_buf  [[buffer(8)]],
    constant ulong4&         dims         [[buffer(9)]],
    constant float4&         params       [[buffer(10)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    uint flags = (uint)dims.z;
    float w = load_scalar(w_buf, params.x, params.z);
    float c = load_scalar(c_buf, params.y, params.w);
    float omw = 1.0f - w, wp_raw = w * omw, w_prod = max(wp_raw, 0.0f);

    ulong base = row * D;
    threadgroup float scratch[5][8];

    float ar[4], br[4], gr[4];
    float acc[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    bool cached = (D <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            float av = (float)a_buf[base + d], bv = (float)b_buf[base + d], gv = (float)grad_out_buf[base + d];
            ar[k] = av; br[k] = bv; gr[k] = gv;
            acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv; acc[3] += gv * av; acc[4] += gv * bv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d], bv = (float)b_buf[base + d], gv = (float)grad_out_buf[base + d];
            acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv; acc[3] += gv * av; acc[4] += gv * bv;
        }}
    }}

    tg_sum_n<5>(acc, scratch, tg_size, sg, lane);
    float sa = acc[0], sb = acc[1], ab = acc[2], ga = acc[3], gb = acc[4];

    float ua = sqrt(1.0f + c * sa), ub = sqrt(1.0f + c * sb);
    float raw_chord = 2.0f * (minkowski_hyp_f(sa, sb, ua, ub, c) - ab);
    float chord = max(raw_chord, 0.0f);
    float inv_den = rsqrt(1.0f + c * w_prod * chord);

    float q = -0.5f * (omw * ga + w * gb) * inv_den * inv_den * inv_den;
    float g_hyp = (raw_chord > 0.0f) ? (2.0f * q * c * w_prod) : 0.0f;
    float fa_g = omw * inv_den, fa_a = g_hyp * (ub / ua);
    float fb_g = w * inv_den,   fb_b = g_hyp * (ua / ub);

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size, ++k) {{
            if (flags & 1u) grad_a_buf[base + d] = ({msl_type})(fa_g * gr[k] + fa_a * ar[k] - g_hyp * br[k]);
            if (flags & 2u) grad_b_buf[base + d] = ({msl_type})(fb_g * gr[k] + fb_b * br[k] - g_hyp * ar[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d], bv = (float)b_buf[base + d], gv = (float)grad_out_buf[base + d];
            if (flags & 1u) grad_a_buf[base + d] = ({msl_type})(fa_g * gv + fa_a * av - g_hyp * bv);
            if (flags & 2u) grad_b_buf[base + d] = ({msl_type})(fb_g * gv + fb_b * bv - g_hyp * av);
        }}
    }}

    if (tid == 0u) {{
        if (flags & 4u) dw_rows_buf[row] = inv_den * (gb - ga) + ((wp_raw >= 0.0f) ? (q * c * chord * (1.0f - 2.0f * w)) : 0.0f);
        if (flags & 8u) dc_rows_buf[row] = q * w_prod * chord + g_hyp * minkowski_dhyp_dc_f(sa, sb, ua, ub);
    }}
}}

kernel void lorentz_dist_fwd(
    device const {msl_type}* a_buf   [[buffer(0)]],
    device const {msl_type}* b_buf   [[buffer(1)]],
    device const float*      c_buf   [[buffer(2)]],
    device {msl_type}*       out_buf [[buffer(3)]],
    constant ulong4&         dims    [[buffer(4)]],
    constant float4&         params  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float c = load_scalar(c_buf, params.x, params.w);
    ulong base = row * D;
    threadgroup float scratch[3][8];

    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d], bv = (float)b_buf[base + d];
        acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv;
    }}
    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);

    if (tid == 0u) {{
        float ua = sqrt(1.0f + c * acc[0]), ub = sqrt(1.0f + c * acc[1]);
        float safe_sq = max(2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]), 0.0f) + params.y;
        out_buf[row] = ({msl_type})(sqrt(safe_sq) * asinh_over_sqrt_f(0.25f * c * safe_sq));
    }}
}}

kernel void lorentz_dist_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const {msl_type}* a_buf        [[buffer(1)]],
    device const {msl_type}* b_buf        [[buffer(2)]],
    device const float*      c_buf        [[buffer(3)]],
    device {msl_type}*       grad_a_buf   [[buffer(4)]],
    device {msl_type}*       grad_b_buf   [[buffer(5)]],
    device float*            dc_rows_buf  [[buffer(6)]],
    constant ulong4&         dims         [[buffer(7)]],
    constant float4&         params       [[buffer(8)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    uint flags = (uint)dims.z;
    float c = load_scalar(c_buf, params.x, params.w);
    ulong base = row * D;
    threadgroup float scratch[3][8];

    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d], bv = (float)b_buf[base + d];
        acc[0] += av * av; acc[1] += bv * bv; acc[2] += av * bv;
    }}
    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);

    float g = (float)grad_out_buf[row];
    float ua = sqrt(1.0f + c * acc[0]), ub = sqrt(1.0f + c * acc[1]);
    float raw = 2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]);
    float safe_sq = max(raw, 0.0f) + params.y;
    float d_l = sqrt(safe_sq), u = 0.25f * c * safe_sq, inv_r = rsqrt(1.0f + u);
    float slope = (raw > 0.0f) ? (g * inv_r / d_l) : 0.0f;
    float ca_a = slope * (ub / ua), cb_b = slope * (ua / ub);

    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d], bv = (float)b_buf[base + d];
        if (flags & 1u) grad_a_buf[base + d] = ({msl_type})(ca_a * av - slope * bv);
        if (flags & 2u) grad_b_buf[base + d] = ({msl_type})(cb_b * bv - slope * av);
    }}

    if ((flags & 4u) && tid == 0u) {{
        float ap = asinh_over_sqrt_f(u);
        dc_rows_buf[row] = slope * minkowski_dhyp_dc_f(acc[0], acc[1], ua, ub) + g * 0.25f * d_l * d_l * d_l * asinh_over_sqrt_deriv_from_f(u, ap, inv_r);
    }}
}}

// 4. row norm/time & fused add_scaled_row helpers

kernel void row_sq_time(
    device const {msl_type}* x_buf  [[buffer(0)]],
    device const float*      c_buf  [[buffer(1)]],
    device float*            sq_buf [[buffer(2)]],
    device float*            u_buf  [[buffer(3)]],
    constant ulong4&         dims   [[buffer(4)]],
    constant float4&         params [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tg_size_v                 [[threads_per_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {{
    ulong M = dims.x, D = dims.y, B = dims.z;
    ulong row_in_b = (ulong)tgid.x, b = (ulong)tgid.y;
    if (row_in_b >= M || b >= B) return;

    ulong row = b * M + row_in_b;
    float c = (params.w > 0.5f) ? c_buf[(dims.w > 0u) ? b : 0ul] : params.x;

    ulong base = row * D;
    threadgroup float scratch[8];

    float s = 0.0f;
    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size_v.x) {{
        float v = (float)x_buf[base + d];
        s += v * v;
    }}
    s = tg_sum_f(s, scratch, tg_size_v.x, sg, lane) * params.y;

    if (tid == 0u) {{
        sq_buf[row] = s;
        u_buf[row] = sqrt(1.0f + c * s);
    }}
}}

kernel void add_scaled_row(
    device {msl_type}*       dst_buf   [[buffer(0)]],
    device const {msl_type}* src_buf   [[buffer(1)]],
    device const float*      coeff_buf [[buffer(2)]],
    device const float*      u_buf     [[buffer(3)]],
    device const float*      scale_buf [[buffer(4)]],
    constant ulong4&         dims      [[buffer(5)]],
    constant float4&         params    [[buffer(6)]],
    uint2 gid                          [[thread_position_in_grid]]
) {{
    ulong num_rows = dims.x, D = dims.y;
    ulong col = (ulong)gid.x, row = (ulong)gid.y;
    if (col >= D || row >= num_rows) return;

    float coeff = coeff_buf[row] * load_scalar(scale_buf, params.x, params.w);
    if (dims.z > 0u) coeff /= u_buf[row];
    ulong idx = row * D + col;
    dst_buf[idx] = ({msl_type})((float)dst_buf[idx] + coeff * (float)src_buf[idx]);
}}

// 5. fused lorentz linear & lorentz mlr

kernel void hyperplane_weight_stats(
    device const {msl_type}* w_buf     [[buffer(0)]],
    device const {msl_type}* b_buf     [[buffer(1)]],
    device const float*      c_buf     [[buffer(2)]],
    device float*            wnorm_buf [[buffer(3)]],
    device float*            ch_buf    [[buffer(4)]],
    device float*            ht_buf    [[buffer(5)]],
    constant ulong4&         dims      [[buffer(6)]],
    constant float4&         params    [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {{
    ulong O = dims.x, D = dims.y;
    ulong o = (ulong)tgid;
    if (o >= O) return;

    float c = load_scalar(c_buf, params.x, params.w);
    ulong base = o * D;
    threadgroup float scratch[8];

    float w_sq = 0.0f;
    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float v = (float)w_buf[base + d];
        w_sq += v * v;
    }}
    w_sq = tg_sum_f(w_sq, scratch, tg_size, sg, lane);

    if (tid == 0u) {{
        float wn = sqrt(w_sq + params.z * params.z);
        wnorm_buf[o] = wn;

        if (dims.z) {{
            float b = (float)b_buf[o], raw_a2 = c * b * b, max_a2 = params.y * params.y;
            bool clamped = raw_a2 > max_a2;
            float a2 = clamped ? max_a2 : raw_a2;
            float eff_b = clamped ? (b * (params.y * rsqrt(raw_a2))) : b;
            ch_buf[o] = cosh_sqrt_f(a2);
            ht_buf[o] = wn * eff_b * sinh_over_sqrt_f(a2);
        }} else {{
            ch_buf[o] = 1.0f;
            ht_buf[o] = 0.0f;
        }}
    }}
}}

kernel void lorentz_linear_fwd(
    device const {msl_type}* dot_buf   [[buffer(0)]],
    device const float*      tx_buf    [[buffer(1)]],
    device const float*      wnorm_buf [[buffer(2)]],
    device const float*      ch_buf    [[buffer(3)]],
    device const float*      ht_buf    [[buffer(4)]],
    device const float*      c_buf     [[buffer(5)]],
    device {msl_type}*       out_buf   [[buffer(6)]],
    device float*            inner_buf [[buffer(7)]],
    constant ulong4&         dims      [[buffer(8)]],
    constant float4&         params    [[buffer(9)]],
    uint2 gid                          [[thread_position_in_grid]]
) {{
    ulong M = dims.x, N = dims.y;
    ulong col = (ulong)gid.x, row = (ulong)gid.y;
    if (col >= N || row >= M) return;

    uint flags = (uint)dims.z;
    ulong idx = row * N + col;
    float inner = (float)dot_buf[idx];
    if (flags & 1u) inner = inner * ch_buf[col] + tx_buf[row] * ht_buf[col];
    if (flags & 4u) inner_buf[idx] = inner;

    float out = inner;
    if (flags & 2u) {{
        float c = load_scalar(c_buf, params.x, params.w);
        float v = inner / wnorm_buf[col];
        out = inner * asinh_over_sqrt_f(c * v * v);
    }}
    out_buf[idx] = ({msl_type})out;
}}

kernel void lorentz_linear_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const float*      inner_buf    [[buffer(1)]],
    device const float*      tx_buf       [[buffer(2)]],
    device const float*      wnorm_buf    [[buffer(3)]],
    device const float*      ch_buf       [[buffer(4)]],
    device const float*      ht_buf       [[buffer(5)]],
    device const float*      c_buf        [[buffer(6)]],
    device {msl_type}*       gdot_buf     [[buffer(7)]],
    device float*            gtx_part_buf [[buffer(8)]],
    device float*            ght_part_buf [[buffer(9)]],
    device float*            gwn_part_buf [[buffer(10)]],
    device float*            dc_tiles_buf [[buffer(11)]],
    constant ulong4&         dims         [[buffer(12)]],
    constant float4&         params       [[buffer(13)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong M = dims.x, N = dims.y, tiles_n = dims.w;
    uint flags = (uint)dims.z;
    bool has_bias = (flags & 1u) != 0u, is_mlr = (flags & 2u) != 0u, need_c = (flags & 4u) != 0u;
    bool want_tx  = has_bias && ((flags & 8u) || need_c);
    bool want_ht  = has_bias && ((flags & 16u) || (flags & 32u) || need_c);
    bool want_wn  = is_mlr && ((flags & 16u) != 0u);

    uint tx = tid & 15u, ty = tid >> 4u;
    ulong col_base = (ulong)tgid.x * 64ul + (ulong)tx;
    ulong row_base = (ulong)tgid.y * 64ul + (ulong)ty;

    float c = load_scalar(c_buf, params.x, params.w);
    float ch_r[4], ht_r[4], inv_wn_r[4];
    float acc_ht[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_wn[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_c = 0.0f;

    for (uint k = 0u; k < 4u; ++k) {{
        ulong col = col_base + (ulong)(k * 16u);
        bool cok = col < N;
        ch_r[k]     = (has_bias && cok) ? ch_buf[col] : 1.0f;
        ht_r[k]     = (has_bias && cok) ? ht_buf[col] : 0.0f;
        inv_wn_r[k] = (is_mlr && cok) ? (1.0f / wnorm_buf[col]) : 1.0f;
    }}

    for (uint r = 0u; r < 4u; ++r) {{
        ulong row = row_base + (ulong)(r * 16u);
        bool row_ok = row < M;
        float tx_v = (want_ht && row_ok) ? tx_buf[row] : 1.0f;
        float g_tx_row = 0.0f;

        if (row_ok) {{
            ulong row_off = row * N;
            for (uint k = 0u; k < 4u; ++k) {{
                ulong col = col_base + (ulong)(k * 16u);
                if (col < N) {{
                    ulong idx = row_off + col;
                    float go = (float)grad_out_buf[idx], g_in = go;

                    if (is_mlr) {{
                        float inner = inner_buf[idx];
                        float v = inner * inv_wn_r[k], v2 = v * v, u = c * v2;
                        float inv_r = rsqrt(1.0f + u);
                        g_in = go * inv_r;
                        if (want_wn || need_c) {{
                            float term = go * inner * asinh_over_sqrt_deriv_from_f(u, asinh_over_sqrt_f(u), inv_r) * v2;
                            if (need_c)  acc_c += term;
                            if (want_wn) acc_wn[k] += (-2.0f * c * inv_wn_r[k]) * term;
                        }}
                    }}

                    gdot_buf[idx] = ({msl_type})(g_in * ch_r[k]);
                    if (want_tx) g_tx_row += g_in * ht_r[k];
                    if (want_ht) acc_ht[k] += g_in * tx_v;
                }}
            }}
        }}

        if (want_tx) {{
            float row_sum = half_simd_sum_f(g_tx_row);
            if (tx == 0u && row_ok) gtx_part_buf[row * tiles_n + (ulong)tgid.x] = row_sum;
        }}
    }}

    threadgroup float s_col[16][16], s_c[8];
    ulong row_tile_off = (ulong)tgid.y * N;

    if (want_ht) flush_col_partials(acc_ht, ght_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    if (want_wn) flush_col_partials(acc_wn, gwn_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    if (need_c)  flush_tile_scalar(acc_c, dc_tiles_buf, s_c, (ulong)tgid.y * tiles_n + (ulong)tgid.x, sg, lane);
}}

kernel void lorentz_weight_finalize(
    device {msl_type}*       gw_buf    [[buffer(0)]],
    device const {msl_type}* w_buf     [[buffer(1)]],
    device const {msl_type}* b_buf     [[buffer(2)]],
    device const float*      wnorm_buf [[buffer(3)]],
    device const float*      ch_buf    [[buffer(4)]],
    device const float*      ght_buf   [[buffer(5)]],
    device const float*      gwn_buf   [[buffer(6)]],
    device const float*      c_buf     [[buffer(7)]],
    device {msl_type}*       gb_buf    [[buffer(8)]],
    device float*            dc_rows   [[buffer(9)]],
    constant ulong4&         dims      [[buffer(10)]],
    constant float4&         params    [[buffer(11)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {{
    ulong O = dims.x, D = dims.y;
    ulong o = (ulong)tgid;
    if (o >= O) return;

    uint flags = (uint)dims.z;
    bool has_bias = (flags & 1u) != 0u, need_w = (flags & 2u) != 0u;
    bool need_b   = (flags & 4u) != 0u, need_c = (flags & 8u) != 0u;

    float c = load_scalar(c_buf, params.x, params.w);
    float wn = wnorm_buf[o];
    float g_wn = (flags & 16u) ? gwn_buf[o] : 0.0f;
    ulong base = o * D;
    threadgroup float scratch[8];

    if (has_bias) {{
        float b = (float)b_buf[o], raw_a2 = c * b * b, max_a2 = params.y * params.y;
        bool clamped = raw_a2 > max_a2;
        float a2 = clamped ? max_a2 : raw_a2;
        float eff_b = clamped ? (b * (params.y * rsqrt(raw_a2))) : b;
        float sh_over = sinh_over_sqrt_f(a2);
        float g_ht = ght_buf[o];
        g_wn += g_ht * eff_b * sh_over;

        float g_ch = 0.0f;
        if (need_b || need_c) {{
            float dot_ww = 0.0f;
            for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
                dot_ww += (float)gw_buf[base + d] * (float)w_buf[base + d];
            }}
            g_ch = tg_sum_f(dot_ww, scratch, tg_size, sg, lane) / ch_buf[o];
        }}

        if (tid == 0u) {{
            if (clamped) {{
                if (need_b) gb_buf[o] = ({msl_type})0.0f;
                if (need_c) dc_rows[o] = g_ht * wn * sh_over * (-0.5f * eff_b / c);
            }} else {{
                float g_u = 0.5f * g_ch * sh_over + g_ht * wn * eff_b * sinh_over_sqrt_deriv_f(a2);
                if (need_b) gb_buf[o] = ({msl_type})(g_ht * wn * sh_over + g_u * (2.0f * c * b));
                if (need_c) dc_rows[o] = g_u * (b * b);
            }}
        }}
    }}

    if (need_w) {{
        float coeff = g_wn / wn;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            gw_buf[base + d] = ({msl_type})((float)gw_buf[base + d] + coeff * (float)w_buf[base + d]);
        }}
    }}
}}

// 6. fused geodesic antipodal linear & antipodal minkowski sim

kernel void antipodal_fwd(
    device const float*      dot_buf   [[buffer(0)]],
    device const float*      x_sq_buf  [[buffer(1)]],
    device const float*      y_sq_buf  [[buffer(2)]],
    device const float*      u_x_buf   [[buffer(3)]],
    device const float*      u_y_buf   [[buffer(4)]],
    device const float*      c_buf     [[buffer(5)]],
    device const {msl_type}* scale_buf [[buffer(6)]],
    device const {msl_type}* bias_buf  [[buffer(7)]],
    device {msl_type}*       out_buf   [[buffer(8)]],
    constant ulong4&         dims      [[buffer(9)]],
    constant float4&         params    [[buffer(10)]],
    constant float4&         extra     [[buffer(11)]],
    uint3 gid                          [[thread_position_in_grid]]
) {{
    ulong B = dims.x, M = dims.y, N = dims.z;
    ulong col = (ulong)gid.x, row = (ulong)gid.y, b = (ulong)gid.z;
    if (col >= N || row >= M || b >= B) return;

    uint flags = (uint)dims.w;
    float c = (params.w > 0.5f) ? c_buf[(flags & 8u) ? b : 0ul] : params.x;

    ulong idx = (b * M + row) * N + col;
    float two_hyp = 2.0f * minkowski_hyp_f(x_sq_buf[b * M + row], y_sq_buf[b * N + col], u_x_buf[b * M + row], u_y_buf[b * N + col], c);
    float two_dot = 2.0f * (dot_buf[idx] * params.z);

    float sp = max(two_hyp + two_dot, 0.0f) + params.y;
    float sm = max(two_hyp - two_dot, 0.0f) + params.y;
    float sim = sqrt(sp) * asinh_over_sqrt_f(0.25f * c * sp) - sqrt(sm) * asinh_over_sqrt_f(0.25f * c * sm);

    float out = sim * ((flags & 4u) ? (extra.x * sqrt(1.0f + 0.5f * c)) : extra.x);
    if (flags & 1u) out *= (float)scale_buf[col];
    if (flags & 2u) out += (float)bias_buf[col];
    out_buf[idx] = ({msl_type})out;
}}

kernel void antipodal_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const float*      dot_buf      [[buffer(1)]],
    device const float*      x_sq_buf     [[buffer(2)]],
    device const float*      y_sq_buf     [[buffer(3)]],
    device const float*      u_x_buf      [[buffer(4)]],
    device const float*      u_y_buf      [[buffer(5)]],
    device const float*      c_buf        [[buffer(6)]],
    device const {msl_type}* scale_buf    [[buffer(7)]],
    device float*            gdot_buf     [[buffer(8)]],
    device float*            cx_part_buf  [[buffer(9)]],
    device float*            cy_part_buf  [[buffer(10)]],
    device float*            gsc_part_buf [[buffer(11)]],
    device float*            gbi_part_buf [[buffer(12)]],
    device float*            dc_tiles_buf [[buffer(13)]],
    constant ulong4&         dims         [[buffer(14)]],
    constant float4&         params       [[buffer(15)]],
    constant float4&         extra        [[buffer(16)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong B = dims.x, M = dims.y, N = dims.z, b = (ulong)tgid.z;
    if (b >= B) return;

    uint flags = (uint)dims.w;
    bool has_scale = (flags & 1u) != 0u, apply_curv_scale = (flags & 2u) != 0u, c_per_batch = (flags & 4u) != 0u;
    bool need_x = (flags & 8u) != 0u, need_y = (flags & 16u) != 0u;
    bool need_scale = (flags & 32u) != 0u, need_bias = (flags & 64u) != 0u, need_c = (flags & 128u) != 0u;
    ulong tiles_m = (M + 63ul) >> 6ul, tiles_n = (N + 63ul) >> 6ul;

    uint tx = tid & 15u, ty = tid >> 4u;
    ulong col_base = (ulong)tgid.x * 64ul + (ulong)tx;
    ulong row_base = (ulong)tgid.y * 64ul + (ulong)ty;

    float c = (params.w > 0.5f) ? c_buf[c_per_batch ? b : 0ul] : params.x;
    float eps = params.y, in_scale = params.z;
    float mult = apply_curv_scale ? (extra.x * sqrt(1.0f + 0.5f * c)) : extra.x;
    float curv_scale_deriv = 0.25f / (1.0f + 0.5f * c);

    float sc_r[4], ysq_r[4], uy_r[4];
    float acc_cy[4] = {{0, 0, 0, 0}}, acc_scale[4] = {{0, 0, 0, 0}}, acc_bias[4] = {{0, 0, 0, 0}};
    float acc_c = 0.0f;

    ulong bN = b * N, bM = b * M;
    for (uint k = 0u; k < 4u; ++k) {{
        ulong col = col_base + (ulong)(k * 16u);
        bool cok = col < N;
        sc_r[k]  = (has_scale && cok) ? (float)scale_buf[col] : 1.0f;
        ysq_r[k] = cok ? y_sq_buf[bN + col] : 0.0f;
        uy_r[k]  = cok ? u_y_buf[bN + col]  : 1.0f;
    }}

    for (uint r = 0u; r < 4u; ++r) {{
        ulong row = row_base + (ulong)(r * 16u);
        bool row_ok = row < M;
        float x_sq = row_ok ? x_sq_buf[bM + row] : 0.0f;
        float u_x  = row_ok ? u_x_buf[bM + row]  : 1.0f;
        float cx_row = 0.0f;

        if (row_ok) {{
            ulong row_off = (bM + row) * N;
            for (uint k = 0u; k < 4u; ++k) {{
                ulong col = col_base + (ulong)(k * 16u);
                if (col < N) {{
                    ulong idx = row_off + col;
                    float go = (float)grad_out_buf[idx];
                    float y_sq = ysq_r[k], u_y = uy_r[k];

                    float two_hyp = 2.0f * minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);
                    float two_dot = 2.0f * (dot_buf[idx] * in_scale);
                    float raw_p = two_hyp + two_dot, raw_m = two_hyp - two_dot;
                    float sp = max(raw_p, 0.0f) + eps, sm = max(raw_m, 0.0f) + eps;
                    float dp = sqrt(sp), dm = sqrt(sm);
                    float up = 0.25f * c * sp, um = 0.25f * c * sm;
                    float inv_rp = rsqrt(1.0f + up), inv_rm = rsqrt(1.0f + um);

                    float g_sim = go * sc_r[k] * mult;
                    float gp = (raw_p > 0.0f) ? (inv_rp / dp) : 0.0f;
                    float gm = (raw_m > 0.0f) ? (inv_rm / dm) : 0.0f;
                    float g_hyp = g_sim * (gp - gm);

                    gdot_buf[idx] = g_sim * (gp + gm) * in_scale;
                    if (need_x) cx_row += g_hyp * u_y;
                    if (need_y) acc_cy[k] += g_hyp * u_x;
                    if (need_bias) acc_bias[k] += go;

                    if (need_scale || need_c) {{
                        float ap = asinh_over_sqrt_f(up), am = asinh_over_sqrt_f(um);
                        if (need_scale || (need_c && apply_curv_scale)) {{
                            float sim = dp * ap - dm * am;
                            if (need_scale) acc_scale[k] += go * mult * sim;
                            if (need_c && apply_curv_scale) acc_c += g_sim * sim * curv_scale_deriv;
                        }}
                        if (need_c) {{
                            float dd_dc = 0.25f * (dp * dp * dp * asinh_over_sqrt_deriv_from_f(up, ap, inv_rp) - dm * dm * dm * asinh_over_sqrt_deriv_from_f(um, am, inv_rm));
                            acc_c += g_hyp * minkowski_dhyp_dc_f(x_sq, y_sq, u_x, u_y) + g_sim * dd_dc;
                        }}
                    }}
                }}
            }}
        }}

        if (need_x) {{
            float row_sum = half_simd_sum_f(cx_row);
            if (tx == 0u && row_ok) cx_part_buf[(bM + row) * tiles_n + (ulong)tgid.x] = row_sum;
        }}
    }}

    threadgroup float s_col[16][16], s_c[8];
    ulong row_tile_off = (b * tiles_m + (ulong)tgid.y) * N;

    if (need_y)     flush_col_partials(acc_cy, cy_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    if (need_scale) flush_col_partials(acc_scale, gsc_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    if (need_bias)  flush_col_partials(acc_bias, gbi_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    if (need_c)     flush_tile_scalar(acc_c, dc_tiles_buf, s_c, (b * tiles_m + (ulong)tgid.y) * tiles_n + (ulong)tgid.x, sg, lane);
}}
"""

@lru_cache(maxsize = 4)
def compile_hyperbolic_lib(dtype: torch.dtype):
    return torch.mps.compile_shader(build_hyperbolic_metal_source(DTYPE_TO_MSL[dtype]))

# autograd functions

class _MpsRadialFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, curv: Tensor | None, curv_scalar: float, mode: int, max_norm: float, eps: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        num_rows, dim = x_2d.shape
        tg_size = select_tg_size(dim)
        c_spec = _scalar_spec(curv, curv_scalar)
        out_2d = torch.empty_like(x_2d)

        compile_hyperbolic_lib(x.dtype).radial_fwd(
            x_2d, c_spec.buf, out_2d,
            (num_rows, dim, mode, 0),
            (c_spec.scalar, max_norm, eps, c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        ctx.save_for_backward(x_2d, c_spec.buf)
        ctx.orig_shape, ctx.c_spec, ctx.mode, ctx.max_norm, ctx.eps = orig_shape, c_spec, mode, max_norm, eps
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, c_buf = ctx.saved_tensors
        num_rows, dim = x_2d.shape
        tg_size = select_tg_size(dim)
        need_x, need_c_in = ctx.needs_input_grad[:2]
        need_c = (ctx.c_spec.is_tensor > 0.5) and need_c_in

        grad_x_2d = torch.empty_like(x_2d)
        dc_rows = torch.empty(num_rows, device = x_2d.device, dtype = torch.float32) if need_c else _dummy_buf()

        compile_hyperbolic_lib(x_2d.dtype).radial_bwd(
            grad_out.contiguous().view(-1, dim), x_2d, c_buf, grad_x_2d, dc_rows,
            (num_rows, dim, ctx.mode, int(need_c)),
            (ctx.c_spec.scalar, ctx.max_norm, ctx.eps, ctx.c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        grad_x = grad_x_2d.view(ctx.orig_shape) if need_x else None
        grad_c = ctx.c_spec.restore_grad(dc_rows.sum()) if need_c else None
        return grad_x, grad_c, None, None, None, None

class _MpsFeatureScalingFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, scale_logit: Tensor, curv: Tensor | None, curv_scalar: float, atanh_alpha: float, eps: float, do_expmap: bool, max_norm: float):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        num_rows, dim = x_2d.shape
        tg_size = select_tg_size(dim)

        logit_spec = _scalar_spec(scale_logit, 0.)
        c_spec = _scalar_spec(curv, curv_scalar)
        out_2d = torch.empty_like(x_2d)

        compile_hyperbolic_lib(x.dtype).feature_scaling_fwd(
            x_2d, logit_spec.buf, c_spec.buf, out_2d,
            (num_rows, dim, int(do_expmap), 0),
            (c_spec.scalar, atanh_alpha, eps, c_spec.is_tensor),
            (max_norm, 0., 0., 0.),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        ctx.save_for_backward(x_2d, logit_spec.buf, c_spec.buf)
        ctx.orig_shape, ctx.logit_spec, ctx.c_spec = orig_shape, logit_spec, c_spec
        ctx.atanh_alpha, ctx.eps, ctx.do_expmap, ctx.max_norm = atanh_alpha, eps, do_expmap, max_norm
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, logit_buf, c_buf = ctx.saved_tensors
        num_rows, dim = x_2d.shape
        tg_size = select_tg_size(dim)
        need_x, need_logit, need_c_in = ctx.needs_input_grad[:3]
        need_c = (ctx.c_spec.is_tensor > 0.5) and need_c_in

        grad_x_2d = torch.empty_like(x_2d)
        dlogit_rows = torch.empty(num_rows, device = x_2d.device, dtype = torch.float32) if need_logit else _dummy_buf()
        dc_rows = torch.empty(num_rows, device = x_2d.device, dtype = torch.float32) if need_c else _dummy_buf()

        compile_hyperbolic_lib(x_2d.dtype).feature_scaling_bwd(
            grad_out.contiguous().view(-1, dim), x_2d, logit_buf, c_buf, grad_x_2d, dlogit_rows, dc_rows,
            (num_rows, dim, int(ctx.do_expmap), int(need_logit) | (int(need_c) << 1)),
            (ctx.c_spec.scalar, ctx.atanh_alpha, ctx.eps, ctx.c_spec.is_tensor),
            (ctx.max_norm, 0., 0., 0.),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        grad_x = grad_x_2d.view(ctx.orig_shape) if need_x else None
        grad_logit = ctx.logit_spec.restore_grad(dlogit_rows.sum()) if need_logit else None
        grad_c = ctx.c_spec.restore_grad(dc_rows.sum()) if need_c else None
        return grad_x, grad_logit, grad_c, None, None, None, None, None

class _MpsLorentzLerpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, w: Tensor | None, w_scalar: float, curv: Tensor | None, curv_scalar: float):
        orig_shape = a.shape
        dim = orig_shape[-1]
        a_2d, b_2d = a.contiguous().view(-1, dim), b.contiguous().view(-1, dim)
        num_rows = a_2d.shape[0]
        tg_size = select_tg_size(dim)

        w_spec, c_spec = _scalar_spec(w, w_scalar), _scalar_spec(curv, curv_scalar)
        out_2d = torch.empty_like(a_2d)

        compile_hyperbolic_lib(a.dtype).lorentz_lerp_fwd(
            a_2d, b_2d, w_spec.buf, c_spec.buf, out_2d,
            (num_rows, dim, 0, 0),
            (w_spec.scalar, c_spec.scalar, w_spec.is_tensor, c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        ctx.save_for_backward(a_2d, b_2d, w_spec.buf, c_spec.buf)
        ctx.orig_shape, ctx.w_spec, ctx.c_spec = orig_shape, w_spec, c_spec
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a_2d, b_2d, w_buf, c_buf = ctx.saved_tensors
        num_rows, dim = a_2d.shape
        tg_size = select_tg_size(dim)
        need_a, need_b, need_w_in, _, need_c_in, _ = ctx.needs_input_grad
        need_w = (ctx.w_spec.is_tensor > 0.5) and need_w_in
        need_c = (ctx.c_spec.is_tensor > 0.5) and need_c_in
        flags = int(need_a) | (int(need_b) << 1) | (int(need_w) << 2) | (int(need_c) << 3)

        grad_a_2d = torch.empty_like(a_2d) if need_a else _dummy_buf(a_2d.dtype)
        grad_b_2d = torch.empty_like(b_2d) if need_b else _dummy_buf(b_2d.dtype)
        dw_rows = torch.empty(num_rows, device = a_2d.device, dtype = torch.float32) if need_w else _dummy_buf()
        dc_rows = torch.empty(num_rows, device = a_2d.device, dtype = torch.float32) if need_c else _dummy_buf()

        compile_hyperbolic_lib(a_2d.dtype).lorentz_lerp_bwd(
            grad_out.contiguous().view(-1, dim), a_2d, b_2d, w_buf, c_buf, grad_a_2d, grad_b_2d, dw_rows, dc_rows,
            (num_rows, dim, flags, 0),
            (ctx.w_spec.scalar, ctx.c_spec.scalar, ctx.w_spec.is_tensor, ctx.c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        grad_a = grad_a_2d.view(ctx.orig_shape) if need_a else None
        grad_b = grad_b_2d.view(ctx.orig_shape) if need_b else None
        grad_w = ctx.w_spec.restore_grad(dw_rows.sum()) if need_w else None
        grad_c = ctx.c_spec.restore_grad(dc_rows.sum()) if need_c else None
        return grad_a, grad_b, grad_w, None, grad_c, None

class _MpsLorentzDistFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, curv: Tensor | None, curv_scalar: float, eps: float):
        orig_shape = a.shape
        dim = orig_shape[-1]
        a_2d, b_2d = a.contiguous().view(-1, dim), b.contiguous().view(-1, dim)
        num_rows = a_2d.shape[0]
        tg_size = select_tg_size(dim)

        c_spec = _scalar_spec(curv, curv_scalar)
        out = a_2d.new_empty(num_rows)

        compile_hyperbolic_lib(a.dtype).lorentz_dist_fwd(
            a_2d, b_2d, c_spec.buf, out,
            (num_rows, dim, 0, 0),
            (c_spec.scalar, eps, 0., c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        ctx.save_for_backward(a_2d, b_2d, c_spec.buf)
        ctx.orig_shape, ctx.c_spec, ctx.eps = orig_shape, c_spec, eps
        return out.view(*orig_shape[:-1])

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a_2d, b_2d, c_buf = ctx.saved_tensors
        num_rows, dim = a_2d.shape
        tg_size = select_tg_size(dim)
        need_a, need_b, need_c_in = ctx.needs_input_grad[:3]
        need_c = (ctx.c_spec.is_tensor > 0.5) and need_c_in
        flags = int(need_a) | (int(need_b) << 1) | (int(need_c) << 2)

        grad_a_2d = torch.empty_like(a_2d) if need_a else _dummy_buf(a_2d.dtype)
        grad_b_2d = torch.empty_like(b_2d) if need_b else _dummy_buf(b_2d.dtype)
        dc_rows = torch.empty(num_rows, device = a_2d.device, dtype = torch.float32) if need_c else _dummy_buf()

        compile_hyperbolic_lib(a_2d.dtype).lorentz_dist_bwd(
            grad_out.contiguous().view(-1), a_2d, b_2d, c_buf, grad_a_2d, grad_b_2d, dc_rows,
            (num_rows, dim, flags, 0),
            (ctx.c_spec.scalar, ctx.eps, 0., ctx.c_spec.is_tensor),
            threads = (num_rows * tg_size,), group_size = (tg_size,)
        )

        grad_a = grad_a_2d.view(ctx.orig_shape) if need_a else None
        grad_b = grad_b_2d.view(ctx.orig_shape) if need_b else None
        grad_c = ctx.c_spec.restore_grad(dc_rows.sum()) if need_c else None
        return grad_a, grad_b, grad_c, None, None

class _MpsLorentzLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, point: Tensor, weight: Tensor, bias: Tensor | None, curv: Tensor | None, curv_scalar: float, is_mlr: bool, max_angle: float, eps: float):
        orig_shape = point.shape
        dim_in, dim_out = orig_shape[-1], weight.shape[0]
        x_2d, w_2d = point.contiguous().view(-1, dim_in), weight.contiguous()
        has_bias = exists(bias)
        b_1d = bias.contiguous() if has_bias else _dummy_buf(x_2d.dtype)
        num_rows, dev = x_2d.shape[0], x_2d.device
        lib = compile_hyperbolic_lib(x_2d.dtype)

        c_spec = _scalar_spec(curv, curv_scalar)
        tg_d = select_tg_size(dim_in)

        if has_bias:
            x_sq = torch.empty(num_rows, device = dev, dtype = torch.float32)
            t_x = torch.empty(num_rows, device = dev, dtype = torch.float32)
            lib.row_sq_time(
                x_2d, c_spec.buf, x_sq, t_x,
                (num_rows, dim_in, 1, 0), (c_spec.scalar, 1., 0., c_spec.is_tensor),
                threads = (num_rows * tg_d, 1), group_size = (tg_d, 1)
            )
        else:
            x_sq = t_x = _dummy_buf()

        w_norm = torch.empty(dim_out, device = dev, dtype = torch.float32)
        ch = torch.empty(dim_out, device = dev, dtype = torch.float32)
        ht = torch.empty(dim_out, device = dev, dtype = torch.float32)
        lib.hyperplane_weight_stats(
            w_2d, b_1d, c_spec.buf, w_norm, ch, ht,
            (dim_out, dim_in, int(has_bias), 0), (c_spec.scalar, max_angle, eps, c_spec.is_tensor),
            threads = (dim_out * tg_d,), group_size = (tg_d,)
        )

        dot = torch.mm(x_2d, w_2d.t())
        save_inner = is_mlr and any(ctx.needs_input_grad)
        inner_buf = torch.empty((num_rows, dim_out), device = dev, dtype = torch.float32) if save_inner else _dummy_buf()

        lib.lorentz_linear_fwd(
            dot, t_x, w_norm, ch, ht, c_spec.buf, dot, inner_buf,
            (num_rows, dim_out, int(has_bias) | (int(is_mlr) << 1) | (int(save_inner) << 2), 0),
            (c_spec.scalar, 0., 0., c_spec.is_tensor),
            threads = (dim_out, num_rows), group_size = (min(16, dim_out), min(16, num_rows))
        )

        ctx.save_for_backward(x_2d, w_2d, b_1d, x_sq, t_x, w_norm, ch, ht, c_spec.buf, inner_buf)
        ctx.orig_shape, ctx.has_bias, ctx.is_mlr, ctx.c_spec, ctx.max_angle = orig_shape, has_bias, is_mlr, c_spec, max_angle
        return dot.view(*orig_shape[:-1], dim_out)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, w_2d, b_1d, x_sq, t_x, w_norm, ch, ht, c_buf, inner_buf = ctx.saved_tensors
        num_rows, dim_in = x_2d.shape
        dim_out, dev = w_2d.shape[0], x_2d.device
        lib = compile_hyperbolic_lib(x_2d.dtype)

        need_x, need_w, need_b_in, need_c_in = ctx.needs_input_grad[:4]
        need_b = ctx.has_bias and need_b_in
        need_c = (ctx.c_spec.is_tensor > 0.5) and need_c_in
        want_tx = ctx.has_bias and (need_x or need_c)
        want_ht = ctx.has_bias and (need_w or need_b or need_c)
        want_wn = ctx.is_mlr and need_w

        grad_out_2d = grad_out.contiguous().view(num_rows, dim_out)
        gdot = torch.empty_like(grad_out_2d)
        tiles_n, tiles_m = ceil_div(dim_out, 64), ceil_div(num_rows, 64)

        gtx_part = torch.empty((num_rows, tiles_n), device = dev, dtype = torch.float32) if want_tx else _dummy_buf()
        ght_part = torch.empty((tiles_m, dim_out), device = dev, dtype = torch.float32) if want_ht else _dummy_buf()
        gwn_part = torch.empty((tiles_m, dim_out), device = dev, dtype = torch.float32) if want_wn else _dummy_buf()
        dc_mlr   = torch.empty(tiles_m * tiles_n, device = dev, dtype = torch.float32) if (ctx.is_mlr and need_c) else _dummy_buf()

        flags = (
            int(ctx.has_bias) | (int(ctx.is_mlr) << 1) | (int(ctx.is_mlr and need_c) << 2)
            | (int(need_x) << 3) | (int(need_w) << 4) | (int(need_b) << 5)
        )
        lib.lorentz_linear_bwd(
            grad_out_2d, inner_buf, t_x, w_norm, ch, ht, c_buf, gdot, gtx_part, ght_part, gwn_part, dc_mlr,
            (num_rows, dim_out, flags, tiles_n), (ctx.c_spec.scalar, 0., 0., ctx.c_spec.is_tensor),
            threads = (tiles_n * 256, tiles_m), group_size = (256, 1)
        )

        gtx = _reduce_partials(gtx_part, -1) if want_tx else _dummy_buf()
        ght = _reduce_partials(ght_part, 0) if want_ht else _dummy_buf()
        gwn = _reduce_partials(gwn_part, 0) if want_wn else _dummy_buf()

        grad_x = None
        if need_x:
            grad_x_2d = torch.mm(gdot, w_2d)
            if ctx.has_bias:
                lib.add_scaled_row(
                    grad_x_2d, x_2d, gtx, t_x, c_buf,
                    (num_rows, dim_in, 1, 0), (ctx.c_spec.scalar, 0., 0., ctx.c_spec.is_tensor),
                    threads = (dim_in, num_rows), group_size = (min(16, dim_in), min(16, num_rows))
                )
            grad_x = grad_x_2d.view(ctx.orig_shape)

        grad_w = grad_b = dc_bias = None
        if need_w or (ctx.has_bias and (need_b or need_c)):
            grad_w_2d = torch.mm(gdot.t(), x_2d)
            if ctx.has_bias or want_wn:
                grad_b_1d = torch.empty(dim_out, device = dev, dtype = x_2d.dtype) if need_b else _dummy_buf(x_2d.dtype)
                dc_b_rows = torch.empty(dim_out, device = dev, dtype = torch.float32) if (ctx.has_bias and need_c) else _dummy_buf()
                tg_d = select_tg_size(dim_in)
                w_flags = int(ctx.has_bias) | (int(need_w) << 1) | (int(need_b) << 2) | (int(ctx.has_bias and need_c) << 3) | (int(want_wn) << 4)
                lib.lorentz_weight_finalize(
                    grad_w_2d, w_2d, b_1d, w_norm, ch, ght, gwn, c_buf, grad_b_1d, dc_b_rows,
                    (dim_out, dim_in, w_flags, 0), (ctx.c_spec.scalar, ctx.max_angle, 0., ctx.c_spec.is_tensor),
                    threads = (dim_out * tg_d,), group_size = (tg_d,)
                )
                if need_b:
                    grad_b = grad_b_1d
                if ctx.has_bias and need_c:
                    dc_bias = dc_b_rows.sum()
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

class _MpsAntipodalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_3d: Tensor, y_3d: Tensor, scale: Tensor | None, bias: Tensor | None, curv: Tensor | None, curv_scalar: float, c_per_batch: bool, input_scale: float, base_out_scale: float, apply_curv_scale: bool, eps: float):
        orig_dtype = x_3d.dtype
        batch, m, dim = x_3d.shape
        n, dev = y_3d.shape[1], x_3d.device

        x_f, y_f = x_3d.float().contiguous(), y_3d.float().contiguous()
        c_is_t = 1. if exists(curv) else 0.
        c_buf = curv.float().contiguous().view(-1) if exists(curv) else _dummy_buf()
        has_scale, has_bias = exists(scale), exists(bias)
        scale_buf = scale.contiguous() if has_scale else _dummy_buf(orig_dtype)
        bias_buf = bias.contiguous() if has_bias else _dummy_buf(orig_dtype)

        lib_f32, lib_out = compile_hyperbolic_lib(torch.float32), compile_hyperbolic_lib(orig_dtype)
        tg_d = select_tg_size(dim)

        x_sq, u_x = torch.empty((batch, m), device = dev, dtype = torch.float32), torch.empty((batch, m), device = dev, dtype = torch.float32)
        lib_f32.row_sq_time(
            x_f, c_buf, x_sq, u_x, (m, dim, batch, int(c_per_batch)), (curv_scalar, input_scale * input_scale, 0., c_is_t),
            threads = (m * tg_d, batch), group_size = (tg_d, 1)
        )

        y_sq, u_y = torch.empty((batch, n), device = dev, dtype = torch.float32), torch.empty((batch, n), device = dev, dtype = torch.float32)
        lib_f32.row_sq_time(
            y_f, c_buf, y_sq, u_y, (n, dim, batch, int(c_per_batch)), (curv_scalar, 1., 0., c_is_t),
            threads = (n * tg_d, batch), group_size = (tg_d, 1)
        )

        dot = _batched_mm(x_f, y_f.mT).contiguous()
        out = torch.empty((batch, m, n), device = dev, dtype = orig_dtype)
        flags = int(has_scale) | (int(has_bias) << 1) | (int(apply_curv_scale) << 2) | (int(c_per_batch) << 3)

        lib_out.antipodal_fwd(
            dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf, bias_buf, out,
            (batch, m, n, flags), (curv_scalar, eps, input_scale, c_is_t), (base_out_scale, 0., 0., 0.),
            threads = (n, m, batch), group_size = (min(16, n), min(16, m), 1)
        )

        ctx.save_for_backward(x_f, y_f, dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf)
        ctx.orig_dtype, ctx.has_scale, ctx.has_bias = orig_dtype, has_scale, has_bias
        ctx.c_is_t, ctx.c_per_batch = c_is_t, c_per_batch
        ctx.c_shape = curv.shape if exists(curv) else None
        ctx.c_dtype = curv.dtype if exists(curv) else torch.float32
        ctx.curv_scalar, ctx.input_scale, ctx.base_out_scale, ctx.apply_curv_scale, ctx.eps = curv_scalar, input_scale, base_out_scale, apply_curv_scale, eps
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_f, y_f, dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf = ctx.saved_tensors
        batch, m, dim = x_f.shape
        n, dev = y_f.shape[1], x_f.device

        need_x, need_y, need_scale_in, need_bias_in, need_c_in = ctx.needs_input_grad[:5]
        need_scale = ctx.has_scale and need_scale_in
        need_bias = ctx.has_bias and need_bias_in
        need_c = (ctx.c_is_t > 0.5) and need_c_in

        gdot = torch.empty_like(dot)
        tiles_n, tiles_m = ceil_div(n, 64), ceil_div(m, 64)

        cx_part     = torch.empty((batch, m, tiles_n), device = dev, dtype = torch.float32) if need_x else _dummy_buf()
        cy_part     = torch.empty((batch, tiles_m, n), device = dev, dtype = torch.float32) if need_y else _dummy_buf()
        gscale_part = torch.empty((batch * tiles_m, n), device = dev, dtype = torch.float32) if need_scale else _dummy_buf()
        gbias_part  = torch.empty((batch * tiles_m, n), device = dev, dtype = torch.float32) if need_bias else _dummy_buf()
        dc_tiles    = torch.empty((batch, tiles_m * tiles_n), device = dev, dtype = torch.float32) if need_c else _dummy_buf()

        flags = (
            int(ctx.has_scale) | (int(ctx.apply_curv_scale) << 1) | (int(ctx.c_per_batch) << 2)
            | (int(need_x) << 3) | (int(need_y) << 4) | (int(need_scale) << 5)
            | (int(need_bias) << 6) | (int(need_c) << 7)
        )
        lib_out, lib_f32 = compile_hyperbolic_lib(ctx.orig_dtype), compile_hyperbolic_lib(torch.float32)

        lib_out.antipodal_bwd(
            grad_out.contiguous().view(batch, m, n), dot, x_sq, y_sq, u_x, u_y, c_buf, scale_buf,
            gdot, cx_part, cy_part, gscale_part, gbias_part, dc_tiles,
            (batch, m, n, flags), (ctx.curv_scalar, ctx.eps, ctx.input_scale, ctx.c_is_t), (ctx.base_out_scale, 0., 0., 0.),
            threads = (tiles_n * 256, tiles_m, batch), group_size = (256, 1, 1)
        )

        grad_x = grad_y = None
        if need_x:
            cx = _reduce_partials(cx_part, -1)
            gx_f = _batched_mm(gdot, y_f).contiguous()
            lib_f32.add_scaled_row(
                gx_f, x_f, cx, u_x, _dummy_buf(), (batch * m, dim, 1, 0), (ctx.input_scale * ctx.input_scale, 0., 0., 0.),
                threads = (dim, batch * m), group_size = (min(16, dim), min(16, batch * m))
            )
            grad_x = gx_f.to(ctx.orig_dtype)

        if need_y:
            cy = _reduce_partials(cy_part, 1)
            gy_f = _batched_mm(gdot.mT, x_f).contiguous()
            lib_f32.add_scaled_row(
                gy_f, y_f, cy, u_y, _dummy_buf(), (batch * n, dim, 1, 0), (1., 0., 0., 0.),
                threads = (dim, batch * n), group_size = (min(16, dim), min(16, batch * n))
            )
            grad_y = gy_f.to(ctx.orig_dtype)

        grad_scale = _reduce_partials(gscale_part, 0).to(ctx.orig_dtype) if need_scale else None
        grad_bias = _reduce_partials(gbias_part, 0).to(ctx.orig_dtype) if need_bias else None
        grad_c = (dc_tiles.sum(dim = -1) if ctx.c_per_batch else dc_tiles.sum()).reshape(ctx.c_shape).to(ctx.c_dtype) if need_c else None
        return grad_x, grad_y, grad_scale, grad_bias, grad_c, None, None, None, None, None, None

# public api

def mps_clip_space_norm(spatial: Tensor, max_norm: float, eps: float = 1e-8) -> Tensor:
    return _MpsRadialFn.apply(spatial, None, 0., RADIAL_CLIP_NORM, float(max_norm), float(eps))

def mps_expmap0(tangent: Tensor, curvature: float | Tensor = 1., max_norm: float | None = 15.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _MpsRadialFn.apply(tangent, curv, curv_scalar, RADIAL_EXPMAP0, float(max_norm) if exists(max_norm) else -1., 0.)

def mps_logmap0(point: Tensor, curvature: float | Tensor = 1.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _MpsRadialFn.apply(point, curv, curv_scalar, RADIAL_LOGMAP0, -1., 0.)

def mps_lorentz_to_poincare(point: Tensor, curvature: float | Tensor = 1.) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _MpsRadialFn.apply(point, curv, curv_scalar, RADIAL_LORENTZ_TO_POINCARE, -1., 0.)

def mps_poincare_to_lorentz(poincare: Tensor, curvature: float | Tensor = 1., eps: float = 1e-6) -> Tensor:
    curv, curv_scalar = _prep_scalar(curvature)
    return _MpsRadialFn.apply(poincare, curv, curv_scalar, RADIAL_POINCARE_TO_LORENTZ, -1., float(eps))

def mps_feature_scaling(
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
    return _MpsFeatureScalingFn.apply(
        features, scale_logit, curv, curv_scalar,
        float(atanh_alpha), float(eps), bool(apply_expmap),
        float(max_norm) if exists(max_norm) else -1.
    )

def mps_lorentz_lerp(start: Tensor, end: Tensor, weight: float | Tensor, curvature: float | Tensor = 1.) -> Tensor:
    if start.shape != end.shape:
        start, end = torch.broadcast_tensors(start, end)
    w, w_scalar = _prep_scalar(weight)
    curv, curv_scalar = _prep_scalar(curvature)
    return _MpsLorentzLerpFn.apply(start, end, w, w_scalar, curv, curv_scalar)

def mps_lorentz_distance(first: Tensor, second: Tensor, curvature: float | Tensor = 1., keepdim: bool = False, eps: float = 1e-6) -> Tensor:
    if first.shape != second.shape:
        first, second = torch.broadcast_tensors(first, second)
    curv, curv_scalar = _prep_scalar(curvature)
    dist = _MpsLorentzDistFn.apply(first, second, curv, curv_scalar, float(eps))
    return dist.unsqueeze(-1) if keepdim else dist

def mps_lorentz_linear(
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
        return mps_clip_space_norm(out, max_norm, eps = eps) if exists(max_norm) else out

    curv, curv_scalar = _prep_scalar(curvature)
    out = _MpsLorentzLinearFn.apply(point, weight, bias, curv, curv_scalar, bool(is_mlr), float(max_angle), float(eps))
    return mps_clip_space_norm(out, max_norm, eps = eps) if (not is_mlr and exists(max_norm)) else out

def mps_antipodal_linear(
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
    out = _MpsAntipodalFn.apply(
        point.reshape(1, -1, orig_shape[-1]), weight.unsqueeze(0), scale, bias, curv, curv_scalar, False,
        float(input_scale), float(base_out_scale), bool(apply_curv_scale), float(eps)
    )
    return out.reshape(*orig_shape[:-1], weight.shape[0])

def mps_antipodal_minkowski_sim(queries: Tensor, keys: Tensor, curvature: float | Tensor = 1., eps: float = 1e-6) -> Tensor:
    if keys.ndim == 2:
        return mps_antipodal_linear(queries, keys, curvature, eps = eps)

    prefix = queries.shape[:-2]
    batch = math.prod(prefix)
    i, dim = queries.shape[-2:]
    j = keys.shape[-2]
    curv, curv_scalar, c_per_batch = _broadcast_pairwise_curv(curvature, prefix, batch)

    out = _MpsAntipodalFn.apply(
        queries.reshape(batch, i, dim), keys.expand(*prefix, j, dim).reshape(batch, j, dim),
        None, None, curv, curv_scalar, c_per_batch, 1., 1., False, float(eps)
    )
    return out.reshape(*prefix, i, j)

# uniform backend aliases for hyperbolic_mlp dispatch

can_use                 = can_use_mps_hyperbolic
clip_space_norm         = mps_clip_space_norm
expmap0                 = mps_expmap0
logmap0                 = mps_logmap0
lorentz_to_poincare     = mps_lorentz_to_poincare
poincare_to_lorentz     = mps_poincare_to_lorentz
feature_scaling         = mps_feature_scaling
lorentz_lerp            = mps_lorentz_lerp
lorentz_distance        = mps_lorentz_distance
lorentz_linear          = mps_lorentz_linear
antipodal_linear        = mps_antipodal_linear
antipodal_minkowski_sim = mps_antipodal_minkowski_sim
