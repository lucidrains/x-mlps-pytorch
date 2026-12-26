from __future__ import annotations

from functools import lru_cache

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
    prep_scalar,
    radial_double_backward,
    reduce_partials,
    scalar_spec
)

# native apple silicon (metal / mps) fused kernels for hyperbolic mlp

# constants

DTYPE_TO_MSL = {
    torch.float16:  'half',
    torch.bfloat16: 'bfloat',
    torch.float32:  'float',
}

# bitmask flags shared between python dispatch and metal kernels

FS_NEED_LOGIT = 1 << 0
FS_NEED_C     = 1 << 1

LERP_NEED_A = 1 << 0
LERP_NEED_B = 1 << 1
LERP_NEED_W = 1 << 2
LERP_NEED_C = 1 << 3

DIST_NEED_A = 1 << 0
DIST_NEED_B = 1 << 1
DIST_NEED_C = 1 << 2

LIN_HAS_BIAS   = 1 << 0
LIN_IS_MLR     = 1 << 1
LIN_SAVE_INNER = 1 << 2

LIN_BWD_HAS_BIAS = 1 << 0
LIN_BWD_IS_MLR   = 1 << 1
LIN_BWD_NEED_C   = 1 << 2
LIN_BWD_WANT_TX  = 1 << 3
LIN_BWD_WANT_HT  = 1 << 4
LIN_BWD_WANT_WN  = 1 << 5

WFIN_HAS_BIAS = 1 << 0
WFIN_NEED_W   = 1 << 1
WFIN_NEED_B   = 1 << 2
WFIN_NEED_C   = 1 << 3
WFIN_HAS_GWN  = 1 << 4

ANTI_FWD_HAS_SCALE        = 1 << 0
ANTI_FWD_HAS_BIAS         = 1 << 1
ANTI_FWD_APPLY_CURV_SCALE = 1 << 2
ANTI_FWD_C_PER_BATCH      = 1 << 3

ANTI_BWD_HAS_SCALE        = 1 << 0
ANTI_BWD_APPLY_CURV_SCALE = 1 << 1
ANTI_BWD_C_PER_BATCH      = 1 << 2
ANTI_BWD_NEED_X           = 1 << 3
ANTI_BWD_NEED_Y           = 1 << 4
ANTI_BWD_NEED_SCALE       = 1 << 5
ANTI_BWD_NEED_BIAS        = 1 << 6
ANTI_BWD_NEED_C           = 1 << 7

# helpers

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
        if not is_tensor(t):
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

def pack_flags(*pairs: tuple[bool, int]) -> int:
    flags = 0

    for enabled, bit in pairs:
        if enabled:
            flags |= bit

    return flags

# metal shaders

def build_hyperbolic_metal_source(msl_type: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)

#define RADIAL_CLIP_NORM           0u
#define RADIAL_EXPMAP0             1u
#define RADIAL_LOGMAP0             2u
#define RADIAL_LORENTZ_TO_POINCARE 3u
#define RADIAL_POINCARE_TO_LORENTZ 4u

#define FS_NEED_LOGIT (1u << 0u)
#define FS_NEED_C     (1u << 1u)

#define LERP_NEED_A (1u << 0u)
#define LERP_NEED_B (1u << 1u)
#define LERP_NEED_W (1u << 2u)
#define LERP_NEED_C (1u << 3u)

#define DIST_NEED_A (1u << 0u)
#define DIST_NEED_B (1u << 1u)
#define DIST_NEED_C (1u << 2u)

#define LIN_HAS_BIAS   (1u << 0u)
#define LIN_IS_MLR     (1u << 1u)
#define LIN_SAVE_INNER (1u << 2u)

#define LIN_BWD_HAS_BIAS (1u << 0u)
#define LIN_BWD_IS_MLR   (1u << 1u)
#define LIN_BWD_NEED_C   (1u << 2u)
#define LIN_BWD_WANT_TX  (1u << 3u)
#define LIN_BWD_WANT_HT  (1u << 4u)
#define LIN_BWD_WANT_WN  (1u << 5u)

#define WFIN_HAS_BIAS (1u << 0u)
#define WFIN_NEED_W   (1u << 1u)
#define WFIN_NEED_B   (1u << 2u)
#define WFIN_NEED_C   (1u << 3u)
#define WFIN_HAS_GWN  (1u << 4u)

#define ANTI_FWD_HAS_SCALE        (1u << 0u)
#define ANTI_FWD_HAS_BIAS         (1u << 1u)
#define ANTI_FWD_APPLY_CURV_SCALE (1u << 2u)
#define ANTI_FWD_C_PER_BATCH      (1u << 3u)

#define ANTI_BWD_HAS_SCALE        (1u << 0u)
#define ANTI_BWD_APPLY_CURV_SCALE (1u << 1u)
#define ANTI_BWD_C_PER_BATCH      (1u << 2u)
#define ANTI_BWD_NEED_X           (1u << 3u)
#define ANTI_BWD_NEED_Y           (1u << 4u)
#define ANTI_BWD_NEED_SCALE       (1u << 5u)
#define ANTI_BWD_NEED_BIAS        (1u << 6u)
#define ANTI_BWD_NEED_C           (1u << 7u)

// analytic hyperboloid math (smooth at zero)

inline float cosh_sqrt_f(float u) {{
    if (u < 1e-4f) {{
        return 1.0f + u * (0.5f + u * ((1.0f / 24.0f) + u * (1.0f / 720.0f)));
    }}
    return cosh(sqrt(u));
}}

inline float sinh_over_sqrt_f(float u) {{
    if (u < 1e-4f) {{
        return 1.0f + u * ((1.0f / 6.0f) + u * ((1.0f / 120.0f) + u * (1.0f / 5040.0f)));
    }}
    float r = sqrt(u);
    return sinh(r) / r;
}}

inline float sinh_over_sqrt_deriv_f(float u) {{
    if (u < 0.2f) {{
        return (1.0f / 6.0f) + u * (
            (1.0f / 60.0f) + u * (
                (1.0f / 1680.0f) + u * (
                    (1.0f / 90720.0f) + u * (1.0f / 7983360.0f)
                )
            )
        );
    }}
    float r = sqrt(u);
    return (cosh(r) - sinh(r) / r) / (2.0f * u);
}}

inline float asinh_over_sqrt_f(float u) {{
    if (u < 1e-4f) {{
        return 1.0f + u * ((-1.0f / 6.0f) + u * ((3.0f / 40.0f) + u * (-5.0f / 112.0f)));
    }}
    float r = sqrt(u);
    return asinh(r) / r;
}}

inline float asinh_over_sqrt_deriv_f(float u, float a_val, float inv_r) {{
    if (u < 0.1f) {{
        return (-1.0f / 6.0f) + u * (
            (3.0f / 20.0f) + u * (
                (-15.0f / 112.0f) + u * (
                    (35.0f / 288.0f) + u * (
                        (-315.0f / 2816.0f) + u * (693.0f / 6656.0f)
                    )
                )
            )
        );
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

inline void clamped_angle_stats(
    float bias,
    float c,
    float max_angle,
    thread bool& clamped,
    thread float& angle_sq,
    thread float& eff_bias
) {{
    float raw_angle_sq = c * bias * bias;
    float max_angle_sq = max_angle * max_angle;
    clamped = raw_angle_sq > max_angle_sq;
    angle_sq = clamped ? max_angle_sq : raw_angle_sq;
    eff_bias = clamped ? (bias * (max_angle * rsqrt(raw_angle_sq))) : bias;
}}

inline float antipodal_score_f(
    float dot,
    float x_sq,
    float y_sq,
    float u_x,
    float u_y,
    float c,
    float eps,
    float input_scale,
    float base_out_scale,
    bool apply_curv_scale
) {{
    float two_hyp = 2.0f * minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);
    float two_dot = 2.0f * (dot * input_scale);

    float sp = max(two_hyp + two_dot, 0.0f) + eps;
    float sm = max(two_hyp - two_dot, 0.0f) + eps;

    float sim = sqrt(sp) * asinh_over_sqrt_f(0.25f * c * sp)
              - sqrt(sm) * asinh_over_sqrt_f(0.25f * c * sm);

    float mult = apply_curv_scale ? (base_out_scale * sqrt(1.0f + 0.5f * c)) : base_out_scale;
    return sim * mult;
}}

inline float load_scalar(device const float* buf, float fallback, float is_tensor) {{
    return (is_tensor > 0.5f) ? buf[0] : fallback;
}}

// simd & threadgroup reduction helpers

template <uint K>
inline void tg_sum_n(
    thread float (&vals)[K],
    threadgroup float (&scratch)[K][8],
    uint tg_size,
    uint sg,
    uint lane
) {{
    for (uint i = 0u; i < K; ++i) {{
        vals[i] = simd_sum(vals[i]);
    }}

    if (tg_size <= 32u) {{
        return;
    }}

    uint num_sgs = (tg_size + 31u) >> 5u;

    if (lane == 0u) {{
        for (uint i = 0u; i < K; ++i) {{
            scratch[i][sg] = vals[i];
        }}
    }}

    SYNC();

    if (sg == 0u) {{
        for (uint i = 0u; i < K; ++i) {{
            float total = simd_sum(lane < num_sgs ? scratch[i][lane] : 0.0f);
            if (lane == 0u) {{
                scratch[i][0] = total;
            }}
        }}
    }}

    SYNC();

    for (uint i = 0u; i < K; ++i) {{
        vals[i] = scratch[i][0];
    }}
}}

inline float tg_sum_f(
    float val,
    threadgroup float* scratch,
    uint tg_size,
    uint sg,
    uint lane
) {{
    val = simd_sum(val);

    if (tg_size <= 32u) {{
        return val;
    }}

    uint num_sgs = (tg_size + 31u) >> 5u;

    if (lane == 0u) {{
        scratch[sg] = val;
    }}

    SYNC();

    if (sg == 0u) {{
        float total = simd_sum(lane < num_sgs ? scratch[lane] : 0.0f);
        if (lane == 0u) {{
            scratch[0] = total;
        }}
    }}

    SYNC();
    return scratch[0];
}}

inline float half_simd_sum_f(float val) {{
    val += simd_shuffle_down(val, 8);
    val += simd_shuffle_down(val, 4);
    val += simd_shuffle_down(val, 2);
    val += simd_shuffle_down(val, 1);
    return val;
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
        SYNC();

        ulong col = col_base + (ulong)(k * 16u);
        if (ty == 0u && col < N) {{
            float sum = 0.0f;
            for (uint i = 0u; i < 16u; ++i) {{
                sum += s_col[i][tx];
            }}
            part_buf[row_tile_off + col] = sum;
        }}

        SYNC();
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
    float sg_val = simd_sum(val);
    if (lane == 0u) {{
        s_c[sg] = sg_val;
    }}

    SYNC();

    if (sg == 0u) {{
        float total = simd_sum(lane < 8u ? s_c[lane] : 0.0f);
        if (lane == 0u) {{
            out_buf[tile_idx] = total;
        }}
    }}
}}

// 1. unified radial primitives

inline void radial_eval(
    uint mode,
    float s,
    float c,
    float max_norm,
    float eps,
    thread float& alpha,
    thread float& da_ds,
    thread float& da_dc
) {{
    alpha = 1.0f;
    da_ds = 0.0f;
    da_dc = 0.0f;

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
            da_ds = c * gp;
            da_dc = s * gp;
        }}
    }} else if (mode == RADIAL_LOGMAP0) {{
        float u = c * s;
        alpha = asinh_over_sqrt_f(u);
        float ap = asinh_over_sqrt_deriv_f(u, alpha, rsqrt(1.0f + u));
        da_ds = c * ap;
        da_dc = s * ap;
    }} else if (mode == RADIAL_LORENTZ_TO_POINCARE) {{
        float t = sqrt(1.0f + c * s);
        alpha = 1.0f / (1.0f + t);
        float d = -0.5f * alpha * alpha / t;
        da_ds = c * d;
        da_dc = s * d;
    }} else {{
        float u = c * s;
        if (u < 1.0f - eps) {{
            alpha = 2.0f / (1.0f - u);
            float d = 0.5f * alpha * alpha;
            da_ds = c * d;
            da_dc = s * d;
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    uint mode = (uint)dims.z;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float max_norm = params.y;
    float eps = params.z;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    ulong base = row * dim;
    threadgroup float scratch[8];

    float x_reg[4];
    float sq_sum = 0.0f;
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float v = (float)x_buf[base + d];
            x_reg[k] = v;
            sq_sum += v * v;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float v = (float)x_buf[base + d];
            sq_sum += v * v;
        }}
    }}

    sq_sum = tg_sum_f(sq_sum, scratch, tg_size, sg, lane);

    float alpha;
    float da_ds;
    float da_dc;
    radial_eval(mode, sq_sum, c, max_norm, eps, alpha, da_ds, da_dc);

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(alpha * x_reg[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    uint mode = (uint)dims.z;
    bool need_c = dims.w != 0ul;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float max_norm = params.y;
    float eps = params.z;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    ulong base = row * dim;
    threadgroup float scratch[2][8];

    float x_reg[4];
    float g_reg[4];
    float acc[2] = {{0.0f, 0.0f}};
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float xv = (float)x_buf[base + d];
            float gv = (float)grad_out_buf[base + d];
            x_reg[k] = xv;
            g_reg[k] = gv;
            acc[0] += xv * xv;
            acc[1] += gv * xv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float xv = (float)x_buf[base + d];
            float gv = (float)grad_out_buf[base + d];
            acc[0] += xv * xv;
            acc[1] += gv * xv;
        }}
    }}

    tg_sum_n<2>(acc, scratch, tg_size, sg, lane);

    float alpha;
    float da_ds;
    float da_dc;
    radial_eval(mode, acc[0], c, max_norm, eps, alpha, da_ds, da_dc);

    float x_coeff = 2.0f * da_ds * acc[1];

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            grad_x_buf[base + d] = ({msl_type})(alpha * g_reg[k] + x_coeff * x_reg[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float gv = (float)grad_out_buf[base + d];
            float xv = (float)x_buf[base + d];
            grad_x_buf[base + d] = ({msl_type})(alpha * gv + x_coeff * xv);
        }}
    }}

    if (need_c && tid == 0u) {{
        dc_rows_buf[row] = da_dc * acc[1];
    }}
}}

// 2. fused hyperbolic feature scaling (+ optional expmap0)

inline void feature_scaling_expmap_bwd_eval(
    float c,
    float gamma,
    float sb,
    float gb,
    float max_norm,
    thread float& k_scale,
    thread float& b_coeff,
    thread float& d_gamma,
    thread float& dc_exp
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    bool do_expmap = dims.z != 0ul;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float atanh_alpha = params.y;
    float eps = params.z;
    float c_is_tensor = params.w;
    float max_norm = extra.x;
    float min_curvature = extra.y;

    float c = load_scalar(c_buf, c_scalar, c_is_tensor);
    float inv_d = 1.0f / (float)dim;
    float inv_sqrt_d = rsqrt((float)dim);
    float sig = 1.0f / (1.0f + exp(-logit_buf[0]));
    float gamma = (atanh_alpha * rsqrt(max(c, min_curvature))) * sig;

    ulong base = row * dim;
    threadgroup float scratch[8];

    float x_reg[4];
    float b_reg[4];
    float sx = 0.0f;
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float v = (float)x_buf[base + d];
            x_reg[k] = v;
            sx += v * v;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float v = (float)x_buf[base + d];
            sx += v * v;
        }}
    }}

    sx = tg_sum_f(sx, scratch, tg_size, sg, lane);
    float inv_rms = rsqrt(sx * inv_d + eps);

    float sb = 0.0f;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float b = tanh(x_reg[k] * inv_rms) * inv_sqrt_d;
            b_reg[k] = b;
            sb += b * b;
        }}
    }} else if (do_expmap) {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float b = tanh((float)x_buf[base + d] * inv_rms) * inv_sqrt_d;
            sb += b * b;
        }}
    }}

    float scale = gamma;

    if (do_expmap) {{
        sb = tg_sum_f(sb, scratch, tg_size, sg, lane);
        float alpha;
        float da_ds;
        float da_dc;
        radial_eval(RADIAL_EXPMAP0, sb * gamma * gamma, c, max_norm, 0.0f, alpha, da_ds, da_dc);
        scale = gamma * alpha;
    }}

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(scale * b_reg[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    bool do_expmap = dims.z != 0ul;
    uint flags = (uint)dims.w;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float atanh_alpha = params.y;
    float eps = params.z;
    float c_is_tensor = params.w;
    float max_norm = extra.x;
    float min_curvature = extra.y;

    float c = load_scalar(c_buf, c_scalar, c_is_tensor);
    float inv_d = 1.0f / (float)dim;
    float inv_sqrt_d = rsqrt((float)dim);
    float sig = 1.0f / (1.0f + exp(-logit_buf[0]));
    float gamma = (atanh_alpha * rsqrt(max(c, min_curvature))) * sig;

    ulong base = row * dim;
    threadgroup float scratch[2][8];

    float x_reg[4];
    float g_reg[4];
    float z_reg[4];
    float th_reg[4];
    float dz_reg[4];
    float sx = 0.0f;
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float xv = (float)x_buf[base + d];
            x_reg[k] = xv;
            g_reg[k] = (float)grad_out_buf[base + d];
            sx += xv * xv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float xv = (float)x_buf[base + d];
            sx += xv * xv;
        }}
    }}

    sx = tg_sum_f(sx, scratch[0], tg_size, sg, lane);
    float inv_rms = rsqrt(sx * inv_d + eps);

    float acc[2] = {{0.0f, 0.0f}};

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float z = x_reg[k] * inv_rms;
            float th = tanh(z);
            float b = th * inv_sqrt_d;
            z_reg[k] = z;
            th_reg[k] = th;
            acc[0] += b * b;
            acc[1] += g_reg[k] * b;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float b = tanh((float)x_buf[base + d] * inv_rms) * inv_sqrt_d;
            acc[0] += b * b;
            acc[1] += (float)grad_out_buf[base + d] * b;
        }}
    }}

    if (do_expmap) {{
        tg_sum_n<2>(acc, scratch, tg_size, sg, lane);
    }} else {{
        acc[1] = tg_sum_f(acc[1], scratch[0], tg_size, sg, lane);
    }}

    float k_scale = gamma;
    float b_coeff = 0.0f;
    float d_gamma = acc[1];
    float dc_exp = 0.0f;

    if (do_expmap) {{
        feature_scaling_expmap_bwd_eval(
            c, gamma, acc[0], acc[1], max_norm,
            k_scale, b_coeff, d_gamma, dc_exp
        );
    }}

    float q = 0.0f;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float th = th_reg[k];
            float db = k_scale * g_reg[k] + b_coeff * (th * inv_sqrt_d);
            float dz = db * inv_sqrt_d * (1.0f - th * th);
            dz_reg[k] = dz;
            q += dz * z_reg[k];
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float z = (float)x_buf[base + d] * inv_rms;
            float th = tanh(z);
            float db = k_scale * (float)grad_out_buf[base + d] + b_coeff * (th * inv_sqrt_d);
            q += db * inv_sqrt_d * (1.0f - th * th) * z;
        }}
    }}

    float q_mean = tg_sum_f(q, scratch[0], tg_size, sg, lane) * inv_d;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            grad_x_buf[base + d] = ({msl_type})(inv_rms * (dz_reg[k] - q_mean * z_reg[k]));
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float z = (float)x_buf[base + d] * inv_rms;
            float th = tanh(z);
            float db = k_scale * (float)grad_out_buf[base + d] + b_coeff * (th * inv_sqrt_d);
            float dz = db * inv_sqrt_d * (1.0f - th * th);
            grad_x_buf[base + d] = ({msl_type})(inv_rms * (dz - q_mean * z));
        }}
    }}

    if (tid == 0u) {{
        if (flags & FS_NEED_LOGIT) {{
            dlogit_rows[row] = d_gamma * gamma * (1.0f - sig);
        }}
        if (flags & FS_NEED_C) {{
            float dc_scale = (c > min_curvature) ? (d_gamma * (-0.5f * gamma / max(c, min_curvature))) : 0.0f;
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float w = load_scalar(w_buf, params.x, params.z);
    float c = load_scalar(c_buf, params.y, params.w);
    float one_minus_w = 1.0f - w;
    float w_prod = max(w * one_minus_w, 0.0f);

    ulong base = row * dim;
    threadgroup float scratch[3][8];

    float a_reg[4];
    float b_reg[4];
    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            a_reg[k] = av;
            b_reg[k] = bv;
            acc[0] += av * av;
            acc[1] += bv * bv;
            acc[2] += av * bv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            acc[0] += av * av;
            acc[1] += bv * bv;
            acc[2] += av * bv;
        }}
    }}

    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);

    float ua = sqrt(1.0f + c * acc[0]);
    float ub = sqrt(1.0f + c * acc[1]);
    float chord = max(2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]), 0.0f);
    float inv_den = rsqrt(1.0f + c * w_prod * chord);

    float coeff_a = one_minus_w * inv_den;
    float coeff_b = w * inv_den;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            out_buf[base + d] = ({msl_type})(coeff_a * a_reg[k] + coeff_b * b_reg[k]);
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            out_buf[base + d] = ({msl_type})(coeff_a * av + coeff_b * bv);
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    uint flags = (uint)dims.z;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float w = load_scalar(w_buf, params.x, params.z);
    float c = load_scalar(c_buf, params.y, params.w);
    float one_minus_w = 1.0f - w;
    float wp_raw = w * one_minus_w;
    float w_prod = max(wp_raw, 0.0f);

    ulong base = row * dim;
    threadgroup float scratch[5][8];

    float a_reg[4];
    float b_reg[4];
    float g_reg[4];
    float acc[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    bool cached = (dim <= (ulong)(4u * tg_size));

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            float gv = (float)grad_out_buf[base + d];
            a_reg[k] = av;
            b_reg[k] = bv;
            g_reg[k] = gv;
            acc[0] += av * av;
            acc[1] += bv * bv;
            acc[2] += av * bv;
            acc[3] += gv * av;
            acc[4] += gv * bv;
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            float gv = (float)grad_out_buf[base + d];
            acc[0] += av * av;
            acc[1] += bv * bv;
            acc[2] += av * bv;
            acc[3] += gv * av;
            acc[4] += gv * bv;
        }}
    }}

    tg_sum_n<5>(acc, scratch, tg_size, sg, lane);

    float sa = acc[0];
    float sb = acc[1];
    float ab = acc[2];
    float ga = acc[3];
    float gb = acc[4];

    float ua = sqrt(1.0f + c * sa);
    float ub = sqrt(1.0f + c * sb);
    float raw_chord = 2.0f * (minkowski_hyp_f(sa, sb, ua, ub, c) - ab);
    float chord = max(raw_chord, 0.0f);
    float inv_den = rsqrt(1.0f + c * w_prod * chord);

    float q = -0.5f * (one_minus_w * ga + w * gb) * inv_den * inv_den * inv_den;
    float g_hyp = (raw_chord > 0.0f) ? (2.0f * q * c * w_prod) : 0.0f;

    float fa_g = one_minus_w * inv_den;
    float fa_a = g_hyp * (ub / ua);
    float fb_g = w * inv_den;
    float fb_b = g_hyp * (ua / ub);

    bool need_a = (flags & LERP_NEED_A) != 0u;
    bool need_b = (flags & LERP_NEED_B) != 0u;

    if (cached) {{
        uint k = 0u;
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size, ++k) {{
            if (need_a) {{
                grad_a_buf[base + d] = ({msl_type})(fa_g * g_reg[k] + fa_a * a_reg[k] - g_hyp * b_reg[k]);
            }}
            if (need_b) {{
                grad_b_buf[base + d] = ({msl_type})(fb_g * g_reg[k] + fb_b * b_reg[k] - g_hyp * a_reg[k]);
            }}
        }}
    }} else {{
        for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            float gv = (float)grad_out_buf[base + d];
            if (need_a) {{
                grad_a_buf[base + d] = ({msl_type})(fa_g * gv + fa_a * av - g_hyp * bv);
            }}
            if (need_b) {{
                grad_b_buf[base + d] = ({msl_type})(fb_g * gv + fb_b * bv - g_hyp * av);
            }}
        }}
    }}

    if (tid == 0u) {{
        if (flags & LERP_NEED_W) {{
            float w_clamp_grad = (wp_raw > 0.0f) ? (q * c * chord * (1.0f - 2.0f * w)) : 0.0f;
            dw_rows_buf[row] = inv_den * (gb - ga) + w_clamp_grad;
        }}
        if (flags & LERP_NEED_C) {{
            dc_rows_buf[row] = q * w_prod * chord + g_hyp * minkowski_dhyp_dc_f(sa, sb, ua, ub);
        }}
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float eps = params.y;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    ulong base = row * dim;
    threadgroup float scratch[3][8];

    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];
        acc[0] += av * av;
        acc[1] += bv * bv;
        acc[2] += av * bv;
    }}

    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);

    if (tid == 0u) {{
        float ua = sqrt(1.0f + c * acc[0]);
        float ub = sqrt(1.0f + c * acc[1]);
        float safe_sq = max(2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]), 0.0f) + eps;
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    uint flags = (uint)dims.z;

    ulong row = (ulong)tgid;
    if (row >= num_rows) {{
        return;
    }}

    float c_scalar = params.x;
    float eps = params.y;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    ulong base = row * dim;
    threadgroup float scratch[3][8];

    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];
        acc[0] += av * av;
        acc[1] += bv * bv;
        acc[2] += av * bv;
    }}

    tg_sum_n<3>(acc, scratch, tg_size, sg, lane);

    float g = (float)grad_out_buf[row];
    float ua = sqrt(1.0f + c * acc[0]);
    float ub = sqrt(1.0f + c * acc[1]);
    float raw = 2.0f * (minkowski_hyp_f(acc[0], acc[1], ua, ub, c) - acc[2]);
    float safe_sq = max(raw, 0.0f) + eps;
    float dist_l = sqrt(safe_sq);
    float u = 0.25f * c * safe_sq;
    float inv_r = rsqrt(1.0f + u);

    float slope = (raw > 0.0f) ? (g * inv_r / dist_l) : 0.0f;
    float coeff_a = slope * (ub / ua);
    float coeff_b = slope * (ua / ub);

    bool need_a = (flags & DIST_NEED_A) != 0u;
    bool need_b = (flags & DIST_NEED_B) != 0u;

    for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];
        if (need_a) {{
            grad_a_buf[base + d] = ({msl_type})(coeff_a * av - slope * bv);
        }}
        if (need_b) {{
            grad_b_buf[base + d] = ({msl_type})(coeff_b * bv - slope * av);
        }}
    }}

    if ((flags & DIST_NEED_C) && tid == 0u) {{
        float ap = asinh_over_sqrt_f(u);
        float d_hyp = slope * minkowski_dhyp_dc_f(acc[0], acc[1], ua, ub);
        float d_asinh = g * 0.25f * dist_l * dist_l * dist_l * asinh_over_sqrt_deriv_f(u, ap, inv_r);
        dc_rows_buf[row] = d_hyp + d_asinh;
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    ulong batch = dims.z;
    bool c_per_batch = dims.w != 0ul;

    ulong row_in_b = (ulong)tgid.x;
    ulong b = (ulong)tgid.y;
    if (row_in_b >= num_rows || b >= batch) {{
        return;
    }}

    float c_scalar = params.x;
    float scale_sq = params.y;
    float c_is_tensor = params.w;
    float c = (c_is_tensor > 0.5f) ? c_buf[c_per_batch ? b : 0ul] : c_scalar;

    ulong row = b * num_rows + row_in_b;
    ulong base = row * dim;
    threadgroup float scratch[8];

    float sq_sum = 0.0f;
    for (ulong d = (ulong)tid; d < dim; d += (ulong)tg_size_v.x) {{
        float v = (float)x_buf[base + d];
        sq_sum += v * v;
    }}

    sq_sum = tg_sum_f(sq_sum, scratch, tg_size_v.x, sg, lane) * scale_sq;

    if (tid == 0u) {{
        sq_buf[row] = sq_sum;
        u_buf[row] = sqrt(1.0f + c * sq_sum);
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
    ulong num_rows = dims.x;
    ulong dim = dims.y;
    bool div_u = dims.z != 0ul;

    ulong col = (ulong)gid.x;
    ulong row = (ulong)gid.y;
    if (col >= dim || row >= num_rows) {{
        return;
    }}

    float scale = load_scalar(scale_buf, params.x, params.w);
    float coeff = coeff_buf[row] * scale;
    if (div_u) {{
        coeff /= u_buf[row];
    }}

    ulong idx = row * dim + col;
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
    ulong dim_out = dims.x;
    ulong dim_in = dims.y;
    bool has_bias = dims.z != 0ul;

    ulong out_idx = (ulong)tgid;
    if (out_idx >= dim_out) {{
        return;
    }}

    float c_scalar = params.x;
    float max_angle = params.y;
    float eps = params.z;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    ulong base = out_idx * dim_in;
    threadgroup float scratch[8];

    float w_sq = 0.0f;
    for (ulong d = (ulong)tid; d < dim_in; d += (ulong)tg_size) {{
        float v = (float)w_buf[base + d];
        w_sq += v * v;
    }}

    w_sq = tg_sum_f(w_sq, scratch, tg_size, sg, lane);

    if (tid == 0u) {{
        float weight_norm = sqrt(w_sq + eps * eps);
        wnorm_buf[out_idx] = weight_norm;

        if (has_bias) {{
            bool clamped;
            float angle_sq;
            float eff_bias;
            clamped_angle_stats((float)b_buf[out_idx], c, max_angle, clamped, angle_sq, eff_bias);
            ch_buf[out_idx] = cosh_sqrt_f(angle_sq);
            ht_buf[out_idx] = weight_norm * eff_bias * sinh_over_sqrt_f(angle_sq);
        }} else {{
            ch_buf[out_idx] = 1.0f;
            ht_buf[out_idx] = 0.0f;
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
    ulong M = dims.x;
    ulong N = dims.y;
    uint flags = (uint)dims.z;

    ulong col = (ulong)gid.x;
    ulong row = (ulong)gid.y;
    if (col >= N || row >= M) {{
        return;
    }}

    ulong idx = row * N + col;
    float inner = (float)dot_buf[idx];

    if (flags & LIN_HAS_BIAS) {{
        inner = inner * ch_buf[col] + tx_buf[row] * ht_buf[col];
    }}

    if (flags & LIN_SAVE_INNER) {{
        inner_buf[idx] = inner;
    }}

    float out = inner;

    if (flags & LIN_IS_MLR) {{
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
    ulong M = dims.x;
    ulong N = dims.y;
    uint flags = (uint)dims.z;
    ulong tiles_n = dims.w;

    bool has_bias = (flags & LIN_BWD_HAS_BIAS) != 0u;
    bool is_mlr   = (flags & LIN_BWD_IS_MLR)   != 0u;
    bool need_c   = (flags & LIN_BWD_NEED_C)   != 0u;
    bool want_tx  = (flags & LIN_BWD_WANT_TX)  != 0u;
    bool want_ht  = (flags & LIN_BWD_WANT_HT)  != 0u;
    bool want_wn  = (flags & LIN_BWD_WANT_WN)  != 0u;

    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    ulong col_base = (ulong)tgid.x * 64ul + (ulong)tx;
    ulong row_base = (ulong)tgid.y * 64ul + (ulong)ty;

    float c = load_scalar(c_buf, params.x, params.w);

    float ch_reg[4];
    float ht_reg[4];
    float inv_wn_reg[4];
    float acc_ht[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_wn[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_c = 0.0f;

    for (uint k = 0u; k < 4u; ++k) {{
        ulong col = col_base + (ulong)(k * 16u);
        bool col_ok = col < N;
        ch_reg[k]     = (has_bias && col_ok) ? ch_buf[col] : 1.0f;
        ht_reg[k]     = (has_bias && col_ok) ? ht_buf[col] : 0.0f;
        inv_wn_reg[k] = (is_mlr   && col_ok) ? (1.0f / wnorm_buf[col]) : 1.0f;
    }}

    for (uint r = 0u; r < 4u; ++r) {{
        ulong row = row_base + (ulong)(r * 16u);
        bool row_ok = row < M;
        float tx_val = (want_ht && row_ok) ? tx_buf[row] : 1.0f;
        float g_tx_row = 0.0f;

        if (row_ok) {{
            ulong row_off = row * N;
            for (uint k = 0u; k < 4u; ++k) {{
                ulong col = col_base + (ulong)(k * 16u);
                if (col < N) {{
                    ulong idx = row_off + col;
                    float grad_out = (float)grad_out_buf[idx];
                    float g_inner = grad_out;

                    if (is_mlr) {{
                        float inner = inner_buf[idx];
                        float v = inner * inv_wn_reg[k];
                        float v2 = v * v;
                        float u = c * v2;
                        float inv_r = rsqrt(1.0f + u);
                        g_inner = grad_out * inv_r;

                        if (want_wn || need_c) {{
                            float deriv = asinh_over_sqrt_deriv_f(u, asinh_over_sqrt_f(u), inv_r);
                            float term = grad_out * inner * deriv * v2;
                            if (need_c) {{
                                acc_c += term;
                            }}
                            if (want_wn) {{
                                acc_wn[k] += (-2.0f * c * inv_wn_reg[k]) * term;
                            }}
                        }}
                    }}

                    gdot_buf[idx] = ({msl_type})(g_inner * ch_reg[k]);

                    if (want_tx) {{
                        g_tx_row += g_inner * ht_reg[k];
                    }}
                    if (want_ht) {{
                        acc_ht[k] += g_inner * tx_val;
                    }}
                }}
            }}
        }}

        if (want_tx) {{
            float row_sum = half_simd_sum_f(g_tx_row);
            if (tx == 0u && row_ok) {{
                gtx_part_buf[row * tiles_n + (ulong)tgid.x] = row_sum;
            }}
        }}
    }}

    threadgroup float s_col[16][16];
    threadgroup float s_c[8];
    ulong row_tile_off = (ulong)tgid.y * N;

    if (want_ht) {{
        flush_col_partials(acc_ht, ght_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    }}
    if (want_wn) {{
        flush_col_partials(acc_wn, gwn_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    }}
    if (need_c) {{
        ulong tile_idx = (ulong)tgid.y * tiles_n + (ulong)tgid.x;
        flush_tile_scalar(acc_c, dc_tiles_buf, s_c, tile_idx, sg, lane);
    }}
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
    ulong dim_out = dims.x;
    ulong dim_in = dims.y;
    uint flags = (uint)dims.z;

    ulong out_idx = (ulong)tgid;
    if (out_idx >= dim_out) {{
        return;
    }}

    bool has_bias = (flags & WFIN_HAS_BIAS) != 0u;
    bool need_w   = (flags & WFIN_NEED_W)   != 0u;
    bool need_b   = (flags & WFIN_NEED_B)   != 0u;
    bool need_c   = (flags & WFIN_NEED_C)   != 0u;
    bool has_gwn  = (flags & WFIN_HAS_GWN)  != 0u;

    float c_scalar = params.x;
    float max_angle = params.y;
    float c_is_tensor = params.w;
    float c = load_scalar(c_buf, c_scalar, c_is_tensor);

    float weight_norm = wnorm_buf[out_idx];
    float g_wn = has_gwn ? gwn_buf[out_idx] : 0.0f;
    ulong base = out_idx * dim_in;
    threadgroup float scratch[8];

    if (has_bias) {{
        float bias = (float)b_buf[out_idx];
        bool clamped;
        float angle_sq;
        float eff_bias;
        clamped_angle_stats(bias, c, max_angle, clamped, angle_sq, eff_bias);

        float sh_over = sinh_over_sqrt_f(angle_sq);
        float g_ht = ght_buf[out_idx];
        g_wn += g_ht * eff_bias * sh_over;

        float g_ch = 0.0f;
        if (need_b || need_c) {{
            float dot_ww = 0.0f;
            for (ulong d = (ulong)tid; d < dim_in; d += (ulong)tg_size) {{
                dot_ww += (float)gw_buf[base + d] * (float)w_buf[base + d];
            }}
            g_ch = tg_sum_f(dot_ww, scratch, tg_size, sg, lane) / ch_buf[out_idx];
        }}

        if (tid == 0u) {{
            if (clamped) {{
                if (need_b) {{
                    gb_buf[out_idx] = ({msl_type})0.0f;
                }}
                if (need_c) {{
                    dc_rows[out_idx] = g_ht * weight_norm * sh_over * (-0.5f * eff_bias / c);
                }}
            }} else {{
                float g_u = 0.5f * g_ch * sh_over
                          + g_ht * weight_norm * eff_bias * sinh_over_sqrt_deriv_f(angle_sq);
                if (need_b) {{
                    gb_buf[out_idx] = ({msl_type})(g_ht * weight_norm * sh_over + g_u * (2.0f * c * bias));
                }}
                if (need_c) {{
                    dc_rows[out_idx] = g_u * (bias * bias);
                }}
            }}
        }}
    }}

    if (need_w) {{
        float coeff = g_wn / weight_norm;
        for (ulong d = (ulong)tid; d < dim_in; d += (ulong)tg_size) {{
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
    ulong B = dims.x;
    ulong M = dims.y;
    ulong N = dims.z;
    uint flags = (uint)dims.w;

    ulong col = (ulong)gid.x;
    ulong row = (ulong)gid.y;
    ulong b = (ulong)gid.z;
    if (col >= N || row >= M || b >= B) {{
        return;
    }}

    float c_scalar = params.x;
    float eps = params.y;
    float input_scale = params.z;
    float c_is_tensor = params.w;
    float base_out_scale = extra.x;

    bool has_scale        = (flags & ANTI_FWD_HAS_SCALE)        != 0u;
    bool has_bias         = (flags & ANTI_FWD_HAS_BIAS)         != 0u;
    bool apply_curv_scale = (flags & ANTI_FWD_APPLY_CURV_SCALE) != 0u;
    bool c_per_batch      = (flags & ANTI_FWD_C_PER_BATCH)      != 0u;

    float c = (c_is_tensor > 0.5f) ? c_buf[c_per_batch ? b : 0ul] : c_scalar;

    ulong row_idx = b * M + row;
    ulong col_idx = b * N + col;
    ulong idx = row_idx * N + col;

    float out = antipodal_score_f(
        dot_buf[idx],
        x_sq_buf[row_idx],
        y_sq_buf[col_idx],
        u_x_buf[row_idx],
        u_y_buf[col_idx],
        c,
        eps,
        input_scale,
        base_out_scale,
        apply_curv_scale
    );

    if (has_scale) {{
        out *= (float)scale_buf[col];
    }}
    if (has_bias) {{
        out += (float)bias_buf[col];
    }}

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
    ulong B = dims.x;
    ulong M = dims.y;
    ulong N = dims.z;
    uint flags = (uint)dims.w;

    ulong b = (ulong)tgid.z;
    if (b >= B) {{
        return;
    }}

    bool has_scale        = (flags & ANTI_BWD_HAS_SCALE)        != 0u;
    bool apply_curv_scale = (flags & ANTI_BWD_APPLY_CURV_SCALE) != 0u;
    bool c_per_batch      = (flags & ANTI_BWD_C_PER_BATCH)      != 0u;
    bool need_x           = (flags & ANTI_BWD_NEED_X)           != 0u;
    bool need_y           = (flags & ANTI_BWD_NEED_Y)           != 0u;
    bool need_scale       = (flags & ANTI_BWD_NEED_SCALE)       != 0u;
    bool need_bias        = (flags & ANTI_BWD_NEED_BIAS)        != 0u;
    bool need_c           = (flags & ANTI_BWD_NEED_C)           != 0u;

    ulong tiles_m = (M + 63ul) >> 6ul;
    ulong tiles_n = (N + 63ul) >> 6ul;

    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    ulong col_base = (ulong)tgid.x * 64ul + (ulong)tx;
    ulong row_base = (ulong)tgid.y * 64ul + (ulong)ty;

    float c_scalar = params.x;
    float eps = params.y;
    float input_scale = params.z;
    float c_is_tensor = params.w;
    float base_out_scale = extra.x;

    float c = (c_is_tensor > 0.5f) ? c_buf[c_per_batch ? b : 0ul] : c_scalar;
    float mult = apply_curv_scale ? (base_out_scale * sqrt(1.0f + 0.5f * c)) : base_out_scale;
    float curv_scale_deriv = 0.25f / (1.0f + 0.5f * c);

    float sc_reg[4];
    float ysq_reg[4];
    float uy_reg[4];
    float acc_cy[4]    = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_scale[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_bias[4]  = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_c = 0.0f;

    ulong bM = b * M;
    ulong bN = b * N;

    for (uint k = 0u; k < 4u; ++k) {{
        ulong col = col_base + (ulong)(k * 16u);
        bool col_ok = col < N;
        sc_reg[k]  = (has_scale && col_ok) ? (float)scale_buf[col] : 1.0f;
        ysq_reg[k] = col_ok ? y_sq_buf[bN + col] : 0.0f;
        uy_reg[k]  = col_ok ? u_y_buf[bN + col]  : 1.0f;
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
                    float grad_out = (float)grad_out_buf[idx];
                    float y_sq = ysq_reg[k];
                    float u_y = uy_reg[k];

                    float two_hyp = 2.0f * minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);
                    float two_dot = 2.0f * (dot_buf[idx] * input_scale);
                    float raw_p = two_hyp + two_dot;
                    float raw_m = two_hyp - two_dot;

                    float sp = max(raw_p, 0.0f) + eps;
                    float sm = max(raw_m, 0.0f) + eps;
                    float dp = sqrt(sp);
                    float dm = sqrt(sm);
                    float up = 0.25f * c * sp;
                    float um = 0.25f * c * sm;
                    float inv_rp = rsqrt(1.0f + up);
                    float inv_rm = rsqrt(1.0f + um);

                    float g_sim = grad_out * sc_reg[k] * mult;
                    float gp = (raw_p > 0.0f) ? (inv_rp / dp) : 0.0f;
                    float gm = (raw_m > 0.0f) ? (inv_rm / dm) : 0.0f;
                    float g_hyp = g_sim * (gp - gm);

                    gdot_buf[idx] = g_sim * (gp + gm) * input_scale;

                    if (need_x) {{
                        cx_row += g_hyp * u_y;
                    }}
                    if (need_y) {{
                        acc_cy[k] += g_hyp * u_x;
                    }}
                    if (need_bias) {{
                        acc_bias[k] += grad_out;
                    }}

                    if (need_scale || need_c) {{
                        float ap = asinh_over_sqrt_f(up);
                        float am = asinh_over_sqrt_f(um);

                        if (need_scale || (need_c && apply_curv_scale)) {{
                            float sim = dp * ap - dm * am;
                            if (need_scale) {{
                                acc_scale[k] += grad_out * mult * sim;
                            }}
                            if (need_c && apply_curv_scale) {{
                                acc_c += g_sim * sim * curv_scale_deriv;
                            }}
                        }}

                        if (need_c) {{
                            float d_pos = dp * dp * dp * asinh_over_sqrt_deriv_f(up, ap, inv_rp);
                            float d_neg = dm * dm * dm * asinh_over_sqrt_deriv_f(um, am, inv_rm);
                            float dd_dc = 0.25f * (d_pos - d_neg);
                            acc_c += g_hyp * minkowski_dhyp_dc_f(x_sq, y_sq, u_x, u_y) + g_sim * dd_dc;
                        }}
                    }}
                }}
            }}
        }}

        if (need_x) {{
            float row_sum = half_simd_sum_f(cx_row);
            if (tx == 0u && row_ok) {{
                cx_part_buf[(bM + row) * tiles_n + (ulong)tgid.x] = row_sum;
            }}
        }}
    }}

    threadgroup float s_col[16][16];
    threadgroup float s_c[8];
    ulong row_tile_off = (b * tiles_m + (ulong)tgid.y) * N;

    if (need_y) {{
        flush_col_partials(acc_cy, cy_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    }}
    if (need_scale) {{
        flush_col_partials(acc_scale, gsc_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    }}
    if (need_bias) {{
        flush_col_partials(acc_bias, gbi_part_buf, s_col, col_base, N, row_tile_off, tx, ty);
    }}
    if (need_c) {{
        ulong tile_idx = (b * tiles_m + (ulong)tgid.y) * tiles_n + (ulong)tgid.x;
        flush_tile_scalar(acc_c, dc_tiles_buf, s_c, tile_idx, sg, lane);
    }}
}}
"""

@lru_cache(maxsize = 4)
def compile_hyperbolic_lib(dtype: torch.dtype):
    return torch.mps.compile_shader(build_hyperbolic_metal_source(DTYPE_TO_MSL[dtype]))

# autograd functions

class _MpsRadialFn(Function):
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
        tg_size = select_tg_size(dim)

        curv_spec = scalar_spec(curvature, curvature_scalar, x_flat.device)
        out_flat = torch.empty_like(x_flat)

        compile_hyperbolic_lib(x.dtype).radial_fwd(
            x_flat,
            curv_spec.buf,
            out_flat,
            (num_rows, dim, mode, 0),
            (curv_spec.scalar, max_norm, eps, curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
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
        tg_size = select_tg_size(dim)

        need_x, need_c_in = ctx.needs_input_grad[:2]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_x_flat = torch.empty_like(x_flat)
        dc_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        compile_hyperbolic_lib(x_flat.dtype).radial_bwd(
            grad_out_flat,
            x_flat,
            curv_buf,
            grad_x_flat,
            dc_rows,
            (num_rows, dim, ctx.mode, int(need_c)),
            (ctx.curv_spec.scalar, ctx.max_norm, ctx.eps, ctx.curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        grad_x = ctx.unpack(grad_x_flat) if need_x else None
        grad_c = ctx.curv_spec.restore_grad(dc_rows.sum()) if need_c else None

        return grad_x, grad_c, None, None, None, None

class _MpsFeatureScalingFn(Function):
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
        tg_size = select_tg_size(dim)

        logit_spec = scalar_spec(scale_logit, 0., device)
        curv_spec = scalar_spec(curvature, curvature_scalar, device)
        out_flat = torch.empty_like(x_flat)

        compile_hyperbolic_lib(x.dtype).feature_scaling_fwd(
            x_flat,
            logit_spec.buf,
            curv_spec.buf,
            out_flat,
            (num_rows, dim, int(apply_expmap), 0),
            (curv_spec.scalar, atanh_alpha, eps, curv_spec.flag),
            (max_norm, min_curvature, 0., 0.),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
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
        tg_size = select_tg_size(dim)

        need_x, need_logit, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_x_flat = torch.empty_like(x_flat)
        dlogit_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_logit else dummy_buf(device)
        dc_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        flags = pack_flags(
            (need_logit, FS_NEED_LOGIT),
            (need_c,     FS_NEED_C)
        )

        compile_hyperbolic_lib(x_flat.dtype).feature_scaling_bwd(
            grad_out_flat,
            x_flat,
            logit_buf,
            curv_buf,
            grad_x_flat,
            dlogit_rows,
            dc_rows,
            (num_rows, dim, int(ctx.apply_expmap), flags),
            (ctx.curv_spec.scalar, ctx.atanh_alpha, ctx.eps, ctx.curv_spec.flag),
            (ctx.max_norm, ctx.min_curvature, 0., 0.),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        grad_x = ctx.unpack(grad_x_flat) if need_x else None
        grad_logit = ctx.logit_spec.restore_grad(dlogit_rows.sum()) if need_logit else None
        grad_c = ctx.curv_spec.restore_grad(dc_rows.sum()) if need_c else None

        return grad_x, grad_logit, grad_c, None, None, None, None, None, None

class _MpsLorentzLerpFn(Function):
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
        tg_size = select_tg_size(dim)

        weight_spec = scalar_spec(weight, weight_scalar, device)
        curv_spec = scalar_spec(curvature, curvature_scalar, device)
        out_flat = torch.empty_like(start_flat)

        compile_hyperbolic_lib(start.dtype).lorentz_lerp_fwd(
            start_flat,
            end_flat,
            weight_spec.buf,
            curv_spec.buf,
            out_flat,
            (num_rows, dim, 0, 0),
            (weight_spec.scalar, curv_spec.scalar, weight_spec.flag, curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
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
        tg_size = select_tg_size(dim)

        need_start, need_end, need_w_in, need_c_in = ctx.needs_input_grad[:4]
        need_w = ctx.weight_spec.is_tensor and need_w_in
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_start_flat = torch.empty_like(start_flat) if need_start else dummy_buf(device, dtype)
        grad_end_flat = torch.empty_like(end_flat) if need_end else dummy_buf(device, dtype)
        dw_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_w else dummy_buf(device)
        dc_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        flags = pack_flags(
            (need_start, LERP_NEED_A),
            (need_end,   LERP_NEED_B),
            (need_w,     LERP_NEED_W),
            (need_c,     LERP_NEED_C)
        )

        compile_hyperbolic_lib(dtype).lorentz_lerp_bwd(
            grad_out_flat,
            start_flat,
            end_flat,
            weight_buf,
            curv_buf,
            grad_start_flat,
            grad_end_flat,
            dw_rows,
            dc_rows,
            (num_rows, dim, flags, 0),
            (ctx.weight_spec.scalar, ctx.curv_spec.scalar, ctx.weight_spec.flag, ctx.curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        grad_start = ctx.unpack(grad_start_flat) if need_start else None
        grad_end = ctx.unpack(grad_end_flat) if need_end else None
        grad_w = ctx.weight_spec.restore_grad(dw_rows.sum()) if need_w else None
        grad_c = ctx.curv_spec.restore_grad(dc_rows.sum()) if need_c else None

        return grad_start, grad_end, grad_w, grad_c, None, None

class _MpsLorentzDistFn(Function):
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
        tg_size = select_tg_size(dim)

        curv_spec = scalar_spec(curvature, curvature_scalar, first_flat.device)
        out = first_flat.new_empty(num_rows)

        compile_hyperbolic_lib(first.dtype).lorentz_dist_fwd(
            first_flat,
            second_flat,
            curv_spec.buf,
            out,
            (num_rows, dim, 0, 0),
            (curv_spec.scalar, eps, 0., curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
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
        tg_size = select_tg_size(dim)

        need_first, need_second, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.curv_spec.is_tensor and need_c_in

        grad_first_flat = torch.empty_like(first_flat) if need_first else dummy_buf(device, dtype)
        grad_second_flat = torch.empty_like(second_flat) if need_second else dummy_buf(device, dtype)
        dc_rows = torch.empty(num_rows, device = device, dtype = torch.float32) if need_c else dummy_buf(device)

        flags = pack_flags(
            (need_first,  DIST_NEED_A),
            (need_second, DIST_NEED_B),
            (need_c,      DIST_NEED_C)
        )

        compile_hyperbolic_lib(dtype).lorentz_dist_bwd(
            grad_out_flat,
            first_flat,
            second_flat,
            curv_buf,
            grad_first_flat,
            grad_second_flat,
            dc_rows,
            (num_rows, dim, flags, 0),
            (ctx.curv_spec.scalar, ctx.eps, 0., ctx.curv_spec.flag),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        grad_first = ctx.unpack(grad_first_flat) if need_first else None
        grad_second = ctx.unpack(grad_second_flat) if need_second else None
        grad_c = ctx.curv_spec.restore_grad(dc_rows.sum()) if need_c else None

        return grad_first, grad_second, grad_c, None, None

class _MpsLorentzLinearFn(Function):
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
        lib = compile_hyperbolic_lib(dtype)
        tg_dim = select_tg_size(dim_in)

        if has_bias:
            x_sq = torch.empty(num_rows, device = device, dtype = torch.float32)
            t_x = torch.empty(num_rows, device = device, dtype = torch.float32)

            lib.row_sq_time(
                x_flat,
                curv_spec.buf,
                x_sq,
                t_x,
                (num_rows, dim_in, 1, 0),
                (curv_spec.scalar, 1., 0., curv_spec.flag),
                threads = (num_rows * tg_dim, 1),
                group_size = (tg_dim, 1)
            )
        else:
            x_sq = dummy_buf(device)
            t_x = dummy_buf(device)

        weight_norm = torch.empty(dim_out, device = device, dtype = torch.float32)
        cosh_angle = torch.empty(dim_out, device = device, dtype = torch.float32)
        hyperplane_time = torch.empty(dim_out, device = device, dtype = torch.float32)

        lib.hyperplane_weight_stats(
            weight_c,
            bias_c,
            curv_spec.buf,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            (dim_out, dim_in, int(has_bias), 0),
            (curv_spec.scalar, max_angle, eps, curv_spec.flag),
            threads = (dim_out * tg_dim,),
            group_size = (tg_dim,)
        )

        dot = torch.mm(x_flat, weight_c.t())
        save_inner = is_mlr and any(ctx.needs_input_grad)
        inner_buf = torch.empty((num_rows, dim_out), device = device, dtype = torch.float32) if save_inner else dummy_buf(device)

        fwd_flags = pack_flags(
            (has_bias,   LIN_HAS_BIAS),
            (is_mlr,     LIN_IS_MLR),
            (save_inner, LIN_SAVE_INNER)
        )

        # updates dot in-place with hyperplane inner / mlr output

        lib.lorentz_linear_fwd(
            dot,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_spec.buf,
            dot,
            inner_buf,
            (num_rows, dim_out, fwd_flags, 0),
            (curv_spec.scalar, 0., 0., curv_spec.flag),
            threads = (dim_out, num_rows),
            group_size = (min(16, dim_out), min(16, num_rows))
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
        lib = compile_hyperbolic_lib(dtype)

        need_x, need_w, need_b_in, need_c_in = ctx.needs_input_grad[:4]
        need_b = ctx.has_bias and need_b_in
        need_c = ctx.curv_spec.is_tensor and need_c_in
        need_mlr_c = ctx.is_mlr and need_c

        want_tx = ctx.has_bias and (need_x or need_c)
        want_ht = ctx.has_bias and (need_w or need_b or need_c)
        want_wn = ctx.is_mlr and need_w

        gdot = torch.empty_like(grad_out_flat)
        tiles_n = ceil_div(dim_out, 64)
        tiles_m = ceil_div(num_rows, 64)

        gtx_part = torch.empty((num_rows, tiles_n), device = device, dtype = torch.float32) if want_tx else dummy_buf(device)
        ght_part = torch.empty((tiles_m, dim_out), device = device, dtype = torch.float32) if want_ht else dummy_buf(device)
        gwn_part = torch.empty((tiles_m, dim_out), device = device, dtype = torch.float32) if want_wn else dummy_buf(device)
        dc_mlr = torch.empty(tiles_m * tiles_n, device = device, dtype = torch.float32) if need_mlr_c else dummy_buf(device)

        bwd_flags = pack_flags(
            (ctx.has_bias, LIN_BWD_HAS_BIAS),
            (ctx.is_mlr,   LIN_BWD_IS_MLR),
            (need_mlr_c,   LIN_BWD_NEED_C),
            (want_tx,      LIN_BWD_WANT_TX),
            (want_ht,      LIN_BWD_WANT_HT),
            (want_wn,      LIN_BWD_WANT_WN)
        )

        lib.lorentz_linear_bwd(
            grad_out_flat,
            inner_buf,
            t_x,
            weight_norm,
            cosh_angle,
            hyperplane_time,
            curv_buf,
            gdot,
            gtx_part,
            ght_part,
            gwn_part,
            dc_mlr,
            (num_rows, dim_out, bwd_flags, tiles_n),
            (ctx.curv_spec.scalar, 0., 0., ctx.curv_spec.flag),
            threads = (tiles_n * 256, tiles_m),
            group_size = (256, 1)
        )

        gtx = reduce_partials(gtx_part, -1) if want_tx else dummy_buf(device)
        ght = reduce_partials(ght_part, 0) if want_ht else dummy_buf(device)
        gwn = reduce_partials(gwn_part, 0) if want_wn else dummy_buf(device)

        grad_x = None

        if need_x:
            grad_x_flat = torch.mm(gdot, weight_c)

            if ctx.has_bias:
                lib.add_scaled_row(
                    grad_x_flat,
                    x_flat,
                    gtx,
                    t_x,
                    curv_buf,
                    (num_rows, dim_in, 1, 0),
                    (ctx.curv_spec.scalar, 0., 0., ctx.curv_spec.flag),
                    threads = (dim_in, num_rows),
                    group_size = (min(16, dim_in), min(16, num_rows))
                )

            grad_x = ctx.unpack(grad_x_flat)

        grad_w = None
        grad_b = None
        dc_bias = None

        if need_w or (ctx.has_bias and (need_b or need_c)):
            grad_w_flat = torch.mm(gdot.t(), x_flat)

            if ctx.has_bias or want_wn:
                need_bias_c = ctx.has_bias and need_c
                grad_b_buf = torch.empty(dim_out, device = device, dtype = dtype) if need_b else dummy_buf(device, dtype)
                dc_b_rows = torch.empty(dim_out, device = device, dtype = torch.float32) if need_bias_c else dummy_buf(device)
                tg_dim = select_tg_size(dim_in)

                wfin_flags = pack_flags(
                    (ctx.has_bias, WFIN_HAS_BIAS),
                    (need_w,       WFIN_NEED_W),
                    (need_b,       WFIN_NEED_B),
                    (need_bias_c,  WFIN_NEED_C),
                    (want_wn,      WFIN_HAS_GWN)
                )

                lib.lorentz_weight_finalize(
                    grad_w_flat,
                    weight_c,
                    bias_c,
                    weight_norm,
                    cosh_angle,
                    ght,
                    gwn,
                    curv_buf,
                    grad_b_buf,
                    dc_b_rows,
                    (dim_out, dim_in, wfin_flags, 0),
                    (ctx.curv_spec.scalar, ctx.max_angle, 0., ctx.curv_spec.flag),
                    threads = (dim_out * tg_dim,),
                    group_size = (tg_dim,)
                )

                if need_b:
                    grad_b = grad_b_buf

                if need_bias_c:
                    dc_bias = dc_b_rows.sum()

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

class _MpsAntipodalFn(Function):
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

        queries_f32 = queries_3d.float().contiguous()
        keys_f32 = keys_3d.float().contiguous()

        curv_is_tensor = exists(curvature)
        curv_flag = 1. if curv_is_tensor else 0.
        curv_buf = rearrange(curvature.float().contiguous(), '... -> (...)') if curv_is_tensor else dummy_buf(device)

        has_scale = exists(scale)
        has_bias = exists(bias)
        scale_buf = scale.contiguous() if has_scale else dummy_buf(device, orig_dtype)
        bias_buf = bias.contiguous() if has_bias else dummy_buf(device, orig_dtype)

        lib_f32 = compile_hyperbolic_lib(torch.float32)
        lib_out = compile_hyperbolic_lib(orig_dtype)
        tg_dim = select_tg_size(dim)

        x_sq = torch.empty((batch, m), device = device, dtype = torch.float32)
        u_x = torch.empty((batch, m), device = device, dtype = torch.float32)

        lib_f32.row_sq_time(
            queries_f32,
            curv_buf,
            x_sq,
            u_x,
            (m, dim, batch, int(curvature_per_batch)),
            (curvature_scalar, input_scale * input_scale, 0., curv_flag),
            threads = (m * tg_dim, batch),
            group_size = (tg_dim, 1)
        )

        y_sq = torch.empty((batch, n), device = device, dtype = torch.float32)
        u_y = torch.empty((batch, n), device = device, dtype = torch.float32)

        lib_f32.row_sq_time(
            keys_f32,
            curv_buf,
            y_sq,
            u_y,
            (n, dim, batch, int(curvature_per_batch)),
            (curvature_scalar, 1., 0., curv_flag),
            threads = (n * tg_dim, batch),
            group_size = (tg_dim, 1)
        )

        dot = batched_mm(queries_f32, keys_f32.mT).contiguous()
        out = torch.empty((batch, m, n), device = device, dtype = orig_dtype)

        fwd_flags = pack_flags(
            (has_scale,             ANTI_FWD_HAS_SCALE),
            (has_bias,              ANTI_FWD_HAS_BIAS),
            (apply_curvature_scale, ANTI_FWD_APPLY_CURV_SCALE),
            (curvature_per_batch,   ANTI_FWD_C_PER_BATCH)
        )

        lib_out.antipodal_fwd(
            dot,
            x_sq,
            y_sq,
            u_x,
            u_y,
            curv_buf,
            scale_buf,
            bias_buf,
            out,
            (batch, m, n, fwd_flags),
            (curvature_scalar, eps, input_scale, curv_flag),
            (base_out_scale, 0., 0., 0.),
            threads = (n, m, batch),
            group_size = (min(16, n), min(16, m), 1)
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
        ctx.has_scale = has_scale
        ctx.has_bias = has_bias
        ctx.curv_is_tensor = curv_is_tensor
        ctx.curv_flag = curv_flag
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

        queries_f32 = queries_3d.float().contiguous()
        keys_f32 = keys_3d.float().contiguous()
        batch, m, dim = shape(queries_f32, 'b m d')
        n = keys_f32.shape[1]
        device = queries_f32.device

        scale_buf = scale.contiguous() if ctx.has_scale else dummy_buf(device, ctx.orig_dtype)

        need_x, need_y, need_scale_in, need_bias_in, need_c_in = ctx.needs_input_grad[:5]
        need_scale = ctx.has_scale and need_scale_in
        need_bias = ctx.has_bias and need_bias_in
        need_c = ctx.curv_is_tensor and need_c_in

        gdot = torch.empty_like(dot)
        tiles_n = ceil_div(n, 64)
        tiles_m = ceil_div(m, 64)

        alloc_f32 = dict(device = device, dtype = torch.float32)

        cx_part = torch.empty((batch, m, tiles_n), **alloc_f32) if need_x else dummy_buf(device)
        cy_part = torch.empty((batch, tiles_m, n), **alloc_f32) if need_y else dummy_buf(device)
        gscale_part = torch.empty((batch * tiles_m, n), **alloc_f32) if need_scale else dummy_buf(device)
        gbias_part = torch.empty((batch * tiles_m, n), **alloc_f32) if need_bias else dummy_buf(device)
        dc_tiles = torch.empty((batch, tiles_m * tiles_n), **alloc_f32) if need_c else dummy_buf(device)

        bwd_flags = pack_flags(
            (ctx.has_scale,             ANTI_BWD_HAS_SCALE),
            (ctx.apply_curvature_scale, ANTI_BWD_APPLY_CURV_SCALE),
            (ctx.curvature_per_batch,   ANTI_BWD_C_PER_BATCH),
            (need_x,                    ANTI_BWD_NEED_X),
            (need_y,                    ANTI_BWD_NEED_Y),
            (need_scale,                ANTI_BWD_NEED_SCALE),
            (need_bias,                 ANTI_BWD_NEED_BIAS),
            (need_c,                    ANTI_BWD_NEED_C)
        )

        lib_out = compile_hyperbolic_lib(ctx.orig_dtype)
        lib_f32 = compile_hyperbolic_lib(torch.float32)

        lib_out.antipodal_bwd(
            grad_out.contiguous(),
            dot,
            x_sq,
            y_sq,
            u_x,
            u_y,
            curv_buf,
            scale_buf,
            gdot,
            cx_part,
            cy_part,
            gscale_part,
            gbias_part,
            dc_tiles,
            (batch, m, n, bwd_flags),
            (ctx.curvature_scalar, ctx.eps, ctx.input_scale, ctx.curv_flag),
            (ctx.base_out_scale, 0., 0., 0.),
            threads = (tiles_n * 256, tiles_m, batch),
            group_size = (256, 1, 1)
        )

        grad_x = None

        if need_x:
            cx = reduce_partials(cx_part, -1)
            grad_x_f32 = batched_mm(gdot, keys_f32).contiguous()

            lib_f32.add_scaled_row(
                grad_x_f32,
                queries_f32,
                cx,
                u_x,
                dummy_buf(device),
                (batch * m, dim, 1, 0),
                (ctx.input_scale * ctx.input_scale, 0., 0., 0.),
                threads = (dim, batch * m),
                group_size = (min(16, dim), min(16, batch * m))
            )

            grad_x = grad_x_f32.to(ctx.orig_dtype)

        grad_y = None

        if need_y:
            cy = reduce_partials(cy_part, 1)
            grad_y_f32 = batched_mm(gdot.mT, queries_f32).contiguous()

            lib_f32.add_scaled_row(
                grad_y_f32,
                keys_f32,
                cy,
                u_y,
                dummy_buf(device),
                (batch * n, dim, 1, 0),
                (1., 0., 0., 0.),
                threads = (dim, batch * n),
                group_size = (min(16, dim), min(16, batch * n))
            )

            grad_y = grad_y_f32.to(ctx.orig_dtype)

        grad_scale = reduce_partials(gscale_part, 0).to(ctx.orig_dtype) if need_scale else None
        grad_bias = reduce_partials(gbias_part, 0).to(ctx.orig_dtype) if need_bias else None

        grad_c = None

        if need_c:
            reduced_c = dc_tiles.sum(dim = -1) if ctx.curvature_per_batch else dc_tiles.sum()
            grad_c = reduced_c.reshape(ctx.curv_shape).to(ctx.curv_dtype)

        return grad_x, grad_y, grad_scale, grad_bias, grad_c, None, None, None, None, None, None

# public api

def mps_clip_space_norm(
    spatial: Tensor,
    max_norm: float,
    eps: float = 1e-8
) -> Tensor:
    return _MpsRadialFn.apply(
        spatial,
        None,
        0.,
        RADIAL_CLIP_NORM,
        float(max_norm),
        float(eps)
    )

def mps_expmap0(
    tangent: Tensor,
    curvature: float | Tensor = 1.,
    max_norm: float | None = 15.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    max_norm_val = float(max_norm) if exists(max_norm) else -1.
    return _MpsRadialFn.apply(tangent, curv, curv_scalar, RADIAL_EXPMAP0, max_norm_val, 0.)

def mps_logmap0(
    point: Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _MpsRadialFn.apply(point, curv, curv_scalar, RADIAL_LOGMAP0, -1., 0.)

def mps_lorentz_to_poincare(
    point: Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _MpsRadialFn.apply(point, curv, curv_scalar, RADIAL_LORENTZ_TO_POINCARE, -1., 0.)

def mps_poincare_to_lorentz(
    poincare: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6
) -> Tensor:
    curv, curv_scalar = prep_scalar(curvature)
    return _MpsRadialFn.apply(poincare, curv, curv_scalar, RADIAL_POINCARE_TO_LORENTZ, -1., float(eps))

def mps_feature_scaling(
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
    return _MpsFeatureScalingFn.apply(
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

def mps_lorentz_lerp(
    start: Tensor,
    end: Tensor,
    weight: float | Tensor,
    curvature: float | Tensor = 1.
) -> Tensor:
    if start.shape != end.shape:
        start, end = torch.broadcast_tensors(start, end)

    w, w_scalar = prep_scalar(weight)
    curv, curv_scalar = prep_scalar(curvature)
    return _MpsLorentzLerpFn.apply(start, end, w, curv, w_scalar, curv_scalar)

def mps_lorentz_distance(
    first: Tensor,
    second: Tensor,
    curvature: float | Tensor = 1.,
    keepdim: bool = False,
    eps: float = 1e-6
) -> Tensor:
    if first.shape != second.shape:
        first, second = torch.broadcast_tensors(first, second)

    curv, curv_scalar = prep_scalar(curvature)
    dist = _MpsLorentzDistFn.apply(first, second, curv, curv_scalar, float(eps))

    if keepdim:
        return rearrange(dist, '... -> ... 1')

    return dist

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
        out = F.linear(point, weight)
        return mps_clip_space_norm(out, max_norm, eps = eps) if exists(max_norm) else out

    curv, curv_scalar = prep_scalar(curvature)
    out = _MpsLorentzLinearFn.apply(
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
        return mps_clip_space_norm(out, max_norm, eps = eps)

    return out

def mps_antipodal_linear(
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

    out_3d = _MpsAntipodalFn.apply(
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

def mps_antipodal_minkowski_sim(
    queries: Tensor,
    keys: Tensor,
    curvature: float | Tensor = 1.,
    eps: float = 1e-6
) -> Tensor:
    if keys.ndim == 2:
        return mps_antipodal_linear(queries, keys, curvature, eps = eps)

    prefix = queries.shape[:-2]
    j, dim = keys.shape[-2:]

    queries_3d, unpack = pack_with_inverse(queries, '* i d')
    keys_3d, _ = pack_with_inverse(keys.expand(*prefix, j, dim), '* j d')
    curv, curv_scalar, curv_per_batch = broadcast_pairwise_curvature(curvature, prefix)

    out_3d = _MpsAntipodalFn.apply(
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
