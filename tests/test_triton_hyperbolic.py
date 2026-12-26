import math
from copy import deepcopy

import pytest
import torch

from x_mlps_pytorch import (
    HyperbolicMLP,
    is_triton_hyperbolic_available
)
from x_mlps_pytorch.hyperbolic_mlp import (
    HyperbolicFeatureScaling,
    LorentzLinear,
    LorentzMLR,
    GeodesicAntipodalLinear,
    clip_space_norm,
    expmap0,
    logmap0,
    lorentz_to_poincare,
    poincare_to_lorentz,
    lorentz_distance,
    lorentz_lerp,
    antipodal_minkowski_sim,
    hyperbolic_feature_scaling
)

pytestmark = pytest.mark.skipif(
    not is_triton_hyperbolic_available(),
    reason = 'CUDA + Triton not available'
)

param = pytest.mark.parametrize

def exists(v):
    return v is not None

def assert_fwd_bwd_close(fn_fused, fn_ref, tensors, atol = 3e-4, rtol = 3e-4):
    t_fused = [t.detach().clone().requires_grad_(True) for t in tensors]
    t_ref = [t.detach().clone().requires_grad_(True) for t in tensors]

    y_fused = fn_fused(*t_fused)
    y_ref = fn_ref(*t_ref)
    assert y_fused.shape == y_ref.shape and y_fused.dtype == y_ref.dtype
    assert torch.allclose(y_fused, y_ref, atol = atol, rtol = rtol)

    grad_out = torch.randn_like(y_fused)
    y_fused.backward(grad_out)
    y_ref.backward(grad_out)

    for a, b in zip(t_fused, t_ref):
        assert exists(a.grad) and torch.isfinite(a.grad).all()
        assert torch.allclose(a.grad, b.grad, atol = atol, rtol = rtol)

# radial primitives (single-pass & multi-pass > 4096)

@param('dim', (65, 5120))
@param('c_val', (0., 0.25, 2.5))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_radial_primitives_fwd_bwd(dim, c_val, dtype):
    torch.manual_seed(0)
    dev = 'cuda'
    n = 37 if dim == 65 else 15
    scale = 0.5 if dim == 65 else 0.05
    x = torch.randn(n, dim, device = dev, dtype = dtype) * scale
    c = torch.tensor(c_val, device = dev, dtype = torch.float32)

    tol = 3e-4 if dtype == torch.float32 else 4e-2

    assert_fwd_bwd_close(
        lambda a: clip_space_norm(a, 1.2, use_fused_kernel = True),
        lambda a: clip_space_norm(a.float(), 1.2, use_fused_kernel = False).to(dtype),
        [x], atol = tol, rtol = tol
    )
    assert_fwd_bwd_close(
        lambda a, cc: expmap0(a, cc, max_norm = 1.5, use_fused_kernel = True),
        lambda a, cc: expmap0(a.float(), cc, max_norm = 1.5, use_fused_kernel = False).to(dtype),
        [x, c], atol = tol, rtol = tol
    )
    assert_fwd_bwd_close(
        lambda a, cc: expmap0(a, cc, max_norm = None, use_fused_kernel = True),
        lambda a, cc: expmap0(a.float(), cc, max_norm = None, use_fused_kernel = False).to(dtype),
        [x, c], atol = tol, rtol = tol
    )
    assert_fwd_bwd_close(
        lambda a, cc: logmap0(a, cc, use_fused_kernel = True),
        lambda a, cc: logmap0(a.float(), cc, use_fused_kernel = False).to(dtype),
        [x, c], atol = tol, rtol = tol
    )
    assert_fwd_bwd_close(
        lambda a, cc: lorentz_to_poincare(a, cc, use_fused_kernel = True),
        lambda a, cc: lorentz_to_poincare(a.float(), cc, use_fused_kernel = False).to(dtype),
        [x, c], atol = tol, rtol = tol
    )
    assert_fwd_bwd_close(
        lambda a, cc: poincare_to_lorentz(a, cc, use_fused_kernel = True),
        lambda a, cc: poincare_to_lorentz(a.float(), cc, use_fused_kernel = False).to(dtype),
        [x * 0.05, c], atol = tol, rtol = tol
    )

# feature scaling (+ fused expmap0)

@param('dim', (65, 5120))
@param('apply_expmap', (False, True))
@param('c_val', (0.25, 2.5))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_feature_scaling_fwd_bwd(dim, apply_expmap, c_val, dtype):
    torch.manual_seed(1)
    dev = 'cuda'
    n = 37 if dim == 65 else 15
    x = torch.randn(n, dim, device = dev, dtype = dtype)
    c = torch.tensor(c_val, device = dev, dtype = torch.float32)

    min_c = 0.5 if c_val == 0.25 else 1e-4
    fs_fused = HyperbolicFeatureScaling(dim, min_curvature = min_c, use_fused_kernel = True).to(dev, dtype = dtype)
    fs_ref = HyperbolicFeatureScaling(dim, min_curvature = min_c, use_fused_kernel = False).to(dev, dtype = torch.float32)
    with torch.no_grad():
        fs_fused.scale_logit.fill_(0.35)
        fs_ref.scale_logit.fill_(0.35)

    x_f = x.detach().clone().requires_grad_(True)
    c_f = c.detach().clone().requires_grad_(True)
    y_f = fs_fused(x_f, c_f, apply_expmap = apply_expmap)

    x_r = x.detach().clone().requires_grad_(True)
    c_r = c.detach().clone().requires_grad_(True)
    y_r = fs_ref(x_r.float(), c_r, apply_expmap = apply_expmap).to(dtype)

    grad_out = torch.randn_like(y_f)
    y_f.backward(grad_out)
    y_r.backward(grad_out)

    tol = 5e-4 if dtype == torch.float32 else 5e-2
    assert torch.allclose(y_f, y_r, atol = tol, rtol = tol)
    assert torch.allclose(x_f.grad, x_r.grad, atol = tol, rtol = tol)
    assert torch.allclose(fs_fused.scale_logit.grad.float(), fs_ref.scale_logit.grad, atol = tol * 2, rtol = tol * 2)
    assert torch.allclose(c_f.grad, c_r.grad, atol = tol * 2, rtol = tol * 2)

# lorentz_lerp & lorentz_distance

@param('dim', (65, 5120))
@param('c_val', (0., 0.25, 2.5))
@param('w_val', (0., 0.3, 1., 1.2))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_lorentz_lerp_and_distance_fwd_bwd(dim, c_val, w_val, dtype):
    torch.manual_seed(2)
    dev = 'cuda'
    n = 33 if dim == 65 else 13
    scale = 0.4 if dim == 65 else 0.05
    a = torch.randn(n, dim, device = dev, dtype = dtype) * scale
    b = torch.randn(n, dim, device = dev, dtype = dtype) * scale
    w = torch.tensor(w_val, device = dev, dtype = torch.float32)
    c = torch.tensor(c_val, device = dev, dtype = torch.float32)

    tol = 4e-4 if dtype == torch.float32 else 4e-2

    assert_fwd_bwd_close(
        lambda x, y, ww, cc: lorentz_lerp(x, y, ww, cc, use_fused_kernel = True),
        lambda x, y, ww, cc: lorentz_lerp(x, y, ww, cc, use_fused_kernel = False),
        [a, b, w, c], atol = tol, rtol = tol
    )
    if w_val == 0.3:
        assert_fwd_bwd_close(
            lambda x, y, cc: lorentz_distance(x, y, cc, keepdim = True, use_fused_kernel = True),
            lambda x, y, cc: lorentz_distance(x, y, cc, keepdim = True, use_fused_kernel = False),
            [a, b, c], atol = tol, rtol = tol
        )

# lorentz linear & lorentz mlr

@param('is_mlr', (False, True))
@param('bias', (False, True))
@param('c_val', (0., 0.25, 2.5))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_lorentz_linear_and_mlr_fwd_bwd(is_mlr, bias, c_val, dtype):
    torch.manual_seed(3)
    dev = 'cuda'
    x = torch.randn(75, 65, device = dev, dtype = dtype) * 0.4
    c = torch.tensor(c_val, device = dev, dtype = torch.float32)

    cls = LorentzMLR if is_mlr else LorentzLinear
    kwargs = dict(bias = bias, rescale_output = bias, min_curvature = 0.1) if is_mlr else dict(bias = bias, max_norm = 2.5)
    mod_fused = cls(65, 81, use_fused_kernel = True, **kwargs).to(dev, dtype = dtype)
    mod_ref = deepcopy(mod_fused).float()
    mod_ref.use_fused_kernel = False

    if bias:
        with torch.no_grad():
            mod_fused.bias.uniform_(-0.8, 0.8)
            mod_ref.bias.copy_(mod_fused.bias.float())

    x_f, c_f = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)
    x_r, c_r = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)

    y_f = mod_fused(x_f, c_f)
    y_r = mod_ref(x_r.float(), c_r).to(dtype)

    grad_out = torch.randn_like(y_f)
    y_f.backward(grad_out)
    y_r.backward(grad_out)

    out_scale = math.sqrt(max(c_val, 0.1) * 65) if (is_mlr and bias) else 1.
    tol = 6e-4 if dtype == torch.float32 else 8e-2
    atol = tol * out_scale
    assert torch.allclose(y_f, y_r, atol = atol, rtol = tol)
    assert torch.allclose(x_f.grad, x_r.grad, atol = atol, rtol = tol)
    assert torch.allclose(mod_fused.weight.grad.float(), mod_ref.weight.grad, atol = atol * 2, rtol = tol * 2)
    if bias:
        assert torch.allclose(mod_fused.bias.grad.float(), mod_ref.bias.grad, atol = atol * 2, rtol = tol * 2)
    if bias or is_mlr:
        assert torch.allclose(c_f.grad, c_r.grad, atol = atol * 4, rtol = tol * 4)

def test_triton_lorentz_linear_clamped_angle_and_frozen_weight():
    torch.manual_seed(4)
    dev = 'cuda'
    x = torch.randn(32, 48, device = dev) * 0.4
    c = torch.tensor(2.0, device = dev)

    mod_fused = LorentzLinear(48, 32, max_angle = 1.5, max_norm = None, use_fused_kernel = True).to(dev)
    with torch.no_grad():
        mod_fused.bias.uniform_(-3.0, 3.0)
    mod_ref = deepcopy(mod_fused)
    mod_ref.use_fused_kernel = False

    mod_fused.weight.requires_grad_(False)
    mod_ref.weight.requires_grad_(False)

    x_f, c_f = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)
    x_r, c_r = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)

    y_f = mod_fused(x_f, c_f)
    y_r = mod_ref(x_r, c_r)
    g = torch.randn_like(y_f)
    y_f.backward(g)
    y_r.backward(g)

    assert torch.allclose(y_f, y_r, atol = 5e-4, rtol = 5e-4)
    assert torch.allclose(x_f.grad, x_r.grad, atol = 5e-4, rtol = 5e-4)
    assert torch.allclose(mod_fused.bias.grad, mod_ref.bias.grad, atol = 5e-4, rtol = 5e-4)
    assert torch.allclose(c_f.grad, c_r.grad, atol = 1e-3, rtol = 1e-3)

def test_triton_lorentz_linear_curvature_only_grad():
    torch.manual_seed(11)
    dev = 'cuda'
    x = torch.randn(32, 48, device = dev) * 0.4
    c_f = torch.tensor(0.75, device = dev, requires_grad = True)
    c_r = torch.tensor(0.75, device = dev, requires_grad = True)

    mod_fused = LorentzLinear(48, 32, max_norm = None, use_fused_kernel = True).to(dev)
    with torch.no_grad():
        mod_fused.bias.uniform_(-0.8, 0.8)
    mod_ref = deepcopy(mod_fused)
    mod_ref.use_fused_kernel = False

    for mod in (mod_fused, mod_ref):
        mod.weight.requires_grad_(False)
        mod.bias.requires_grad_(False)

    y_f = mod_fused(x, c_f)
    y_r = mod_ref(x, c_r)
    g = torch.randn_like(y_f)
    y_f.backward(g)
    y_r.backward(g)

    assert exists(c_f.grad) and torch.isfinite(c_f.grad).all()
    assert torch.allclose(c_f.grad, c_r.grad, atol = 1e-3, rtol = 1e-3)

# geodesic antipodal linear & pairwise antipodal_minkowski_sim

@param('learnable_scale', (False, True))
@param('bias', (False, True))
@param('c_val', (0., 0.25, 2.5))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_antipodal_linear_fwd_bwd(learnable_scale, bias, c_val, dtype):
    torch.manual_seed(5)
    dev = 'cuda'
    x = torch.randn(75, 65, device = dev, dtype = dtype) * 0.4
    c = torch.tensor(c_val, device = dev, dtype = torch.float32)

    mod_fused = GeodesicAntipodalLinear(
        65, 81, bias = bias, learnable_scale = learnable_scale, use_fused_kernel = True
    ).to(dev, dtype = dtype)
    mod_ref = deepcopy(mod_fused).float()
    mod_ref.use_fused_kernel = False

    x_f, c_f = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)
    x_r, c_r = x.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)

    y_f = mod_fused(x_f, c_f)
    y_r = mod_ref(x_r.float(), c_r).to(dtype)

    g = torch.randn_like(y_f)
    y_f.backward(g)
    y_r.backward(g)

    tol = 6e-4 if dtype == torch.float32 else 8e-2
    assert torch.allclose(y_f, y_r, atol = tol, rtol = tol)
    assert torch.allclose(x_f.grad, x_r.grad, atol = tol, rtol = tol)
    assert torch.allclose(mod_fused.weight.grad.float(), mod_ref.weight.grad, atol = tol * 2, rtol = tol * 2)
    if learnable_scale:
        assert torch.allclose(mod_fused.scale.grad.float(), mod_ref.scale.grad, atol = tol * 2, rtol = tol * 2)
    if bias:
        assert torch.allclose(mod_fused.bias.grad.float(), mod_ref.bias.grad, atol = tol * 2, rtol = tol * 2)
    assert torch.allclose(c_f.grad, c_r.grad, atol = tol * 4, rtol = tol * 4)

@param('c_mode', ('scalar', 'per_head'))
def test_triton_antipodal_pairwise_fwd_bwd(c_mode):
    torch.manual_seed(6)
    dev = 'cuda'
    q = torch.randn(2, 4, 24, 32, device = dev) * 0.4
    k = torch.randn(2, 4, 20, 32, device = dev) * 0.4
    c = torch.tensor(0.75, device = dev) if c_mode == 'scalar' else torch.tensor([0.2, 0.8, 1.5, 3.0], device = dev).view(1, 4, 1, 1)

    assert_fwd_bwd_close(
        lambda a, b, cc: antipodal_minkowski_sim(a, b, cc, use_fused_kernel = True),
        lambda a, b, cc: antipodal_minkowski_sim(a, b, cc, use_fused_kernel = False),
        [q, k, c], atol = 5e-4, rtol = 5e-4
    )

# full HyperbolicMLP end-to-end equivalence

@param('mode', ('hyperplane', 'antipodal'))
@param('residual', (False, True))
@param('use_rmsnorm', (False, True))
@param('per_layer_curvature', (False, True))
def test_triton_hyperbolic_mlp_matches_reference(mode, residual, use_rmsnorm, per_layer_curvature):
    torch.manual_seed(7)
    dev = 'cuda'
    mlp_fused = HyperbolicMLP(
        18, 32, 32, 7,
        mode = mode,
        residual = residual,
        use_rmsnorm = use_rmsnorm,
        per_layer_curvature = per_layer_curvature,
        use_fused_kernel = True
    ).to(dev)
    mlp_ref = deepcopy(mlp_fused)
    for mod in mlp_ref.modules():
        if hasattr(mod, 'use_fused_kernel'):
            mod.use_fused_kernel = False

    x = torch.randn(16, 5, 18, device = dev) * 0.5
    x_f = x.detach().clone().requires_grad_(True)
    x_r = x.detach().clone().requires_grad_(True)

    y_f = mlp_fused(x_f)
    y_r = mlp_ref(x_r)
    assert torch.allclose(y_f, y_r, atol = 1e-3, rtol = 1e-3)

    g = torch.randn_like(y_f)
    y_f.backward(g)
    y_r.backward(g)

    assert torch.allclose(x_f.grad, x_r.grad, atol = 2e-3, rtol = 2e-3)
    for (name, pf), (_, pr) in zip(mlp_fused.named_parameters(), mlp_ref.named_parameters()):
        assert exists(pf.grad) and torch.isfinite(pf.grad).all(), f'bad grad for {name}'
        assert torch.allclose(pf.grad, pr.grad, atol = 2e-3, rtol = 2e-3), f'grad mismatch for {name}'

def test_triton_hyperbolic_mlp_inference_and_1d():
    torch.manual_seed(8)
    dev = 'cuda'
    for mode in ('hyperplane', 'antipodal'):
        mlp = HyperbolicMLP(12, 24, 24, 1, mode = mode, residual = True, squeeze_out = True).to(dev)
        with torch.no_grad():
            out_1d = mlp(torch.randn(12, device = dev))
            out_2d = mlp(torch.randn(9, 12, device = dev))
        assert out_1d.shape == () and torch.isfinite(out_1d).all()
        assert out_2d.shape == (9,) and torch.isfinite(out_2d).all()

# double-backward (create_graph = True, e.g. R1 gradient penalty / Jacobian reg)

def assert_double_bwd_close(fn_fused, fn_ref, tensors, atol = 2e-3, rtol = 2e-3):
    t_f = [t.detach().clone().requires_grad_(True) for t in tensors]
    t_r = [t.detach().clone().requires_grad_(True) for t in tensors]

    y_f = fn_fused(*t_f)
    y_r = fn_ref(*t_r)
    v = torch.randn_like(y_f)

    g_f = torch.autograd.grad((y_f * v).sum(), t_f, create_graph = True)
    g_r = torch.autograd.grad((y_r * v).sum(), t_r, create_graph = True)

    loss_f = sum(g.square().sum() for g in g_f)
    loss_r = sum(g.square().sum() for g in g_r)
    loss_f.backward()
    loss_r.backward()

    for gf, gr in zip(g_f, g_r):
        assert torch.allclose(gf, gr, atol = atol, rtol = rtol)
    for a, b in zip(t_f, t_r):
        assert exists(a.grad) and torch.isfinite(a.grad).all()
        assert torch.allclose(a.grad, b.grad, atol = atol, rtol = rtol)

def test_triton_primitives_double_backward():
    torch.manual_seed(9)
    dev = 'cuda'
    a = torch.randn(16, 32, device = dev) * 0.4
    b = torch.randn(16, 32, device = dev) * 0.4
    w = torch.tensor(0.35, device = dev)
    c = torch.tensor(0.75, device = dev)

    assert_double_bwd_close(
        lambda x: clip_space_norm(x, 1.2, use_fused_kernel = True),
        lambda x: clip_space_norm(x, 1.2, use_fused_kernel = False),
        [a]
    )
    assert_double_bwd_close(
        lambda x, cc: expmap0(x, cc, max_norm = 1.5, use_fused_kernel = True),
        lambda x, cc: expmap0(x, cc, max_norm = 1.5, use_fused_kernel = False),
        [a, c]
    )
    assert_double_bwd_close(
        lambda x, cc: logmap0(x, cc, use_fused_kernel = True),
        lambda x, cc: logmap0(x, cc, use_fused_kernel = False),
        [a, c]
    )
    assert_double_bwd_close(
        lambda x, cc: lorentz_to_poincare(x, cc, use_fused_kernel = True),
        lambda x, cc: lorentz_to_poincare(x, cc, use_fused_kernel = False),
        [a, c]
    )
    assert_double_bwd_close(
        lambda x, cc: poincare_to_lorentz(x, cc, use_fused_kernel = True),
        lambda x, cc: poincare_to_lorentz(x, cc, use_fused_kernel = False),
        [a * 0.1, c]
    )
    assert_double_bwd_close(
        lambda x, y, ww, cc: lorentz_lerp(x, y, ww, cc, use_fused_kernel = True),
        lambda x, y, ww, cc: lorentz_lerp(x, y, ww, cc, use_fused_kernel = False),
        [a, b, w, c]
    )
    assert_double_bwd_close(
        lambda x, ww, cc: lorentz_lerp(x, x, ww, cc, use_fused_kernel = True),
        lambda x, ww, cc: lorentz_lerp(x, x, ww, cc, use_fused_kernel = False),
        [a, w, c]
    )
    assert_double_bwd_close(
        lambda x, y, cc: lorentz_distance(x, y, cc, use_fused_kernel = True),
        lambda x, y, cc: lorentz_distance(x, y, cc, use_fused_kernel = False),
        [a, b, c]
    )
    scale_logit = torch.tensor(0.35, device = dev)
    assert_double_bwd_close(
        lambda x, sl, cc: hyperbolic_feature_scaling(x, sl, cc, atanh_alpha = 1.8, min_curvature = 0.5, apply_expmap = True, use_fused_kernel = True),
        lambda x, sl, cc: hyperbolic_feature_scaling(x, sl, cc, atanh_alpha = 1.8, min_curvature = 0.5, apply_expmap = True, use_fused_kernel = False),
        [a, scale_logit, c]
    )
    q = torch.randn(2, 3, 8, 16, device = dev) * 0.4
    k = torch.randn(2, 3, 6, 16, device = dev) * 0.4
    c_h = torch.tensor([0.2, 0.8, 1.5], device = dev).view(1, 3, 1, 1)
    assert_double_bwd_close(
        lambda qq, kk, cc: antipodal_minkowski_sim(qq, kk, cc, use_fused_kernel = True),
        lambda qq, kk, cc: antipodal_minkowski_sim(qq, kk, cc, use_fused_kernel = False),
        [q, k, c_h]
    )

@param('mode', ('hyperplane', 'antipodal'))
@param('hybrid', (False, True))
@param('residual', (False, True))
@param('per_layer_curvature', (False, True))
def test_triton_hyperbolic_mlp_double_backward_r1(mode, hybrid, residual, per_layer_curvature):
    if hybrid and mode != 'hyperplane':
        return

    torch.manual_seed(10)
    dev = 'cuda'
    mlp_f = HyperbolicMLP(
        18, 32, 32, 1,
        mode = mode,
        hybrid = hybrid,
        residual = residual,
        use_rmsnorm = True,
        per_layer_curvature = per_layer_curvature,
        squeeze_out = True,
        use_fused_kernel = True
    ).to(dev)
    mlp_r = deepcopy(mlp_f)
    for mod in mlp_r.modules():
        if hasattr(mod, 'use_fused_kernel'):
            mod.use_fused_kernel = False

    x = torch.randn(16, 18, device = dev) * 0.5
    x_f = x.detach().clone().requires_grad_(True)
    x_r = x.detach().clone().requires_grad_(True)

    y_f = mlp_f(x_f)
    y_r = mlp_r(x_r)
    gx_f, = torch.autograd.grad(y_f.sum(), x_f, create_graph = True)
    gx_r, = torch.autograd.grad(y_r.sum(), x_r, create_graph = True)

    assert gx_f.requires_grad
    assert torch.allclose(gx_f, gx_r, atol = 2e-3, rtol = 2e-3)

    r1_f = gx_f.square().sum(dim = -1).mean()
    r1_r = gx_r.square().sum(dim = -1).mean()
    r1_f.backward()
    r1_r.backward()

    assert torch.allclose(x_f.grad, x_r.grad, atol = 3e-3, rtol = 3e-3)
    for (name, pf), (_, pr) in zip(mlp_f.named_parameters(), mlp_r.named_parameters()):
        if not exists(pr.grad):
            assert not exists(pf.grad), f'unexpected grad for {name}'
        else:
            assert exists(pf.grad) and torch.isfinite(pf.grad).all(), f'bad grad for {name}'
            assert torch.allclose(pf.grad, pr.grad, atol = 3e-3, rtol = 3e-3), f'r1 grad mismatch for {name}'
