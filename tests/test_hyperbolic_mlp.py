import math
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import einx
from einops import einsum, rearrange, reduce

from x_mlps_pytorch import MLP, HyperbolicMLP
from x_mlps_pytorch.hyperbolic_mlp import (
    create_hyperbolic_mlp,
    HyperbolicFeatureScaling,
    LorentzLinear,
    LorentzMLR,
    GeodesicAntipodalLinear,
    expmap0,
    logmap0,
    lorentz_distance,
    lorentz_to_poincare,
    poincare_to_lorentz,
    antipodal_minkowski_sim,
    lorentz_lerp
)

param = pytest.mark.parametrize

def exists(v):
    return v is not None

def assert_finite_grads(params, *inputs):
    for tensor in inputs:
        assert exists(tensor.grad) and torch.isfinite(tensor.grad).all()

    for param in params:
        assert exists(param.grad) and torch.isfinite(param.grad).all()

# primitives

@param('curvature', (0., 0.25, 1., 2.5))
def test_hyperboloid_primitives(curvature):
    torch.manual_seed(0)
    tangent = torch.randn(16, 8, dtype = torch.float64) * 0.8

    point = expmap0(tangent, curvature = curvature)
    assert torch.allclose(logmap0(point, curvature = curvature), tangent, atol = 1e-6)

    if curvature == 0.:
        assert torch.allclose(point, tangent, atol = 1e-6)

    poincare = lorentz_to_poincare(point, curvature = curvature)
    assert torch.allclose(poincare_to_lorentz(poincare, curvature = curvature), point, atol = 1e-6)

    other = expmap0(torch.randn(16, 8, dtype = torch.float64) * 0.8, curvature = curvature)
    dist = lorentz_distance(point, other, curvature = curvature, eps = 1e-12)

    if curvature == 0.:
        assert torch.allclose(dist, (point - other).norm(dim = -1), atol = 1e-5)
        return

    point_time = (1. / curvature + reduce(point.square(), '... dim -> ...', 'sum')).sqrt()
    other_time = (1. / curvature + reduce(other.square(), '... dim -> ...', 'sum')).sqrt()
    minkowski = -point_time * other_time + einsum(point, other, '... dim, ... dim -> ...')
    expected = torch.acosh((-curvature * minkowski).clamp(min = 1. + 1e-12)) / math.sqrt(curvature)
    assert torch.allclose(dist, expected, atol = 1e-5)

@param('curvature', (0.25, 1., 2.5))
def test_lorentz_mlr_matches_klein_eq26(curvature):
    torch.manual_seed(1)
    mlr = LorentzMLR(8, 5).double()
    with torch.no_grad():
        mlr.bias.uniform_(-1., 1.)

    points = torch.randn(10, 8, dtype = torch.float64)
    logits = mlr(points, curvature = curvature)

    # ambient hyperboloid mlr reference
    sqrt_curv = math.sqrt(curvature)
    shift = -mlr.bias
    weight = mlr.weight
    weight_norm = weight.norm(dim = -1)

    point_time = (1. / curvature + reduce(points.square(), 'batch dim -> batch', 'sum')).sqrt()
    spatial_inner = einsum(points, weight, 'batch dim, out dim -> batch out')

    time_term = einx.multiply('batch, out -> batch out', point_time, torch.sinh(sqrt_curv * shift) * weight_norm)
    space_term = einx.multiply('batch out, out -> batch out', spatial_inner, torch.cosh(sqrt_curv * shift))

    inner = space_term - time_term
    expected = (weight_norm / sqrt_curv) * torch.asinh((sqrt_curv / weight_norm) * inner)
    assert torch.allclose(logits, expected, atol = 1e-6)

@param('curvature', (0., 0.5, 1., 2.5))
def test_geodesic_antipodal_and_lerp(curvature):
    torch.manual_seed(2)
    queries = torch.randn(10, 6, dtype = torch.float64) * 0.5
    keys = torch.randn(8, 6, dtype = torch.float64) * 0.5

    sim = antipodal_minkowski_sim(queries, keys, curvature = curvature)
    assert torch.allclose(antipodal_minkowski_sim(-queries, keys, curvature = curvature), -sim, atol = 1e-6)

    queries_grid = rearrange(queries, 'query dim -> query 1 dim')
    keys_grid = rearrange(keys, 'key dim -> 1 key dim')
    dist_antipodal = lorentz_distance(queries_grid, -keys_grid, curvature = curvature)
    dist_direct = lorentz_distance(queries_grid, keys_grid, curvature = curvature)
    assert torch.allclose(sim, dist_antipodal - dist_direct, atol = 1e-5)

    start = torch.randn(6, 5, dtype = torch.float64) * 0.4
    end = torch.randn(6, 5, dtype = torch.float64) * 0.4
    assert torch.allclose(lorentz_lerp(start, end, 0., curvature = curvature), start, atol = 1e-6)
    assert torch.allclose(lorentz_lerp(start, end, 1., curvature = curvature), end, atol = 1e-6)

    if curvature == 0.:
        assert torch.allclose(lorentz_lerp(start, end, 0.3, curvature = 0.), start.lerp(end, 0.3), atol = 1e-6)

# zero curvature limit

def test_exact_zero_curvature_matches_euclidean_mlp():
    torch.manual_seed(3)
    hyp_mlp = HyperbolicMLP(
        8, 12, 12, 5,
        activation = nn.SiLU(),
        curvature = 0.,
        learnable_curvature = False,
        feature_scaling = False,
        max_norm = None
    ).double()

    euc_mlp = MLP(8, 12, 12, 5, activation = nn.SiLU()).double()
    hyp_linears = [mod for mod in hyp_mlp.modules() if isinstance(mod, (LorentzLinear, LorentzMLR))]
    euc_linears = [mod for mod in euc_mlp.modules() if isinstance(mod, nn.Linear)]

    with torch.no_grad():
        for hyp_layer, euc_layer in zip(hyp_linears, euc_linears):
            euc_layer.weight.copy_(hyp_layer.weight)
            euc_layer.bias.copy_(hyp_layer.weight.norm(dim = -1) * hyp_layer.bias)

    inputs = torch.randn(7, 8, dtype = torch.float64)
    assert torch.allclose(hyp_mlp(inputs), euc_mlp(inputs), atol = 1e-6)

@param('mode', ('hyperplane', 'antipodal'))
def test_zero_curvature_gradients_finite(mode):
    torch.manual_seed(4)
    curvature = torch.tensor(0., dtype = torch.float64, requires_grad = True)
    inputs = torch.randn(6, 8, dtype = torch.float64, requires_grad = True)

    if mode == 'hyperplane':
        linear = LorentzLinear(8, 10).double()
        mlr = LorentzMLR(10, 4).double()
        with torch.no_grad():
            linear.bias.uniform_(-0.5, 0.5)
            mlr.bias.uniform_(-0.5, 0.5)

        out = mlr(F.silu(linear(inputs, curvature = curvature)), curvature = curvature)
        params = list(linear.parameters()) + list(mlr.parameters())
    else:
        layer = GeodesicAntipodalLinear(8, 4).double()
        out = layer(inputs, curvature = curvature)
        params = list(layer.parameters())

    out.square().mean().backward()
    assert_finite_grads(params, inputs, curvature)

# hyper++ feature scaling

@param('curvature', (0.25, 1., 2.5))
@param('alpha', (0.85, 0.95))
def test_klein_feature_scaling_bound(curvature, alpha):
    torch.manual_seed(5)
    scaling = HyperbolicFeatureScaling(32, alpha = alpha)
    with torch.no_grad():
        scaling.scale_logit.fill_(10.)

    features = torch.randn(32, 32) * 1e3
    point = expmap0(scaling(features, curvature = curvature), curvature = curvature)
    poincare = lorentz_to_poincare(point, curvature = curvature)
    assert (poincare.norm(dim = -1) <= alpha / math.sqrt(curvature) + 1e-4).all()

    mlp = HyperbolicMLP(
        16, 256, 256, 14,
        hybrid = True,
        curvature = curvature,
        min_curvature = 1e-5,
        scaling_alpha = alpha,
        output_init_scale = 0.01
    )
    assert mlp.feature_scaling.min_curvature == 1e-5
    with torch.no_grad():
        out_std = mlp(torch.randn(128, 16)).std().item()
    assert 2e-3 < out_std < 2e-2

    clamped = HyperbolicFeatureScaling(32, alpha = alpha, min_curvature = 0.5)
    assert torch.allclose(clamped(features, curvature = 0.1), clamped(features, curvature = 0.5))

# mlp variants

@param('mode', ('hyperplane', 'antipodal'))
@param('residual', (False, True))
@param('use_rmsnorm', (False, True))
@param('per_layer_curvature', (False, True))
def test_hyperbolic_mlp_variants(mode, residual, use_rmsnorm, per_layer_curvature):
    torch.manual_seed(6)
    mlp = HyperbolicMLP(
        10, 16, 16, 5,
        mode = mode,
        residual = residual,
        use_rmsnorm = use_rmsnorm,
        per_layer_curvature = per_layer_curvature
    )

    inputs = torch.randn(4, 3, 10, requires_grad = True)
    out = mlp(inputs)

    assert out.shape == (4, 3, 5)
    assert mlp.curvature.shape == ((3,) if per_layer_curvature else ())
    assert sum(param.numel() for param in mlp.curvature_parameters()) == (3 if per_layer_curvature else 1)

    out.square().mean().backward()
    assert_finite_grads(mlp.parameters(), inputs)

@param('residual', (False, True))
@param('use_rmsnorm', (False, True))
@param('feature_scaling', (False, True))
def test_klein_hybrid_hyperbolic_mlp(residual, use_rmsnorm, feature_scaling):
    torch.manual_seed(7)
    mlp = HyperbolicMLP(
        10, 16, 16, 5,
        hybrid = True,
        residual = residual,
        use_rmsnorm = use_rmsnorm,
        feature_scaling = feature_scaling
    )

    inputs = torch.randn(4, 3, 10, requires_grad = True)
    out = mlp(inputs)
    assert out.shape == (4, 3, 5)

    out.square().mean().backward()
    assert_finite_grads(mlp.parameters(), inputs)

def test_factory_list_inputs_and_single_sample():
    mlp = create_hyperbolic_mlp(dim = 32, depth = 3, dim_in = 16, dim_out = 1, squeeze_out = True)
    assert mlp(torch.randn(5, 7, 16)).shape == (5, 7)

    assert isinstance(create_hyperbolic_mlp(dim = 16, depth = 0), nn.Identity)

    proj = create_hyperbolic_mlp(dim = 16, depth = 0, dim_in = 12, dim_out = 5)
    assert proj(torch.randn(3, 12)).shape == (3, 5)

    mlp_list = HyperbolicMLP(16, 12, 4, use_rmsnorm = True, residual = True)
    assert mlp_list([torch.randn(5, 10), torch.randn(5, 6)]).shape == (5, 4)

    out_1d = HyperbolicMLP(10, 16, 5)(torch.randn(10))
    assert out_1d.shape == (5,) and torch.isfinite(out_1d).all()
