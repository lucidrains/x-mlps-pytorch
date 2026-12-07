import pytest
import torch

from x_mlps_pytorch import VisionSimba, InterpolatedSpatialPool


@pytest.mark.parametrize('coord_conv', (False, True))
@pytest.mark.parametrize('pool_weight', (None, 0., 0.3, 1.))
@pytest.mark.parametrize('dynamic_pool_gate', (True, False))
@pytest.mark.parametrize('use_rmsnorm', (False, True))
def test_vision_simba_variants(coord_conv, pool_weight, dynamic_pool_gate, use_rmsnorm):
    enc = VisionSimba(
        dim = 32,
        channels = 3,
        dim_out = 64,
        image_size = 16,
        coord_conv = coord_conv,
        pool_weight = pool_weight,
        pool_kwargs = dict(dynamic_gate = dynamic_pool_gate),
        use_rmsnorm = use_rmsnorm,
    )

    x = torch.randn(4, 3, 16, 16)
    out, gate = enc(x, return_gate = True)

    assert out.shape == (4, 64)
    assert (gate >= 0.).all() and (gate <= 1.).all()

    if pool_weight is None:
        assert torch.allclose(gate, torch.full_like(gate, 0.5), atol = 1e-5)
    else:
        assert torch.allclose(gate, torch.full_like(gate, pool_weight), atol = 1e-5)

    out.sum().backward()


def test_vision_simba_arbitrary_leading_dims_and_resolutions():
    # 64x64 video (Dreamer4 style: b t c h w with 6 channels, downsample_factor = 8 -> 8x8 grid)
    enc = VisionSimba(
        dim = 32,
        channels = 6,
        dim_out = 128,
        image_size = 64,
        downsample_factor = 8,
        dim_proj = 8,
    )

    video = torch.randn(2, 5, 6, 64, 64)
    out, gate = enc(video, return_gate = True)
    assert out.shape == (2, 5, 128)
    assert gate.shape == (2, 5, 128)

    # unbatched single frame (c h w)
    single = torch.randn(6, 64, 64)
    out_single, gate_single = enc(single, return_gate = True)
    assert out_single.shape == (128,)
    assert gate_single.shape == (128,)


def test_vision_simba_feature_map_mode():
    enc = VisionSimba(dim = 32, channels = 3, dim_proj = 16, downsample_factor = 4)

    x = torch.randn(2, 3, 3, 16, 16)
    assert enc(x).shape == (2, 3, 16, 4, 4)


def test_pure_impoola_variable_resolution():
    # pool_weight = 1. requires neither image_size nor grid_size and handles variable resolutions
    enc = VisionSimba(dim = 32, channels = 3, dim_out = 48, pool_weight = 1., coord_conv = True)
    assert enc(torch.randn(2, 3, 16, 16)).shape == (2, 48)
    assert enc(torch.randn(2, 3, 40, 28)).shape == (2, 48)

    # grid_size also allows variable input resolutions while keeping the spatial branch
    enc_grid = VisionSimba(dim = 32, channels = 3, dim_out = 48, grid_size = 4)
    assert enc_grid(torch.randn(2, 3, 16, 16)).shape == (2, 48)
    assert enc_grid(torch.randn(2, 3, 32, 24)).shape == (2, 48)


def test_interpolated_spatial_pool_extremes_and_grad():
    torch.manual_seed(0)

    # standalone channels-first usage
    pool = InterpolatedSpatialPool(dim = 16, dim_out = 32, spatial_shape = (4, 4), channels_last = False, init_pool_weight = 0.25)
    feat = torch.randn(3, 16, 4, 4, requires_grad = True)
    out, gate = pool(feat, return_gate = True)

    assert out.shape == (3, 32)
    assert torch.allclose(gate, torch.full_like(gate, 0.25), atol = 1e-5)

    out.pow(2).mean().backward()
    assert feat.grad is not None
    assert any(p.grad is not None for p in pool.to_gate.parameters())

    # pure Impoola GAP is strictly translation-invariant across rolled spatial maps
    gap = InterpolatedSpatialPool(dim = 16, dim_out = 32, pool_weight = 1., channels_last = False)
    feat2 = torch.randn(2, 16, 6, 6)
    rolled = feat2.roll(shifts = (2, -3), dims = (-2, -1))
    assert torch.allclose(gap(feat2), gap(rolled), atol = 1e-5)

    # pure unpooled distinguishes spatial position
    unpooled = InterpolatedSpatialPool(dim = 16, dim_out = 32, spatial_shape = (6, 6), pool_weight = 0., channels_last = False)
    assert not torch.allclose(unpooled(feat2), unpooled(rolled), atol = 1e-3)

    # edge cases: dim_out = 1 (scalar critic head) and 1x1 spatial collapse to pure GAP
    scalar_head = VisionSimba(dim = 16, channels = 3, dim_out = 1, image_size = 16)
    assert scalar_head(torch.randn(2, 3, 16, 16)).shape == (2, 1)

    pool_1x1 = InterpolatedSpatialPool(dim = 8, dim_out = 4, spatial_shape = 1)
    assert pool_1x1.to_spatial is None
    assert pool_1x1(torch.randn(2, 1, 1, 8)).shape == (2, 4)


def test_interpolated_spatial_pool_learns_to_specialize():
    # verify gradient descent pushes the gate -> 1 on a global-mean task, -> 0 on a spatial-position task,
    # and specializes per-dimension simultaneously on a mixed task
    torch.manual_seed(42)

    # 1. Pure global-mean task (Impoola regime -> gate -> 1)
    pool_inv = InterpolatedSpatialPool(dim = 8, dim_out = 4, spatial_shape = (4, 4), dynamic_gate = False)
    opt = torch.optim.AdamW(pool_inv.parameters(), lr = 5e-2, weight_decay = 1e-3)
    w_true = torch.randn(8, 4)

    for _ in range(180):
        x = torch.randn(32, 4, 4, 8) + torch.randn(32, 1, 1, 8)
        target = x.mean(dim = (1, 2)) @ w_true
        loss = (pool_inv(x) - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert pool_inv.pool_gate.sigmoid().mean().item() > 0.85

    # 2. Pure spatial-position task (unpooled regime -> gate -> 0)
    pool_sp = InterpolatedSpatialPool(dim = 8, dim_out = 4, spatial_shape = (4, 4), dynamic_gate = False)
    opt2 = torch.optim.AdamW(pool_sp.parameters(), lr = 5e-2, weight_decay = 1e-3)
    w_lr = torch.randn(8, 4)

    for _ in range(180):
        x = torch.randn(32, 4, 4, 8) + torch.randn(32, 1, 1, 8)
        target = (x[:, :, :2].mean(dim = (1, 2)) - x[:, :, 2:].mean(dim = (1, 2))) @ w_lr
        loss = (pool_sp(x) - target).pow(2).mean()
        opt2.zero_grad()
        loss.backward()
        opt2.step()

    assert pool_sp.pool_gate.sigmoid().mean().item() < 0.15

    # 3. Mixed task: dims 0,1 = global mean, dims 2,3 = spatial contrast
    pool_mix = InterpolatedSpatialPool(dim = 8, dim_out = 4, spatial_shape = (4, 4), dynamic_gate = False)
    opt3 = torch.optim.AdamW(pool_mix.parameters(), lr = 5e-2, weight_decay = 1e-3)
    w_m1, w_m2 = torch.randn(8, 2), torch.randn(8, 2)

    for _ in range(200):
        x = torch.randn(32, 4, 4, 8) + torch.randn(32, 1, 1, 8)
        t_pool = x.mean(dim = (1, 2)) @ w_m1
        t_sp = (x[:, :, :2].mean(dim = (1, 2)) - x[:, :, 2:].mean(dim = (1, 2))) @ w_m2
        loss = (pool_mix(x) - torch.cat((t_pool, t_sp), dim = -1)).pow(2).mean()
        opt3.zero_grad()
        loss.backward()
        opt3.step()

    gates = pool_mix.pool_gate.sigmoid()
    assert gates[:2].mean().item() > 0.85
    assert gates[2:].mean().item() < 0.15
