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


@pytest.mark.parametrize('share_params,view_embed_mode', (
    (False, 'add'),
    (True, 'add'),
    (True, 'film'),
    (True, 'none'),
))
@pytest.mark.parametrize('combine_views', ('mean', 'sum', 'concat', 'attn', 'stack'))
def test_vision_simba_multiview_e2e(share_params, view_embed_mode, combine_views):
    torch.manual_seed(0)
    num_views = 2
    dim_out = 32

    enc = VisionSimba(
        dim = 16,
        channels = 3,
        dim_out = dim_out,
        image_size = 16,
        num_views = num_views,
        share_params = share_params,
        view_embed_mode = view_embed_mode,
        combine_views = combine_views,
        coord_conv = True,
    )

    imgs = torch.randn(4, num_views, 3, 16, 16)
    out, gate = enc(imgs, return_gate = True)

    expected_shape = {
        'mean': (4, dim_out),
        'sum': (4, dim_out),
        'attn': (4, dim_out),
        'concat': (4, num_views * dim_out),
        'stack': (4, num_views, dim_out),
    }[combine_views]

    assert out.shape == expected_shape
    assert gate.shape == (4, num_views, dim_out)
    assert torch.allclose(gate, torch.zeros_like(gate))

    # list/tuple input matches stacked tensor
    assert torch.allclose(out, enc(list(imgs.unbind(dim = 1))), atol = 1e-5)

    # unbatched (v c h w) and video (b t v c h w)
    assert enc(torch.randn(num_views, 3, 16, 16)).shape == expected_shape[1:]
    assert enc(torch.randn(2, 3, num_views, 3, 16, 16)).shape == (2, 3, *expected_shape[1:])

    # backward reaches every parameter
    out.pow(2).sum().backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0., f'missing/zero grad for {name}'


def test_vision_simba_multiview_param_sharing_and_heterogeneous_e2e():
    torch.manual_seed(0)
    kw = dict(dim = 32, channels = 3, dim_out = 64, image_size = 16)

    single = VisionSimba(**kw, pool_weight = 0.)
    separate = VisionSimba(**kw, num_views = 3, share_params = False, combine_views = 'stack')
    shared_add = VisionSimba(**kw, num_views = 3, share_params = True, view_embed_mode = 'add', combine_views = 'stack')
    shared_film = VisionSimba(**kw, num_views = 3, share_params = True, view_embed_mode = 'film', combine_views = 'stack')
    shared_none = VisionSimba(**kw, num_views = 3, share_params = True, view_embed_mode = 'none', combine_views = 'stack')

    n_single = sum(p.numel() for p in single.parameters())
    assert separate.pool_weight == 0. and shared_add.pool_weight == 0.
    assert VisionSimba(**kw, num_views = 2, pool_weight = 'learned').pool_weight is None
    assert sum(p.numel() for p in separate.parameters()) == 3 * n_single
    assert sum(p.numel() for p in shared_none.parameters()) == n_single
    assert sum(p.numel() for p in shared_add.parameters()) == n_single + 3 * 32
    assert sum(p.numel() for p in shared_film.parameters()) == n_single + 2 * (2 + 2) * 3 * 32

    # identical image across views: view embeddings break symmetry, pure sharing preserves it
    img = torch.randn(2, 3, 16, 16)
    same_views = torch.stack((img, img, img), dim = 1)

    assert not torch.allclose(separate(same_views)[:, 0], separate(same_views)[:, 1], atol = 1e-4)
    assert not torch.allclose(shared_add(same_views)[:, 0], shared_add(same_views)[:, 1], atol = 1e-5)
    assert not torch.allclose(shared_film(same_views)[:, 0], shared_film(same_views)[:, 1], atol = 1e-5)
    assert torch.allclose(shared_none(same_views)[:, 0], shared_none(same_views)[:, 1], atol = 1e-6)

    # heterogeneous RGB (3ch, 64x64) + depth (1ch, 32x32)
    enc_rgbd = VisionSimba(
        dim = 16,
        channels = (3, 1),
        dim_out = 32,
        image_size = [(64, 64), (32, 32)],
        combine_views = 'concat',
    )
    out = enc_rgbd((torch.randn(3, 3, 64, 64), torch.randn(3, 1, 32, 32)))
    assert out.shape == (3, 64)
    out.sum().backward()

    # shared encoder with different spatial resolutions via grid_size + feature map mode
    enc_grid = VisionSimba(dim = 16, channels = 3, dim_out = 32, grid_size = 4, num_views = 2, share_params = True, view_embed_mode = 'film')
    out_grid = enc_grid((torch.randn(3, 3, 32, 32), torch.randn(3, 3, 16, 24)))
    assert out_grid.shape == (3, 32)
    out_grid.sum().backward()

    enc_fmap = VisionSimba(dim = 16, channels = 3, dim_proj = 8, num_views = 2, share_params = True)
    assert enc_fmap(torch.randn(2, 2, 3, 16, 16)).shape == (2, 2, 8, 4, 4)

    feats = enc_fmap((torch.randn(2, 3, 16, 16), torch.randn(2, 3, 32, 24)))
    assert isinstance(feats, tuple) and feats[0].shape == (2, 8, 4, 4) and feats[1].shape == (2, 8, 8, 6)


@pytest.mark.parametrize('view_embed_mode', ('add', 'film'))
def test_vision_simba_shared_view_embedding_learns_asymmetric_task(view_embed_mode):
    # target = mean(view_0) - mean(view_1): anti-symmetric across views,
    # impossible under share_params=True + combine_views='mean' without injected view embeddings
    torch.manual_seed(7)

    enc = VisionSimba(
        dim = 24,
        channels = 3,
        dim_out = 3,
        depth = 2,
        image_size = 8,
        downsample_factor = 4,
        pool_weight = 1.,
        num_views = 2,
        share_params = True,
        view_embed_mode = view_embed_mode,
        combine_views = 'mean',
    )
    opt = torch.optim.AdamW(enc.parameters(), lr = 1e-2)

    for _ in range(250):
        v0 = torch.randn(32, 3, 1, 1).expand(32, 3, 8, 8)
        v1 = torch.randn(32, 3, 1, 1).expand(32, 3, 8, 8)
        target = v0[:, :, 0, 0] - v1[:, :, 0, 0]
        loss = (enc((v0, v1)) - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        v0 = torch.randn(64, 3, 1, 1).expand(64, 3, 8, 8)
        v1 = torch.randn(64, 3, 1, 1).expand(64, 3, 8, 8)
        eval_loss = (enc((v0, v1)) - (v0[:, :, 0, 0] - v1[:, :, 0, 0])).pow(2).mean().item()

    assert eval_loss < 0.08


def test_vision_simba_view_attention_learns_informative_view():
    # view 0 is pure noise, view 1 carries the signal -> view_attn focuses on view 1
    torch.manual_seed(11)

    enc = VisionSimba(
        dim = 16,
        channels = 3,
        dim_out = 3,
        depth = 1,
        image_size = 8,
        downsample_factor = 4,
        pool_weight = 1.,
        num_views = 2,
        share_params = True,
        view_embed_mode = 'none',
        combine_views = 'attn',
    )
    opt = torch.optim.AdamW(enc.parameters(), lr = 3e-2)

    for _ in range(160):
        noise = torch.randn(32, 3, 8, 8)
        signal = torch.randn(32, 3, 1, 1).expand(32, 3, 8, 8)
        loss = (enc((noise, signal)) - signal[:, :, 0, 0]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        noise = torch.randn(64, 3, 8, 8)
        signal = torch.randn(64, 3, 1, 1).expand(64, 3, 8, 8)
        per_view = enc._encode(torch.stack((noise, signal), dim = 1))
        weights = enc.view_attn.attn_weights(per_view).mean(dim = 0)

    assert weights[1].item() > 0.90
