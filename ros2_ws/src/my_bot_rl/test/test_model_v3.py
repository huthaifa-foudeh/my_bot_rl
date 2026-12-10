"""v3 stack (stereo + circular polar CNN + residual MLP): sizes from the spec, shapes, equivariance, stereo matching."""

import torch

from my_bot_rl.model_v3 import ActorV3, TwinCriticV3, StereoDepthEstimator, depth_to_z_tilde_u8
from my_bot_rl.model_v3.encoders import DynamicsEncoder, PolarEncoder, PolarInput, VisualEncoder
from my_bot_rl.model_v3.stereo import FB, correlation_volume, correlation_volume_reference, depth_to_disparity


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_parameter_counts_match_spec():
    st = StereoDepthEstimator(variant="spec")
    assert n_params(st.features) == 92_672
    assert n_params(st.refine) == 3_329
    assert n_params(st) == 96_001
    assert n_params(VisualEncoder()) == 318_976
    assert n_params(PolarEncoder()) == 136_992
    assert n_params(DynamicsEncoder()) == 5_504
    actor = ActorV3()
    assert n_params(actor.fusion) + n_params(actor.head) == 1_519_892
    assert n_params(actor.observer) == 148_224
    assert n_params(actor) + n_params(st) == 2_225_589          # total deployed system
    assert n_params(TwinCriticV3()) == 2_528_064


def _batch(b=3):
    return dict(
        depth=torch.randint(0, 256, (b, 32, 32), dtype=torch.uint8),
        lidar=torch.rand(b, 256) * 8.0,
        goal=torch.randn(b, 2) * 4.0,
        tilt=torch.randn(b, 2) * 0.1,
        proprio=torch.randn(b, 16),
    )


def test_actor_and_critic_shapes():
    x = _batch()
    actor, critic = ActorV3(), TwinCriticV3()
    mem = actor.init_memory(3)
    y, a_exec, a_pred, h = actor(x["depth"], x["lidar"], x["goal"], x["tilt"], x["proprio"], mem)
    assert y.shape == (3, 20) and a_exec.shape == (3, 6) and a_pred.shape == (3, 14) and h.shape == (3, 128)
    assert torch.all(a_exec[:, 1::2].abs() <= 0.62 + 1e-6)
    q1, q2 = critic(x["depth"], x["lidar"], x["goal"], a_exec, x["tilt"], x["proprio"], h)
    assert q1.shape == (3, 48) and q2.shape == (3, 48)
    assert critic.q1_only(x["depth"], x["lidar"], x["goal"], a_exec, x["tilt"], x["proprio"], h).shape == (3, 48)


def test_lidar_dropout_only_touches_lidar_channel():
    x = _batch(2)
    actor = ActorV3().eval()
    drop = torch.tensor([True, False])
    s = actor.perception.polar_in(x["lidar"], x["goal"], x["tilt"])
    e_drop = actor.perception(x["depth"], x["lidar"], x["goal"], x["tilt"], x["proprio"], lidar_drop=drop)
    e_zero = actor.perception(x["depth"], torch.full_like(x["lidar"], 1e6), x["goal"], x["tilt"], x["proprio"])
    assert torch.allclose(e_drop[0], e_zero[0], atol=1e-5)    # exp(-0.5 * 1e6) == 0: same as dropping LiDAR
    assert s.shape == (2, 3, 256)


def test_polar_cnn_is_circular():
    """Rotating the ring by 16 bins (the total conv stride) rotates the conv features by exactly one step: no seam."""
    enc = PolarEncoder().eval()
    s = torch.rand(2, 3, 256)
    f = enc.convs(s)
    f_rot = enc.convs(torch.roll(s, 16, dims=-1))
    assert torch.allclose(torch.roll(f, 1, dims=-1), f_rot, atol=1e-5)


def test_polar_input_channels():
    pin = PolarInput()
    s = pin(torch.full((1, 256), 2.0), torch.tensor([[3.0, 0.0]]), torch.zeros(1, 2))
    assert torch.allclose(s[0, 0], torch.full((256,), float(torch.exp(torch.tensor(-1.0)))), atol=1e-6)
    assert int(torch.argmax(s[0, 1])) == 128                   # goal straight ahead -> bin 128


def test_stereo_correlation_finds_the_shift():
    """Right image = left image shifted by 4*d px: the correlation peak is at disparity d for interior pixels."""
    torch.manual_seed(0)
    st = StereoDepthEstimator().eval()
    scene = torch.rand(1, 1, 128, 128 + 64)
    for d in (2, 5, 9):
        il = scene[..., :128]                                    # I_R(x) = I_L(x + 4d): a point at x in the left
        ir = scene[..., 4 * d: 4 * d + 128]                      # image is at x - 4d in the right one
        with torch.no_grad():
            f = torch.nn.functional.normalize(st.features(torch.cat([il, ir], 0)), dim=1)
            cost, valid = correlation_volume(f[:1], f[1:])
        interior = cost[0, :, 2:-2, 20:-2]                       # away from image borders
        hit = (interior.argmax(0) == d).float().mean().item()
        assert hit > 0.9, (d, hit)


def test_stereo_forward_is_differentiable_and_bounded():
    for variant in ("fixed", "spec"):
        st = StereoDepthEstimator(variant=variant)
        il, ir = torch.rand(2, 1, 128, 128), torch.rand(2, 1, 128, 128)
        out = st(il, ir)
        assert out["z"].shape == (2, 1, 32, 32)
        assert float(out["z"].min()) >= 0.10 - 1e-6 and float(out["z"].max()) <= 10.0 + 1e-6
        (out["d_tilde"].mean() + out["d_hat"].mean()).backward()
        assert st.features.conv1.weight.grad is not None and st.features.conv1.weight.grad.abs().sum() > 0
        assert st.z_tilde_u8(il, ir).dtype == torch.uint8


def test_fixed_stereo_variant():
    """The review's variant: 123,345 params, linear last feature layer, residual refinement that starts at D_hat."""
    st = StereoDepthEstimator()
    assert st.variant == "fixed" and n_params(st) == 123_345
    il, ir = torch.rand(2, 1, 128, 128), torch.rand(2, 1, 128, 128)
    with torch.no_grad():
        out = st(il, ir)
        f = st.features(il)
    assert torch.equal(out["d_tilde"], out["d_hat"])               # zero-initialised last refinement conv
    assert float(f.min()) < 0.0                                    # no ReLU on the features that get normalised


def test_review_weights_load():
    """The weights trained for the review (synthetic Stage 0) load into the package's module key for key."""
    import os

    import pytest
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..",
                        "docs", "specification", "review_results", "model_fixed.pt")
    if not os.path.exists(path):
        pytest.skip("review weights not in this checkout")
    st = StereoDepthEstimator()
    st.load_stage0_state_dict(torch.load(path, map_location="cpu"))
    assert float(st.tau) == 8.0
    with torch.no_grad():
        assert st(torch.rand(1, 1, 128, 128), torch.rand(1, 1, 128, 128))["z"].shape == (1, 1, 32, 32)


def test_fast_correlation_matches_definition():
    torch.manual_seed(1)
    fl = torch.nn.functional.normalize(torch.randn(2, 128, 32, 32), dim=1)
    fr = torch.nn.functional.normalize(torch.randn(2, 128, 32, 32), dim=1)
    c_ref, v_ref = correlation_volume_reference(fl, fr)
    c_new, v_new = correlation_volume(fl, fr)
    assert torch.equal(v_ref, v_new) and float((c_ref - c_new).abs().max()) < 1e-5


def test_depth_labels():
    z = torch.full((1, 128, 128), 2.0)
    z[:, :, :4] = 0.5                                            # a near wall in the first 4 columns
    zt = depth_to_z_tilde_u8(z)
    assert zt.shape == (1, 32, 32) and int(zt[0, 5, 10]) == round(255 * float(torch.exp(torch.tensor(-1.0))))
    assert int(zt[0, 5, 0]) == round(255 * float(torch.exp(torch.tensor(-0.25))))   # foreground wins the block
    assert abs(float(depth_to_disparity(torch.tensor(FB / 4.0 / 8.0))) - 8.0) < 1e-4
