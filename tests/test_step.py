"""Compares the training step with the plain way of computing the same thing, on a tiny model."""

import copy

import pytest
import torch

from hsvc_trainer.core.discriminators import MultiDomainSANDiscriminator
from hsvc_trainer.core.glottal_losses import HarmonicPeakValleyLoss
from hsvc_trainer.core.losses import (
    HSVCLoss,
    SubbandEnvelopeLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_sub_f0_noise_loss,
    relative_feature_loss,
)
from hsvc_trainer.core.model import HSVCConfig, HSVCGenerator
from hsvc_trainer.step import METRICS, WARMUP_STEPS, TrainStep

T, HOP, SR = 48, 480, 48000
WEIGHTS = {"mel": 25.0, "stft_mag": 6.0, "stft_sc": 3.0, "delta": 5.0, "env": 1.0, "valley": 5.0}
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def batch(size=2):
    torch.manual_seed(1)
    f0 = torch.linspace(90.0, 420.0, size * T).view(size, T).clone()
    f0[:, 10:16] = 0.0
    energy = torch.full((size, T), -20.0)
    energy[:, 40:] = -80.0
    return [torch.randn(size, T, 768), f0, (f0 > 1).float(), energy, energy - 10.0,
            0.1 * torch.randn(size, 1, T * HOP), torch.zeros(size, dtype=torch.long)]


def build(device, precision="fp32", splits=1, use_graph=False):
    torch.manual_seed(0)
    cfg = HSVCConfig(num_speakers=2, hidden_dim=64, n_enc_layers=2, n_dec_1d_layers=1, n_spec_2d_layers=1, spec_2d_channels=16)
    g = HSVCGenerator(cfg).to(device).train()
    d = MultiDomainSANDiscriminator(SR).to(device)
    ema = copy.deepcopy(g).eval().requires_grad_(False)
    fused = device == "cuda"
    og = torch.optim.AdamW(g.parameters(), lr=1e-4, fused=fused)
    od = torch.optim.AdamW(d.parameters(), lr=1e-4, fused=fused)
    valley = HarmonicPeakValleyLoss(SR, HOP).to(device)
    valley.set_f0_range(80.0, 450.0)
    return TrainStep(g, ema, d, og, od, HSVCLoss(SR, HOP).to(device), SubbandEnvelopeLoss(SR).to(device), valley,
                     WEIGHTS, 32 * HOP, True, precision, device, splits, use_graph)


def plain_step(s, data, adv):
    content, f0, vuv, energy, hf, wave, sid = data
    content = content * (1.0 + 0.05 * torch.randn(content.shape[0], 1, content.shape[-1])) + 0.025 * torch.randn_like(content)
    y = s.net_g(content, f0, vuv, energy, hf, sid, return_bottleneck=True, reduce_artifacts=False)[0]
    real, fake = wave[..., 960 : 960 + 32 * HOP], y[..., 960 : 960 + 32 * HOP]
    r, g, _, _ = s.net_d(real, fake.detach(), san_training=True)
    s.optim_d.zero_grad()
    bigvsan_discriminator_loss(r, g)[0].backward()
    torch.nn.utils.clip_grad_norm_(s.net_d.parameters(), 10.0)
    s.optim_d.step()
    s.net_d.normalize_san_weights()
    x = s.criterion(wave, y, energy_db=energy)
    loss = sum(WEIGHTS[k] * x[k] for k in ("mel", "stft_mag", "stft_sc", "delta")) + 3.0 * x["rms"] + 35.0 * x["silence"]
    loss = loss + s.env_loss(y, wave) + 5.0 * s.valley_loss(y, wave, f0) + 2.5 * compute_sub_f0_noise_loss(y, wave, f0, energy, SR, HOP)
    with torch.no_grad():
        maps = s.net_d.forward_single(real)[1]
    outs, fakes = s.net_d.forward_single(fake)
    loss = loss + adv * (4.0 * bigvsan_generator_loss(outs)[0] + 3.0 * relative_feature_loss(maps, fakes))
    s.optim_g.zero_grad()
    loss.backward()
    return loss, torch.nn.utils.clip_grad_norm_(s.net_g.parameters(), 10.0)


def test_piecewise_losses_give_the_same_gradient_as_one_big_loss():
    ours, plain = build("cpu"), build("cpu")
    torch.manual_seed(5)
    m = dict(zip(METRICS, ours(batch(), 0.5, 0.01, True, 960)))
    torch.manual_seed(5)
    loss, norm = plain_step(plain, batch(), 0.5)
    torch.testing.assert_close(m["loss_g"], loss.detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(m["grad_norm_g"], norm, rtol=1e-3, atol=1e-3)
    for a, b in zip(ours.net_d.parameters(), plain.net_d.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=2e-5)
    # ours already stepped, the clipped gradients are still there to compare
    for a, b in zip(ours.net_g.parameters(), plain.net_g.parameters()):
        if b.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-2, atol=1e-4)


def test_split_batches_run_and_train():
    s = build("cpu", splits=2)
    before = [p.detach().clone() for p in s.g_params]
    m = s(batch(), 0.5, 0.01, True, 960)
    assert torch.isfinite(m).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, s.g_params))


@needs_cuda
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_recorded_step_keeps_training(precision):
    s = build("cuda", precision, use_graph=True)
    losses = [float(s(batch(), 1.0, 0.01, True, 960)[0]) for _ in range(WARMUP_STEPS + 20)]
    assert s._recorded is not None
    assert losses[-1] < losses[0]


@needs_cuda
def test_overflow_skips_the_step_and_lowers_the_scale():
    s = build("cuda", "fp16")
    s(batch(), 1.0, 0.01, True, 960)
    before = [p.detach().clone() for p in s.g_params]
    s.scales["g"].fill_(1e38)
    m = dict(zip(METRICS, s(batch(), 1.0, 0.01, True, 960).tolist()))
    assert m["skipped"] == 1.0
    assert all(torch.equal(a, b) for a, b in zip(before, s.g_params))
    assert float(s.scales["g"]) < 1e38
