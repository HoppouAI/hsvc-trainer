"""Loads the base model and sets up everything that gets trained."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from hsvc_trainer.core.discriminators import MultiDomainSANDiscriminator
from hsvc_trainer.core.glottal_losses import HarmonicPeakValleyLoss
from hsvc_trainer.core.losses import HSVCLoss, SubbandEnvelopeLoss
from hsvc_trainer.core.model import HSVCGenerator
from hsvc_trainer.step import TrainStep

DECODER = ("dec_1d_blocks.", "latent_to_2d.", "src_to_2d.", "spec_2d_blocks.", "head_1d.", "head_2d.")
FURTHER_LR, FURTHER_WARMUP = 0.5, 100
AUGMENT = {
    "_ft_f0_jitter_prob": "finetune_prosody_f0_jitter_prob",
    "_ft_f0_jitter_semitones": "finetune_prosody_f0_jitter_semitones",
    "_ft_src_mag_drop_prob": "finetune_src_mag_drop_prob",
    "_ft_hf_drop_prob": "finetune_hf_drop_prob",
    "_ft_content_noise_std": "finetune_content_noise_std",
    "_ft_content_dropout": "finetune_content_dropout",
    "_ft_bottleneck_noise_std": "finetune_bottleneck_noise_std",
    "_ft_bottleneck_dropout": "finetune_bottleneck_dropout",
}


def recipe() -> dict:
    with open(Path(__file__).parent / "core" / "48000_v5.json", encoding="utf-8") as f:
        return json.load(f)["train"]


class Networks:
    def __init__(self, base: str, disc: str, device: str, train: dict, f0_range, lr_scale: float = 1.0, voice=None):
        self.device, self.train, self.further = device, train, voice is not None
        self.net_g, speakers = HSVCGenerator.from_package(base, device=device)
        self.net_g.train()
        bank, known = self.net_g.timbre_bank, max(1, len(speakers))
        with torch.no_grad():
            for table in (bank.global_emb, bank.proto_values):
                table.weight[0] = table.weight[:known].mean(dim=0)
        if voice is not None:
            self.net_g.load_state_dict(voice.fit(self.net_g.state_dict(), self.net_g.config))
        # the content bottleneck is what keeps words apart from the voice, it stays as it is
        self.net_g.content_norm.requires_grad_(False)
        self.net_g.content_down.requires_grad_(False)
        self.net_g.config.use_soft_limiter = True
        self.ema_g = copy.deepcopy(self.net_g).eval().requires_grad_(False)
        for attr, key in AUGMENT.items():
            setattr(self.net_g, attr, float(train[key]))
        self.config = self.net_g.config

        self.net_d = MultiDomainSANDiscriminator(sample_rate=self.config.sample_rate).to(device)
        self.net_d.load_state_dict(torch.load(disc, map_location="cpu", weights_only=True)["model"])

        named = [(n, p) for n, p in self.net_g.named_parameters() if p.requires_grad]
        groups = [
            {"params": list(bank.parameters()), "lr": train["finetune_timbre_lr"]},
            {"params": [p for n, p in named if not n.startswith(("timbre_bank.", *DECODER))], "lr": train["finetune_backbone_lr"]},
            {"params": [p for n, p in named if n.startswith(DECODER)], "lr": train["finetune_decoder_lr"]},
        ]
        # a finished voice only needs small changes, the discriminator starts over and keeps its full rate
        scale_g = lr_scale * (FURTHER_LR if self.further else 1.0)
        for g in groups:
            g["lr"] *= scale_g
        common = dict(betas=tuple(train["betas"]), weight_decay=train["weight_decay"], fused=device.startswith("cuda"))
        self.optim_g = torch.optim.AdamW(groups, **common)
        self.optim_d = torch.optim.AdamW(self.net_d.parameters(), lr=train["finetune_disc_lr"] * lr_scale, **common)
        self.lrs_g = [g["lr"] for g in groups]
        self.lr_d = train["finetune_disc_lr"] * lr_scale
        self.floor_g, self.floor_d = train["finetune_backbone_lr"] * 0.1 * scale_g, 5e-6 * lr_scale

        sr, hop = self.config.sample_rate, self.config.hop_in
        self.criterion = HSVCLoss(sr=sr, hop_in=hop).to(device)
        self.env_loss = SubbandEnvelopeLoss(sample_rate=sr).to(device)
        self.valley_loss = HarmonicPeakValleyLoss(sample_rate=sr, hop_length=hop).to(device)
        self.valley_loss.set_f0_range(*f0_range)

    def set_lr(self, step: int, total: int) -> None:
        part = 0.5 * (1.0 + math.cos(math.pi * min(step, total) / max(1, total)))
        warm = min(1.0, (step + 1) / FURTHER_WARMUP) if self.further else 1.0
        for g, lr in zip(self.optim_g.param_groups, self.lrs_g):
            g["lr"] = (self.floor_g + (lr - self.floor_g) * part) * warm
        self.optim_d.param_groups[0]["lr"] = self.floor_d + (self.lr_d - self.floor_d) * part

    def make_step(self, precision: str, use_graph: bool, note) -> TrainStep:
        t = self.train
        return TrainStep(
            self.net_g, self.ema_g, self.net_d, self.optim_g, self.optim_d, self.criterion, self.env_loss, self.valley_loss,
            weights={
                "mel": t["mel_weight"], "stft_mag": t["stft_mag_weight"], "stft_sc": t["stft_sc_weight"],
                "delta": t["delta_weight"], "env": t["subband_env_weight"], "valley": t["harmonic_peak_valley_weight"],
            },
            disc_samples=t["disc_frames"] * self.config.hop_in, content_aug=t["finetune_content_aug_prob"] > 0.0,
            precision=precision, device=self.device, use_graph=use_graph, note=note,
        )

    def step_values(self, step: int, rng: np.random.Generator) -> dict:
        t = self.train
        decay = float(t["finetune_ema_decay"])
        if not self.further:
            decay = min(decay, (1.0 + step) / (10.0 + step))
        spare = (t["crop_frames"] - t["disc_frames"]) * self.config.hop_in
        return {
            "adv_weight": float(t["finetune_adv_weight"]) * min(1.0, step / 200.0),
            "ema_weight": 1.0 - decay,
            "content_aug": bool(rng.random() < t["finetune_content_aug_prob"]),
            "d_start": int(rng.integers(0, spare + 1)),
        }
