"""One training step, recorded once as a CUDA graph and replayed, with the losses run one piece at a time."""

from __future__ import annotations

from typing import Callable, Dict, List

import torch

from hsvc_trainer.core.losses import (
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_sub_f0_noise_loss,
    relative_feature_loss,
)

METRICS = (
    "loss_g", "loss_d", "adv_gen", "feat_match", "grad_norm_g", "grad_norm_d",
    "mel", "stft_mag", "stft_sc", "delta", "rms", "silence", "skipped",
)
# cudnn picks its kernels on the first eager steps, recording before that fails
WARMUP_STEPS = 2
SCALE_START, SCALE_MAX, SCALE_GROW_EVERY = 2.0**14, 2.0**16, 500


class TrainStep:
    """Updates both networks and the running average, returns ``METRICS`` as one tensor still on the card."""

    def __init__(self, net_g, ema_g, net_d, optim_g, optim_d, criterion, env_loss, valley_loss,
                 weights: Dict[str, float], disc_samples: int, content_aug: bool,
                 precision: str, device: str, splits: int = 1, use_graph: bool = True,
                 note: Callable[[str], None] = print):
        self.net_g, self.ema_g, self.net_d = net_g, ema_g, net_d
        self.optim_g, self.optim_d = optim_g, optim_d
        self.criterion, self.env_loss, self.valley_loss = criterion, env_loss, valley_loss
        self.w = dict(weights)
        self.disc_samples = int(disc_samples)
        self.content_aug = content_aug
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
        self.scaled = precision == "fp16"
        self.splits = max(1, int(splits))
        self.use_graph = bool(use_graph) and self.cuda
        self.note = note
        self.g_params = [p for p in net_g.parameters() if p.requires_grad]
        self.d_params = list(net_d.parameters())
        pairs = [(e, p) for e, p in zip(ema_g.parameters(), net_g.parameters()) if p.requires_grad]
        self.ema_params, self.ema_src = [e for e, _ in pairs], [p for _, p in pairs]
        # one loss scale per network, the discriminator overflows on its own schedule
        self.scales = {k: torch.tensor(SCALE_START if self.scaled else 1.0, device=self.device) for k in "gd"}
        self.growth = {k: torch.zeros((), dtype=torch.int32, device=self.device) for k in "gd"}
        self._recorded = None
        self._seen = 0
        self._signature = None

    def state_dict(self) -> dict:
        return {"scales": {k: float(v) for k, v in self.scales.items()}, "growth": {k: int(v) for k, v in self.growth.items()}}

    def load_state_dict(self, state: dict) -> None:
        for k in "gd":
            if self.scaled:
                self.scales[k].fill_(state["scales"][k])
                self.growth[k].fill_(state["growth"][k])

    def __call__(self, batch, adv_weight: float, ema_weight: float, content_aug: bool, d_start: int):
        lrs = [float(g["lr"]) for o in (self.optim_g, self.optim_d) for g in o.param_groups]
        host = torch.tensor([adv_weight, ema_weight, float(content_aug), float(d_start), *lrs], dtype=torch.float32)
        inputs = [*batch, host]
        if self.cuda:
            inputs = [t.pin_memory() for t in inputs]
        run_adv = adv_weight > 0.0
        signature = tuple(tuple(t.shape) for t in inputs)
        if self.use_graph and run_adv:
            if self._recorded is None and self._seen >= WARMUP_STEPS:
                self._record(inputs, signature)
            if self._recorded is not None and self._signature == signature:
                graph, static, out = self._recorded
                for dst, src in zip(static, inputs):
                    dst.copy_(src, non_blocking=True)
                graph.replay()
                return out.clone()
        self._seen += run_adv
        return self._run([t.to(self.device, non_blocking=True) for t in inputs], run_adv)

    def _record(self, inputs, signature) -> None:
        static = [t.to(self.device).clone() for t in inputs]
        self._clear_grads()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                out = self._run(static, True, recording=True)
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            self.use_graph = False
            self._clear_grads()
            self.net_d.requires_grad_(True)
            self.note(f"could not record the training step ({exc}), going on without it")
            return
        self._recorded, self._signature = (graph, static, out), signature

    def _clear_grads(self) -> None:
        self.optim_g.zero_grad(set_to_none=True)
        self.optim_d.zero_grad(set_to_none=True)

    def _amp(self, recording: bool):
        return torch.amp.autocast(
            self.device.type, dtype=self.dtype or torch.float16, enabled=self.cuda and self.dtype is not None,
            cache_enabled=not recording,
        )

    def _update(self, key: str, optim, params: List[torch.Tensor], lrs: torch.Tensor):
        """Unscales, clips and steps without ever asking the card whether something overflowed."""
        grads = [p.grad for p in params if p.grad is not None]
        found = torch.zeros((), device=self.device)
        if self.scaled:
            torch._amp_foreach_non_finite_check_and_unscale_(grads, found, self.scales[key].reciprocal())
        norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
        if not self.cuda:
            optim.step()
            return norm, found
        # tensor lrs only live inside the step so the scheduler and checkpoints keep plain floats
        saved = [(g["lr"], g["capturable"]) for g in optim.param_groups]
        try:
            for i, g in enumerate(optim.param_groups):
                g["lr"], g["capturable"] = lrs[i], True
            if self.scaled:
                optim.found_inf = found
            optim.step()
        finally:
            for g, (lr, cap) in zip(optim.param_groups, saved):
                g["lr"], g["capturable"] = lr, cap
            if self.scaled:
                del optim.found_inf
        if self.scaled:
            torch._amp_update_scale_(self.scales[key], self.growth[key], found, 2.0, 0.5, SCALE_GROW_EVERY)
            self.scales[key].clamp_(1.0, SCALE_MAX)
        return norm, found

    def _run(self, inputs, run_adv: bool, recording: bool = False):
        content, f0, vuv, energy, hf_energy, wave, sid, scal = inputs
        adv_weight, ema_weight, aug_on, d_start = scal[0], scal[1], scal[2], scal[3]
        n_g = len(self.optim_g.param_groups)
        lrs_g, lrs_d = scal[4 : 4 + n_g], scal[4 + n_g :]
        w, heads = self.w, len(self.net_d.discs)
        if self.content_aug:
            scale = 1.0 + 0.05 * torch.randn(content.shape[0], 1, content.shape[-1], device=content.device)
            content = torch.where(aug_on > 0.5, content * scale + 0.025 * torch.randn_like(content), content)

        parts = range(self.splits)
        size = content.shape[0] // self.splits
        cut = lambda x, i: x[i * size : (i + 1) * size]
        self.optim_g.zero_grad(set_to_none=True)
        self.optim_d.zero_grad(set_to_none=True)
        idx = d_start.long() + torch.arange(self.disc_samples, device=wave.device)
        fakes, leaves = [], []
        for i in parts:
            with self._amp(recording):
                y = self.net_g(cut(content, i), cut(f0, i), cut(vuv, i), cut(energy, i), cut(hf_energy, i), cut(sid, i),
                               return_bottleneck=True, reduce_artifacts=False)[0]
            fakes.append(y)
            # losses run against a detached copy, each piece frees its memory before the next one starts
            leaves.append(y.detach().float().requires_grad_(True))
        reals_d = [cut(wave, i).index_select(-1, idx) for i in parts]

        loss_d = scal.new_zeros(())
        for i in parts:
            fake_d = leaves[i].detach().index_select(-1, idx)
            for disc in self.net_d.discs:
                with self._amp(recording):
                    out = disc(torch.cat((reals_d[i], fake_d)), san_training=True)[0]
                    real, fake = tuple(o[:size] for o in out), tuple(o[size:] for o in out)
                    part = bigvsan_discriminator_loss([real], [fake])[0] / (heads * self.splits)
                (part * self.scales["d"]).backward()
                loss_d = loss_d + part.detach()
        norm_d, bad_d = self._update("d", self.optim_d, self.d_params, lrs_d)
        self.net_d.normalize_san_weights()

        total = scal.new_zeros(())
        kept = {k: scal.new_zeros(()) for k in ("mel", "stft_mag", "stft_sc", "delta", "rms", "silence", "gen", "fm")}
        self.net_d.requires_grad_(False)
        for i in parts:
            y, ref = leaves[i], cut(wave, i)
            losses = self.criterion(ref, y, energy_db=cut(energy, i))
            pieces = [
                lambda: w["mel"] * losses["mel"] + w["stft_mag"] * losses["stft_mag"] + w["stft_sc"] * losses["stft_sc"]
                + w["delta"] * losses["delta"] + 3.0 * losses["rms"] + 35.0 * losses["silence"],
                lambda: w["env"] * self.env_loss(y, ref),
                lambda: w["valley"] * self.valley_loss(y, ref, cut(f0, i)),
                lambda: 2.5 * compute_sub_f0_noise_loss(y, ref, cut(f0, i), cut(energy, i), self.criterion.sr, self.criterion.hop_in),
            ]
            for piece in pieces:
                part = piece() / self.splits
                (part * self.scales["g"]).backward()
                total = total + part.detach()
            for k in losses:
                kept[k] = kept[k] + losses[k].detach() / self.splits
            losses.clear()
            if run_adv:
                for disc in self.net_d.discs:
                    with self._amp(recording):
                        with torch.no_grad():
                            real_maps = disc(reals_d[i], san_training=False)[1]
                        out, fake_maps = disc(y.index_select(-1, idx), san_training=False)
                    gen = bigvsan_generator_loss([out])[0] / (heads * self.splits)
                    fm = relative_feature_loss([real_maps], [fake_maps]) / (heads * self.splits)
                    part = adv_weight * (4.0 * gen + 3.0 * fm)
                    (part * self.scales["g"]).backward()
                    total = total + part.detach()
                    kept["gen"] = kept["gen"] + gen.detach()
                    kept["fm"] = kept["fm"] + fm.detach()
                    del real_maps, fake_maps, out, gen, fm, part
        self.net_d.requires_grad_(True)
        for y, leaf in zip(fakes, leaves):
            y.backward(leaf.grad.to(y.dtype))
        norm_g, bad_g = self._update("g", self.optim_g, self.g_params, lrs_g)
        with torch.no_grad():
            diff = torch._foreach_sub(self.ema_src, self.ema_params)
            torch._foreach_mul_(diff, ema_weight)
            torch._foreach_add_(self.ema_params, diff)
        values = (total, loss_d, kept["gen"], kept["fm"], norm_g, norm_d, kept["mel"], kept["stft_mag"],
                  kept["stft_sc"], kept["delta"], kept["rms"], kept["silence"], torch.maximum(bad_g, bad_d))
        return torch.stack([v.detach().float() for v in values])
