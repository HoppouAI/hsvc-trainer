"""Reads the packed features and builds training batches that only depend on the seed and the step."""

from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

from hsvc_trainer.prepare import CONTENT_DIM, FIELDS, HOP, SR

# in frames of 10 ms
HOLDOUT_FRAMES = 300
HOLDOUT_GAP = 20


class Pack:
    def __init__(self, folder: str):
        rows = []
        with open(os.path.join(folder, "clips.jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if "at" in row:
                    rows.append(row)
        self.clips = rows
        # mapped from disk, so hours of audio cost no memory of our own
        self.data = {
            name: np.memmap(os.path.join(folder, name + ".bin"), dtype=dtype, mode="r")
            for name, (dtype, _, _) in FIELDS.items()
        }
        self.data["content"] = self.data["content"].reshape(-1, CONTENT_DIM)

    def frames(self, i: int) -> int:
        return self.clips[i]["frames"]

    def seconds(self, i: int) -> float:
        return self.frames(i) * HOP / SR

    def crop(self, i: int, start: int, count: int):
        """Content (upsampled to 100 Hz), f0, voicing, energy, high band energy and audio of one stretch."""
        row, at = self.clips[i], self.clips[i]["at"]
        n, c_len, c_at = row["frames"], row["content"], at["content"]
        pos = np.clip((np.arange(start, start + count, dtype=np.float32) + 0.5) * (c_len / n) - 0.5, 0.0, c_len - 1.0)
        lo = pos.astype(np.int64)
        hi = np.minimum(lo + 1, c_len - 1)
        first, last = int(lo[0]), int(hi[-1]) + 1
        rows = self.data["content"][c_at + first : c_at + last].astype(np.float32)
        rows *= self.data["scale"][c_at + first : c_at + last].astype(np.float32)[:, None]
        w = (pos - lo)[:, None]
        content = rows[lo - first] * (1.0 - w) + rows[hi - first] * w
        a = at["frames"] + start
        out = [content.astype(np.float32)]
        out += [np.array(self.data[k][a : a + count], dtype=np.float32) for k in ("f0", "vuv", "energy", "hf_energy")]
        s = at["samples"] + start * HOP
        out.append(np.array(self.data["audio"][s : s + count * HOP], dtype=np.float32))
        return out

    def f0_range(self) -> Tuple[float, float]:
        f0 = np.asarray(self.data["f0"])
        voiced = f0[f0 > 1.0]
        return (float(voiced.min()), float(voiced.max())) if len(voiced) else (100.0, 400.0)

    def index_features(self, limit: int = 250_000, quiet_db: float = -52.0) -> np.ndarray:
        """Content frames of every clip that is not silent there, thinned out to ``limit``."""
        keep = np.zeros(len(self.data["scale"]), dtype=bool)
        for row in self.clips:
            at, n, c = row["at"], row["frames"], row["content"]
            energy = np.asarray(self.data["energy"][at["frames"] : at["frames"] + n], dtype=np.float32)
            e50 = np.interp(np.linspace(0.0, n - 1.0, c), np.arange(n), energy)
            loud = e50 > quiet_db
            keep[at["content"] : at["content"] + c] = loud if loud.any() else True
        rows = np.flatnonzero(keep)
        if len(rows) > limit:
            rows = rows[np.floor(np.arange(limit) * (len(rows) / limit)).astype(np.int64)]
        return self.data["content"][rows].astype(np.float32) * self.data["scale"][rows].astype(np.float32)[:, None]


def split_holdout(pack: Pack, percent: float) -> Tuple[List[int], List[Tuple[int, int, int]]]:
    """Keeps the endings of clean clips all over the recording to judge the voice on, they are never trained on."""
    usable = [pack.frames(i) for i in range(len(pack.clips))]
    total = sum(usable)
    if percent <= 0.0:
        return usable, []
    target = min(9000.0, max(total * percent / 100.0, min(1500.0, 0.12 * total)))
    size = int(np.clip(target / 3.0, 120, HOLDOUT_FRAMES))
    ok = [i for i, n in enumerate(usable) if n >= size + HOLDOUT_GAP + 120 and pack.clips[i]["quality"] >= 0.6]
    count = min(len(ok), max(3, round(target / size)))
    if count < 3:
        return usable, []
    held = []
    for i in sorted({ok[int((k + 0.5) * len(ok) / count)] for k in range(count)}):
        held.append((i, usable[i] - size, size))
        usable[i] -= size + HOLDOUT_GAP
    return usable, held


class Batches:
    """``usable`` says how many frames of each clip training may touch."""

    def __init__(self, pack: Pack, usable: List[int], batch_size: int, crop_frames: int, seed: int,
                 silence_prob: float, gain_db: float):
        self.pack, self.usable = pack, usable
        self.batch_size, self.crop = batch_size, crop_frames
        self.seed, self.silence_prob, self.gain_db = seed, silence_prob, gain_db
        clips = pack.clips
        quality = np.maximum(0.35, [c["quality"] for c in clips])
        self.weights = quality / quality.sum() if quality.min() < 0.85 else None
        self.steps_per_epoch = max(1, -(-len(clips) // batch_size))
        self._order: Tuple[int, Optional[np.ndarray]] = (-1, None)

    def _epoch_order(self, epoch: int) -> np.ndarray:
        if self._order[0] != epoch:
            rng = np.random.default_rng([self.seed, 1, epoch])
            size, n = self.steps_per_epoch * self.batch_size, len(self.usable)
            if self.weights is not None:
                order = rng.choice(n, size=size, p=self.weights)
            else:
                # every batch stays full, so the recorded step never has to be recorded again
                order = np.concatenate([rng.permutation(n) for _ in range(-(-size // n))])[:size]
            self._order = (epoch, order)
        return self._order[1]

    def __call__(self, step: int):
        epoch, k = divmod(step, self.steps_per_epoch)
        picks = self._epoch_order(epoch)[k * self.batch_size : (k + 1) * self.batch_size]
        rng = np.random.default_rng([self.seed, 2, step])
        items = [self._item(int(i), rng) for i in picks]
        batch = [torch.from_numpy(np.stack(x)) for x in zip(*items)]
        batch[5] = batch[5].unsqueeze(1)
        return [*batch, torch.zeros(len(picks), dtype=torch.long)], rng

    def _item(self, clip: int, rng: np.random.Generator):
        C, n = self.crop, self.usable[clip]
        if n >= C:
            x = self.pack.crop(clip, int(rng.integers(0, n - C + 1)), C)
        else:
            pad = C - n
            c, f0, vuv, e, hf, wav = self.pack.crop(clip, 0, n)
            quiet = {"constant_values": -100.0}
            x = [np.pad(c, ((0, pad), (0, 0))), np.pad(f0, (0, pad)), np.pad(vuv, (0, pad)),
                 np.pad(e, (0, pad), **quiet), np.pad(hf, (0, pad), **quiet), np.pad(wav, (0, pad * HOP))]
        content, f0, vuv, energy, hf, wav = x
        if self.gain_db > 0.0:
            top = min(self.gain_db, 20.0 * np.log10(0.96 / max(float(np.abs(wav).max()), 1e-4)))
            db = float(rng.uniform(-self.gain_db, max(-self.gain_db, top)))
            wav *= np.float32(10.0 ** (db / 20.0))
            energy, hf = np.clip(energy + np.float32(db), -120.0, 0.0), np.clip(hf + np.float32(db), -120.0, 0.0)
        if rng.random() < self.silence_prob and C >= 30:
            size = int(rng.integers(12, min(28, C - 4)))
            a = int(rng.integers(0, C - size))
            b = a + size
            if rng.random() < 0.5:
                content[a:b] = 0.0
            f0[a:b] = vuv[a:b] = 0.0
            energy[a:b] = hf[a:b] = float(rng.uniform(-100.0, -72.0))
            fade = min(240, size * HOP // 4)
            sa, sb = a * HOP, b * HOP
            wav[sa:sb] = 0.0
            if sa >= fade:
                wav[sa - fade : sa] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            if sb + fade <= len(wav):
                wav[sb : sb + fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        return content, f0, vuv, energy, hf, wav
