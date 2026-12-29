"""Decides from held out clips when a voice stopped improving or started to overtrain."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


class OvertrainingDetector:
    """Compares the same clips with themselves over time, so one noisy check cannot end a run."""

    def __init__(self, patience_steps: int, min_steps: int, min_gain: float = 0.004, max_rise: float = 0.01,
                 smooth: int = 3, rises_to_stop: int = 4):
        self.patience_steps, self.min_steps = int(patience_steps), int(min_steps)
        self.min_gain, self.max_rise = float(min_gain), float(max_rise)
        self.smooth, self.rises_to_stop = int(smooth), int(rises_to_stop)
        self.recent: List[List[float]] = []
        self.reference: Optional[List[float]] = None
        self.gain_step = 0
        self.rises = 0
        self.best_score = float("inf")
        self.best_step = -1
        self.kept_step = -1

    def add(self, step: int, scores: Sequence[float]) -> dict:
        self.recent = [*self.recent, [float(s) for s in scores]][-self.smooth :]
        now = np.mean(self.recent, axis=0)
        score = float(now.mean())
        if score < self.best_score:
            self.best_score, self.best_step = score, int(step)
        # scores this close sound the same, and the later one had more time to learn the voice
        keep = score <= self.best_score * (1.0 + self.min_gain)
        if keep:
            self.kept_step = int(step)
        verdict, stop = "improving", ""
        if self.reference is None:
            self.reference, self.gain_step = now.tolist(), int(step)
        else:
            ref = np.asarray(self.reference)
            gain = ref - now
            level = float(ref.mean())
            # standard error of the per clip change, big when only a few clips moved
            noise = float(gain.std(ddof=1) / np.sqrt(len(gain))) if len(gain) > 1 else 0.0
            if gain.mean() > max(self.min_gain * level, noise):
                self.reference, self.gain_step, self.rises = now.tolist(), int(step), 0
            elif -gain.mean() > max(self.max_rise * level, 2.0 * noise):
                self.rises += 1
                verdict = "worse"
            else:
                self.rises = 0
                verdict = "flat"
        if step >= self.min_steps:
            if self.rises >= self.rises_to_stop:
                stop = "overtraining"
            elif step - self.gain_step >= self.patience_steps:
                stop = "no_longer_improving"
        return {
            "score": score, "raw_score": float(np.mean(scores)), "keep": keep, "kept_step": self.kept_step,
            "best_score": self.best_score, "best_step": self.best_step, "verdict": verdict, "steps_without_gain": int(step) - self.gain_step, "stop": stop,
        }

    def state_dict(self) -> dict:
        return dict(self.__dict__)

    def load_state_dict(self, state: dict) -> None:
        for k in ("recent", "reference", "gain_step", "rises", "best_score", "best_step", "kept_step"):
            setattr(self, k, state[k])
