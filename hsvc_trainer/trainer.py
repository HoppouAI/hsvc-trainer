"""The whole job: check the card, download, prepare, train, judge, and write the voice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import json
import os
import re
import time
from typing import List, Optional

import numpy as np

from hsvc_trainer.control import StopControl, StopRequested
from hsvc_trainer.events import Reporter, TrainerError
from hsvc_trainer.hardware import MB, pick_card, precisions
from hsvc_trainer.hub import ASSETS, ModelStore
from hsvc_trainer.voice_file import StartVoice

import torch  # noqa: E402

PRESETS = {
    "quick": {"steps": 1500, "patience": 600},
    "balanced": {"steps": 3000, "patience": 1200},
    "best": {"steps": 6000, "patience": 2400},
}
# what the whole process takes on the card at the default batch size, measured, plus some air
NEEDS_FREE_MB = {"bf16": 2900, "fp16": 3000, "fp32": 3500}
LOG_EVERY = 20
SAVE_EVERY_SEC = 120.0
EMBEDDER = "spin-v2"


@dataclass
class Settings:
    name: str
    inputs: List[str]
    work: str
    models: str
    preset: str = "balanced"
    steps: int = 0
    batch_size: int = 6
    lr_scale: float = 1.0
    seed: int = 42
    holdout_percent: float = 8.0
    eval_every: int = 50
    patience: int = 0
    min_steps: int = 300
    early_stop: bool = True
    precision: str = "auto"
    gpu: Optional[int] = None
    ignore_minimum: bool = False
    memory_cap_mb: int = 0
    snapshot_every: int = 0
    gguf: bool = True
    fresh: bool = False
    workers: int = 0
    use_graph: bool = True
    recipe: dict = field(default_factory=dict)
    from_voice: str = ""
    from_speaker: int = 0

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise TrainerError("bad_arguments", f"Unknown preset {self.preset}, pick one of {', '.join(PRESETS)}.")
        self.steps = self.steps or PRESETS[self.preset]["steps"]
        self.patience = self.patience or PRESETS[self.preset]["patience"]
        self.name = self.name.strip()
        if not self.name:
            raise TrainerError("bad_arguments", "The voice needs a name.")

    @property
    def file_name(self) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", self.name).strip(" .") or "voice"


# changing one of these means the old checkpoint no longer fits
RESUME_KEYS = ("name", "steps", "batch_size", "lr_scale", "seed", "holdout_percent", "eval_every", "recipe")


class WorkLock:
    """Keeps two runs out of one work folder, the system drops the lock when the process dies."""

    def __init__(self, path: str):
        self.file = open(path, "a+")
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise TrainerError("work_folder_busy", "Another training run is already using this work folder.") from None

    def close(self) -> None:
        self.file.close()


class Trainer:
    def __init__(self, settings: Settings, report: Reporter, control: StopControl):
        self.s, self.report, self.control = settings, report, control
        self.work = os.path.abspath(settings.work)
        self.store = ModelStore(settings.models)
        self.checkpoint = os.path.join(self.work, "checkpoint.pt")
        self.started = time.perf_counter()
        self.times = {}
        self.step = 0
        self.best = None
        self.last_eval: dict = {}
        self.voice = None
        self.start_score = None

    def run(self) -> dict:
        s, report = self.s, self.report
        if s.from_voice:
            self.voice = StartVoice(s.from_voice, s.from_speaker)
        self.card = pick_card(s.gpu, s.ignore_minimum)
        self.device = f"cuda:{self.card['index']}"
        torch.cuda.set_device(self.card["index"])
        self.precision = self.card["precision"] if s.precision == "auto" else s.precision
        if self.precision not in precisions(self.card["index"]):
            raise TrainerError("bad_arguments", f"The {self.card['name']} cannot run {self.precision}.")
        if s.memory_cap_mb:
            torch.cuda.set_per_process_memory_fraction(min(1.0, s.memory_cap_mb / self.card["total_mb"]))
        self.free_at_start = self.card["free_mb"]
        needs = NEEDS_FREE_MB[self.precision]
        if self.free_at_start < needs:
            text = (f"Only {self.free_at_start / 1024:.1f} GB of the {self.card['name']} is free and training needs about "
                    f"{needs / 1024:.1f} GB. Close games or other apps that use the graphics card.")
            if not s.ignore_minimum:
                raise TrainerError("gpu_busy", text)
            report.warn("gpu_busy", text)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        # its tuning costs 10 seconds and gigabytes at the start and barely speeds up the steps
        torch.backends.cudnn.benchmark = False
        report.emit(
            "start", name=s.name, preset=s.preset, steps=s.steps, batch_size=s.batch_size, precision=self.precision,
            card=self.card, work_folder=self.work, stop_file=self.control.stop_file, pid=os.getpid(),
            from_voice=self.voice is not None,
        )
        status, reason = "stopped", ""
        try:
            self._download()
            self._prepare()
            self._setup()
            status, reason = self._train()
        except StopRequested as stop:
            reason = str(stop)
        return self._finish(status, reason)

    def _timed(self, name: str, since: float) -> None:
        self.times[name] = round(time.perf_counter() - since, 2)

    def _memory(self) -> dict:
        free, total = torch.cuda.mem_get_info()
        return {
            "used_mb": torch.cuda.memory_reserved() // MB, "peak_mb": torch.cuda.max_memory_reserved() // MB,
            "card_free_mb": free // MB, "card_total_mb": total // MB,
        }

    def _download(self) -> None:
        t0 = time.perf_counter()
        for asset in self.store.missing():
            last = [0.0]

            def tick(have: int, total: int) -> None:
                self.control.check()
                if time.monotonic() - last[0] > 0.5 or have == total:
                    last[0] = time.monotonic()
                    self.report.progress("download", have, total, note=asset.path, file=asset.path)

            self.store.fetch(asset.key, tick)
        self.paths = {k: str(self.store.path(k)) for k in ASSETS}
        self._timed("download", t0)

    def _prepare(self) -> None:
        from hsvc_trainer.audio_files import find_audio
        from hsvc_trainer.prepare import prepare

        t0 = time.perf_counter()
        files = find_audio(self.s.inputs)
        if not files:
            raise TrainerError("no_audio", "No audio files were found in what was given.")
        self.folder = os.path.join(self.work, "prepared")
        torch.cuda.reset_peak_memory_stats()
        self.dataset = prepare(
            files, self.folder, self.paths["embedder"], self.paths["pitch"], self.device, self.precision != "fp32",
            self.report, self.control.check, self.s.workers,
        )
        self.prepare_peak = torch.cuda.max_memory_reserved() // MB
        gc.collect()
        torch.cuda.empty_cache()
        self._timed("prepare", t0)
        self.report.emit("dataset", **{k: v for k, v in self.dataset.items() if k not in ("key", "warnings")})

    def _setup(self) -> None:
        from hsvc_trainer.core.index import EmbeddedFeatureIndex
        from hsvc_trainer.data import Batches, Pack, split_holdout
        from hsvc_trainer.detector import OvertrainingDetector
        from hsvc_trainer.networks import Networks, recipe

        t0 = time.perf_counter()
        s = self.s
        self.report.progress("setup", 0, 1)
        self.recipe = {**recipe(), **s.recipe}
        self.pack = Pack(self.folder)
        usable, self.held = split_holdout(self.pack, s.holdout_percent)
        if not self.held:
            self.report.warn(
                "no_early_stop", "There is too little audio to hold some back, so the run cannot tell when to stop by itself."
            )
        r = self.recipe
        self.batches = Batches(self.pack, usable, s.batch_size, r["crop_frames"], s.seed, r["silence_aug_prob"], r["gain_aug_db"])
        # a tiny seeded index is part of every package, HSVC and runo.cpp both read it
        torch.manual_seed(s.seed)
        index = EmbeddedFeatureIndex.from_features(
            self.pack.index_features(), max_vectors=4096, quant="int8", embedder_model=EMBEDDER, device=self.device
        )
        self.index = index.to_dict()
        del index
        self.nets = Networks(self.paths["base"], self.paths["disc"], self.device, r, self.pack.f0_range(), s.lr_scale, self.voice)
        self.stepper = self.nets.make_step(self.precision, s.use_graph, self.report.note)
        self.detector = OvertrainingDetector(s.patience, s.min_steps)
        if self.held:
            self._load_eval_clips()
        torch.manual_seed(s.seed)
        self._resume()
        self._timed("setup", t0)
        self.report.progress("setup", 1, 1, train_seconds=sum(usable) / 100.0, held_out_clips=len(self.held),
                             held_out_seconds=sum(h[2] for h in self.held) / 100.0, resumed_at_step=self.step)

    def _load_eval_clips(self) -> None:
        self.eval_clips = [
            tuple(torch.from_numpy(a).to(self.device).unsqueeze(0) for a in self.pack.crop(*part)) for part in self.held
        ]

    @torch.no_grad()
    def _evaluate(self) -> List[float]:
        """Spectral error of the averaged voice on audio it never trained on, one number per clip."""
        scores = []
        sid = torch.zeros(1, dtype=torch.long, device=self.device)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision, torch.float16)
        # the same noise every time, otherwise the noise source moves the score on its own
        with torch.random.fork_rng(devices=[self.card["index"]]):
            for n, (content, f0, vuv, energy, hf, wav) in enumerate(self.eval_clips):
                torch.manual_seed(1000 + n)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=self.precision != "fp32"):
                    y = self.nets.ema_g(content, f0, vuv, energy, hf, sid, return_bottleneck=True, reduce_artifacts=False)[0]
                parts = self.nets.criterion(wav.unsqueeze(1), y, energy_db=energy)
                scores.append(parts["mel"] + 0.25 * parts["stft_mag"])
        return torch.stack(scores).tolist()

    def _judge(self) -> dict:
        result = self.detector.add(self.step, self._evaluate())
        if not np.isfinite(result["raw_score"]):
            raise TrainerError("training_diverged", "The training became unstable. Try again with a lower learning rate.")
        if result["keep"]:
            self.best = {
                "step": self.step,
                "weights": {k: v.detach().to("cpu", copy=True) for k, v in self.nets.ema_g.state_dict().items()},
            }
        self.last_eval = result
        self.report.emit("eval", step=self.step, **{k: v for k, v in result.items()})
        return result

    def _resume_key(self) -> str:
        kept = {k: v for k, v in asdict(self.s).items() if k in RESUME_KEYS}
        if self.voice:
            kept["from_voice"] = [self.voice.hash, self.voice.speaker]
        return json.dumps({**kept, "data": self.dataset["key"]}, sort_keys=True)

    def _save(self) -> None:
        n = self.nets
        state = {
            "key": self._resume_key(), "step": self.step, "net_g": n.net_g.state_dict(), "ema_g": n.ema_g.state_dict(),
            "net_d": n.net_d.state_dict(), "optim_g": n.optim_g.state_dict(), "optim_d": n.optim_d.state_dict(),
            "scaler": self.stepper.state_dict(), "detector": self.detector.state_dict(), "best": self.best,
            "last_eval": self.last_eval, "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        }
        # written aside and swapped in, a crash while saving cannot ruin the old one
        torch.save(state, self.checkpoint + ".tmp")
        os.replace(self.checkpoint + ".tmp", self.checkpoint)
        self.saved_at, self.saved_step = time.monotonic(), self.step

    def _resume(self) -> None:
        self.saved_at, self.saved_step = time.monotonic(), -1
        if self.s.fresh or not os.path.isfile(self.checkpoint):
            return
        try:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        except Exception as exc:
            self.report.warn("bad_checkpoint", f"The saved progress could not be read ({exc}), starting over.")
            return
        if state["key"] != self._resume_key():
            self.report.warn("settings_changed", "The recordings or settings changed since the last run, starting over.")
            return
        n = self.nets
        for name in ("net_g", "ema_g", "net_d", "optim_g", "optim_d"):
            getattr(n, name).load_state_dict(state[name])
        self.stepper.load_state_dict(state["scaler"])
        self.detector.load_state_dict(state["detector"])
        self.step, self.best, self.last_eval = state["step"], state["best"], state["last_eval"]
        self.saved_step = self.step
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def _rebuild_step(self, precision: str) -> None:
        self.precision = precision
        self.stepper = None
        self.nets.optim_g.zero_grad(set_to_none=True)
        self.nets.optim_d.zero_grad(set_to_none=True)
        self.nets.net_d.requires_grad_(True)
        gc.collect()
        torch.cuda.empty_cache()
        self.stepper = self.nets.make_step(precision, self.s.use_graph, self.report.note)

    def _train(self) -> tuple:
        from hsvc_trainer.data import Batches
        from hsvc_trainer.step import METRICS

        s, report, t0 = self.s, self.report, time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        began, total, count = self.step, None, 0
        clock, ms = time.perf_counter(), 0.0
        outcome = ("finished", "all_steps_done")
        ended = False
        if self.held and self.step == 0:
            # without a finished voice this is only for the curve, the untrained one would drag the smoothed score up
            scores = self._evaluate()
            if self.voice:
                self.detector.start_from(scores)
            report.emit("eval", step=0, raw_score=float(np.mean(scores)), verdict="start")
        if self.detector.start:
            self.start_score = float(np.mean(self.detector.start))
        try:
            while self.step < s.steps:
                self.control.check()
                self.nets.set_lr(self.step, s.steps)
                batch, rng = self.batches(self.step)
                try:
                    out = self.stepper(batch, **self.nets.step_values(self.step, rng))
                except torch.OutOfMemoryError:
                    b = self.batches
                    if b.batch_size <= 1:
                        raise TrainerError("out_of_memory", "The graphics card ran out of memory. Close other apps that use it.") from None
                    smaller = b.batch_size // 2
                    report.warn("out_of_memory", f"The card ran out of memory, going on with {smaller} clips at a time instead of {b.batch_size}.")
                    self.batches = Batches(b.pack, b.usable, smaller, b.crop, b.seed, b.silence_prob, b.gain_db)
                    self._rebuild_step(self.precision)
                    total, count = None, 0
                    continue
                self.step += 1
                total = out if total is None else total + out
                count += 1
                if s.snapshot_every and self.step % s.snapshot_every == 0:
                    self._export(os.path.join(self.work, "snapshots", f"{s.file_name}_{self.step}.pth"), None, self.step)
                last = self.step == s.steps
                if self.step % LOG_EVERY == 0 or last:
                    m = dict(zip(METRICS, (total / count).tolist()))
                    now = time.perf_counter()
                    ms = 1000.0 * (now - clock) / count
                    clock, total, count = now, None, 0
                    self._log(m, ms, began, t0)
                    if self.precision == "fp16" and m["skipped"] > 0.5 and self.step - began > 100:
                        report.warn("fp16_unstable", "Half precision keeps overflowing on this card, going on in full precision.")
                        self._rebuild_step("fp32")
                    elif not np.isfinite(m["loss_g"]) and self.precision != "fp16":
                        raise TrainerError("training_diverged", "The training became unstable. Try again with a lower learning rate.")
                if self.held and (self.step % s.eval_every == 0 or last):
                    stop = self._judge()["stop"]
                    if stop and s.early_stop and not last:
                        outcome = ("stopped_early", stop)
                        break
                if time.monotonic() - self.saved_at > SAVE_EVERY_SEC:
                    self._save()
            ended = True
        except StopRequested:
            if self.held and self.step > began:
                self._judge()
            raise
        finally:
            self.train_steps = self.step - began
            self._timed("train", t0)
            self.train_peak = torch.cuda.max_memory_reserved() // MB
            self.card_peak = max(0, self.free_at_start - torch.cuda.mem_get_info()[0] // MB)
            if (ended or self.control.requested()) and self.saved_step != self.step:
                self._save()
        return outcome

    def _log(self, m: dict, ms: float, began: int, t0: float) -> None:
        s = self.s
        spent = time.perf_counter() - t0
        done = max(1, self.step - began)
        self.report.progress(
            "train", self.step, s.steps, note=f"mel {m['mel']:.3f}, {ms:.0f} ms per step",
            epoch=1 + self.step // self.batches.steps_per_epoch, seconds_left=round(spent / done * (s.steps - self.step), 1),
            ms_per_step=round(ms, 1),
            losses={k: v for k, v in m.items() if k not in ("skipped", "grad_norm_g", "grad_norm_d")},
            grad_norms={"generator": m["grad_norm_g"], "discriminator": m["grad_norm_d"]}, skipped_steps=m["skipped"],
            eval_score=self.last_eval.get("score"), best_score=self.last_eval.get("best_score"),
            kept_step=self.last_eval.get("kept_step"), memory=self._memory(),
        )

    def _export(self, path: str, weights: Optional[dict], step: int) -> None:
        from hsvc_trainer.core.slicing import _format_duration

        os.makedirs(os.path.dirname(path), exist_ok=True)
        model = self.nets.ema_g
        if weights is not None:
            model.load_state_dict(weights)
        meta = {
            "model_name": self.s.name, "epoch": -(-step // self.batches.steps_per_epoch) + (self.voice.epoch if self.voice else 0),
            "step": step + (self.voice.step if self.voice else 0),
            "creation_date": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset_length": _format_duration(self.dataset["seconds"]),
            "embedder_model": EMBEDDER, "author": "HSVC",
        }
        model.export_package(path + ".tmp", speaker_map={self.s.name: 0}, metadata=meta, feature_index=self.index)
        os.replace(path + ".tmp", path)

    def _finish(self, status: str, reason: str) -> dict:
        s, result = self.s, {"status": status, "reason": reason, "voice_pth": None, "voice_gguf": None}
        t0 = time.perf_counter()
        improved = None
        if self.voice and (self.start_score is not None or self.step == 0):
            improved = self.best is not None
        if self.step > 0 and improved is not False:
            self.report.progress("finish", 0, 1)
            step = self.best["step"] if self.best else self.step
            weights = self.best["weights"] if self.best else None
            if step == 0:
                # nothing beat the untouched base model, still hand over what was trained
                step, weights = self.step, None
            pth = os.path.join(self.work, "voice", s.file_name + ".pth")
            self._export(pth, weights, step)
            result.update(voice_pth=pth, voice_step=step)
            if s.gguf:
                from hsvc_trainer.gguf_export import convert_voice

                gguf = os.path.splitext(pth)[0] + ".gguf"
                convert_voice(pth, gguf + ".tmp", s.name)
                os.replace(gguf + ".tmp", gguf)
                result["voice_gguf"] = gguf
            self.report.progress("finish", 1, 1)
        self._timed("finish", t0)
        steps = getattr(self, "train_steps", 0)
        result.update(
            steps_done=self.step, steps_planned=s.steps, improved=improved, start_score=self.start_score,
            score=self.start_score if improved is False else self.last_eval.get("best_score"), card=self.card["name"],
            precision=self.precision, seconds=round(time.perf_counter() - self.started, 1), stage_seconds=self.times,
            ms_per_step=round(1000.0 * self.times["train"] / steps, 1) if steps else None,
            peak_memory_mb={"prepare": getattr(self, "prepare_peak", 0), "train": getattr(self, "train_peak", 0),
                            "card_after_train": getattr(self, "card_peak", 0)},
            can_resume=status == "stopped" and os.path.isfile(self.checkpoint),
            # artifact reduction thins out the voice, it sounds fuller without it
            convert_with={"reduce_artifacts": False, "pitch": 0},
        )
        self.control.clear()
        return result
