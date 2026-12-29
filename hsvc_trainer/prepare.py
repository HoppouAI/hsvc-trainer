"""Turns recordings into packed training features, one clip at a time so it fits small cards."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import time
from typing import Callable, Dict, List, Sequence

import numpy as np
import soxr
import torch

from hsvc_trainer.audio_files import clipping_per_minute, duration, read_blocks
from hsvc_trainer.core.audio import compute_energy_100hz_torch
from hsvc_trainer.core.rmvpe import RMVPE
from hsvc_trainer.core.slicing import (
    audit_clip_acoustics,
    calibrate_audio_active_rms,
    compute_clip_quality_score,
    slice_audio_hsvc,
)
from hsvc_trainer.embedder import ContentEncoder
from hsvc_trainer.events import Reporter, TrainerError

SR, HOP = 48000, 480
CONTENT_DIM = 768
PACK_VERSION = 2
MIN_TOTAL_SEC = 20.0

# name: (dtype, row width, what counts its rows)
FIELDS = {
    "audio": (np.float32, 1, "samples"),
    "content": (np.int8, CONTENT_DIM, "content"),
    "scale": (np.float16, 1, "content"),
    "f0": (np.float32, 1, "frames"),
    "vuv": (np.float16, 1, "frames"),
    "energy": (np.float16, 1, "frames"),
    "hf_energy": (np.float16, 1, "frames"),
}


def quantize_content(c50: np.ndarray):
    scale = np.maximum(np.max(np.abs(c50), axis=1, keepdims=True), 1e-6) / 127.0
    return np.clip(np.round(c50 / scale), -127, 127).astype(np.int8), scale.squeeze(1).astype(np.float16)


def fingerprint(files: Sequence[str]) -> str:
    h = hashlib.sha256(f"v{PACK_VERSION}".encode())
    for path in files:
        st = os.stat(path)
        h.update(f"{path}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()


class PackWriter:
    """Appends clips to flat files and keeps a journal, so a crash loses one block at most."""

    def __init__(self, folder: str, key: str):
        self.folder = folder
        self.journal = os.path.join(folder, "clips.jsonl")
        self.done: set = set()
        self.stats: List[dict] = []
        self.counts = {"samples": 0, "content": 0, "frames": 0}
        self.clips = 0
        keep = self._read_journal(key)
        if keep is None:
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder, exist_ok=True)
            with open(self.journal, "w", encoding="utf-8") as f:
                f.write(json.dumps({"key": key}) + "\n")
        self.files = {}
        for name, (dtype, width, unit) in FIELDS.items():
            path = os.path.join(folder, name + ".bin")
            size = self.counts[unit] * width * np.dtype(dtype).itemsize
            f = open(path, "r+b" if os.path.exists(path) else "w+b")
            f.truncate(size)
            f.seek(size)
            self.files[name] = f
        self.pending: List[str] = []
        self.log = open(self.journal, "a", encoding="utf-8")

    def _read_journal(self, key: str):
        if not os.path.isfile(self.journal):
            return None
        good, waiting = [], []
        with open(self.journal, encoding="utf-8") as f:
            for i, line in enumerate(f):
                try:
                    row = json.loads(line)
                except ValueError:
                    break
                if i == 0:
                    if row.get("key") != key:
                        return None
                    good.append(line)
                elif "done" in row:
                    good += [*waiting, line]
                    self.clips += len(waiting)
                    waiting = []
                    self.done.add(tuple(row["done"]))
                    self.stats.append(row["stats"])
                    self.counts = row["counts"]
                else:
                    waiting.append(line)
        if not good:
            return None
        tmp = self.journal + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(good)
        os.replace(tmp, self.journal)
        return True

    def add(self, meta: dict, arrays: Dict[str, np.ndarray]) -> None:
        row = {**meta, "at": dict(self.counts), "frames": len(arrays["f0"]), "content": len(arrays["content"])}
        for name, (dtype, _, _) in FIELDS.items():
            np.ascontiguousarray(arrays[name], dtype=dtype).tofile(self.files[name])
        self.counts = {
            "samples": self.counts["samples"] + len(arrays["audio"]),
            "content": self.counts["content"] + len(arrays["content"]),
            "frames": self.counts["frames"] + len(arrays["f0"]),
        }
        self.pending.append(json.dumps(row) + "\n")
        self.clips += 1

    def commit(self, block: tuple, stats: dict) -> None:
        for f in self.files.values():
            f.flush()
        done = json.dumps({"done": list(block), "stats": stats, "counts": self.counts}) + "\n"
        self.log.writelines([*self.pending, done])
        self.log.flush()
        self.pending = []
        self.done.add(block)
        self.stats.append(stats)

    def close(self) -> None:
        self.log.close()
        for f in self.files.values():
            f.close()


class Unreadable(Exception):
    pass


def _blocks(path: str):
    try:
        yield from read_blocks(path)
    except (MemoryError, GeneratorExit):
        raise
    except Exception as exc:
        print(f"{path}: {exc}", flush=True)
        raise Unreadable("it could not be read as audio") from exc


def summarize(stats: List[dict]) -> dict:
    warnings: List[dict] = []

    def warn(code: str, message: str) -> None:
        warnings.append({"code": code, "message": message})

    clips = [c for s in stats for c in s["clips"]]
    total = sum(c["seconds"] for c in clips)
    if total < MIN_TOTAL_SEC:
        raise TrainerError(
            "audio_too_short",
            f"Only {total:.0f} seconds of usable voice were found. Add more recordings, a few minutes is a good start.",
        )
    if total < 120.0:
        warn("little_audio", f"Only {total / 60:.1f} minutes of voice. It will train, but 5 minutes or more sounds better.")
    snr = float(np.median([c["snr"] for c in clips]))
    if snr < 18.0:
        warn("noisy_audio", f"The recordings sound noisy or echoey (about {snr:.0f} dB between voice and background).")
    clipped = [s for s in stats if s["clipping_per_min"] > 20.0]
    clipped_sec = sum(s["seconds"] for s in clipped)
    if clipped_sec > 0.1 * sum(s["seconds"] for s in stats):
        warn("clipping_audio", f"{clipped_sec / 60:.1f} minutes of the recordings are clipped (recorded too loud), the voice may pick up that distortion.")
    dull = sum(c["seconds"] for c in clips if c["bandwidth"] < 10000.0)
    if dull > 0.35 * total:
        warn("dull_audio", f"{100 * dull / total:.0f}% of the audio has no high end, so the voice may sound muffled.")
    dropped = sum(s["dropped"] for s in stats)
    if dropped:
        warn("dropped_clips", f"{dropped} clips were left out because they were badly clipped, silent or too noisy.")
    return {
        "seconds": round(total, 2), "clips": len(clips), "median_snr_db": round(snr, 1),
        "clipped_seconds": round(clipped_sec, 1), "dull_percent": round(100 * dull / total, 1), "dropped_clips": dropped,
        "warnings": warnings,
    }


def prepare(
    files: List[str],
    folder: str,
    embedder_path: str,
    pitch_path: str,
    device: str,
    half: bool,
    report: Reporter,
    check_stop: Callable[[], None],
    workers: int = 0,
) -> dict:
    """Fills ``folder`` and returns a summary, or returns right away when it is already up to date."""
    key = fingerprint(files)
    summary_path = os.path.join(folder, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        if summary.get("key") == key:
            for w in summary["warnings"]:
                report.warn(**w)
            report.progress("prepare", 1, 1, reused=True)
            return summary

    started = time.perf_counter()
    lengths = [duration(p) for p in files]
    total = max(1.0, sum(lengths))
    pack = PackWriter(folder, key)
    workers = workers or max(1, min(6, (os.cpu_count() or 4) // 3))
    encoder = pitch = None

    def analyze(clip: np.ndarray, rate: int):
        frames = len(clip) // HOP
        if frames < 20:
            return None
        clip = np.ascontiguousarray(clip[: frames * HOP], dtype=np.float32)
        qa = audit_clip_acoustics(clip, sr=SR, orig_sr=rate)
        quality, broken = compute_clip_quality_score(qa)
        if broken:
            return broken
        wav_16k = soxr.resample(clip, SR, 16000, quality="HQ").astype(np.float32)
        energy, hf = compute_energy_100hz_torch(torch.from_numpy(clip), sr=SR, n_frames=frames)
        arrays = {"audio": clip, "energy": energy[0].numpy(), "hf_energy": hf[0].numpy()}
        info = {"frames": frames, "seconds": frames / 100.0, "snr": qa["snr_db"], "bandwidth": qa["effective_bw_hz"], "quality": quality}
        return arrays, wav_16k, info

    past = 0.0
    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for n, path in enumerate(files):
                in_file = 0.0
                try:
                    for b, (block, rate) in enumerate(_blocks(path)):
                        check_stop()
                        seconds = len(block) / rate
                        if (n, b) in pack.done:
                            in_file += seconds
                            continue
                        stats = {
                            "seconds": round(seconds, 2), "clipping_per_min": round(clipping_per_minute(block, rate), 1),
                            "clips": [], "dropped": 0,
                        }
                        if rate != SR:
                            block = soxr.resample(block, rate, SR, quality="HQ").astype(np.float32)
                        # leveled over the whole block, leveling every clip would lift the quiet ones
                        level = calibrate_audio_active_rms(block, SR)[0] if len(block) >= SR // 4 else None
                        slices = slice_audio_hsvc(level, sr=SR) if level is not None else []
                        jobs = [pool.submit(analyze, s, rate) for s in slices]
                        for i, job in enumerate(jobs):
                            try:
                                check_stop()
                            except BaseException:
                                for j in jobs[i:]:
                                    j.cancel()
                                raise
                            got = job.result()
                            if got is None or isinstance(got, str):
                                stats["dropped"] += got is not None
                                continue
                            arrays, wav_16k, info = got
                            if encoder is None:
                                encoder = ContentEncoder.load(embedder_path).to(device)
                                pitch = RMVPE.load(pitch_path).to(device)
                            arrays["content"], arrays["scale"] = quantize_content(encoder.extract(wav_16k, half))
                            arrays["f0"], arrays["vuv"] = pitch.infer_100hz(wav_16k, info.pop("frames"))
                            pack.add({"file": n, "quality": info["quality"]}, arrays)
                            stats["clips"].append(info)
                            at = past + in_file + seconds * (i + 1) / len(jobs)
                            spent = time.perf_counter() - started
                            report.progress(
                                "prepare", int(min(at, total)), int(total), note="seconds of audio",
                                seconds_left=round(spent / max(at, 1e-6) * max(0.0, total - at), 1), clips=pack.clips,
                            )
                        pack.commit((n, b), stats)
                        in_file += seconds
                    if in_file < 0.25:
                        raise Unreadable("there is no sound in it")
                except Unreadable as exc:
                    report.warn("unreadable_file", f"Skipped {os.path.basename(path)}, {exc}.")
                past += lengths[n]
    finally:
        pack.close()

    if not any(s["clips"] for s in pack.stats):
        raise TrainerError("no_audio", "No voice was found in these files. Check that they play and are not silent.")
    summary = summarize(pack.stats)
    for w in summary["warnings"]:
        report.warn(**w)
    summary.update(key=key, prepare_seconds=round(time.perf_counter() - started, 2), files=len(files))
    tmp = summary_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, summary_path)
    report.progress("prepare", 1, 1, reused=False)
    return summary
