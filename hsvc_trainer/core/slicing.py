"""Loudness leveling, slicing and quality checks for training audio, unchanged from HSVC."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def apply_zero_phase_highpass(
    wav: np.ndarray,
    sr: int,
    cutoff_hz: float = 45.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter to remove DC rumble without phase distortion."""
    if wav.size < 32 or cutoff_hz <= 0.0 or cutoff_hz >= 0.45 * sr:
        return wav
    sos = signal.butter(order, cutoff_hz, btype="high", fs=sr, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(0, wav.size - 1))
    if padlen < 1:
        return wav
    return signal.sosfiltfilt(sos, wav, padlen=padlen).astype(np.float32)


def _frame_rms_db(wav: np.ndarray, sr: int, hop_ms: float = 10.0) -> np.ndarray:
    """Compute per-frame RMS energy in dBFS on a 10 ms grid."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    n_frames = len(wav) // hop
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))
        return np.array([20.0 * math.log10(max(rms, 1e-6))], dtype=np.float32)
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    power = np.mean(frames.astype(np.float64) ** 2, axis=1)
    return (10.0 * np.log10(np.maximum(power, 1e-12))).astype(np.float32)


def calibrate_audio_active_rms(
    wav: np.ndarray,
    sr: int,
    mode: str = "active_rms",
    target_rms_db: float = -20.0,
    peak_limit: float = 0.89125,  # -1.0 dBFS
    max_gain_db: float = 18.0,
) -> Tuple[Optional[np.ndarray], float]:
    """Calibrate loudness while preserving natural within-utterance dynamics and silence floor.

    Unlike legacy per-chunk peak normalization (which boosts quiet breaths/room-noise slices
    toward -3 dBFS and warps HSVC's ``E_dB`` silence gate), active-RMS calibration measures
    only speech/singing active frames and applies a single linear gain to the entire file.
    """
    if wav.size == 0:
        return None, 0.0

    # Remove DC offset cleanly
    out = (wav - float(np.mean(wav, dtype=np.float64))).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(peak) or peak > 2.5:
        return None, 0.0
    if peak < 1e-6:
        return out, 0.0

    norm_mode = (mode or "active_rms").strip().lower()
    if norm_mode in ("none", "off", "false"):
        return out, 0.0

    frame_db = _frame_rms_db(out, sr)
    p10 = float(np.percentile(frame_db, 10))
    active_thresh = max(p10 + 10.0, -50.0)
    active_mask = frame_db > active_thresh
    if int(np.sum(active_mask)) < max(3, int(0.05 * len(frame_db))):
        # Near-silent clip: do not boost background noise
        return out, 0.0

    active_power = np.power(10.0, frame_db[active_mask].astype(np.float64) / 10.0)
    active_rms_db = 10.0 * math.log10(max(float(np.mean(active_power)), 1e-12))
    if active_rms_db < -55.0:
        return out, 0.0

    gain_db = float(np.clip(target_rms_db - active_rms_db, -max_gain_db, max_gain_db))
    gain = float(10.0 ** (gain_db / 20.0))

    # Linear peak headroom guard (never clips, preserves dynamics)
    if peak * gain > peak_limit:
        gain = peak_limit / peak
        gain_db = 20.0 * math.log10(max(gain, 1e-8))

    return (out * gain).astype(np.float32), gain_db


def _apply_edge_taper(wav: np.ndarray, sr: int, taper_ms: float = 10.0) -> np.ndarray:
    """Apply a raised-cosine edge fade-in/out to prevent boundary click transients."""
    n = int(round(sr * taper_ms / 1000.0))
    if n <= 1 or len(wav) < 2 * n:
        return wav
    out = wav.copy()
    ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32)))).astype(np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _split_long_segment_at_min_energy(
    wav: np.ndarray,
    sr: int,
    max_sec: float,
    min_sec: float,
) -> List[np.ndarray]:
    """Split a long continuous speech/singing segment at local energy minima instead of hard cuts."""
    max_samples = max(1, int(round(max_sec * sr)))
    min_samples = max(1, int(round(min_sec * sr)))
    if len(wav) <= max_samples:
        return [wav]

    hop = max(1, int(round(sr * 0.01)))
    slices: List[np.ndarray] = []
    start = 0
    total = len(wav)
    while start < total:
        rem = total - start
        if rem <= max_samples:
            tail = wav[start:]
            if len(tail) >= min_samples or not slices:
                slices.append(tail)
            break

        # Search [65%, 100%] of max_sec for the quietest 10 ms energy valley
        search_lo = start + int(round(max(min_sec, 0.65 * max_sec) * sr))
        search_hi = min(total, start + max_samples)
        if search_hi - search_lo < 2 * hop:
            cut = search_hi
        else:
            seg = wav[search_lo:search_hi]
            frame_db = _frame_rms_db(seg, sr, hop_ms=10.0)
            # Smooth over 50 ms so we pick true dip/breath, not a single zero-crossing
            if len(frame_db) >= 5:
                kernel = np.ones(5, dtype=np.float32) / 5.0
                smooth_db = np.convolve(frame_db, kernel, mode="same")
            else:
                smooth_db = frame_db
            min_idx = int(np.argmin(smooth_db))
            cut = search_lo + min_idx * hop + hop // 2
            cut = max(search_lo, min(cut, search_hi))

        # Avoid leaving a tiny unusable stub at the very end
        if total - cut < min_samples and total - start <= int(round(1.25 * max_samples)):
            slices.append(wav[start:])
            break
        slices.append(wav[start:cut])
        start = cut
    return slices


def slice_audio_hsvc(
    wav: np.ndarray,
    sr: int,
    mode: str = "Automatic",
    min_sec: float = 1.0,
    max_sec: float = 8.0,
    chunk_len: float = 6.0,
    overlap_len: float = 0.3,
    min_silence_ms: float = 250.0,
    keep_margin_ms: float = 150.0,
    taper_ms: float = 10.0,
) -> List[np.ndarray]:
    """Slice mono audio for HSVC training without mid-phoneme hard chops.

    Modes:
      - ``"Automatic"`` (default): Adaptive pause-aware phrase slicing with natural onset/release
        margins, greedy merging up to ``max_sec``, local-minimum splitting for long singing notes,
        and 10 ms raised-cosine edge tapers.
      - ``"Simple"``: Fixed-length chunks (``chunk_len`` / ``overlap_len``) with edge tapers,
        preserving valid trailing audio >= ``min_sec``.
      - ``"Skip"``: Returns the input clip intact (with edge taper only if ends are non-zero).
    """
    if wav.size == 0:
        return []

    cut_mode = (mode or "Automatic").strip().lower()
    min_samples = max(int(round(sr * 0.25)), int(round(min_sec * sr)))

    if cut_mode == "skip":
        if len(wav) < int(round(sr * 0.25)):
            return []
        if abs(float(wav[0])) > 1e-3 or abs(float(wav[-1])) > 1e-3:
            return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)]
        return [wav]

    if cut_mode == "simple":
        c_len = max(int(round(max(0.5, chunk_len) * sr)), min_samples)
        ov_len = max(0, min(int(round(max(0.0, overlap_len) * sr)), c_len // 2))
        step = max(1, c_len - ov_len)
        if len(wav) <= c_len:
            return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)] if len(wav) >= min_samples else []
        out: List[np.ndarray] = []
        i = 0
        while i < len(wav):
            chunk = wav[i : i + c_len]
            if len(chunk) >= min_samples:
                out.append(_apply_edge_taper(chunk, sr, taper_ms=taper_ms))
            if i + c_len >= len(wav):
                break
            i += step
        return out

    # Default: "Automatic" pause-aware phrase slicer
    hop = max(1, int(round(sr * 0.01)))  # 10 ms
    frame_db = _frame_rms_db(wav, sr, hop_ms=10.0)
    n_frames = len(frame_db)
    if n_frames < 25:
        return [_apply_edge_taper(wav, sr, taper_ms=taper_ms)] if len(wav) >= min_samples else []

    p10 = float(np.percentile(frame_db, 10))
    p85 = float(np.percentile(frame_db, 85))
    if p85 < -58.0:
        # Pure silence file
        return []

    sil_thresh = min(max(p10 + 8.0, -58.0), -36.0, p85 - 16.0)
    is_silent = frame_db < sil_thresh

    min_sil_frames = max(5, int(round(min_silence_ms / 10.0)))
    margin_frames = max(2, int(round(keep_margin_ms / 10.0)))

    # Find contiguous silent intervals >= min_sil_frames
    sil_runs: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for idx, flag in enumerate(is_silent):
        if flag and run_start is None:
            run_start = idx
        elif not flag and run_start is not None:
            if idx - run_start >= min_sil_frames:
                sil_runs.append((run_start, idx))
            run_start = None
    if run_start is not None and n_frames - run_start >= min_sil_frames:
        sil_runs.append((run_start, n_frames))

    # Build active speech/singing intervals between silent runs, keeping natural margin
    active_spans: List[Tuple[int, int]] = []
    cur = 0
    for s0, s1 in sil_runs:
        if s0 > cur:
            span_start = max(0, cur - margin_frames) if cur > 0 else max(0, cur)
            span_end = min(n_frames, s0 + margin_frames)
            if span_end > span_start:
                active_spans.append((span_start, span_end))
        cur = s1
    if cur < n_frames:
        span_start = max(0, cur - margin_frames) if cur > 0 else 0
        active_spans.append((span_start, n_frames))

    if not active_spans:
        active_spans = [(0, n_frames)]

    # Greedily merge nearby spans up to max_sec (and <= 0.8s intervening gap)
    max_frames = max(50, int(round(max_sec * 100.0)))
    max_gap_frames = 80  # 0.8 s
    merged: List[Tuple[int, int]] = [active_spans[0]]
    for a, b in active_spans[1:]:
        pa, pb = merged[-1]
        if (a - pb) <= max_gap_frames and (b - pa) <= max_frames:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))

    # Materialize slices, splitting overly long continuous phrases at local energy minima
    slices: List[np.ndarray] = []
    for a, b in merged:
        s_a = a * hop
        s_b = min(len(wav), b * hop)
        seg = wav[s_a:s_b]
        if len(seg) < min_samples:
            continue
        for sub in _split_long_segment_at_min_energy(seg, sr, max_sec=max_sec, min_sec=min_sec):
            if len(sub) < min_samples:
                continue
            # Filter out dead-silence-only slices
            sub_db = _frame_rms_db(sub, sr, hop_ms=10.0)
            if float(np.percentile(sub_db, 90)) < -55.0:
                continue
            slices.append(_apply_edge_taper(sub, sr, taper_ms=taper_ms))

    # Fallback: if the whole file was short (< max_sec) and active, keep it intact
    if not slices and len(wav) >= int(round(sr * 0.5)) and p85 >= -55.0:
        slices.append(_apply_edge_taper(wav, sr, taper_ms=taper_ms))
    return slices


def audit_clip_acoustics(
    wav: np.ndarray,
    sr: int,
    orig_sr: Optional[int] = None,
) -> Dict[str, float]:
    """Compute lightweight acoustic QA metrics for a prepared clip."""
    if wav.size == 0:
        return {
            "duration_sec": 0.0,
            "orig_sr": float(orig_sr or sr),
            "active_rms_db": -100.0,
            "peak_db": -100.0,
            "snr_db": 0.0,
            "clip_ratio": 0.0,
            "silence_ratio": 1.0,
            "effective_bw_hz": 0.0,
            "hf_8k_ratio_db": -100.0,
        }

    frame_db = _frame_rms_db(wav, sr, hop_ms=10.0)
    p10 = float(np.percentile(frame_db, 10))
    p90 = float(np.percentile(frame_db, 90))
    active_mask = frame_db > max(p10 + 10.0, -50.0)
    if np.any(active_mask):
        active_pow = np.power(10.0, frame_db[active_mask].astype(np.float64) / 10.0)
        active_rms_db = 10.0 * math.log10(max(float(np.mean(active_pow)), 1e-12))
    else:
        active_rms_db = p90

    peak = float(np.max(np.abs(wav)))
    peak_db = 20.0 * math.log10(max(peak, 1e-6))
    clip_ratio = float(np.mean(np.abs(wav) >= 0.995))
    silence_ratio = float(np.mean(frame_db < -50.0))
    snr_db = max(0.0, p90 - p10)

    # Effective spectral bandwidth: highest frequency bin (<= 98% Nyquist) where the
    # median-smoothed log-PSD remains within 50 dB of the vocal reference band (0.3-3.5 kHz).
    # Avoids false positives from linear 99% energy on natural voice while catching 16 kHz
    # upsampled or heavily low-passed sources accurately.
    nperseg = min(2048, max(256, len(wav) // 4))
    if len(wav) >= 256:
        freqs, psd = signal.welch(wav, fs=sr, nperseg=nperseg)
        psd = np.maximum(psd, 1e-16)
        psd_db = 10.0 * np.log10(psd)
        ref_mask = (freqs >= 300.0) & (freqs <= 3500.0)
        ref_db = float(np.mean(psd_db[ref_mask])) if np.any(ref_mask) else float(np.max(psd_db))
        k = min(15, len(psd_db) if len(psd_db) % 2 == 1 else len(psd_db) - 1)
        med_db = signal.medfilt(psd_db, kernel_size=max(3, k))
        valid = (freqs <= 0.98 * (sr / 2.0)) & (med_db > (ref_db - 50.0))
        effective_bw_hz = float(freqs[valid][-1]) if np.any(valid) else 0.0
        low_pow = float(np.sum(psd[(freqs >= 100.0) & (freqs <= 4000.0)])) + 1e-15
        hf_pow = float(np.sum(psd[freqs >= 8000.0])) + 1e-15
        hf_8k_ratio_db = 10.0 * math.log10(hf_pow / low_pow)
    else:
        effective_bw_hz = 0.0
        hf_8k_ratio_db = -100.0

    return {
        "duration_sec": round(len(wav) / float(sr), 3),
        "orig_sr": float(orig_sr or sr),
        "active_rms_db": round(active_rms_db, 2),
        "peak_db": round(peak_db, 2),
        "snr_db": round(snr_db, 2),
        "clip_ratio": round(clip_ratio, 6),
        "silence_ratio": round(silence_ratio, 4),
        "effective_bw_hz": round(effective_bw_hz, 1),
        "hf_8k_ratio_db": round(hf_8k_ratio_db, 2),
    }


def compute_clip_quality_score(qa: Dict[str, float]) -> Tuple[float, Optional[str]]:
    """Score a slice in ``[0.2, 1.0]`` and flag objectively broken clips for optional quarantine."""
    snr = float(qa.get("snr_db", 30.0))
    clip_r = float(qa.get("clip_ratio", 0.0))
    sil_r = float(qa.get("silence_ratio", 0.0))
    act_rms = float(qa.get("active_rms_db", -20.0))

    reason: Optional[str] = None
    if clip_r > 0.05:
        reason = "heavy_clipping"
    elif sil_r > 0.90:
        reason = "mostly_silence"
    elif snr < 6.0 and act_rms < -38.0:
        reason = "severe_noise"

    score = 1.0
    if snr < 22.0:
        score -= 0.40 * min(1.0, max(0.0, (22.0 - snr) / 16.0))
    if clip_r > 0.002:
        score -= 0.35 * min(1.0, (clip_r - 0.002) / 0.048)
    if sil_r > 0.65:
        score -= 0.20 * min(1.0, (sil_r - 0.65) / 0.30)
    return round(float(np.clip(score, 0.20, 1.0)), 4), reason
