# turns an hsvc voice (.pth) into the gguf runo-server loads, same file its own converter makes
from pathlib import Path

import gguf
import numpy as np
import torch


def writer(path, arch):
    w = gguf.GGUFWriter(str(path), arch)

    def half(name, value):
        w.add_tensor(name, np.ascontiguousarray(np.asarray(value).astype(np.float16)))

    def full(name, value):
        w.add_tensor(name, np.ascontiguousarray(np.asarray(value).astype(np.float32)))

    return w, half, full


def mel_frequencies(count, top):
    step, knee, log_step = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    hz_mel = lambda f: f / step if f < knee else knee / step + np.log(f / knee) / log_step
    mels = np.linspace(0.0, hz_mel(top), count)
    return np.where(mels >= knee / step, knee * np.exp(log_step * (mels - knee / step)), mels * step)


def erb_basis(bands, n_fft, win, rate):
    bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, rate / 2, bins)
    centers = mel_frequencies(bands, rate / 2)
    centers[0], centers[-1] = 0.0, rate / 2
    basis = np.stack([np.interp(freqs, centers, np.eye(bands)[b]) for b in range(bands)])
    basis /= np.maximum(basis.sum(0, keepdims=True), 1e-8)
    cep = np.fft.irfft(basis, n=n_fft, axis=-1)
    fold = np.zeros(n_fft)
    fold[0] = fold[n_fft // 2] = 1.0
    fold[1 : n_fft // 2] = 2.0
    quef = np.arange(n_fft)
    lifter = np.where(quef < win // 2, 0.5 * (1.0 + np.cos(np.pi * quef / (win // 2))), 0.0)
    return basis, np.fft.rfft(cep * fold * lifter, axis=-1).imag


def convert_voice(src, dst, name=None):
    pkg = torch.load(src, map_location="cpu", weights_only=True)
    if pkg.get("architecture") != "hsvc":
        raise ValueError(f"{src} is not an hsvc voice")
    cfg = pkg["config"]
    if cfg["sample_rate"] != 48000 or not cfg.get("spec_2d_causal_norm") or cfg.get("use_spec_res"):
        raise ValueError("only the 48 kHz v5 layout is supported")
    sd = {k: v.float().numpy() for k, v in pkg["weight"].items()}
    speakers = sorted((pkg.get("speaker_map") or {}).items(), key=lambda kv: kv[1]) or [("voice", 0)]
    w, half, full = writer(dst, "hsvc-voice")
    w.add_string("hsvc.name", name or pkg.get("model_name") or Path(src).stem)
    w.add_array("hsvc.speakers", [str(s) for s, _ in speakers])
    w.add_uint32("hsvc.hidden", cfg["hidden_dim"])
    w.add_uint32("hsvc.enc_layers", cfg["n_enc_layers"])
    w.add_uint32("hsvc.dec_layers", cfg["n_dec_1d_layers"])
    w.add_uint32("hsvc.spec_layers", cfg["n_spec_2d_layers"])
    w.add_float32("hsvc.silence_thresh", cfg["silence_thresh_db"])
    w.add_float32("hsvc.silence_slope", cfg["silence_slope_db"])
    w.add_float32("hsvc.top_hz", cfg["nyquist_ratio"] * 24000.0)
    w.add_uint32("hsvc.epoch", int(pkg.get("epoch") or 0))
    w.add_uint32("hsvc.step", int(pkg.get("step") or 0))
    ids = [i for _, i in speakers]
    full("timbre_bank.global_emb", sd.pop("timbre_bank.global_emb.weight")[ids])
    full("timbre_bank.proto_values", sd.pop("timbre_bank.proto_values.weight")[ids])
    full("timbre_bank.proto_keys", sd.pop("timbre_bank.proto_keys"))
    for key, value in sd.items():
        if key.endswith(".gamma"):
            full(key, value.reshape(-1))
        elif key.endswith(".dw.weight") or key == "src_to_2d.weight":
            # the c++ side keeps frequency on the first axis
            full(key, value.transpose(0, 1, 3, 2))
        elif key.endswith(".dwconv.weight"):
            full(key, value[:, :, None, :])
        elif key.endswith(".bias") or value.ndim == 1:
            full(key, value)
        else:
            half(key, value.reshape(value.shape[0], -1))
    basis, phase = erb_basis(cfg["n_erb_bands"], cfg["n_fft_dec"], cfg["win_dec"], 48000)
    full("w_erb", basis.T)
    full("w_minphase", phase.T)
    hz = mel_frequencies(cfg["erb_2d_bins"], 24000.0)
    full("freq_coords", np.stack([hz / 24000.0 * 2 - 1, np.log1p(hz / 200.0) / np.log1p(120.0) * 2 - 1]))
    index = pkg.get("feature_index")
    if index:
        bank = index["vectors_int8"].float() * index["scales"].float() if "vectors_int8" in index else index["vectors_fp16"].float()
        half("index.bank", bank.numpy())
        half("index.unit", torch.nn.functional.normalize(bank, dim=-1).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
