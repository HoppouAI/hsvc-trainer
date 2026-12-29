"""Reads a finished voice, .pth or .gguf, so training can go on from it."""

from __future__ import annotations

import hashlib
import os
from typing import Dict

import numpy as np
import torch

from hsvc_trainer.events import TrainerError

TABLES = ("timbre_bank.global_emb.weight", "timbre_bank.proto_values.weight")
# what the gguf header says about the layout, and what the config calls it
LAYOUT = {
    "hsvc.hidden": "hidden_dim", "hsvc.enc_layers": "n_enc_layers", "hsvc.dec_layers": "n_dec_1d_layers",
    "hsvc.spec_layers": "n_spec_2d_layers", "hsvc.silence_thresh": "silence_thresh_db", "hsvc.silence_slope": "silence_slope_db",
}


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class StartVoice:
    """One singer of a voice file. ``fit`` turns it into weights for the model the base file describes."""

    def __init__(self, path: str, speaker: int = 0):
        if not os.path.isfile(path):
            raise TrainerError("bad_voice", f"The voice to go on from was not found: {path}")
        self.path, self.speaker = path, int(speaker)
        self.epoch = self.step = 0
        with open(path, "rb") as f:
            self.is_gguf = f.read(4) == b"GGUF"
        try:
            self.layout: Dict[str, float] = {}
            self.weights: Dict[str, np.ndarray] = {}
            singers = self._read_gguf() if self.is_gguf else self._read_pth()
            self.hash = file_hash(path)
        except TrainerError:
            raise
        except Exception as exc:
            raise TrainerError("bad_voice", f"{os.path.basename(path)} is damaged or not an HSVC voice ({type(exc).__name__}).") from None
        if not 0 <= self.speaker < singers:
            raise TrainerError("bad_voice", f"{os.path.basename(path)} has {singers} singer(s), there is no number {self.speaker}.")

    def _read_gguf(self) -> int:
        import gguf

        reader = gguf.GGUFReader(self.path)
        get = lambda key: reader.fields[key].contents()
        if get("general.architecture") != "hsvc-voice":
            raise TrainerError("bad_voice", f"{os.path.basename(self.path)} is not an HSVC voice.")
        self.layout = {name: get(key) for key, name in LAYOUT.items()}
        self.layout["nyquist_ratio"] = get("hsvc.top_hz") / 24000.0
        self.epoch, self.step = int(get("hsvc.epoch")), int(get("hsvc.step"))
        # copied out, the reader keeps the file mapped and windows would not let anyone replace it
        self.weights = {t.name: np.array(t.data, dtype=np.float32) for t in reader.tensors}
        for name in TABLES:
            self.weights[name] = self.weights.pop(name.removesuffix(".weight"))
        return len(get("hsvc.speakers"))

    def _read_pth(self) -> int:
        pkg = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(pkg, dict) or pkg.get("architecture") != "hsvc":
            raise TrainerError("bad_voice", f"{os.path.basename(self.path)} is not an HSVC voice. RVC voices cannot be trained further here.")
        self.layout = {name: pkg["config"][name] for name in (*LAYOUT.values(), "sample_rate", "nyquist_ratio")}
        self.epoch, self.step = int(pkg.get("epoch") or 0), int(pkg.get("step") or 0)
        self.weights = {k: v.float().numpy() for k, v in pkg["weight"].items()}
        ids = sorted((pkg.get("speaker_map") or {"voice": 0}).values())
        for name in TABLES:
            self.weights[name] = self.weights[name][ids]
        return len(ids)

    def fit(self, base: Dict[str, torch.Tensor], config) -> Dict[str, torch.Tensor]:
        """Weights shaped like ``base``, with the chosen singer in the first row of the tables."""
        other = TrainerError("bad_voice", f"{os.path.basename(self.path)} was made with a different HSVC version and cannot be trained further.")
        if any(abs(float(getattr(config, k)) - float(v)) > 1e-4 for k, v in self.layout.items()):
            raise other
        out = {}
        for name, like in base.items():
            value = self.weights.get(name)
            if value is None:
                raise other
            if name in TABLES:
                if value.shape[1:] != tuple(like.shape[1:]):
                    raise other
                row, new = torch.from_numpy(value[self.speaker]), like.detach().cpu().float().clone()
                new[0] = row
            else:
                shape = tuple(like.shape)
                # the gguf keeps frequency on the first axis
                turned = self.is_gguf and (name.endswith(".dw.weight") or name == "src_to_2d.weight")
                if value.size != like.numel():
                    raise other
                value = value.reshape(shape[0], shape[1], shape[3], shape[2]).transpose(0, 1, 3, 2) if turned else value.reshape(shape)
                new = torch.from_numpy(np.ascontiguousarray(value)).to(like.dtype)
            if not torch.isfinite(new).all():
                raise TrainerError("bad_voice", f"{os.path.basename(self.path)} is damaged, some of its numbers are broken.")
            out[name] = new
        self.weights = {}
        return out
