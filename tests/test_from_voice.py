"""Going on from a finished voice: reading it back, and never handing over a worse one."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from hsvc_trainer.core.model import HSVCConfig, HSVCGenerator
from hsvc_trainer.detector import OvertrainingDetector
from hsvc_trainer.events import TrainerError
from hsvc_trainer.gguf_export import convert_voice
from hsvc_trainer.voice_file import TABLES, StartVoice

SMALL = dict(hidden_dim=64, n_enc_layers=2, n_dec_1d_layers=1, n_spec_2d_layers=1, spec_2d_channels=16, spec_2d_causal_norm=True)
INDEX = {"vectors_fp16": torch.zeros(4, 8).half()}


def model(seed, speakers, **changes):
    torch.manual_seed(seed)
    m = HSVCGenerator(HSVCConfig(num_speakers=speakers, **{**SMALL, **changes}))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return m


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    folder = tmp_path_factory.mktemp("voice")
    made = model(1, 2)
    made.export_package(str(folder / "v.pth"), speaker_map={"a": 0, "b": 1}, metadata={"epoch": 7, "step": 90}, feature_index=INDEX)
    convert_voice(str(folder / "v.pth"), str(folder / "v.gguf"))
    return folder, made.state_dict()


@pytest.mark.parametrize("kind", ["pth", "gguf"])
@pytest.mark.parametrize("speaker", [0, 1])
def test_a_voice_comes_back_the_same(voice, kind, speaker):
    folder, want = voice
    base = model(2, 5)
    v = StartVoice(str(folder / f"v.{kind}"), speaker)
    got = v.fit(base.state_dict(), base.config)
    assert (v.epoch, v.step) == (7, 90)
    assert got.keys() == want.keys()
    for name, value in got.items():
        if name in TABLES:
            assert torch.equal(value[0], want[name][speaker]) and torch.equal(value[1:], base.state_dict()[name][1:])
        else:
            # big weights are stored in half precision in a gguf
            assert torch.allclose(value, want[name], rtol=1e-3, atol=1e-6), name
    base.load_state_dict(got)


def test_files_that_cannot_be_used_say_so(voice, tmp_path):
    folder, _ = voice
    (tmp_path / "text.gguf").write_text("hello")
    (tmp_path / "cut.gguf").write_bytes((folder / "v.gguf").read_bytes()[:5000])
    torch.save({"weight": {}, "config": [1], "f0": 1}, tmp_path / "rvc.pth")
    other = model(3, 1, hidden_dim=32)

    def wrong_size():
        StartVoice(str(folder / "v.gguf")).fit(other.state_dict(), other.config)

    tries = [lambda n=n: StartVoice(str(tmp_path / n)) for n in ("missing.pth", "text.gguf", "cut.gguf", "rvc.pth")]
    for attempt in [*tries, wrong_size, lambda: StartVoice(str(folder / "v.pth"), 2), lambda: StartVoice(str(folder / "v.gguf"), -1)]:
        with pytest.raises(TrainerError) as e:
            attempt()
        assert e.value.code == "bad_voice" and e.value.exit_code == 22


def follow(curve, noise=0.0, steps=1500):
    rng = np.random.default_rng(5)
    level = rng.uniform(0.8, 1.2, 8)
    d = OvertrainingDetector(600, 300)
    d.start_from(level)
    kept = []
    for step in range(50, steps + 1, 50):
        out = d.add(step, level * curve(step) + rng.normal(0, noise, 8))
        kept += [step] * out["keep"]
        if out["stop"]:
            break
    return kept, out, d


def test_a_voice_that_only_gets_worse_is_never_kept():
    kept, out, _ = follow(lambda s: 1.0 + s / 5000, noise=0.002)
    assert not kept and out["stop"] == "overtraining" and out["kept_step"] == 0


def test_no_real_change_is_not_called_better():
    kept, out, _ = follow(lambda s: 0.999)
    assert not kept and out["stop"] == "no_longer_improving"


def test_a_better_voice_is_kept_even_after_a_rough_start():
    kept, _, d = follow(lambda s: 1.0 + 0.03 * np.exp(-s / 100) - 0.05 * min(1.0, s / 600), noise=0.002)
    assert kept and kept[0] > 50 and d.best_score < float(np.mean(d.start))


@pytest.mark.parametrize("steps,held,best,improved,writes", [
    (0, True, False, False, False), (400, True, False, False, False), (400, True, True, True, True), (400, False, False, None, True),
])
def test_only_a_better_voice_is_handed_over(tmp_path, monkeypatch, steps, held, best, improved, writes):
    from hsvc_trainer.control import StopControl
    from hsvc_trainer.events import Reporter
    from hsvc_trainer.trainer import Settings, Trainer

    s = Settings(name="v", inputs=[], work=str(tmp_path), models=str(tmp_path), gguf=False, from_voice="old.gguf")
    t = Trainer(s, Reporter(), StopControl(str(tmp_path / "STOP")))
    t.voice, t.step, t.card, t.precision = object(), steps, {"name": "card"}, "fp32"
    t.start_score = 0.5 if held and steps else None
    t.best = {"step": 300, "weights": {}} if best else None
    t.last_eval = {"best_score": 0.4 if best else 0.499}
    written = []
    monkeypatch.setattr(t, "_export", lambda path, weights, step: written.append(step))
    out = t._finish("stopped", "")
    assert out["improved"] is improved and bool(written) == writes == bool(out["voice_pth"])
    if improved is False:
        assert out["score"] == out["start_score"]


def test_a_bad_voice_is_reported_before_anything_else(tmp_path):
    p = subprocess.run([sys.executable, "-m", "hsvc_trainer", "train", "x", "--name", "v", "--work", str(tmp_path / "w"),
                        "--models", str(tmp_path), "--from-voice", str(tmp_path / "none.gguf")], capture_output=True, encoding="utf-8")
    assert p.returncode == 22 and json.loads(p.stdout.splitlines()[-1])["code"] == "bad_voice"


def test_the_starting_score_survives_a_restart():
    _, _, a = follow(lambda s: 0.98, steps=150)
    b = OvertrainingDetector(600, 300)
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert a.start == b.start and a.add(200, [0.9] * 8) == b.add(200, [0.9] * 8)
