"""Everything around the training step: decoding, packing, batches, the detector, stopping and progress lines."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from hsvc_trainer import audio_files
from hsvc_trainer.control import StopControl, StopRequested
from hsvc_trainer.data import Batches, Pack, split_holdout
from hsvc_trainer.detector import OvertrainingDetector
from hsvc_trainer.events import TrainerError
from hsvc_trainer.prepare import CONTENT_DIM, HOP, PackWriter, quantize_content, summarize


def tone(seconds, sr, hz=220.0):
    return 0.3 * np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr).astype(np.float32)


def fill(folder, key="k", clips=20, frames=200, commit=True):
    rng = np.random.default_rng(0)
    pack = PackWriter(str(folder), key)
    for i in range(clips):
        content, scale = quantize_content(rng.normal(size=(frames // 2, CONTENT_DIM)).astype(np.float32))
        pack.add({"file": 0, "quality": 1.0}, {
            "audio": np.full(frames * HOP, 0.01 * (i + 1), dtype=np.float32), "content": content, "scale": scale,
            "f0": np.full(frames, 100.0 + i), "vuv": np.ones(frames), "energy": np.full(frames, -20.0), "hf_energy": np.full(frames, -30.0),
        })
    if commit:
        pack.commit((0, 0), {"seconds": 40.0, "clips": [], "dropped": 0, "clipping_per_min": 0.0})
    pack.close()
    return pack


@pytest.mark.parametrize("name,kind", [("a.wav", {"subtype": "PCM_24"}), ("a.flac", {}), ("a.ogg", {}), ("a.mp3", {})])
@pytest.mark.parametrize("sr", [22050, 44100])
def test_common_formats_come_back_the_right_length(tmp_path, name, kind, sr):
    path = tmp_path / name
    sf.write(path, np.stack([tone(3, sr)] * 2, axis=1), sr, **kind)
    x, rate = next(audio_files.read_blocks(str(path)))
    assert rate == sr
    assert abs(len(x) / sr - 3.0) < 0.1
    assert abs(np.abs(x[sr : 2 * sr]).max() - 0.3) < 0.03


def test_m4a_is_read_without_ffmpeg_installed(tmp_path):
    import av

    path = str(tmp_path / "a.m4a")
    with av.open(path, "w") as box:
        stream = box.add_stream("aac", rate=44100, layout="stereo")
        x = np.stack([tone(3, 44100)] * 2)
        frame = av.AudioFrame.from_ndarray(x, format="fltp", layout="stereo")
        frame.sample_rate = 44100
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            box.mux(packet)
    x, rate = next(audio_files.read_blocks(path))
    assert abs(len(x) / rate - 3.0) < 0.1
    assert abs(np.abs(x[rate : 2 * rate]).max() - 0.3) < 0.03
    assert abs(audio_files.duration(path) - 3.0) < 0.1


def test_long_files_come_in_blocks_and_nothing_is_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_files, "BLOCK_SEC", 100.0)
    path = tmp_path / "long.wav"
    x = tone(400, 8000)
    x[95 * 8000 : 96 * 8000] = 0.0
    sf.write(path, x, 8000, subtype="FLOAT")
    blocks = [b for b, _ in audio_files.read_blocks(str(path))]
    assert len(blocks) > 2
    assert 95 <= len(blocks[0]) / 8000 <= 96
    np.testing.assert_array_equal(np.concatenate(blocks), x)


def test_out_of_phase_stereo_does_not_vanish(tmp_path):
    path = tmp_path / "phase.wav"
    x = tone(2, 16000)
    sf.write(path, np.stack([x, -x], axis=1), 16000, subtype="FLOAT")
    assert np.abs(next(audio_files.read_blocks(str(path)))[0]).max() > 0.2


def test_clipping_is_seen_even_after_the_file_was_turned_down():
    x = tone(60, 16000)
    assert audio_files.clipping_per_minute(np.clip(x, -0.2, 0.2) * 0.5, 16000) > 100
    noise = np.random.default_rng(0).normal(size=16000 * 60).astype(np.float32) * 0.1
    assert audio_files.clipping_per_minute(noise, 16000) == 0


def test_pack_drops_what_a_crash_left_half_written(tmp_path):
    fill(tmp_path / "p")
    fill(tmp_path / "p", commit=False)
    assert (tmp_path / "p" / "f0.bin").stat().st_size == 40 * 200 * 4
    again = PackWriter(str(tmp_path / "p"), "k")
    again.close()
    pack = Pack(str(tmp_path / "p"))
    assert (0, 0) in again.done and len(pack.clips) == 20
    assert len(pack.data["f0"]) == 20 * 200
    # windows will not shrink a file that is still mapped
    del pack
    PackWriter(str(tmp_path / "p"), "other files now").close()
    assert (tmp_path / "p" / "f0.bin").stat().st_size == 0


def test_batches_depend_only_on_the_step(tmp_path):
    fill(tmp_path / "p")
    pack = Pack(str(tmp_path / "p"))
    make = lambda: Batches(pack, [200] * 20, 6, 80, 7, 0.5, 3.0)
    a, b = make(), make()
    a(0), a(1)
    (x, r1), (y, r2) = a(9), b(9)
    assert all(np.array_equal(p, q) for p, q in zip(x, y)) and r1.random() == r2.random()
    assert [tuple(t.shape) for t in x] == [(6, 80, 768), *[(6, 80)] * 4, (6, 1, 80 * HOP), (6,)]


def test_holdout_is_spread_out_and_never_trained_on(tmp_path):
    fill(tmp_path / "p", clips=40, frames=600)
    pack = Pack(str(tmp_path / "p"))
    usable, held = split_holdout(pack, 8.0)
    assert held[0][0] < 10 and held[-1][0] > 30 and len(held) >= 5
    assert all(usable[i] < start and start + count <= 600 for i, start, count in held)
    assert 0.06 < sum(h[2] for h in held) / 24000 < 0.10
    assert split_holdout(pack, 0.0) == ([600] * 40, [])


def test_little_audio_only_gives_up_a_small_part(tmp_path):
    fill(tmp_path / "p", clips=9, frames=600)
    usable, held = split_holdout(Pack(str(tmp_path / "p")), 8.0)
    assert len(held) == 3 and sum(usable) > 0.85 * 5400


@pytest.mark.skipif(not os.environ.get("HSVC_TRAINER_MODELS"), reason="set HSVC_TRAINER_MODELS")
def test_pitch_is_right_and_silence_has_none():
    from hsvc_trainer.core.rmvpe import RMVPE
    from hsvc_trainer.hub import ModelStore

    model = RMVPE.load(str(ModelStore(os.environ["HSVC_TRAINER_MODELS"]).path("pitch")))
    voice = sum(tone(2, 16000, 180.0 * k) / k for k in range(1, 20))
    f0, conf = model.infer_100hz(np.concatenate([voice, np.zeros(32000, np.float32)]), 400)
    assert len(f0) == len(conf) == 400
    assert abs(np.median(f0[20:180]) - 180.0) < 2.0 and conf[20:180].min() > 0.3
    assert (f0[230:] == 0).all() and conf[230:].max() < 0.1
    # the shortest clip that is kept, and one frame more than the audio has
    assert len(model.infer_100hz(voice[: 20 * 160], 22)[0]) == 22


def run_detector(curve, noise=0.0, clips=10, **kw):
    rng = np.random.default_rng(3)
    d = OvertrainingDetector(**{"patience_steps": 600, "min_steps": 300, **kw})
    level = rng.uniform(0.8, 1.2, clips)
    for step in range(50, 6001, 50):
        out = d.add(step, level * curve(step) + rng.normal(0, noise, clips))
        if out["stop"]:
            return step, out["stop"], d
    return None, "", d


def test_detector_lets_a_voice_that_still_improves_run():
    assert run_detector(lambda s: 1.0 - 0.08 * s / 1000, noise=0.005)[0] is None


def test_detector_stops_on_a_plateau():
    step, why, d = run_detector(lambda s: 0.5 + 0.5 * np.exp(-s / 200), noise=0.003)
    assert why == "no_longer_improving" and 1000 < step < 2600


def test_detector_catches_overtraining_and_keeps_the_low_point():
    step, why, d = run_detector(lambda s: 0.5 + abs(s - 1000) / 5000, noise=0.002)
    assert why == "overtraining" and 1000 < step < 1800
    assert 900 <= d.best_step <= d.kept_step <= 1250


def test_one_bad_check_does_not_stop_the_run():
    d = OvertrainingDetector(600, 300)
    for step in range(50, 1001, 50):
        out = d.add(step, np.full(8, 1.0 - step / 5000 + (0.3 if step == 500 else 0.0)))
        assert not out["stop"]


def test_detector_survives_a_restart():
    a, b = OvertrainingDetector(600, 300), OvertrainingDetector(600, 300)
    for step in (50, 100, 150):
        a.add(step, [1.0 / step, 2.0 / step])
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert a.add(200, [0.1, 0.2]) == b.add(200, [0.1, 0.2])


def test_stop_file_stops_once_and_old_ones_are_ignored(tmp_path):
    path = tmp_path / "STOP"
    path.write_text("")
    control = StopControl(str(path))
    control.check()
    path.write_text("")
    with pytest.raises(StopRequested):
        control.check()
    control.clear()
    assert not path.exists()


def test_warnings_and_errors_about_the_recordings():
    clip = {"seconds": 5.0, "snr": 10.0, "bandwidth": 6000.0, "quality": 0.5}
    stats = [{"seconds": 60.0, "clips": [clip] * 10, "dropped": 2, "clipping_per_min": 50.0}]
    codes = {w["code"] for w in summarize(stats)["warnings"]}
    assert codes == {"little_audio", "noisy_audio", "clipping_audio", "dull_audio", "dropped_clips"}
    with pytest.raises(TrainerError) as e:
        summarize([{**stats[0], "clips": [clip]}])
    assert e.value.code == "audio_too_short"


def run_cli(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-m", "hsvc_trainer", *args], capture_output=True, encoding="utf-8", env=env)
    return p.returncode, [json.loads(line) for line in p.stdout.splitlines()]


def test_mistakes_come_back_as_json_with_a_code(tmp_path):
    code, lines = run_cli("train", "nothing_here")
    assert code == 2 and lines[-1]["event"] == "error" and lines[-1]["code"] == "bad_arguments"
    code, lines = run_cli("check", "--models", str(tmp_path / "m"))
    assert code == 0 and lines[0]["event"] == "check" and len(lines[0]["downloads"]) == 4
