"""Trains for real, stops, crashes and resumes. Needs a GPU, HSVC_TEST_AUDIO and the base models."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

AUDIO = os.environ.get("HSVC_TEST_AUDIO")
MODELS = os.environ.get("HSVC_TRAINER_MODELS")
pytestmark = pytest.mark.skipif(not (AUDIO and MODELS), reason="set HSVC_TEST_AUDIO and HSVC_TRAINER_MODELS")


def start(work, *extra):
    cmd = [sys.executable, "-m", "hsvc_trainer", "train", AUDIO, "--name", "Test voice", "--work", str(work),
           "--models", MODELS, "--steps", "160", "--eval-every", "20", "--stdin-control", *extra]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8")


def follow(p, act=None, at=0):
    """Reads events until the run ends, and calls ``act`` once training reaches step ``at``."""
    events = []
    # a hung run fails the test instead of blocking it forever
    timer = threading.Timer(150, p.kill)
    timer.daemon = True
    timer.start()
    for line in p.stdout:
        e = json.loads(line)
        events.append(e)
        if act and e["event"] == "progress" and e["stage"] == "train" and e["step"] >= at:
            act()
            act = None
    return p.wait(), events


def resumed(events):
    return next(e["resumed_at_step"] for e in events if e.get("resumed_at_step") is not None)


def test_stop_crash_and_resume(tmp_path):
    work = tmp_path / "work folder é"
    p = start(work)

    def second_run_then_stop():
        code, events = follow(start(work))
        assert code == 32 and events[-1]["code"] == "work_folder_busy"
        p.stdin.write("stop\n")
        p.stdin.flush()

    code, events = follow(p, second_run_then_stop, at=20)
    end = events[-1]
    assert code == 0 and end["event"] == "result" and end["status"] == "stopped" and end["can_resume"]
    assert Path(end["voice_pth"]).is_file() and Path(end["voice_gguf"]).is_file()
    first = end["steps_done"]

    code, events = follow(start(work), lambda: (work / "STOP").write_text(""), at=first + 20)
    assert resumed(events) == first and events[-1]["status"] == "stopped"
    second = events[-1]["steps_done"]
    assert second > first and not (work / "STOP").exists()

    p = start(work)
    code, events = follow(p, p.kill, at=second + 1)
    assert code != 0 and events[-1]["event"] != "result"

    code, events = follow(start(work))
    end = events[-1]
    assert resumed(events) == second
    assert code == 0 and end["status"] == "finished" and end["steps_done"] == 160
    assert not (work / "voice" / "Test voice.pth.tmp").exists()

    # going on from that voice, stopped halfway and continued
    voice, further = end["voice_gguf"], tmp_path / "further"
    p = start(further, "--from-voice", voice)
    code, events = follow(p, lambda: (further / "STOP").write_text(""), at=40)
    first, end = events[0], events[-1]
    assert code == 0 and first["from_voice"] and end["status"] == "stopped"
    began = next(e["raw_score"] for e in events if e["event"] == "eval" and e["step"] == 0)
    assert end["start_score"] == began and end["improved"] == bool(end["voice_pth"])
    middle = end["steps_done"]

    code, events = follow(start(further, "--from-voice", voice))
    end = events[-1]
    assert resumed(events) == middle and end["steps_done"] == 160 and end["start_score"] == began
    assert end["improved"] == bool(end["voice_gguf"]) and (not end["improved"] or end["score"] < began)
