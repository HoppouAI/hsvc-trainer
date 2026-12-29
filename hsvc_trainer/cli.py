"""Command line: train, check, download and export."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

from hsvc_trainer import __version__
from hsvc_trainer.events import FORMAT_VERSION, Reporter, TrainerError


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise TrainerError("bad_arguments", message)


def default_models() -> str:
    return os.environ.get("HSVC_TRAINER_MODELS") or os.path.join(os.path.expanduser("~"), ".cache", "hsvc-trainer", "models")


def build_parser() -> argparse.ArgumentParser:
    p = Parser(prog="hsvc-trainer", description="Train HSVC voices from recordings.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)

    t = sub.add_parser("train", help="recordings in, a voice out")
    t.add_argument("inputs", nargs="+", help="audio files or folders")
    t.add_argument("--name", required=True, help="name of the voice")
    t.add_argument("--work", required=True, help="folder for everything this run writes")
    t.add_argument("--models", default=default_models(), help="folder for the downloaded base models")
    t.add_argument("--cache", help="folder for temporary files and caches (default: inside the work folder)")
    t.add_argument("--preset", default="balanced", help="quick, balanced or best")
    t.add_argument("--stop-file", help="training stops cleanly once this file exists (default: STOP in the work folder)")
    t.add_argument("--stdin-control", action="store_true", help="also stop when a line saying stop arrives on stdin")
    t.add_argument("--fresh", action="store_true", help="ignore saved progress and start over")
    t.add_argument("--from-voice", default="", metavar="FILE", help="go on from a finished .pth or .gguf voice instead of the base model")
    t.add_argument("--from-speaker", type=int, default=0, help="which singer of that voice, counted from 0")
    t.add_argument("--no-gguf", action="store_true", help="only write the .pth voice")
    a = t.add_argument_group("advanced")
    a.add_argument("--gpu", type=int, help="card number as nvidia-smi shows it (default: the one with most free memory)")
    a.add_argument("--ignore-min-memory", action="store_true", help="try even when the card has less than 6 GB")
    a.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    a.add_argument("--steps", type=int, default=0, help="most training steps to run")
    a.add_argument("--batch-size", type=int, default=6)
    a.add_argument("--lr-scale", type=float, default=1.0, help="multiplies every learning rate")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--holdout-percent", type=float, default=8.0, help="share of the audio kept back to judge the voice")
    a.add_argument("--eval-every", type=int, default=50, help="steps between checks on the held back audio")
    a.add_argument("--patience", type=int, default=0, help="steps without improvement before stopping")
    a.add_argument("--no-early-stop", action="store_true", help="run every step, the best checkpoint is still the one kept")
    a.add_argument("--snapshot-every", type=int, default=0, help="also save a playable voice every this many steps")
    a.add_argument("--memory-cap-mb", type=int, default=0, help="never let training use more card memory than this")
    a.add_argument("--workers", type=int, default=0, help="processor threads for preparing audio")
    a.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a value of the training recipe")

    c = sub.add_parser("check", help="print what this computer can do as JSON")
    c.add_argument("--models", default=default_models())
    c.add_argument("--work")

    d = sub.add_parser("download", help="fetch the base models ahead of time")
    d.add_argument("--models", default=default_models())

    e = sub.add_parser("export-gguf", help="turn a .pth voice into a gguf for runo.cpp")
    e.add_argument("voice")
    e.add_argument("output")
    e.add_argument("--name")
    return p


def _overrides(pairs) -> dict:
    from hsvc_trainer.networks import recipe

    known, out = recipe(), {}
    for pair in pairs:
        key, _, text = pair.partition("=")
        if key not in known:
            raise TrainerError("bad_arguments", f"The recipe has no value called {key}.")
        try:
            out[key] = json.loads(text)
        except ValueError:
            raise TrainerError("bad_arguments", f"{text} is not a number or list.") from None
    return out


def _train(args, report: Reporter) -> None:
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    cache = os.path.abspath(args.cache or os.path.join(work, "cache"))
    os.makedirs(cache, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR", "TORCH_HOME", "XDG_CACHE_HOME"):
        os.environ[name] = cache

    from hsvc_trainer.control import StopControl
    from hsvc_trainer.trainer import Settings, Trainer, WorkLock

    lock = WorkLock(os.path.join(work, "run.lock"))
    try:
        report.log_to(os.path.join(work, "events.jsonl"))
        control = StopControl(os.path.abspath(args.stop_file or os.path.join(work, "STOP")), args.stdin_control)
        settings = Settings(
            name=args.name, inputs=args.inputs, work=work, models=args.models, preset=args.preset, steps=args.steps,
            batch_size=max(1, args.batch_size), lr_scale=args.lr_scale, seed=args.seed, holdout_percent=args.holdout_percent,
            eval_every=max(1, args.eval_every), patience=args.patience, early_stop=not args.no_early_stop,
            precision=args.precision, gpu=args.gpu, ignore_minimum=args.ignore_min_memory, memory_cap_mb=args.memory_cap_mb,
            snapshot_every=args.snapshot_every, gguf=not args.no_gguf, fresh=args.fresh, workers=args.workers,
            recipe=_overrides(args.set), from_voice=os.path.abspath(args.from_voice) if args.from_voice else "",
            from_speaker=args.from_speaker,
        )
        report.emit("result", **Trainer(settings, report, control).run())
    finally:
        lock.close()


def _download(args, report: Reporter) -> None:
    from hsvc_trainer.hub import ModelStore

    store = ModelStore(args.models)
    for asset in store.missing():
        store.fetch(asset.key, lambda have, total: report.progress("download", have, total, note=asset.path, file=asset.path))
    report.emit("result", status="finished", models_folder=str(store.folder))


def main() -> int:
    # windows consoles default to a code page that cannot print every file name
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    report = Reporter()
    try:
        args = build_parser().parse_args()
        if args.command == "train":
            _train(args, report)
        elif args.command == "check":
            from hsvc_trainer.hardware import check_report
            from hsvc_trainer.hub import ModelStore

            report.emit("check", format=FORMAT_VERSION, version=__version__, **check_report(ModelStore(args.models), args.work))
        elif args.command == "download":
            _download(args, report)
        else:
            from hsvc_trainer.gguf_export import convert_voice

            convert_voice(args.voice, args.output, args.name)
            report.emit("result", status="finished", voice_gguf=os.path.abspath(args.output))
        return 0
    except TrainerError as exc:
        report.note(f"error: {exc.message}")
        report.emit("error", code=exc.code, message=exc.message)
        return exc.exit_code
    except KeyboardInterrupt:
        report.emit("error", code="interrupted", message="Stopped before it could finish.")
        return 130
    except Exception as exc:
        traceback.print_exc()
        code, text = "internal", f"Something went wrong: {exc}"
        if type(exc).__name__ == "OutOfMemoryError":
            code, text = "out_of_memory", "The graphics card ran out of memory. Close other apps that use it."
        elif getattr(exc, "errno", None) == 28:
            code, text = "disk_full", "The disk is full."
        failure = TrainerError(code, text)
        report.emit("error", code=code, message=text)
        return failure.exit_code


if __name__ == "__main__":
    sys.exit(main())
