# HSVC Trainer

A standalone trainer for [HSVC](https://github.com/IAHispano/HSVC) voices. You give it recordings of one voice, it gives you a voice file. It is based on the training code of HSVC by AI Hispano, rebuilt to be faster and to fit on 6 GB graphics cards.

- Trains on any NVIDIA card with 6 GB of memory or more. Training takes about 2.8 GB of it, preparing the audio about 1 GB.
- One command from a folder of recordings to a finished voice, as a `.pth` for HSVC and a `.gguf` for runo.cpp.
- Stops by itself when the voice no longer improves, judged on recordings it never trained on.
- Can be stopped at any time and picks up where it left off, also after a crash.
- Reports progress as JSON lines, so other apps can run it.

It only trains voices. It has no user interface, and it does not convert audio.

## Before you use it

**Voices made with this are for non-commercial use.** The code is MIT, but the models it starts from are not that simple: part of the audio behind the HSVC base model has non-commercial terms, and the HSPE pitch model may only be used for research and non-commercial evaluation. They are downloaded from their original pages the first time you train, and their terms apply to what you make.

Only train on a voice when the person it belongs to agreed to it.

## Install

You need an NVIDIA card with a current driver and [uv](https://docs.astral.sh/uv/). It runs on Windows and Linux.

```
git clone <this repo>
cd hsvc-trainer
uv sync --extra cu130
```

Pick the option that fits the card:

| Card | Option |
|---|---|
| RTX 20, 30, 40 and 50 series | `cu130` |
| Older cards, such as GTX 10 series or Tesla V100 | `cu126` |

`cu126` also works for the RTX 20, 30 and 40 series, but not for the 50 series.

## Train a voice

```
uv run --no-sync hsvc-trainer train path/to/recordings --name "My voice" --work path/to/work
```

You can pass several files and folders. WAV, FLAC, MP3, OGG, OPUS, M4A, AAC and most other formats work, in any sample rate, mono or stereo. The voice ends up in the `voice` folder inside the work folder.

Around 5 to 10 minutes of clean singing or speech is a good start. Remove music, echo and other voices first. The trainer warns when there is too little audio, or when it is noisy, clipped or dull.

When you convert with the voice in HSVC, turn artifact reduction off (`--no-reduce-artifacts`). It thins out the sound, and voices keep more of their depth without it.

### Presets

| Preset | Most steps | Stops after this many steps without improvement |
|---|---|---|
| `quick` | 500 | 300 |
| `balanced` (default) | 1500 | 600 |
| `best` | 3000 | 900 |

Choose one with `--preset`. Everything behind them can be changed too, `hsvc-trainer train --help` lists it all.

### Stopping and going on

A stopped run still writes the best voice so far. Any of these stops it cleanly:

- create a file called `STOP` in the work folder
- send the line `stop` to its input, when it was started with `--stdin-control`
- press Ctrl+C once

Run the same command again to go on. Add `--fresh` to start over instead. Progress is saved every two minutes, so a crash costs two minutes at most.

### Smaller cards

Cards under 6 GB are turned away unless you add `--ignore-min-memory`. If memory runs out during training, the trainer lowers the batch size and goes on.

## For apps

Every command writes JSON lines to stdout, one object per line, and text for people to stderr. The same lines are kept in `events.jsonl` in the work folder.

```
hsvc-trainer check --models path/to/models
hsvc-trainer download --models path/to/models
hsvc-trainer train <files or folders> --name NAME --work FOLDER --models FOLDER --cache FOLDER --preset balanced --stdin-control
hsvc-trainer export-gguf voice.pth voice.gguf
```

`--models` is where the downloads go and can be shared between runs. An existing HSVC model folder works too. `--cache` holds temporary files and defaults to a folder inside the work folder.

Every line has `event` and `time` (Unix seconds). Numbers that are unknown are `null`. Ignore events and fields you do not know, new ones may be added.

| Event | What it holds |
|---|---|
| `check` | `ok`, `problems` (each with `code` and `message`), `cards` (each with `index`, `name`, `total_mb`, `free_mb`, `precisions`, `precision`, `supported_by_this_install`, `meets_minimum`), `recommended_card`, `downloads`, `download_bytes`, `free_disk_mb` |
| `start` | `name`, `preset`, `steps`, `batch_size`, `precision`, `card`, `work_folder`, `stop_file`, `pid` |
| `progress` | `stage`, `step`, `total`, `percent` of that stage, and usually `seconds_left` |
| `dataset` | `seconds` of usable voice, `clips`, `median_snr_db`, `clipped_seconds`, `dull_percent`, `dropped_clips` |
| `eval` | `step`, `raw_score`, `score` (smoothed, lower is better), `best_score`, `kept_step`, `verdict` (`start`, `improving`, `flat` or `worse`), `steps_without_gain` |
| `warning` | `code`, `message` |
| `error` | `code`, `message`. Always the last line, and the exit code is not 0 |
| `result` | Always the last line of a run that worked, see below |

The stages are `download` (counted in bytes), `prepare` (seconds of audio), `setup`, `train` (steps) and `finish`. A training line looks like this:

```json
{"event": "progress", "time": 1798545124.6, "stage": "train", "step": 1320, "total": 3000, "percent": 44.0, "epoch": 102, "seconds_left": 192.3, "ms_per_step": 109.1, "losses": {"loss_g": 43.2, "loss_d": 0.9, "adv_gen": 1.7, "feat_match": 4.4, "mel": 0.46, "stft_mag": 0.4, "stft_sc": 0.55, "delta": 0.66, "rms": 0.22, "silence": 0.0}, "grad_norms": {"generator": 93.6, "discriminator": 312.7}, "skipped_steps": 0.0, "eval_score": 0.575, "best_score": 0.572, "kept_step": 1100, "memory": {"used_mb": 2592, "peak_mb": 2592, "card_free_mb": 8365, "card_total_mb": 12287}}
```

`mel` is the loss to plot. `loss_g` also holds the part that competes with the discriminator, so it does not fall steadily.

And the last line:

```json
{"event": "result", "status": "stopped_early", "reason": "no_longer_improving", "voice_pth": "...", "voice_gguf": "...", "voice_step": 1100, "steps_done": 1200, "steps_planned": 1500, "score": 0.572, "seconds": 150.2, "can_resume": false, "convert_with": {"reduce_artifacts": false, "pitch": 0}}
```

`status` is `finished`, `stopped_early` (the trainer decided) or `stopped` (someone asked). `reason` for an early stop is `no_longer_improving` or `overtraining`. The voice files are `null` when a run was stopped before training began.

| Error code | Exit code | Meaning |
|---|---|---|
| `bad_arguments` | 2 | Something in the command is wrong |
| `no_gpu` | 10 | No NVIDIA card, or the driver is too old |
| `gpu_too_small` | 11 | Less than 6 GB of memory |
| `gpu_busy` | 12 | Too little of the memory is free right now |
| `gpu_not_supported` | 13 | This install does not cover the card, use the other CUDA option |
| `out_of_memory` | 14 | Memory ran out even with small batches |
| `no_audio`, `audio_too_short` | 20, 21 | No usable voice, or less than 20 seconds of it |
| `download_failed` | 30 | A base model could not be downloaded |
| `disk_full` | 31 | No disk space left |
| `work_folder_busy` | 32 | Another run uses this work folder |
| `training_diverged` | 40 | Training became unstable |
| `internal` | 1 | Anything else, details are on stderr |

Warning codes: `little_audio`, `noisy_audio`, `clipping_audio`, `dull_audio`, `dropped_clips`, `unreadable_file`, `no_early_stop`, `settings_changed`, `bad_checkpoint`, `gpu_busy`, `out_of_memory`, `fp16_unstable`.

## How it decides to stop

About 8% of the audio, in short pieces from all over the recordings, is kept out of training. Every 50 steps the voice rebuilds those pieces and the trainer measures how far off they sound. The score is averaged over the last three checks and compared piece by piece, so one odd check cannot end a run. Training stops when nothing improved for a while, or when the score keeps getting worse. The voice that is kept is the latest one that is as good as the best one.

This is a measurement, not a pair of ears. See the benchmarks for how it did on a real voice.

<!-- benchmarks -->

## Tests

```
uv run --group dev --extra cu130 pytest
```

Set `HSVC_TEST_AUDIO` to a folder of recordings and `HSVC_TRAINER_MODELS` to the model folder to also run the test that really trains, stops, crashes and resumes.

## Credits

- [HSVC](https://github.com/IAHispano/HSVC) by Pascal Aznar and AI Hispano, MIT. The model, losses, discriminator, audio preparation and training recipe in `hsvc_trainer/core` come from there. If you use this in research, cite their paper.
- [HSPE](https://huggingface.co/IAHispano/HSPE), the pitch model, and SpIn v2, the content model, are downloaded from AI Hispano's pages.

The code here is under the [MIT license](LICENSE).
