# HSVC Trainer

A standalone trainer for [HSVC](https://github.com/IAHispano/HSVC) voices. You give it recordings of one voice, it gives you a voice file. It is based on the training code of HSVC by AI Hispano, rebuilt to be faster and to fit on 6 GB graphics cards.

- Trains on any NVIDIA card with 6 GB of memory or more. Training takes about 2.8 GB of it, preparing the audio about 1 GB.
- One command from a folder of recordings to a finished voice, as a `.pth` for HSVC and a `.gguf` for runo.cpp.
- Stops by itself when the voice no longer improves, judged on recordings it never trained on.
- Can be stopped at any time and picks up where it left off, also after a crash.
- Reports progress as JSON lines, so other apps can run it.

It only trains voices. It has no user interface, and it does not convert audio.

If you would rather click buttons, [Runo](https://github.com/HoppouAI/Runo) can train voices with this. In newer versions it is an optional install in the settings, under Voice conversion. The `.gguf` voices run in [runo.cpp](https://github.com/HoppouAI/runo.cpp).

## Before you use it

**Voices made with this are for non-commercial use.** The code is MIT, but part of the audio behind the HSVC base model has non-commercial terms, and every voice starts from that model. The models are downloaded the first time you train, and their terms apply to what you make.

Only train on a voice when the person it belongs to agreed to it.

## Install

You need an NVIDIA card with a current driver and [uv](https://docs.astral.sh/uv/). It runs on Windows and Linux.

```
git clone https://github.com/HoppouAI/hsvc-trainer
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
| `quick` | 1500 | 600 |
| `balanced` (default) | 3000 | 1200 |
| `best` | 6000 | 2400 |

A run also stops earlier when the score clearly keeps getting worse.

Choose one with `--preset`. Everything behind them can be changed too, `hsvc-trainer train --help` lists it all.

### Stopping and going on

A stopped run still writes the best voice so far. Any of these stops it cleanly:

- create a file called `STOP` in the work folder
- send the line `stop` to its input, when it was started with `--stdin-control`
- press Ctrl+C once

Run the same command again to go on. Add `--fresh` to start over instead. Progress is saved every two minutes, so a crash costs two minutes at most.

### Training a finished voice further

```
uv run --no-sync hsvc-trainer train path/to/recordings --name "My voice" --work path/to/new/work --from-voice "My voice.gguf"
```

This goes on from a `.pth` or `.gguf` voice instead of the base model, with the same recordings or new ones. For a file with several singers, `--from-speaker` picks one, counted from 0. The old voice is the one to beat: it is scored first, and a new voice is only written when it is clearly better on the held back audio. If it never is, `improved` in the last line is `false` and there are no voice files, so keep the old one. With too little audio to hold some back, nothing can be compared: the new voice is written and `improved` is `null`.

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
| `start` | `name`, `preset`, `steps`, `batch_size`, `precision`, `card`, `work_folder`, `stop_file`, `pid`, `from_voice` |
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
{"event": "result", "status": "stopped_early", "reason": "no_longer_improving", "voice_pth": "...", "voice_gguf": "...", "voice_step": 1100, "steps_done": 1900, "steps_planned": 3000, "score": 0.572, "seconds": 237.8, "can_resume": false, "convert_with": {"reduce_artifacts": false, "pitch": 0}}
```

`status` is `finished`, `stopped_early` (the trainer decided) or `stopped` (someone asked). `reason` for an early stop is `no_longer_improving` or `overtraining`. The voice files are `null` when a run was stopped before training began, or when `--from-voice` did not lead to a better voice.

`improved` and `start_score` belong to `--from-voice` and are `null` in other runs. `start_score` is the old voice on the held back audio, compare it with `score`.

| Error code | Exit code | Meaning |
|---|---|---|
| `bad_arguments` | 2 | Something in the command is wrong |
| `no_gpu` | 10 | No NVIDIA card, or the driver is too old |
| `gpu_too_small` | 11 | Less than 6 GB of memory |
| `gpu_busy` | 12 | Too little of the memory is free right now |
| `gpu_not_supported` | 13 | This install does not cover the card, use the other CUDA option |
| `out_of_memory` | 14 | Memory ran out even with small batches |
| `no_audio`, `audio_too_short` | 20, 21 | No usable voice, or less than 20 seconds of it |
| `bad_voice` | 22 | The file for `--from-voice` is missing, damaged or not a voice this trainer can use |
| `download_failed` | 30 | A base model could not be downloaded |
| `disk_full` | 31 | No disk space left |
| `work_folder_busy` | 32 | Another run uses this work folder |
| `training_diverged` | 40 | Training became unstable |
| `internal` | 1 | Anything else, details are on stderr |

Warning codes: `little_audio`, `noisy_audio`, `clipping_audio`, `dull_audio`, `dropped_clips`, `unreadable_file`, `no_early_stop`, `settings_changed`, `bad_checkpoint`, `gpu_busy`, `out_of_memory`, `fp16_unstable`.

## How it decides to stop

About 8% of the audio, in short pieces from all over the recordings, is kept out of training. Every 50 steps the voice rebuilds those pieces and the trainer measures how far off they sound. The score is averaged over the last three checks and compared piece by piece, so one odd check cannot end a run. Training stops when nothing improved for a while, or when the score keeps getting worse. The voice that is kept is the latest one that is as good as the best one.

This is a measurement, not a pair of ears. See the benchmarks for how it did on a real voice.

## Benchmarks

All on the same recording, 7 minutes 53 seconds of one voice, with 6 clips per step. That is a single voice, so yours may behave differently. They were measured with version 0.1.0, which found the pitch with HSPE instead of RMVPE. Its presets were also shorter: 500, 1500 and 3000 steps, stopping after 300, 600 and 900 steps without improvement.

| Card | Precision | Time per step | Card memory while training |
|---|---|---|---|
| RTX 3080, HSVC 5.2.1 | bf16 | 505 ms | not measured |
| RTX 3080, HSVC 5.2.1 with our earlier speedups | bf16 | 97 to 104 ms | 4.9 GB |
| RTX 3080 | bf16 | 107 to 129 ms | 2.8 GB |
| Tesla V100 | fp16 | 149 to 163 ms | 2.9 GB |
| Tesla V100 | fp32 | 208 to 221 ms | 3.4 GB |
| Tesla V100 | bf16 (emulated) | 863 ms | 2.4 GB |

The higher times are whole runs with the checks and saving included. Preparing the audio takes 0.8 GB, HSVC 5.2.1 went up to about 10 GB there. The V100 has no bf16 hardware, so the trainer picks fp16 for it.

| Preset on the RTX 3080 | Steps done | Whole run |
|---|---|---|
| `quick` | 500 | 1:31 |
| `balanced` | 1450, stopped early | 3:23 |
| `best` | 1650, stopped early | 3:26 |

These ran with PyTorch limited to 3 GB. That is how the 6 GB claim was tested, not on a real 6 GB card. They were also timed before a small change to which audio is held back, which moves the stopping point a little.

**Quality.** Two test clips were converted with voices from this trainer and from HSVC 5.2.1 with our earlier speedups. A speaker recognition model rated how close they are to the real voice. At every step count from 375 to 3000 the two were within 0.015 of each other. fp16 and fp32 on the V100 were within 0.005.

**Stopping.** On the full recording the held back score was lowest around step 850 and then slowly got worse. The trainer keeps step 1200 there. With three different seeds, `balanced` stopped after 1100, 1250 and 1300 steps. On only 90 seconds of audio the score got worse from step 200, and the same rules applied to that run would stop at step 750 and keep step 350.

The speaker recognition rating did not drop in those later steps, not even on the 90 seconds. So the detector mostly saves time, and nobody has confirmed by ear that it picks the better voice. It was tuned on this one voice.

## Tests

```
uv run --group dev --extra cu130 pytest
```

Set `HSVC_TEST_AUDIO` to a folder of recordings and `HSVC_TRAINER_MODELS` to the model folder to also run the test that really trains, stops, crashes and resumes.

## Credits

| What | By | License | Used for |
|---|---|---|---|
| [HSVC](https://github.com/IAHispano/HSVC) | Pascal Aznar, AI Hispano | MIT | The model, losses, discriminator, audio preparation and training recipe in `hsvc_trainer/core` |
| [HSVC base model](https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M) | AI Hispano | Marked MIT, trained partly on non-commercial recordings | What every voice starts from, downloaded |
| [RMVPE](https://github.com/Dream-High/RMVPE) | Haojie Wei and others, weights from the [RVC project](https://huggingface.co/lj1995/VoiceConversionWebUI) | Apache-2.0 code, weights marked MIT | Finds the pitch, downloaded from AI Hispano's Applio page |
| [SpIn v2](https://huggingface.co/dr87/spinv2_rvc) | dr87, after [SPIN](https://github.com/vectominist/spin) by its authors | MIT | Finds what is being said, downloaded from AI Hispano's Applio page |
| [runo.cpp](https://github.com/HoppouAI/runo.cpp) | HoppouAI | AGPL-3.0, this part is released here under MIT | Writing the `.gguf` file |

If you use this in research, cite the HSVC paper.

The code here is under the [MIT license](LICENSE). No model weights are included.
