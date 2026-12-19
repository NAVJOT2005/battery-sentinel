# Battery Sentinel

[![CI](https://github.com/NAVJOT2005/battery-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/NAVJOT2005/battery-sentinel/actions/workflows/ci.yml)

Battery Sentinel is a two-tier vision system for a waste conveyor. It finds
lithium batteries and battery-containing items (vapes, singing cards, toys,
earbud cases, power banks), says **inspect** when it cannot tell, and publishes
its own accuracy from a committed evaluation report.

Theme Track: waste reduction, sorting and recycling. The waste problem is the
point. Crushed batteries start fires in collection vehicles and sorting plants.

**Status: P3 verifier.** The eval harness, detector adapter, Tier-1 tracker,
live/replay commands, capture and prelabel tools, and the Tier-2 verifier
(prompt, provider router, breaker, cache, non-blocking worker queue, fixture
replay, `bench-providers`) exist. The live detector is a zero-shot YOLO-World
placeholder behind the detector interface; trained weights drop in through
config. Own capture is not done yet, so the repository has a public external
proxy baseline only. That baseline is not a claim about own-capture accuracy.
No live provider numbers exist yet: keys were rejected and model env vars were
blank on 19 December 2026. Known limits are in `LIMITATIONS.md`.

## Install (Python 3.11)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.lock          # Windows
.venv/Scripts/python -m pip install -e . --no-deps
# .venv/bin/python ... for Linux / macOS
```

Use Python 3.11 for everything: lockfile, CI, local tests and the vision env.
The vision env for live commands:

```bash
python -m venv .venv-vision
.venv-vision/Scripts/python -m pip install -r requirements.lock
.venv-vision/Scripts/python -m pip install torch==2.9.1+cpu torchvision==0.24.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
.venv-vision/Scripts/python -m pip install ultralytics opencv-python \
  "git+https://github.com/ultralytics/CLIP.git"
.venv-vision/Scripts/python -m pip install -e . --no-deps
```

Tests and CI do not need the vision extra or a model download.

## Run

```bash
sentinel config-check -c configs/default.yaml
sentinel sources run -c configs/default.yaml
sentinel eval --help
```

`config-check` validates the config and prints the resolved settings. Every CLI
startup prints which providers have a key present and which model env var is set
or unset. It never prints a value.

Live Tier 1 (zero-shot placeholder, CPU):

```bash
# Run the configured source (webcam, video or folder)
sentinel live run -c configs/live_zeroshot.yaml \
  --out-video runs/live.mp4 --out-events runs/live_alerts.jsonl

# Deterministic replay of a recorded capture session
sentinel live replay --session-dir data/captures/<session> \
  -c configs/live_zeroshot.yaml --out-dir runs/replay/<session>
```

Replay writes `alerts.jsonl`, `summary.json` and `annotated.mp4`. Two replays of
the same session give byte-identical `alerts.jsonl` and `summary.json`.
One track gives at most one alert. To use trained weights, set
`detector.kind: yolo` and `detector.model: data/weights/baseline_nano.pt` in a
config. No code change is needed.

Speed knobs in config: `live.stride` (process every Nth frame),
`live.imgsz` (detector input size) and `live.max_queue` (verifier queue bound).
Measured CPU speed for the placeholder YOLO-World-s is in
`eval/reports/live_speed_v0.json`. Tracker motion results at measured FPS are in
`eval/reports/tracker_motion_v0.json` (synthetic, perfect detector).

Tier 2 verifier:

```bash
# Send fixed crops to every configured provider (live calls, uses .env)
sentinel bench-providers -c configs/default.yaml \
  --out eval/reports/bench_providers_v0.json \
  --markdown eval/reports/bench_providers_v0.md
```

The bench uses battery crops from the public dataset plus up to 15 phone photos
from `samples/bench_own/` (gitignored). It reports latency, time-to-verdict,
schema-valid rate, error rate and 429 rate only. It never reports accuracy from
proxy crops. Set the model env vars and keys in `.env` first. With
`verify.enabled: true`, inspect-band tracks in `live run`/`live replay` raise a
provisional `inspect` at once and update when a verdict arrives, off the frame
loop. Tests and CI use fake providers and recorded fixtures only.

Only crops are sent, never full frames. Free-tier Gemini may use inputs to
improve Google products; do not send sensitive images.

## Capture, prelabel and training

```bash
# New session folder: data/captures/<session>/{images,capture.json}
python scripts/capture.py new-session --session session_2026_12_17_a

# Phone video to frames at 2 FPS (max side 1280) + SHA-256 manifest
python scripts/capture.py from-video --session session_2026_12_17_a \
  --video phone_video.mp4 --fps 2 --max-side 1280

# Zero-shot draft prelabels for a person to correct (NOT ground truth)
python scripts/prelabel.py --session-dir data/captures/session_2026_12_17_a \
  --config configs/live_zeroshot.yaml --min-conf 0.05

# Train on Colab/Kaggle with a YOLO dataset; export for CPU
python scripts/train.py --data data/yolo/battery/data.yaml --model yolo11n.pt \
  --epochs 100 --imgsz 640 --batch 16 --device 0 --name baseline_nano
python scripts/export_model.py --weights data/weights/baseline_nano.pt \
  --format onnx --imgsz 640 --copy-to data/weights/baseline_nano.onnx
```

Use `notebooks/train_colab.ipynb` for the train/export/download flow. Weights
stay in `data/weights/` (gitignored); the SHA-256 goes into the report. The
phone checklist is in `docs/DATA.md`. Single-instance item classes must be
recorded in `LIMITATIONS.md`.

## Baseline report

`eval/reports/baseline_public_v0.json` (and `.md`) holds a public external
proxy baseline: zero-shot YOLO-World on the CC0 Kaggle dataset "Object
Detection: Batteries, Dice, and Toy Cars". Batteries are hazard items; dice and
toy cars are non-hazard items. Every number is generated by `sentinel eval run`
from the committed manifest with image hashes. Scoring is image-level, not
tracked video. Confidence intervals resample image clusters (not boxes) with
2000 resamples from config.

From that report (219 frames, 98 hazard items, 235 non-hazard items, minimum
resolvable budget 0.426 per 100 non-hazard items):

- recall at 0.5 false alerts per 100 non-hazard items: 0.041 (95% CI 0.000 to 0.117)
- recall at 1 false alert per 100 non-hazard items: 0.061 (95% CI 0.009 to 0.160)
- recall at 5 false alerts per 100 non-hazard items: 0.306 (95% CI 0.112 to 0.456)
- at fixed confidence 0.25: recall 0.347 (95% CI 0.253 to 0.442), precision
  0.667, 17 false alerts
- at fixed confidence 0.50: recall 0.051 (95% CI 0.011 to 0.101), precision
  0.714, 2 false alerts

This baseline is weak on purpose: it is zero-shot, not trained, and it is a
proxy to prove the harness. It is **not** a claim about own-capture accuracy.
See `docs/DATA.md` for the commands and `DECISIONS.md` (D14) for the limits.

Own-capture numbers, with a held-out session, come after capture and labelling.

## Layout

```
configs/        default.yaml, baseline_public.yaml, live_zeroshot.yaml
src/sentinel/
  config.py     typed, validated config (providers, breaker, eval, tracker)
  schemas.py    verdict, detection, track, alert, verifier output, verdict record
  envcheck.py   startup provider key/model presence check (never values)
  sources/      webcam.py, video.py, folder.py behind one interface
  detect/       detector interface, YOLO adapter, class-name check
  track/        tracker (IoU + velocity prediction/centre gate), motion bench, metrics
  live/         Tier-1 engine, rendering, contact sheet, live run, deterministic replay
  verify/       prompt, crops, providers, router, breaker, cache, queue, fixtures, bench
  eval/         manifest, metrics, cluster bootstrap, dedupe, splits, harness
  cli.py        Typer + Rich command line
scripts/        capture.py, prelabel.py, train.py, export_model.py,
                make_samples.py, make_smoke_set.py, fetch_public_eval.py,
                check.ps1, check.sh (same checks as CI)
notebooks/      train_colab.ipynb (train, export, download)
docs/           DATA.md (safety, phone checklist, labelling, manifests), REMOTE.md
eval/           manifests/ (hashed), reports/ (committed results)
samples/        session_a (smoke), smoke (50 synthetic frames + manifest)
tests/          pytest
requirements.lock  pinned dev dependencies with hashes
LIMITATIONS.md  limits and single-instance class table
```

Planned: `policy/`, `store/`, `server/`.

## Notes

- Ultralytics is AGPL-3.0. It is used as a dependency only.
- Data sources, licences and attributions are in `docs/DATA.md`.
- This system makes no claim about fully enclosed batteries. Visible-light
  detection stops at occlusion; that limit is measured and published.
- API keys and model names live in `.env` (gitignored) and config. Copy
  `.env.example` to `.env` to set them. Never paste a key in chat or commits.
