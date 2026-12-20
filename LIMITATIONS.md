# Limitations

What Battery Sentinel does not claim, and what the current evidence does not
cover. Keep this page honest. Update it after capture and labelling.

## What the system does not claim

- No claim to find batteries fully enclosed in a device or hidden by the item.
  Visible-light detection stops at occlusion. This limit is measured and
  published, not hidden.
- No X-ray, thermal camera or hardware beyond a webcam.
- A crushed, bent, wet or dirty battery may not be detected or classified. The
  system does not judge whether a cell is safe to handle.
- Detection is a pick alert and an `inspect` hint, not a legal or safety
  certification.

## Data limits

- **No own-capture results yet.** The only committed evaluation report is a
  public external proxy baseline: zero-shot YOLO-World on the CC0 Kaggle
  dataset "Object Detection: Batteries, Dice, and Toy Cars" (val and test
  splits, 209 frames after leakage drops, 97 battery items, 221 non-hazard
  items). It is image-level and not tracked video. It is **not** a claim about
  own-capture accuracy.
- **Easy negatives, in-distribution.** Held-out lookalikes are dice and toy
  cars only. They are easier than real hard lookalikes (foil, caps, lipstick,
  candles, highlighters, spoons), so false-alarm numbers on this data look
  better than they will on a real waste stream.
- **Leakage check:** the dhash check found 10 official val frames that matched
  an official train frame (Hamming <= 4). Those 10 frames are dropped from the
  held-out manifest. Official test had 0 train matches; within held-out, 0
  near-duplicates.
- **Dropped lookalike classes:** candle, highlighter and spoon occur only in
  the official train split (101, 90 and 46 boxes). They are dropped from the
  training labels in `scripts/prep_public_yolo.py`. They occur in 0 held-out
  frames, so the evaluation never had them.
- The public proxy has no `battery_device` items (no vapes, earbud cases, power
  banks or toys with cells) and no real waste conveyor background. The public
  YOLO mapping therefore has no training examples for class 1
  (`battery_device`); that class is untrained in the public baseline.
- Occlusion curve: skipped. Own capture footage in `samples/` / `data/captures/`
  does not exist yet (19 December 2026), so no measured occlusion curve is
  reported. This stays untested until own video exists.
- Own capture with at least two sessions and a held-out session is pending.
  Until it exists, own-capture accuracy is untested. The P4 gate runs on the
  public held-out manifest and on fixtures only; it is not own-capture accuracy.
- Splits are by physical item and session. If only one physical instance of an
  item class exists, it cannot be split across train and test. Record it here.

### Single-instance item classes (fill after labelling)

| class | sessions | unique physical instances | note |
| --- | ---: | ---: | --- |
| loose_battery | pending | pending | |
| battery_device | pending | pending | |
| lookalike | pending | pending | |

The prelabel script prints classes with 0 or 1 draft detections. Check the real
count by hand and update this table.

## Evaluation limits

- Metrics are item-level (one ground-truth box = one item) with IoU >= 0.5 and
  image-level scoring, not tracked video.
- Confidence intervals use an image-cluster bootstrap with `eval.n_boot` = 2000
  resamples. The public set has 219 frames, so intervals are wide.
- False-alert budgets are per `eval.budget_per` (100) non-hazard items. A
  budget below `100 / n_non_hazard` is below the resolution of the data; reports
  print a warning and the minimum resolvable budget.
- Precision and false-alert counts at fixed thresholds are item-level only.
- The tracker is covered by unit tests, replay determinism and a synthetic
  motion bench (`eval/reports/tracker_motion_v0.json`). That bench uses a
  perfect detector and moving items, not own-capture video. Add the same
  metrics (ID switches, fragmentation, alerts per true item) to a report once
  real phone video with ground truth exists.
- The live speed report (`eval/reports/live_speed_v0.json`) measures the
  placeholder zero-shot YOLO-World-s on CPU, not trained nano weights.

## Hardware and latency limits

- CPU only. The GTX 1650 (4 GB VRAM) is not used; the CUDA torch wheel is not
  installed.
- Placeholder YOLO-World-s on CPU measured about 1.0 FPS on 640 px images and
  2.9 FPS on 160 px synthetic frames (16 December, CPU torch 2.9.1). Trained
  nano weights and ONNX/OpenVINO FPS are not measured yet.
- No live camera test was run in this environment. Replay uses recorded frames.

## P4 ablation and gate limits

- H1 ablation is **untested** in `eval/reports/h1_ablation_v0.json`: no
  verifier provider is configured (model env vars blank on 19 December 2026).
  The harness, scoring rule and tests exist; run `sentinel eval ablation` after
  keys and model env vars are set. A local Ollama model is supported for
  recording the fixtures (`configs/ablation_ollama.yaml`, `--provider ollama`,
  `--save-fixtures`). Every fixture records provider and model, and the report
  and Markdown say "local model, not the cloud cascade"; such numbers measure
  that local model only.
- The CI gate (`sentinel gate`) baseline is the public external zero-shot
  report. The gate checks committed files only: recall in a committed candidate
  report, fixture schema validity and the frozen smoke-set hashes. It runs in
  CI. **CI does not re-run the detector** (weights are gitignored and torch is
  not installed in CI), so the gate does not catch a model change by itself.
  Run `sentinel eval run` locally and pass the new report with `--candidate`.
- The trained public baseline is pending the Colab run; no trained-weights
  report is committed yet.
- Occlusion curve: skipped (no own capture footage).
- P5/P6 limits: the static HTML report and review-queue JSONL are local files,
  not a web service. The Rich console view is terminal output only and does not
  change deterministic replay files. The README results block is generated from
  committed reports only; missing reports are shown as pending.

## Provider and Tier-2 limits (P3)

- The verifier is implemented: versioned prompt (`verify_v1`), crop-only
  requests, per-provider token bucket, circuit breaker, cache keyed by crop
  hash + prompt hash + provider + model, one repair retry on invalid JSON,
  guardrails, non-blocking worker queue with drop policy, fixture replay and
  `sentinel bench-providers`. Tests use fake providers and fixtures only.
- **No live provider numbers yet.** On 19 December 2026 the keys in local
  `.env` were rejected (Groq HTTP 403, Gemini HTTP 401) and the model name env
  vars (`SENTINEL_GROQ_MODEL`, `SENTINEL_GEMINI_MODEL`, `SENTINEL_OLLAMA_MODEL`)
  were blank. `eval/reports/bench_providers_v0.json` therefore marks every
  provider `not_configured` and has no latency, time-to-verdict or
  schema-valid numbers. Re-run the bench after rotating keys and setting model
  env vars; do not type numbers by hand.
- Local Ollama is not installed or verified. If used, it is a slow last-resort
  fallback only; cloud providers stay first.
- The verifier does not claim to see fully enclosed batteries. It classifies
  only what is visible in the crop and returns `inspect` when unsure.

## Privacy limits

- Only crops are sent to a provider, never full frames.
- Free-tier Gemini may use inputs (including crops) to improve Google products.
  Do not send sensitive images or personal data through a free tier.
- Keys and model names stay in `.env` (gitignored) and config env var names.
  Logs and reports never contain keys.

## Safety limits for capture

Capture uses intact, discharged cells only, on a non-flammable tray with sand
nearby. Never use swollen, damaged, leaking or hot cells. Never puncture, bend
or crush a cell. These rules limit the data to safe cells; damage states are not
covered.
