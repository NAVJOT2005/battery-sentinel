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
  splits, 219 frames, 98 battery items, 235 non-hazard items). It is image-level
  and not tracked video. It is **not** a claim about own-capture accuracy.
- The public proxy has no `battery_device` items (no vapes, earbud cases, power
  banks or toys with cells) and no real waste conveyor background. Dice and toy
  cars are only rough lookalikes.
- Own capture with at least two sessions and a held-out session is pending.
  Until it exists, held-out accuracy and the P4 gate are blocked.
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
- The P2 tracker is covered by unit tests and replay determinism, but has no
  accuracy or tracking metric on own capture yet.

## Hardware and latency limits

- CPU only. The GTX 1650 (4 GB VRAM) is not used; the CUDA torch wheel is not
  installed.
- Placeholder YOLO-World-s on CPU measured about 1.0 FPS on 640 px images and
  2.9 FPS on 160 px synthetic frames (16 December, CPU torch 2.9.1). Trained
  nano weights and ONNX/OpenVINO FPS are not measured yet.
- No live camera test was run in this environment. Replay uses recorded frames.

## Provider and Tier-2 limits (until P3 lands)

- Tier 2 verification (`verify/`) is not implemented yet. `bench-providers`,
  routing, breaker, cache and fixture replay are P3 work.
- Cloud keys were pasted into a chat earlier. The user will rotate them.
  Model name env vars are not set yet. Local Ollama is not installed or verified.
- Ollama, if used, is a slow last-resort fallback only; cloud providers stay
  first.

## Safety limits for capture

Capture uses intact, discharged cells only, on a non-flammable tray with sand
nearby. Never use swollen, damaged, leaking or hot cells. Never puncture, bend
or crush a cell. These rules limit the data to safe cells; damage states are not
covered.
