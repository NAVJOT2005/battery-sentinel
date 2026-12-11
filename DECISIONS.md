# Decisions

Notable choices, newest last. Each entry says what we chose and why.

## D1 — One config file, typed and strict

`configs/default.yaml` is validated by pydantic, and unknown keys are rejected.
A typo such as `conf_treshold` fails at load time, before a camera opens.
Model names and provider names come from this file or the environment. No
secrets and no model identifiers in code.

## D2 — Config holds all four verdicts as a policy input

`policy.alert_verdicts` lists the verdicts that raise a pick alert
(`battery_visible`, `likely_contains`). `inspect` is a verdict, not an error,
so it is never in this list. The review queue rate is a separate setting.

## D3 — Sources yield RGB frames with provenance

Every source (webcam, video, folder) yields `Frame(frame_id, timestamp,
session, image, path)` in RGB order. OpenCV gives BGR, so video and webcam
sources convert once, at the edge. The detector never learns where pixels came
from. `path` is kept so evaluation can dedupe frames with perceptual hashing and
re-crop without guessing.

## D4 — OpenCV and Ultralytics are optional extras

`pip install -e ".[dev]"` gives a working CLI, config and test suite with no
camera, no model download and no network in tests. `.[vision]` adds OpenCV and
Ultralytics for the live path. CI installs the light set, which keeps runs fast
and offline-safe.

## D5 — Python 3.11 target, 3.14 tolerated

`requires-python = ">=3.11"`. CI runs 3.11 because Ultralytics support is
widest there. The development machine runs 3.14, so the scaffold avoids 3.12+
only features. Optional extras may not install on 3.14; the core does.

## D6 — Sample frames are generated, not captured

`samples/session_a` holds synthetic frames from `scripts/make_samples.py`. They
exist only to exercise the source layer in tests and the smoke run. They are not
training data and carry no annotation. Real capture starts in P1, under the
safety rules in the brief.

## D7 — No metric is typed by hand

The README shows no accuracy number until `eval/reports` holds a committed run.
The CI gate (P4) compares a frozen fixture set against
`eval/baselines/main.json`.
