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

## D5 — Python 3.11 everywhere

`requires-python = ">=3.11"`. The lockfile, CI, local tests (`.venv`) and the
vision env (`.venv-vision`) all use Python 3.11. The 3.13 vision env was
recreated on 3.11 and then deleted. Local test and eval commands run on 3.11.

## D6 — Sample frames are generated, not captured

`samples/session_a` holds synthetic frames from `scripts/make_samples.py`. They
exist only to exercise the source layer in tests and the smoke run. They are not
training data and carry no annotation. Real capture starts in P1, under the
safety rules in the brief.

## D7 — No metric is typed by hand

The README shows no accuracy number until `eval/reports` holds a committed run.
The CI gate (P4) compares a frozen fixture set against
`eval/baselines/main.json`.

## D8 — One entry per verifier provider, model names from env

`verify.providers` is an ordered list of provider entries. Each entry has a
`name`, a `model_env` variable that holds the model name, an `api_key_env`
variable that holds the key, a `timeout_s`, an `rpm` limit, a `thinking`
setting (`"off"` or `"minimal"`), and for Ollama a `keep_alive` time and a
`host_env` variable. Keys and model names never live in code or in git.
`verify.breaker` holds `failures` and `cooldown_s`. `verify.crop.max_side_px`
(default 512) limits crop size. `verify.hedge` (default false) allows a
parallel second request.

YAML reads bare `off` as `false`, so the value is quoted: `thinking: "off"`.

## D9 — Provider routing (spec now, code in P3)

Goal: the fastest correct verdict for uncertain items. A high-confidence alert
comes from the detector and never waits on an API.

- Starting order is `groq -> gemini -> ollama`. The order is a hypothesis for
  the cloud providers. Cloud providers stay first. Ollama on this machine is a
  slow last-resort fallback only; `bench-providers` reports its latency
  honestly and does not move it ahead of the cloud providers.
- `sentinel bench-providers` sends the same fixed crops to every configured
  provider. It reports p50 and p95 latency, schema-valid rate, error rate and
  429 rate to `eval/reports`. The router order and timeouts come from that
  report.
- Router: a per-provider token bucket from `rpm`. Use the lowest reported limit
  until console limits are confirmed. Timeout is about 1.5–2 times measured
  p95. Fail over at once on 429 or timeout, with no retry on the same provider.
  A circuit breaker opens after `breaker.failures` consecutive failures and
  skips the provider for `breaker.cooldown_s`, then allows one probe. Invalid
  JSON gets one repair retry on the same provider. If every provider fails,
  return `inspect` with reason `provider_unavailable`.
- Speed rules: verify each track once. Verify again only when the best crop
  improves a lot. Cache by crop hash. Reuse HTTP connections. Warm Ollama at
  startup and set `keep_alive`. Temperature 0. Thinking off or minimal. Short
  prompt. Output is short enums plus one line of evidence. Send crops, never
  full frames.
- Tests use fake providers: slow provider times out and fails over; 429 skips
  the provider; breaker opens and recovers; invalid JSON repair; all-fail
  returns `inspect`; a cache hit makes no provider call.
- CI and the evaluation harness replay recorded fixtures only. They never call
  a live provider. Ollama is for bulk and development runs.

## D10 — Lockfile, two operating systems, stable line endings

`requirements.lock` is generated with `uv pip compile` for Python 3.11 with the
`dev` extra and hashes. CI and local installs use it, so the environments match.
CI runs on `ubuntu-latest` and `windows-latest`. `.gitattributes` sets LF for
text files and marks binary assets, so Windows checkouts do not change hashes.

## D11 — Small smoke set in git, datasets by manifest

Only a frozen synthetic smoke set of 50 low-res frames (`samples/smoke/`) lives
in git. Its `manifest.json` marks it `synthetic: true` and `eval_allowed: false`,
and the evaluation harness rejects synthetic manifests. Real datasets stay in
`data/`, which is gitignored. They are described by a manifest JSON with
ground-truth boxes, sessions and SHA-256 hashes. The harness checks every hash
before scoring.

## D12 — Time plan in hours (re-planned for P2–P6)

Assumption: deadline 21 December at end of day, local time, and 5 working days
at 8 hours per day = 40 hours. The deadline time/timezone and hours per day
were blank in the review message, so these were assumed values. The user later
confirmed the real deadline: Monday 21 December 2026, 10:30 IST (UTC+5:30).
The earlier plan assumed a late-day deadline; with 10:30 IST the upload must be
done before Monday morning ends, so recording moves to Sunday 20 December. D22
has the confirmed backwards plan.

Day 1 is 16 December. Day 4 is 19 December. Feature freeze is at the end of
day 4. Day 5 morning (20 December, 08:00–12:00) is demo recording, write-up and
upload. That leaves at least 6 hours of buffer before the deadline (more if the
deadline is late on 21 December).

| Item | Hours | When |
| --- | ---: | --- |
| P1 fixes, capture/prelabel tools, training scripts, hardware plan | 3 h | Day 1 |
| P2 live Tier 1 (placeholder detector, tracker, replay) | 5 h | Day 1–2 |
| P3 verifier: `bench-providers`, router, breaker, cache, fake tests | 10 h | Day 2–3 |
| P4 full eval + CI gate (own capture dependent) | 5 h | Day 3 |
| P5 thin read-only live view + review-queue file export | 3 h | Day 4 |
| P6 polish (2 h) + day-5 morning demo/write-up/upload (3 h) | 5 h | Day 4–5 |
| Reserve for capture/label integration and retraining | 3 h | Any day |
| Buffer before deadline | 6 h | After upload |
| Total | 40 h | |

Cut order stays: label export, tracker polish, sliced inference. P5 is cut to
a thin read-only live view plus review-queue file export now. The full
dashboard is only built if time remains after P4 and the gate. Capture and
labelling are the user's parallel task; P4 cannot close without at least two
sessions and a held-out session.

## D13 — Detector class check and optional open-vocabulary mode

`YoloDetector` fails at load if the model's class names differ from
`detector.classes` (order included). `detector.kind: yoloworld` supports the
zero-shot open-vocabulary baseline: it sets prompts from `detector.prompts`,
keeps the configured class names as output names, and is not a product model.

## D14 — P1 public external baseline is a proxy, not an accuracy claim

Own capture is not confirmed yet. To prove the harness on real images, P1 runs
a zero-shot YOLO-World detector on the public CC0 dataset "Object Detection:
Batteries, Dice, and Toy Cars" (Kaggle, markcsizmadia, CC0 1.0). The manifest
uses the official val and test splits: 219 frames, 98 battery boxes and 235
non-hazard boxes (dice, toy cars). Battery boxes map to `loose_battery`; dice
and toy cars map to `lookalike` (non-hazard). Near-duplicate frames are dropped
with dhash first. The dataset is an external test only: no model is trained on
it, images stay in `data/`, and each image hash is in the committed manifest.
The report is labelled `public_external_zero_shot_baseline`. It is not a claim
about own-capture accuracy.

## D15 — Evaluation gauge: false alerts per 100, resolution warnings, cluster bootstrap

The false-alert budget unit is alerts on non-hazard items per `eval.budget_per`
non-hazard items (default 100), not per 1000. With small non-hazard counts a
per-1000 budget is below the resolution of the data. Every report prints
`n_non_hazard`, `min_resolvable_budget` (`budget_per / n_non_hazard`) and a
warning for every budget whose expected alert count is below 1. The fixed
threshold report also prints item-level precision and false-alert count.

Bootstrap resamples follow `eval.n_boot` (default 2000) from config, and one
number is printed in the report. The resampling unit is the image cluster: all
items in one image stay together. The report states the unit. The harness is
image-level and does not track items across video frames; the report says so.
The public report was regenerated with these rules and Python 3.11.

## D16 — Hardware and training plan (GTX 1650 4 GB VRAM, 8 GB RAM)

- Do not install the CUDA torch wheel. Local inference runs on CPU with CPU
  torch. The trained model target is the nano size.
- Train the baseline on Colab or Kaggle, not on the laptop GPU. `scripts/train.py`
  trains a YOLO nano model from a YOLO data.yaml and writes weights plus a
  SHA-256 sidecar. `scripts/export_model.py` exports ONNX or OpenVINO and
  writes a SHA-256 sidecar. `notebooks/train_colab.ipynb` has the minimal
  train, export and download steps. Weights stay in `data/weights/` (gitignored).
  The evaluation and replay reports record `weights_sha256` when the weight
  file exists.
- Measure CPU FPS and report it. If FPS is too low, export to ONNX or OpenVINO
  and report the measured FPS. Placeholder YOLO-World-s on CPU (16 December):
  about 1.0 FPS on 640 px images (12-frame replay) and 2.9 FPS on 160 px
  synthetic frames. Trained nano weights are not available yet.
- Ollama is a slow last-resort fallback only. Cloud providers stay first in
  `verify.providers`. `bench-providers` in P3 must report Ollama latency
  honestly.

## D17 — Capture tooling and split rules

`scripts/capture.py` creates session folders (`images/`, `capture.json`,
`manifest.json`), extracts frames from a phone video at a chosen FPS and writes
a SHA-256 manifest of frames and source video. `scripts/prelabel.py` runs the
zero-shot detector on a session and writes YOLO draft labels plus
`prelabels.json`; the drafts are hints and are not ground truth. The one-page
phone checklist is in `docs/DATA.md`. Splits are by physical item and session.
If there is only one physical instance of an item class, record it in
`LIMITATIONS.md`; the prelabel script prints classes with 0 or 1 draft
detections as a reminder.

## D18 — P2 live Tier 1 with the placeholder zero-shot detector

`Tier1Engine` uses the existing `Detector` interface. The placeholder config
`configs/live_zeroshot.yaml` uses YOLO-World zero-shot (`kind: yoloworld`);
trained weights drop in by setting `kind: yolo` and `model` to one file, with no
code change. `IouTracker` matches detections by IoU in a deterministic order,
suppresses overlapping detections in one frame, and keeps track ids across
frames up to `tracker.max_age`. One track gives at most one alert (a hazard
class track at or above `detector.conf_threshold`). Annotation uses Pillow and
is deterministic; MP4 writing uses OpenCV. `sentinel live run` runs the
configured source. `sentinel live replay` replays a capture session folder and
writes `alerts.jsonl` and `summary.json` with no wall-clock fields, so replays
are byte-identical. Measured FPS is printed, not written into the deterministic
summary. `eval/reports/p2_replay_zeroshot_demo.json` and
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` are the generated replay
output on 12 public val images (placeholder demo, not an evaluation report: 12
frames, 6 tracks, 5 alerts).

## D19 — Secrets check and startup check

A pickaxe search for `gsk_` and `AIza` found no key in any commit. The working
tree has no key; the only match is the fake string in a unit test. `.env` is
untracked and gitignored. No logs, transcripts, databases or weight files are
tracked. The user will rotate the keys; never ask for a key in chat. Every CLI
startup prints which providers have a key present and which model env var is
set or unset. It never prints a value (`sentinel.envcheck`).

## D20 — P3 verifier: routing, queue, cache, prompt and guardrails

The verifier lives in `sentinel.verify`. The prompt is a versioned file
(`sentinel/verify/prompts/verify_v1.txt`); its SHA-256 is part of the cache key
together with the crop hash, provider name and model. The crop hash is the
SHA-256 of the RGB pixels and size, not of the PNG bytes, so it is the same on
Windows and Linux (PNG bytes depend on the zlib build). Changing the prompt
invalidates old cache entries. Providers are called with crops only (PNG,
long side <= `verify.crop.max_side_px`), temperature 0, short enum output, one
repair retry on invalid JSON/schema text, and no same-provider retry on 429,
timeout or HTTP error. Failover follows the configured order (cloud first,
Ollama last). A per-provider token bucket uses `rpm`; a circuit breaker opens
after `breaker.failures` consecutive failures for `breaker.cooldown_s`, then
allows one probe. If every provider fails the verdict is `inspect` with reason
`provider_unavailable`. Guardrails: `battery_visible` needs non-empty
`evidence_visible`; a `clear` verdict against a detector score >=
`verify.trigger_high` becomes `inspect`.

`VerifyQueue` runs a bounded worker off the frame loop (`live.max_queue`).
`submit` and `poll` never block. Inspect-band tracks (`trigger_low <= score <
trigger_high`) raise a provisional `inspect` event at once, are verified once
per track, and re-verify only on a crop change with score gain >= 0.1. When the
queue is full the oldest low-priority task is dropped and logged; if all tasks
are high priority the incoming task is dropped and logged. Priority is the
upper vs lower half of the inspect band. `time_to_verdict_ms` (detection frame
to verdict) is stored per event and reported per provider in the bench. With
`verify.enabled: true`, live/replay writes `verify_events.jsonl`.

`sentinel bench-providers` sends fixed crops (public external battery boxes plus
up to 15 photos from gitignored `samples/bench_own/`) to every configured
provider and writes latency, time-to-verdict, schema-valid, error and 429 rates
to `eval/reports/`. It reports no accuracy numbers from proxy crops. Fixtures
record provider, model, timestamp, prompt hash, crop hash and raw reply; tests
and CI replay them only. On 19 December 2026 the local `.env` keys were rejected
(Groq 403, Gemini 401) and model env vars were blank, so the committed bench
report has `not_configured` rows and no latency numbers. No live calls are made
in tests or CI.

## D21 — Compressed schedule, P3 follow-ups and P4-SLIM

Schedule: deadline Monday 21 December 2026, 10:30 IST (UTC+5:30); 19 December is
Saturday; feature freeze Sunday midday (12:00 IST); Monday morning is upload
only. Review
stop after P4-SLIM, then P5-SLIM, then P6 EARLY. Cut order stays: label export,
tracker polish, sliced inference.

P3 follow-ups:
- Scoring rule (`sentinel.verify.scoring`): item-level eval scores the FINAL
  verifier verdict when it arrives within `verify.verdict_timeout_s` (default
  5.0 s). If no usable verdict arrives (missing, `provider_unavailable`, or
  after the timeout), it scores the provisional Tier-1 alert. The provisional
  state is the Tier-1 alert; provisional alerts, retractions (provisional
  alerts removed by a final verdict) and timeouts are reported separately.
- `sentinel provider-check`: one minimal text-only call per configured
  provider. Prints status class (ok, 401, 403, 429, timeout, 404, error,
  not_configured) and a one-line hint; never prints a key or URL. `--list-models`
  prints the model IDs the provider lists per key/host. `.env.example` says
  where to find model IDs for each provider.
- `bench-providers`: requires at least 30 crops/calls per provider
  (`--min-calls 30`), uses own photos first (`samples/bench_own/`, up to 15)
  then public battery crops to fill to the minimum. n is printed beside every
  latency; n < 30 warns that p95 is not meaningful. Report schema_version 2.
  Rows carry `routable`: false for not_configured or failing status; the router
  skips not-configured providers (not built) and failing providers (failover
  and breaker). No other router change.

P4-SLIM:
- Public dataset mapping: battery -> loose_battery[0], dice/toycar ->
  lookalike[2]; candle/highlighter/spoon dropped; battery_device[1] has no
  public examples. Recorded in `docs/DATA.md`. Official train is split
  deterministically into train_fit (trains) and train_cal (internal
  calibration); official val/test are held out, exported for reference only,
  not in `data.yaml`, and evaluated through the committed manifest.
- Training runs on Colab/Kaggle only (notebook updated). No CUDA wheel is
  installed on the laptop. Weights stay in `data/weights/` (gitignored); the
  eval report records `weights_sha256`.
- Trained vs zero-shot: same held-out frames, same metric, `configs/baseline_trained.yaml`,
  comparison script `scripts/compare_baselines.py`. State clearly that this is
  in-distribution public data. Pending: weights from the Colab run are not in
  the repository yet (19 December 2026), so no trained report exists.
- H1 ablation (`sentinel eval ablation`, `sentinel.eval.ablation`): select
  about 100 inspect-band items with quotas across session and hazard strata;
  verify each crop once with the router (cloud first), save replies as
  fixtures; compare detector-only vs detector+verifier at matched recall with
  image-cluster CIs at the full-sample thresholds; report alerts per 100
  non-hazard items, inspect rate (inspect decisions / all items), inspect yield
  (hazard items / inspect decisions), provisional alerts, retractions and
  timeouts, with n. If no provider returns a usable verdict, H1 is `untested`
  and no numbers are reported (`eval/reports/h1_ablation_v0.json`).
- Occlusion curve: skipped; no own capture footage exists. Line added to
  `LIMITATIONS.md`.
- CI gate (`sentinel gate`, `sentinel.eval.gate`, CI step after tests):
  committed baseline `eval/baselines/main.json` (copy of the public zero-shot
  report); fail if recall at budget 5 per 100 non-hazard items drops more than
  0.03; fail if any `eval/fixtures/verify/*.jsonl` entry is schema-invalid
  (must be 100%, n > 0); fail if the frozen smoke set changes. Tests cover a
  degraded recall report and an invalid fixture. Gate uses committed files
  only: no network, no model.

## D22 — P4 review fixes, P5-SLIM and P6-EARLY

P4 review fixes (20 December 2026):
- Mapping honesty: official val/test contain 0 candle, highlighter or spoon
  boxes (those classes exist only in official train: 101, 90, 46 boxes and are
  dropped from training labels). Held-out lookalikes are dice and toy cars
  only: easy negatives, in-distribution public data. Stated in the manifest
  notes, `docs/DATA.md`, `LIMITATIONS.md` and README.
- Leakage: dhash (Hamming <= 4) now runs across train versus val/test as well
  as within held-out. 10 official val frames matched a train frame and are
  dropped from the manifest; test had 0 train matches. Manifest, baseline
  report and gate baseline regenerated: 209 frames, 97 hazard, 221 non-hazard.
- Gate wording: `sentinel gate` checks committed evaluation reports, fixture
  schema validity and smoke-set hashes. CI does not re-run the detector. The CI
  step name and all prose say this.
- H1 fallback: `configs/ablation_ollama.yaml` sends crops to a local Ollama
  model only (model from `SENTINEL_OLLAMA_MODEL`, timeout 120 s). Every fixture
  records provider and model; the report and Markdown say "local model, not the
  cloud cascade". `sentinel eval ablation --provider ollama --save-fixtures`.

P5-SLIM (done): annotated MP4 writer for live/replay, Rich console view
(`--console-view`, terminal only), deterministic `review_queue.jsonl` in
replay and live outputs, static HTML evaluation report (`sentinel eval html`,
no web server).

P6-EARLY (done): `scripts/render_readme_results.py` (README results block from
committed reports only, `--update` and `--check`), `docs/theme-statement.md`
with measured numbers, `DEMO.md` (2:30 shot list with exact commands and replay
backup per shot), README with what/how/next, run in two commands and limits.

Deadline (confirmed by the user, 20 December 2026): Monday 21 December 2026,
10:30 IST (UTC+5:30). Backwards plan, written into DEMO.md:
- Feature freeze: Sunday 20 December, 12:00 IST.
- Backup run, README check, gate, HTML report: Sunday afternoon or evening.
- Latest recording start: Monday 21 December, 07:30 IST (deadline minus 3
  hours), changed from 90 minutes after review: upload and YouTube processing
  need more time. 07:30-08:00 record and edit, 08:00-10:30 upload, YouTube
  processing, checks, buffer.
- Record the demo on Sunday afternoon or evening if possible; recording on
  Monday morning is allowed only as a fallback, before the upload.
- Monday morning after the upload is done: no code or content changes.

## D23 — CI colour fix, plain commits and demo replay

- CI red on 8faec70: `test_provider_check_cli_help_runs_without_live_calls`
  failed on both operating systems. With `CI=true` and `GITHUB_ACTIONS=true`
  Typer/Rich writes ANSI colour codes into help text, and the codes split the
  `--list-models` string. Fix: `tests/cli_helper.py` runs the CLI with
  `NO_COLOR=1`, `TERM=dumb`, `COLUMNS=200`, `_TYPER_FORCE_DISABLE_TERMINAL=1`
  and strips ANSI codes before assertions. All CLI tests use it.
  `scripts/check.sh` and `scripts/check.ps1` now set `CI=true` and
  `GITHUB_ACTIONS=true` for pytest. Full suite: 202 passed under those
  variables on Python 3.11.
- Commits: plain messages only. No tool names, trailers, emoji or
  "Generated with" lines. No tool config files are tracked.
- Demo: the live run on synthetic smoke frames raises 0 alerts, so the demo
  replay now uses 12 real battery photos from the public val set
  (`scripts/public_replay_session.py` builds `runs/public_battery_session`).
  Measured 20 December 2026: 12 frames, 2 tracks, 2 alerts (loose_battery,
  0.31 and 0.39), 0.66 FPS, 2 review-queue lines. The annotated MP4 writer now
  tries H.264 (`avc1`) first and falls back to MPEG-4 (`mp4v`); on Windows it
  uses the Media Foundation backend. Output file: 565,789 bytes, 12 frames at
  2 FPS (6 s), H.264 (`avcC` box present).
