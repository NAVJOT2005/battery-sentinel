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

- Starting order is `groq -> gemini -> ollama`. The order is a hypothesis. Set
  it from measured results. If Ollama is fastest on this machine, Ollama leads.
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

## D12 — Time plan in hours (deadline 21 December)

Assumption: 6 days from 16 to 21 December at 8 hours a day is 48 hours. P0 is
done. P1–P6 are 95 percent of the plan, which is 45.6 hours, with 2.4 hours of
slack.

| Phase | Share | Hours at 48 h | Fits? |
| --- | ---: | ---: | --- |
| P1 data + baseline | 20% | 9.6 h | Only if capture and labels exist. Capture is not confirmed. |
| P2 live Tier 1 | 15% | 7.2 h | Tight. Needs trained weights. |
| P3 verifier | 20% | 9.6 h | Fits if provider keys work. |
| P4 full eval + gate | 15% | 7.2 h | Needs own-capture sessions for the held-out split. |
| P5 dashboard + queue | 10% | 4.8 h | Fits as a thin version. |
| P6 polish + demo | 15% | 7.2 h | At risk. Feature freeze must hold. |

Each lost day removes 8 hours. If only 5 days are left (40 hours), multiply the
hours by 0.83. P1 and P4 still need the missing capture confirmation. P1 was
delivered with a public external proxy baseline for that reason.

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
