# Submission: Battery Sentinel

Arbiter Hacks v1, Theme Track: waste reduction, sorting and recycling.

## Project description (300-400 words)

Battery Sentinel is a two-tier vision system for a waste conveyor. It finds
lithium batteries and battery-containing items, such as vapes, power banks and
toys with cells. It tells a pick station what to pick and what to inspect. It
does not claim to find batteries that are fully enclosed or hidden. Visible
light stops at occlusion.

Tier 1 looks at each frame. A detector finds candidate items, and a tracker
gives one track per item. One track gives at most one alert. The detector sits
behind an interface. Zero-shot YOLO-World is the placeholder, and trained
weights drop in through config. Tier 2 looks at the crop of an uncertain item
only. A cloud-first router tries Groq, then Gemini, then local Ollama. It
returns `battery_visible`, `likely_contains`, `inspect` or `clear`. A provisional
`inspect` shows at once, and the final verdict replaces it off the frame loop.
Only crops are sent, never full frames.

The project was built in six small phases: schemas, config and evaluation
metrics; the Tier-1 engine, tracker and deterministic replay; the Tier-2
verifier, router, breaker, cache and fixtures; the public-data converter, Colab
training notebook, comparison script and H1 ablation harness; an annotated MP4
writer, review-queue JSONL and static HTML report; and a README results
renderer, theme statement and demo shot list. Every number in the README and
the HTML report comes from committed report files. A gate command checks
committed reports, fixture validity and smoke-frame hashes in CI. CI runs on
Linux and Windows with Python 3.11.

All committed accuracy is a public external proxy: zero-shot YOLO-World on 209
held-out frames from a CC0 Kaggle dataset (batteries, dice and toy cars). The
data is in-distribution public data with easy negatives (dice and toy cars
only). It is not own-capture accuracy. Recall at 5 false alerts per 100
non-hazard items is 0.351 (95% CI 0.128 to 0.477). H1 (detector only vs
detector plus verifier) is `untested` because no provider is configured. No
ablation numbers are reported or invented. The provider bench is also
`not_configured`.

Next, I would bring back trained nano weights from the Colab notebook and
compare them on the same held-out frames. Then I would connect one working
verifier provider and run the H1 ablation. Then I would capture own sessions
with a phone, label them, hold one session out, and measure own-capture
accuracy and an occlusion curve. Finally I would measure trained-weights CPU
speed.

## Theme Track: waste reduction, sorting and recycling

Crushed and punctured lithium cells start fires in collection trucks and
sorting plants, and mixed waste loses the battery materials. Battery Sentinel
is a two-tier pick alert for a sorting line: Tier 1 tracks each candidate item
and raises at most one alert, and Tier 2 checks only the crop of an uncertain
item and returns `battery_visible`, `likely_contains`, `inspect` or `clear`.
Only crops leave the machine, never full frames.

Measured numbers only:

- Public external proxy baseline (zero-shot YOLO-World, 209 held-out public
  frames, 318 items: 97 hazard, 221 non-hazard; in-distribution public data
  with easy negatives, not own-capture accuracy): recall at 5 false alerts per
  100 non-hazard items is 0.351 (95% CI 0.128 to 0.477); recall at 2 is 0.072
  (95% CI 0.021 to 0.344); recall at 1 is 0.062 (95% CI 0.009 to 0.204); recall
  at 0.5 is 0.041 (95% CI 0.000 to 0.122). At fixed confidence 0.25: recall
  0.351, precision 0.708, 14 false alerts. At fixed confidence 0.50: recall
  0.052, precision 0.714, 2 false alerts.
- Demo replay on 12 real battery photos from the public val set: 12 frames, 2
  tracks, 2 alerts (loose_battery, scores 0.31 and 0.39), 0.66 FPS on CPU, 2
  review-queue lines, H.264 MP4 of 6 seconds.
- H1 ablation: `untested`. No verifier verdicts were recorded, so no ablation
  numbers are reported and none are fabricated.
- Provider bench: all three providers `not_configured`; no latency or
  schema-valid numbers exist yet.
- Gate: baseline recall drop 0.0000 at budget 5 (limit 0.03), 1/1 fixture
  entries schema-valid, 50/50 smoke frames match hashes.

## Narration script (2:30 total)

Record with `DEMO.md` open. Every shot has a fallback.

### Shot 1 (0:00-0:20): Problem and claim

On screen: README top section and the Results table.

Say: "Crushed lithium batteries start fires in waste trucks and sorting
plants. Battery Sentinel finds loose batteries and battery items on a
conveyor, says 'inspect' when it is unsure, and publishes its own accuracy.
All numbers come from committed reports."

Fallback if README does not show: "Battery Sentinel is a two-tier vision
system for a waste conveyor. It finds batteries, flags uncertain items, and
publishes its limits."

### Shot 2 (0:20-0:50): Tier 1 replay with annotated video

On screen command:

```bash
.venv-vision/Scripts/python -m sentinel.cli live replay \
  --session-dir runs/public_battery_session -c configs/live_zeroshot.yaml \
  --out-dir runs/demo_backup_public --video-fps 2 \
  --contact-sheet runs/demo_backup_public/contact_sheet.png --console-view
```

On screen: terminal output (frames, tracks, alerts, FPS), then
`runs/demo_backup_public/annotated.mp4` or `contact_sheet.png`.

Say: "The placeholder detector is zero-shot YOLO-World on CPU. It reads 12 real
battery photos from the public val set and raises 2 alerts at 0.67 FPS. On the
50 synthetic smoke frames it raises 0 alerts; those only check the pipeline."

Fallback if the replay fails: play `runs/demo_backup_public/annotated.mp4` and
show `alerts.jsonl`. Say: "This is the saved replay: 12 frames, 2 alerts at
0.67 FPS."

### Shot 3 (0:50-1:15): Alerts and review queue

On screen commands:

```bash
cat runs/demo_backup_public/alerts.jsonl
cat runs/demo_backup_public/review_queue.jsonl
```

Say: "One track gives at most one alert. The review queue is JSONL: Tier-1
alerts, final inspect verdicts, and inspect-band tracks with no verdict in
time. Here it has the 2 Tier-1 alerts, one line each. Replay writes the same
files every time."

Fallback if the files are missing: show committed
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` and point to `kind`,
`priority` and `verdict`.

### Shot 4 (1:15-1:40): Measured baseline, honest limits

On screen command:

```bash
cat eval/reports/baseline_public_v0.md
```

Say: "209 held-out public frames, in-distribution, easy negatives: dice and
toy cars. Recall at 5 false alerts per 100 non-hazard items is 0.350, 95% CI
0.128 to 0.477. That is zero-shot placeholder accuracy, not own-capture
accuracy. Ten leaked val frames were dropped. The held-out splits have no
candle, highlighter or spoon boxes."

Fallback if the file does not open: show the README Results table and say the
same numbers.

### Shot 5 (1:40-2:05): H1 ablation, gate, HTML report

On screen commands:

```bash
cat eval/reports/h1_ablation_v0.md
.venv/Scripts/python -m sentinel.cli gate
```

On screen: open `eval/reports/eval_report.html`.

Say: "H1 is untested because no provider is configured. I do not invent
numbers. The gate checks committed reports, fixtures and smoke-frame hashes.
CI does not re-run the detector."

Fallback if the commands fail: show `eval/reports/h1_ablation_v0.md` and the
gate output from the backup run.

### Shot 6 (2:05-2:20): Own-photo check or status

On screen: `samples/bench_own/` photos if they exist.

Say: "This is a qualitative own-photo check, not a metric."

Fallback if no own photos exist: show one committed sample frame from
`samples/session_a` and say: "Own capture is still pending."

### Shot 7 (2:20-2:30): What next

On screen: README "What next" section and `LIMITATIONS.md`.

Say: "Next: Colab-trained nano weights, one working verifier provider, own
capture with a held-out session, and the occlusion curve. Limits are in
LIMITATIONS.md."

Fallback if the README is not open: say the same line over the HTML report.

## YouTube title and description

Title: Battery Sentinel: two-tier battery detection for a waste conveyor

Description:

Battery Sentinel is a two-tier vision system for a waste conveyor. Tier 1 finds
candidate battery items and tracks them, with at most one alert per item. Tier
2 checks only the crop of an uncertain item and returns battery_visible,
likely_contains, inspect or clear. It publishes its own accuracy from committed
reports.

Measured results shown in this video: zero-shot YOLO-World on 209 held-out
public frames (in-distribution public data, easy negatives: dice and toy cars;
not own-capture accuracy). Recall at 5 false alerts per 100 non-hazard items is
0.351 (95% CI 0.128 to 0.477). Demo replay: 12 real battery photos from the
public val set, 2 alerts, 0.66 FPS on CPU.

H1 ablation (detector only vs detector plus verifier) is untested: no verifier
provider is configured. Provider bench entries are not configured. No claim is
made about fully enclosed batteries.

Repository: https://github.com/NAVJOT2005/battery-sentinel

## AI-assisted development

Some code, tests and documentation were written with an AI coding assistant
under my direction; I reviewed the changes and ran the checks and CI.

## Pre-submission checklist

- [ ] Video is recorded and is 2:30 or less; audio is clear.
- [ ] Video is uploaded and processed on YouTube.
- [ ] Submission form is filled with the video link and repository link.
- [ ] Report numbers in this file still match `eval/reports/` after any late
      run (trained baseline, H1 ablation, provider bench).
- [ ] README results block matches the reports:
      `.venv/Scripts/python scripts/render_readme_results.py --root . --readme README.md --check`
- [ ] Gate passes: `.venv/Scripts/python -m sentinel.cli gate`
- [ ] Local checks pass: `bash scripts/check.sh` (or the same commands on
      Windows with `scripts/check.ps1`).
- [ ] CI is green on the pushed commit, both jobs.
- [ ] No weights, keys, `.env` or large video files are tracked by git.
- [ ] `DEMO.md` and this file are on `origin/main`.
- [ ] Keep or delete the "AI-assisted development" sentence as you prefer.
