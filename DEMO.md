# Demo shot list (2:30)

All commands run from the repository root. Use the vision env
`.venv-vision/Scripts/python -m sentinel.cli ...` (PowerShell:
`.venv-vision\Scripts\python -m sentinel.cli ...`). Every shot has a replay or
file backup that needs no camera, no network and no API key.

**Deadline:** the exact deadline time and timezone were not given in the brief
or the chat, so no clock time is written here. **Latest time to start recording
= deadline minus 90 minutes.** That leaves 30 minutes to record/edit and 60
minutes for upload, README check and buffer. Fill in the real deadline before
recording.

## Before recording (T-90 min)

Run the backup folder once so every shot has a file ready:

```bash
.venv-vision/Scripts/python -m sentinel.cli config-check -c configs/default.yaml
.venv-vision/Scripts/python -m sentinel.cli live run -c configs/live_zeroshot.yaml \
  --out-video runs/demo_backup/annotated.mp4 \
  --out-events runs/demo_backup/alerts.jsonl \
  --out-summary runs/demo_backup/summary.json --console-view
.venv/Scripts/python -m sentinel.cli eval html --out eval/reports/eval_report.html
.venv/Scripts/python -m sentinel.cli gate
.venv/Scripts/python scripts/render_readme_results.py --root . --readme README.md --check
```

This needs `data/weights/yolov8s-worldv2.pt` (gitignored). The live run uses
the 50 synthetic smoke frames in `samples/smoke`; the zero-shot placeholder
measured 0 alerts on those frames at threshold 0.25. That is expected: the
smoke set is synthetic and only checks the pipeline. Keep these ready:

- `runs/demo_backup/annotated.mp4`, `alerts.jsonl`, `review_queue.jsonl`,
  `summary.json`
- `eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` (2 committed alerts on 12
  public val frames, zero-shot placeholder)
- `eval/reports/eval_report.html`
- `eval/reports/baseline_public_v0.md`
- `eval/reports/h1_ablation_v0.md`
- `README.md` results table

If the live run fails (weights missing), skip it and use the committed
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` and `eval_report.html`.

## Shot list

### Shot 1 — 0:00–0:20 — Problem and claim (20 s)

Say: crushed lithium batteries start fires in waste trucks and sorting plants.
Battery Sentinel finds loose batteries and battery items on a conveyor, says
"inspect" when unsure, and publishes its own accuracy.

Show: README top section and the Results table.

Backup: static screen of `README.md` results table.

### Shot 2 — 0:20–0:50 — Tier 1 run with annotated video (30 s)

```bash
.venv-vision/Scripts/python -m sentinel.cli live run -c configs/live_zeroshot.yaml \
  --out-video runs/demo_backup/annotated.mp4 \
  --out-events runs/demo_backup/alerts.jsonl --console-view
```

Show: terminal output (FPS, output paths), Rich tables if anything is tracked,
and `runs/demo_backup/annotated.mp4`.

Say: the placeholder detector is zero-shot YOLO-World on CPU. It raises 0
alerts on the 50 synthetic smoke frames; the committed P2 replay on 12 public
val frames raised 2 alerts.

Backup: play `runs/demo_backup/annotated.mp4` and show
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl`.

### Shot 3 — 0:50–1:15 — Alerts, review queue and replay (25 s)

```bash
cat eval/reports/p2_replay_zeroshot_demo_alerts.jsonl
cat runs/demo_backup/review_queue.jsonl
```

Say: one track gives at most one alert. The review queue is JSONL: Tier-1
alerts, final `inspect` verdicts, and inspect-band tracks with no verdict in
time. On the smoke frames it is empty, so show the format from the tests or
`tests/test_p5_outputs.py`. Replay of a recorded session writes the same files
deterministically.

Backup: show both JSONL files; if the review queue is empty, show the committed
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` and the fields
`kind` / `priority` / `verdict`.

### Shot 4 — 1:15–1:40 — Measured baseline, honest limits (25 s)

```bash
cat eval/reports/baseline_public_v0.md
```

Say: 209 held-out public frames, in-distribution, easy negatives (dice and toy
cars). Recall at 5 false alerts per 100 non-hazard items is 0.350 (95% CI 0.128
to 0.477). That is zero-shot placeholder accuracy, not own-capture accuracy.
Ten leaked val frames were dropped; no candle, highlighter or spoon boxes exist
in the held-out splits.

Backup: static screen of `eval/reports/baseline_public_v0.md` and the README
results table.

### Shot 5 — 1:40–2:05 — H1 ablation, gate, HTML report (25 s)

```bash
cat eval/reports/h1_ablation_v0.md
.venv/Scripts/python -m sentinel.cli gate
```

Show: H1 is `untested` because no provider is configured (no fabricated
numbers). The gate checks committed reports, fixtures and smoke-frame hashes.
CI does not re-run the detector. Open `eval/reports/eval_report.html`.

Backup: static screen of `eval/reports/h1_ablation_v0.md`, the gate output, and
the HTML report.

### Shot 6 — 2:05–2:20 — Own-photo check or status (15 s)

If `samples/bench_own/` has phone photos (10 to 15 real items on a table), show
them. Say clearly: this is a **qualitative own-photo check**, not a metric.
There is no command here because `configs/live_zeroshot.yaml` points at
`samples/smoke`; to run the detector on own stills, copy them into a capture
session and use `live replay` (see README).

Backup: show one committed sample frame from `samples/session_a` and say own
capture is still pending.

### Shot 7 — 2:20–2:30 — What next (10 s)

Say: next is Colab-trained nano weights, one working verifier provider (cloud
or local Ollama fallback), own capture with a held-out session, and the
occlusion curve. Limits are in `LIMITATIONS.md`.

Backup: static screen of the README "What next" section and `LIMITATIONS.md`.

## After recording (deadline minus 60 min at latest)

1. Check the video length is 2:30 or less and the audio is clear.
2. Fill the submission form and upload the video and repository link.
3. Confirm the README block still matches:
   `python scripts/render_readme_results.py --root . --readme README.md --check`.
4. Confirm CI is green on the pushed commit.
