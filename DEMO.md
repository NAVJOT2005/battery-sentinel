# Demo shot list (2:30)

All commands run from the repository root. Use the vision env
`.venv-vision/Scripts/python -m sentinel.cli ...` (PowerShell:
`.venv-vision\Scripts\python -m sentinel.cli ...`). Every shot has a replay or
file backup that needs no camera, no network and no API key.

**Deadline:** Monday 21 December 2026, 10:30 IST (UTC+5:30).
**Latest time to start recording:** Monday 21 December 2026, 07:30 IST
(deadline minus 3 hours). That leaves time to record and edit, upload the
video, wait for YouTube processing, check the README and fill the form.

Feature freeze is Sunday 20 December, 12:00 IST. Record the demo on Sunday
afternoon or evening if you can; 07:30 IST on Monday is the hard latest start.
The backup run below changes no code, so it is allowed after the freeze.

## Before recording (T-3 h = 07:30 IST Monday)

Run the backup folder once so every shot has a file ready. The demo replay
uses 12 real battery photos from the public val set, because the synthetic
smoke frames raise 0 alerts:

```bash
.venv-vision/Scripts/python -m sentinel.cli config-check -c configs/default.yaml
.venv/Scripts/python scripts/public_replay_session.py \
  --manifest eval/manifests/public_external_v0.json \
  --data-root data/external/battery_dice_toycars \
  --out runs/public_battery_session --limit 12
.venv-vision/Scripts/python -m sentinel.cli live replay \
  --session-dir runs/public_battery_session -c configs/live_zeroshot.yaml \
  --out-dir runs/demo_backup_public --video-fps 2 \
  --contact-sheet runs/demo_backup_public/contact_sheet.png --console-view
.venv/Scripts/python -m sentinel.cli eval html --out eval/reports/eval_report.html
.venv/Scripts/python -m sentinel.cli gate
.venv/Scripts/python scripts/render_readme_results.py --root . --readme README.md --check
```

This needs `data/weights/yolov8s-worldv2.pt` and the public images in
`data/external/battery_dice_toycars` (both gitignored). Measured on 20 December
2026: the replay reads 12 frames, tracks 2 items, raises 2 alerts (loose_battery,
scores 0.31 and 0.39), runs at about 0.67 FPS on CPU, and writes a 6-second
H.264 `annotated.mp4`. The smoke run `live run -c configs/live_zeroshot.yaml`
raises 0 alerts on the 50 synthetic frames; that is expected and only checks
the pipeline. Keep these ready:

- `runs/demo_backup_public/annotated.mp4`, `alerts.jsonl`, `review_queue.jsonl`,
  `summary.json`, `contact_sheet.png`
- `eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` (2 committed alerts on 12
  public val frames, zero-shot placeholder)
- `eval/reports/eval_report.html`
- `eval/reports/baseline_public_v0.md`
- `eval/reports/h1_ablation_v0.md`
- `README.md` results table

If the replay fails (weights or public images missing), use the committed
`eval/reports/p2_replay_zeroshot_demo_alerts.jsonl` and `eval_report.html`.

## Shot list

### Shot 1 — 0:00–0:20 — Problem and claim (20 s)

Say: crushed lithium batteries start fires in waste trucks and sorting plants.
Battery Sentinel finds loose batteries and battery items on a conveyor, says
"inspect" when unsure, and publishes its own accuracy.

Show: README top section and the Results table.

Backup: static screen of `README.md` results table.

### Shot 2 — 0:20–0:50 — Tier 1 replay with annotated video (30 s)

```bash
.venv-vision/Scripts/python -m sentinel.cli live replay \
  --session-dir runs/public_battery_session -c configs/live_zeroshot.yaml \
  --out-dir runs/demo_backup_public --video-fps 2 \
  --contact-sheet runs/demo_backup_public/contact_sheet.png --console-view
```

Show: terminal output (frames, tracks, alerts, FPS, output paths), and
`runs/demo_backup_public/annotated.mp4` or `contact_sheet.png`. Red boxes with
`ALERT` labels show the 2 alert tracks on real battery photos.

Say: the placeholder detector is zero-shot YOLO-World on CPU. It reads 12 real
battery photos from the public val set and raises 2 alerts at 0.67 FPS. On the
50 synthetic smoke frames it raises 0 alerts; those frames only check the
pipeline.

Backup: play `runs/demo_backup_public/annotated.mp4` and show
`runs/demo_backup_public/alerts.jsonl`.

### Shot 3 — 0:50–1:15 — Alerts and review queue (25 s)

```bash
cat runs/demo_backup_public/alerts.jsonl
cat runs/demo_backup_public/review_queue.jsonl
```

Say: one track gives at most one alert. The review queue is JSONL: Tier-1
alerts, final `inspect` verdicts, and inspect-band tracks with no verdict in
time. Here it has the 2 Tier-1 alerts, one line each. Replay of a recorded
session writes the same files deterministically.

Backup: show both JSONL files, or the committed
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

## After recording (finish upload and checks by 09:30 IST Monday at the latest)

1. Check the video length is 2:30 or less and the audio is clear.
2. Fill the submission form and upload the video and repository link.
3. Confirm the README block still matches:
   `python scripts/render_readme_results.py --root . --readme README.md --check`.
4. Confirm CI is green on the pushed commit.
