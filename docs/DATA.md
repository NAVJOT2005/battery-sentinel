# Data, capture and labelling

This page covers how Battery Sentinel collects images, labels them, stores them
outside git, and keeps synthetic images out of every evaluation split.

## Safety rules for capture

Read this list before you touch a battery. Do not skip it.

- Use intact, discharged cells only.
- Never use a swollen, damaged, leaking or hot cell.
- Never puncture, bend, crush or cut a cell.
- Put cells on a non-flammable tray.
- Keep a bucket of sand near the tray.
- Do not charge or discharge cells during capture.
- Stop and leave the room if a cell gets warm, hisses or smells strange.
- Vapes: use empty or fully discharged units only. Do not open them.
- Keep water away from the tray.

## Phone capture checklist (one page)

Read the safety rules above first.

- [ ] One session name: `session_YYYY_MM_DD_a`.
- [ ] Fixed phone, height, angle and light for the whole session.
- [ ] Phone above the tray, looking down. No zoom changes.
- [ ] One item at a time. Let it fully enter and leave the view.
- [ ] Record 10–20 seconds per pass. Several passes per item.
- [ ] Vary position, angle and distance.
- [ ] Include loose cells: AA, AAA, 9V, coin, pouch, 18650.
- [ ] Include battery devices: vapes, earbud cases, singing cards, toys.
- [ ] Include lookalikes: lighters, USB sticks, glue sticks, lipstick,
      chalk, small bottles, dice, toy cars.
- [ ] Note the real count of each item class you use.
- [ ] Capture at least 2 sessions. One session is held out for test in full.
- [ ] Keep all frames of one session in one folder.
- [ ] Record the session in `data/sessions.csv` (not in git):
      `session,date,item_count,camera,notes`.

## Session folders, video and prelabels

One session is one folder. All frames of a session stay in one split. Capture
at least 2 sessions; hold out one whole session for test.

```
data/captures/<session>/
  capture.json     # session, UTC date, notes
  images/          # frame_000001.png, ...
  manifest.json    # SHA-256 of every frame (+ source video hash)
  prelabels/       # optional draft prelabels from the zero-shot detector
```

```bash
# Make an empty session folder
python scripts/capture.py new-session --session session_2026_12_17_a

# Phone video to frames + SHA-256 manifest (2 FPS, max side 1280 px)
python scripts/capture.py from-video --session session_2026_12_17_a \
  --video phone_video.mp4 --fps 2 --max-side 1280

# Rebuild the manifest from images/ (for example after copying phone stills)
python scripts/capture.py manifest --session session_2026_12_17_a

# Draft prelabels with the zero-shot detector (needs the vision env)
python scripts/prelabel.py --session-dir data/captures/session_2026_12_17_a \
  --config configs/live_zeroshot.yaml --min-conf 0.05
```

The capture `manifest.json` is a hash list of frames, not a ground-truth
evaluation manifest. Prelabels are hints for the person who labels. Correct
every box and class before you build the evaluation manifest. The prelabel
script prints per-class counts and flags classes with 0 or 1 draft detections;
check the real count and record single-instance classes in `LIMITATIONS.md`.

## Labelling workflow

Use CVAT, Label Studio or Roboflow. Any tool that exports YOLO or COCO boxes works.

- Classes: `loose_battery`, `battery_device`, `lookalike`.
- `loose_battery`: a cell or battery on its own (AA, AAA, 9V, pouch, prismatic,
  cylindrical, coin cell).
- `battery_device`: an item that contains a battery (vape, earbud case, power
  bank, toy, singing card).
- `lookalike`: a non-hazard item that looks like a battery or a battery device.
- Draw one box per visible item. Do not label an item as `battery_visible` when
  the battery is fully enclosed; label the whole device as `battery_device`.
- Do not label hidden batteries. This system does not claim to find them.
- After labelling, export to YOLO format and run the manifest builder (below).
- One person labels; a second person checks 10 percent of frames in each session.

## Dataset manifest with hashes

Datasets stay out of git. Only two small things live in git:

- a frozen synthetic smoke set of about 50 low-res frames in `samples/smoke/`,
  marked `"synthetic": true` and `"eval_allowed": false`;
- dataset manifests: small JSON files with ground-truth boxes and SHA-256 hashes.

Manifest format (strict, validated by `sentinel.eval.manifest.DatasetManifest`):

```json
{
  "name": "own_capture_v1",
  "synthetic": false,
  "license": "own work",
  "source": "conveyor session_2026_12_17_a",
  "classes": ["loose_battery", "battery_device", "lookalike"],
  "files": {"images/session_a/frame_001.png": "<sha256>"},
  "frames": [
    {
      "image": "images/session_a/frame_001.png",
      "session": "session_a",
      "items": [
        {"item_id": "session_a-0001", "cls": "loose_battery", "box": [120, 80, 210, 150]}
      ]
    }
  ],
  "notes": "optional text"
}
```

Rules enforced by the loader and harness:

- Every item class must be in the manifest `classes`.
- Box is `[x1, y1, x2, y2]` in pixels, with `x2 > x1` and `y2 > y1`.
- `files` holds the SHA-256 of every frame image. The harness re-checks every
  hash before it scores anything.
- Item ids are unique. One item is one labelled box on one frame.
- A manifest with `"synthetic": true` is rejected by the evaluation harness.
- `data/` is gitignored. Keep images, labels and exports there.

Write the manifest with a small script and commit only the manifest file, for
example under `eval/manifests/own_capture_v1.json`. Use `--data-root` to point
the harness at the folder that holds the images.

## Splits and dedupe

- Evaluate at item level: one ground-truth item gives one alert at most.
- Hold out one whole session for test. Train and test never share a session.
- Item ids are unique, so an item cannot sit in two splits.
- Remove near-duplicate frames with a 64-bit difference hash (`dhash`,
  Hamming distance 4 or less) before splitting. Check both within the held-out
  splits and across train versus held-out (leakage). Functions are in
  `sentinel.eval.splits`.
- Public datasets are train-only, unless the run is labelled as an external test.
- Synthetic frames are smoke-test only and never enter an evaluation split.

## Public data

- **Object Detection: Batteries, Dice, and Toy Cars** (Kaggle,
  `markcsizmadia/object-detection-batteries-dices-and-toy-cars`, CC0 1.0,
  1,644 images at 640 x 640, KITTI annotations). Classes: `battery` (928 boxes:
  AAA, AA, 9 V), `dice` (895), `toycar` (755), `candle` (101), `highlighter`
  (90), `spoon` (46). Used as a **public external proxy**: official val and test
  are the held-out test set (`eval/manifests/public_external_v0.json`, 209
  frames, 97 battery boxes and 221 non-hazard boxes); the official train split
  trains the P4 nano baseline. Images stay in `data/`. `scripts/fetch_public_eval.py`
  drops near-duplicate frames with dhash and writes the held-out manifest.
- **Leakage check (train vs val/test):** dhash (64-bit, Hamming <= 4) found 10
  official val frames that match an official train frame; they are dropped from
  the manifest (official test had 0 train matches, 0 near-duplicates within the
  held-out splits). Before those drops, held-out source boxes were dice 113,
  toycar 108, battery 97: **no candle, highlighter or spoon boxes exist in the
  held-out splits**. The 209-frame manifest and every report reflect the drops.
- **Easy negatives:** held-out lookalikes are dice and toy cars only. They are
  easier than the hard lookalikes the system met in the theme (foil, caps,
  lipstick). All public numbers are in-distribution public data with easy
  negatives, not own-capture accuracy.

### Public dataset YOLO mapping (P4)

`scripts/prep_public_yolo.py` converts the KITTI labels (train/val/test) to
YOLO format under `data/yolo/public_battery/` (gitignored):

| source class | YOLO class | index | note |
| --- | --- | ---: | --- |
| battery | loose_battery | 0 | hazard |
| dice, toycar | lookalike | 2 | non-hazard lookalike |
| candle, highlighter, spoon | dropped | - | not task classes; train only (101/90/46 boxes), 0 in val/test |
| (none) | battery_device | 1 | **no public examples here** |

Splits: the official train split is split deterministically (seed 0, 10%) into
`images/train_fit` (trains) and `images/train_cal` (internal calibration for
early stopping). Official val and test are exported as `images/val` and
`images/test` for reference only: they are held out, never used for tuning, and
are not in `data.yaml`. Evaluation uses `eval/manifests/public_external_v0.json`
(official val + test). The trained baseline is in-distribution public data and
is **not** a claim about own-capture accuracy.

```bash
python scripts/prep_public_yolo.py        # 1425 train, 99 val, 120 test images
# then train on Colab/Kaggle with notebooks/train_colab.ipynb (never the 4 GB laptop GPU)
```
- **Battery and Vape** dataset (Roboflow, CC BY 4.0, 9.4k images, classes
  `battery` and `vape`): candidate train set for the detector when own capture
  has no vapes. Needs a Roboflow API key. Train-only.

No number in this repository comes from a public dataset and own capture
together. The public external baseline is labelled as a proxy only. It uses a
zero-shot open-vocabulary detector, so it is not trained on the external test
set and makes no claim about own-capture accuracy.

## Commands

```bash
# Frozen synthetic smoke set (already committed; regenerate if needed)
python scripts/make_smoke_set.py

# Public external baseline: fetch data, build manifest with hashes, run eval
python scripts/fetch_public_eval.py
sentinel eval run -c configs/baseline_public.yaml \
  --manifest eval/manifests/public_external_v0.json \
  --data-root data/external/battery_dice_toycars \
  --out eval/reports/baseline_public_v0.json \
  --markdown eval/reports/baseline_public_v0.md \
  --kind public_external_zero_shot_baseline
```
