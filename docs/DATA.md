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

## Capture checklist

1. Pick a session name, for example `session_2026_12_17_a`.
2. Set up the camera above the conveyor line, looking down. Keep the light even.
3. Use one fixed camera, height and lighting per session. Write it down.
4. Put one item at a time on the belt. Let it pass fully.
5. Vary position, angle, distance and item type across the session.
6. Include lookalikes: lighters, USB sticks, glue sticks, lipstick tubes,
   AA-like sweets or chalk, small bottles, and similar items.
7. Include battery devices: vapes, earbud cases, singing cards, small toys.
8. Record each session in `data/sessions.csv` (not in git):
   `session,date,item_count,camera,notes`.
9. Capture at least 2 sessions. One session is held out for test in full.
10. Keep all images of a session in one folder.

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
  Hamming distance 4 or less) before splitting. Functions are in
  `sentinel.eval.splits`.
- Public datasets are train-only, unless the run is labelled as an external test.
- Synthetic frames are smoke-test only and never enter an evaluation split.

## Public data

- **Object Detection: Batteries, Dice, and Toy Cars** (Kaggle,
  `markcsizmadia/object-detection-batteries-dices-and-toy-cars`, CC0 1.0,
  1,644 images at 640 x 640, KITTI annotations). Classes: `battery` (928 boxes:
  AAA, AA, 9 V), `dice` (895), `toycar` (755), `candle` (101), `highlighter`
  (90), `spoon` (46). Used here as an **external test set only**, through its
  official val and test splits: 219 frames, 98 battery boxes and 235 non-hazard
  boxes (dice, toy cars). Batteries map to `loose_battery`. Dice and toy cars map
  to `lookalike` (non-hazard). No model is trained on it. Images stay in `data/`.
  `scripts/fetch_public_eval.py` drops near-duplicate frames with dhash and
  writes `eval/manifests/public_external_v0.json` with an image hash per frame.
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
