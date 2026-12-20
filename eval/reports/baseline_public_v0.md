# Evaluation report: public_external_battery_dice_toycars_v0

- Kind: `public_external_zero_shot_baseline`
- License: CC0 1.0 Public Domain
- Source: Kaggle: markcsizmadia/object-detection-batteries-dices-and-toy-cars (M. A. Csizmadia, 2020, University of Manchester; CC0 1.0)
- Detector: yoloworld / data/weights/yolov8s-worldv2.pt (conf 0.05)
- Frames: 209 in 2 session(s)
- Granularity: image-level (none: single images only, not tracked video)
- Items: 318 (97 hazard, 221 non-hazard)
- n_non_hazard: 221
- Minimum resolvable budget: 0.452 false alerts per 100 non-hazard items
- Bootstrap: 2000 resamples, seed 0, unit = image cluster: all items in one image are resampled together; the resampling unit is the image, not the box
- Detections: 378 (95 unmatched hazard-class)

## Recall at false-alarm budget

Budget unit: alerts on non-hazard items per 100 non-hazard items. n_non_hazard = 221. Minimum resolvable budget = 0.452 false alerts per 100 non-hazard items.

| budget | expected alerts | allowed alerts | threshold | recall | 95% CI | n hazard | n non-hazard |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0.5 | 1.10 | 1 | 0.523 | 0.041 | 0.000 to 0.122 | 97 | 221 |
| 1 | 2.21 | 2 | 0.484 | 0.062 | 0.009 to 0.204 | 97 | 221 |
| 2 | 4.42 | 4 | 0.467 | 0.072 | 0.021 to 0.344 | 97 | 221 |
| 5 | 11.05 | 11 | 0.267 | 0.351 | 0.128 to 0.477 | 97 | 221 |

## Recall at fixed threshold

Precision and false alerts are item-level: false alerts are non-hazard items with a hazard-class score above the threshold.

| threshold | recall | 95% CI | precision | false alerts | n hazard | n non-hazard |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.25 | 0.351 | 0.265 to 0.447 | 0.708 | 14 | 97 | 221 |
| 0.50 | 0.052 | 0.011 to 0.100 | 0.714 | 2 | 97 | 221 |

## Notes

Public external test set (not used for training). Official val and test splits of the CC0 Kaggle dataset. Source classes: battery -> loose_battery; dice, toycar -> lookalike. dhash near-duplicates dropped: 0 within held-out and 10 matching train frames (max Hamming 4). Held-out source boxes after drops: {'dice': 113, 'toycar': 108, 'battery': 97}. No held-out candle, highlighter or spoon boxes are present. Lookalikes are dice and toy cars only: easy negatives, in-distribution. External proxy only: this is not own-capture data.
