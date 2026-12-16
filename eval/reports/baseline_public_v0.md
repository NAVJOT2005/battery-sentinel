# Evaluation report: public_external_battery_dice_toycars_v0

- Kind: `public_external_zero_shot_baseline`
- License: CC0 1.0 Public Domain
- Source: Kaggle: markcsizmadia/object-detection-batteries-dices-and-toy-cars (M. A. Csizmadia, 2020, University of Manchester; CC0 1.0)
- Detector: yoloworld / data/weights/yolov8s-worldv2.pt (conf 0.05)
- Frames: 219 in 2 session(s)
- Granularity: image-level (none: single images only, not tracked video)
- Items: 333 (98 hazard, 235 non-hazard)
- n_non_hazard: 235
- Minimum resolvable budget: 0.426 false alerts per 100 non-hazard items
- Bootstrap: 2000 resamples, seed 0, unit = image cluster: all items in one image are resampled together; the resampling unit is the image, not the box
- Detections: 392 (97 unmatched hazard-class)

## Recall at false-alarm budget

Budget unit: alerts on non-hazard items per 100 non-hazard items. n_non_hazard = 235. Minimum resolvable budget = 0.426 false alerts per 100 non-hazard items.

| budget | expected alerts | allowed alerts | threshold | recall | 95% CI | n hazard | n non-hazard |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0.5 | 1.18 | 1 | 0.523 | 0.041 | 0.000 to 0.117 | 98 | 235 |
| 1 | 2.35 | 2 | 0.484 | 0.061 | 0.009 to 0.160 | 98 | 235 |
| 2 | 4.70 | 4 | 0.467 | 0.071 | 0.021 to 0.298 | 98 | 235 |
| 5 | 11.75 | 11 | 0.285 | 0.306 | 0.112 to 0.456 | 98 | 235 |

## Recall at fixed threshold

Precision and false alerts are item-level: false alerts are non-hazard items with a hazard-class score above the threshold.

| threshold | recall | 95% CI | precision | false alerts | n hazard | n non-hazard |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.25 | 0.347 | 0.253 to 0.442 | 0.667 | 17 | 98 | 235 |
| 0.50 | 0.051 | 0.011 to 0.101 | 0.714 | 2 | 98 | 235 |

## Notes

Public external test set (not used for training). Official val and test splits of the CC0 Kaggle dataset. Source classes: battery -> loose_battery; dice, toycar -> lookalike. dhash near-duplicates dropped: 0 (max Hamming 4). External proxy only: this is not own-capture data.
