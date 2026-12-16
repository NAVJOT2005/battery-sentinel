# Evaluation report: public_external_battery_dice_toycars_v0

- Kind: `public_external_zero_shot_baseline`
- License: CC0 1.0 Public Domain
- Source: Kaggle: markcsizmadia/object-detection-batteries-dices-and-toy-cars (M. A. Csizmadia, 2020, University of Manchester; CC0 1.0)
- Detector: yoloworld / data/weights/yolov8s-worldv2.pt (conf 0.05)
- Frames: 219 in 2 session(s)
- Items: 333 (98 hazard, 235 non-hazard)
- Detections: 392 (97 unmatched hazard-class)

## Recall at false-alarm budget

Budget unit: alerts on non-hazard items per 1000 non-hazard items.

| budget | allowed alerts | threshold | recall | 95% CI | n hazard | n non-hazard |
| ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 | 0 | 0.593 | 0.020 (95% CI 0.000 to 0.092) | 98 | 235 |
| 5 | 1 | 0.523 | 0.041 (95% CI 0.000 to 0.112) | 98 | 235 |
| 10 | 2 | 0.484 | 0.061 (95% CI 0.010 to 0.133) | 98 | 235 |

## Recall at fixed threshold

| threshold | recall | 95% CI | n hazard | n non-hazard |
| ---: | --- | --- | ---: | ---: |
| 0.25 | 0.347 (95% CI 0.245 to 0.449) | 98 | 235 |
| 0.50 | 0.051 (95% CI 0.010 to 0.092) | 98 | 235 |

## Notes

Public external test set (not used for training). Official val and test splits of the CC0 Kaggle dataset. Source classes: battery -> loose_battery; dice, toycar -> lookalike. dhash near-duplicates dropped: 0 (max Hamming 4). External proxy only: this is not own-capture data.
