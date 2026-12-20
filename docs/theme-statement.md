# Theme statement: waste sorting and recycling

Theme Track: waste reduction, sorting and recycling.

## The waste problem

Lithium batteries in household waste are a fire risk. A crushed or punctured
cell can short and start a fire in a collection truck or a sorting plant.
Mixed waste also loses the battery materials. A pick station needs a fast hint
for loose cells and battery-containing items, and an honest "inspect" hint for
items that look like a hazard but are not (dice, toy cars, candles,
highlighters, spoons, lipstick, foil, caps).

Battery Sentinel is a two-tier triage system for a waste conveyor:

- **Tier 1** looks at every frame, tracks candidate items and raises at most
  one alert per item.
- **Tier 2** looks at only the crop of an uncertain item, returns
  `battery_visible`, `likely_contains`, `inspect` or `clear`, and never blocks
  the frame loop. A provisional `inspect` is shown at once.
- It refuses to claim hidden batteries: visible-light detection stops at
  occlusion.

## Measured numbers (from committed reports only)

All numbers below come from committed reports under `eval/reports/`. The README
results block is generated from the same files by
`scripts/render_readme_results.py`.

### Public external proxy baseline

`eval/reports/baseline_public_v0.json`: zero-shot YOLO-World, 209 held-out
frames, 318 items (97 hazard, 221 non-hazard). This is in-distribution public
data with **easy negatives** (dice and toy cars only). Ten official val frames
that matched a train frame by dhash were dropped; the held-out splits contain
no candle, highlighter or spoon boxes. It is **not** own-capture accuracy.

- recall at 5 false alerts per 100 non-hazard items: 0.351 (95% CI 0.128 to
  0.477)
- recall at 2 false alerts per 100 non-hazard items: 0.072 (95% CI 0.021 to
  0.344)
- recall at 1 false alert per 100 non-hazard items: 0.062 (95% CI 0.009 to
  0.204)
- recall at 0.5 false alerts per 100 non-hazard items: 0.041 (95% CI 0.000 to
  0.122)
- at fixed confidence 0.25: recall 0.351 (95% CI 0.265 to 0.447), precision
  0.708, 14 false alerts
- at fixed confidence 0.50: recall 0.052 (95% CI 0.011 to 0.100), precision
  0.714, 2 false alerts

The baseline is weak on purpose: it is zero-shot, not trained, and it proves
the harness on real public images.

### What is not measured yet

- **Trained baseline:** pending (Colab run). No trained report is committed.
- **H1 ablation (detector only vs detector + verifier):**
  `eval/reports/h1_ablation_v0.json` is `untested` because no provider is
  configured. No numbers are fabricated. The harness, fixtures format and
  scoring rule exist and are tested. A local Ollama model is supported for
  recording fixtures; such a report is labelled "local model, not the cloud
  cascade".
- **Provider bench:** `eval/reports/bench_providers_v0.json` marks every
  provider `not_configured`; no latency or schema-valid numbers exist yet.
- **Own capture:** pending. The occlusion curve is skipped until own video
  exists.

## Why this matters for the theme

The system is built to sort batteries out of a waste stream without hiding its
errors. It reports alerts per 100 non-hazard items, prints n and confidence
intervals, separates provisional alerts from final verdicts, and marks
untested claims as untested. That is the honest version of a recycling pick
alert: catch what is visible, flag what is uncertain for a person, and publish
the limits.
