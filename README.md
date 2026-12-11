# Battery Sentinel

Battery Sentinel is a two-tier vision system for a waste conveyor. It finds
lithium batteries and battery-containing items (vapes, singing cards, toys,
earbud cases, power banks), says **inspect** when it cannot tell, and publishes
its own accuracy from a committed evaluation report.

Theme Track: waste reduction, sorting and recycling. The waste problem is the
point. Crushed batteries start fires in collection vehicles and sorting plants.

**Status: P0 scaffold.** No detector is trained yet. There are no results to
report, and this README makes no accuracy claim.

## Install

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Windows
# .venv/bin/python -m pip install -e ".[dev]"     # Linux / macOS
```

The live capture and detector extra (`.[vision]`) adds OpenCV and Ultralytics.
Tests and CI do not need them.

## Run

```bash
sentinel config-check -c configs/default.yaml
sentinel sources run -c configs/default.yaml
```

`config-check` validates the config and prints the resolved settings.
`sources run` reads frames through the source interface and prints them. It is
the smoke run: webcam, video file and image folder use the same code path.

Make the synthetic sample frames that the smoke run uses:

```bash
python scripts/make_samples.py
```

## Layout

```
configs/        default.yaml
src/sentinel/
  config.py     typed, validated config
  schemas.py    verdict, detection, track, verifier output, verdict record
  sources/      webcam.py, video.py, folder.py behind one interface
  cli.py        Typer + Rich command line
scripts/        make_samples.py (P1 adds capture, prelabel, train)
tests/          pytest
```

Planned: `detect/`, `verify/`, `policy/`, `store/`, `server/`, `eval/`.

## Notes

- Ultralytics is AGPL-3.0. It is used as a dependency only, and the repository
  states this here when the detector lands.
- The detector is trained on public data plus own capture. Data licences and
  attributions go in `docs/DATA.md` (P1).
- This system makes no claim about fully enclosed batteries. Visible-light
  detection stops at occlusion; that limit is measured and published.
