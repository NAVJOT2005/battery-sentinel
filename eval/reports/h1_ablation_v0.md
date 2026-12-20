# H1 ablation: detector-only vs detector + verifier

- Status: `untested`
- Reason: H1 untested: no provider is configured. Providers skipped: model env SENTINEL_GROQ_MODEL is not set; model env SENTINEL_GEMINI_MODEL is not set; model env SENTINEL_OLLAMA_MODEL is not set. Set keys and model env vars, then re-run.
- Dataset: public_external_battery_dice_toycars_v0 (held-out public external proxy)
- Scoring rule: score the final verdict; if no usable verdict arrives within `verify.verdict_timeout_s`, score the provisional Tier-1 alert. Provisional alerts, retractions and timeouts are reported separately.

H1 is untested. No verifier verdicts were recorded, so no ablation numbers are reported and none are fabricated.
