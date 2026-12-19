# Provider bench report

- Recorded at: 2026-12-19T16:57:10+00:00
- Prompt: `verify_v1` (sha256 `56a16ecf0386...`)
- Crops: 12 public external, 0 own phone photos
- Crop note: own photo folder missing (samples\bench_own): 0 own crops
- Note: Latency, time-to-verdict and schema validity only. No accuracy numbers: public proxy crops and phone photos are not an accuracy evaluation.

| provider | model | status | n | latency p50 ms | latency p95 ms | time-to-verdict p50 ms | time-to-verdict p95 ms | schema valid | final schema valid | error rate | 429 rate | note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| groq | n/a | not_configured | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | model env SENTINEL_GROQ_MODEL is not set |
| gemini | n/a | not_configured | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | model env SENTINEL_GEMINI_MODEL is not set |
| ollama | n/a | not_configured | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | model env SENTINEL_OLLAMA_MODEL is not set |
