# Provider bench report

- Recorded at: 2026-12-20T15:07:26+00:00
- Prompt: `verify_v1` (sha256 `56a16ecf0386...`)
- Crops: 30 public external, 0 own phone photos
- Crop note: own photo folder missing (samples\bench_own): 0 own crops
- Note: Latency, time-to-verdict and schema validity only. No accuracy numbers: public proxy crops and phone photos are not an accuracy evaluation.
- Minimum calls per provider: 30. n is printed beside every latency; when n < 30, p95 is not meaningful.

| provider | model | status | routable | n | latency p50 ms | latency p95 ms | time-to-verdict p50 ms | time-to-verdict p95 ms | schema valid | final schema valid | error rate | 429 rate | note |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| groq | n/a | not_configured | False | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a | n/a | n/a | n/a | model env SENTINEL_GROQ_MODEL is not set |
| gemini | n/a | not_configured | False | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a | n/a | n/a | n/a | model env SENTINEL_GEMINI_MODEL is not set |
| ollama | n/a | not_configured | False | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a (n=0) | n/a | n/a | n/a | n/a | model env SENTINEL_OLLAMA_MODEL is not set |

## Warnings

- groq: n=0 is below 30: p95 latency is not meaningful
- gemini: n=0 is below 30: p95 latency is not meaningful
- ollama: n=0 is below 30: p95 latency is not meaningful
