# Scoring and interpretation

Each side receives the same case. The runner timestamps each adapter call with a monotonic clock and stores answer, context, citations, successful tools, reported tokens, status and scores. Timing includes the HTTP request when applicable and excludes judging. No token count is inferred. A configured token gate fails if usage is unavailable.

Offline correctness requires equality after lowercasing and whitespace normalization. Relevance uses unique word F1 against the reference. Grounding measures the fraction of answer words observed in retrieved or supplied context. Citation sets must match, and successful tool names must match in order. Completion requires the adapter to report success with a nonempty answer. These deterministic checks can miss semantic errors and penalize valid paraphrases.

The quality score averages applicable metrics with equal weights. DeepEval adds answer relevancy and, when context exists, faithfulness. Missing adapter outputs or judge errors fail the comparison. Any component drop exceeding max_drop or candidate score under min_score fails a case. Compare latency with repeated measurements before selecting a budget. A single timing is sensitive to cold starts and load.

Local SQLite traces include full evaluation data. Restrict file access and use synthetic or approved inputs. Langfuse receives ID, adapter, timing, score, error class and usage metadata when enabled. Optional trace errors never fail a case, but each one increments the counter from `tracing.trace_failures()` and logs a warning. External model providers and optional judges receive case content. Do not put secrets in config files.
