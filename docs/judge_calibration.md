# DeepEval judge investigation and calibration

19 December 2026. Dataset: `datasets/calibration/judge_calibration_v1.json` (12 synthetic human-labelled cases, SHA-256 `6049d1c46c9907cafca7e029b2779c30f487e415e76cc451caf8026dd95b2f07`). Machine-readable run: `benchmarks/judge_calibration_results.json`.

## 1. Why a reference answer once scored faithfulness 0

The earlier local check used a smaller Qwen3 4B model with schema-constrained generation. DeepEval returned valid JSON for every call, but the model's verdict on the claim for `"22 days"` was `no`, so faithfulness was 0. That was a model-judgment error, not a JSON parsing or schema bug. Two design factors make this failure mode misleading:

- DeepEval's `FaithfulnessMetric` counts a verdict as faithful when it is **anything other than `no`**. `idk` verdicts (claims not supported by the context) therefore count as faithful unless `penalize_ambiguous_claims=True`. In this project that option is now enabled, so an unsupported claim is penalized instead of silently passing.
- DeepEval's faithfulness compares the answer against **truths extracted from the context**, not against the reference answer. A terse answer such as `"22 days"` can be turned into the meta-claim "The AI output is '22 days'", which a small model may mishandle. Faithfulness therefore measures grounding in the supplied context, not correctness against a reference.

The model-reason text can also contradict the numeric score: in the diagnostic run, answer relevancy scored 1.00 while the generated reason said the output was "completely irrelevant". The numeric verdict is used; reasons are treated as untrusted text.

## 2. Diagnostic evidence (Qwen3.5 9B IQ2_M, native Ollama)

A probe against the reference answer `"22 days"` with context `"Staff receive 22 days of leave."` logged every judge request and response:

- Seven calls (truths, claims, verdicts, reason; statements, relevancy verdicts, reason), all valid against the requested JSON schemas.
- Faithfulness 1.00 (truths `["Staff receive 22 days of leave."]`, claim `"The AI output is '22 days'."`, verdict `yes`).
- Answer relevancy 1.00; the generated reason text was contradictory as noted above.
- Total judge latency for both metrics: about 68 seconds.

So the request construction, native Ollama `think: false` JSON schema path, DeepEval metric configuration, context passing, display of reference answers and threshold defaults are wired correctly. The remaining risk is model judgment quality and latency.

## 3. Implementation changes

- `app/evaluation/metrics.py`: deterministic `score()` and model-judge `judge_scores()` are separate functions. Faithfulness is created with `penalize_ambiguous_claims=True`.
- `app/evaluation/runner.py`: rows store `metrics` (deterministic), `judge_metrics`, `judge_score` and `judge_status` (`disabled`, `evaluated`, `failed`). **Judge metrics are advisory by default and do not decide the gate.** `EVALBENCH_JUDGE_GATE=1` explicitly includes them. A judge exception sets the row error, fails the comparison and never looks like a successful evaluation. Reports and CSV export label the two metric families separately.
- Streamlit dashboard: separate deterministic and model-judge tables, and a warning that judge output is advisory unless `EVALBENCH_JUDGE_GATE=1`.
- `scripts/calibrate.py`: runs the versioned calibration set, records commit, dataset hash, environment, model, per-case metrics, agreement, confusion counts, latency and parsing failures.

## 4. Calibration run (local model)

Environment: Windows 10, Python 3.10.11, DeepEval 3.9.9, native Ollama structured JSON, model `qwen3.5:9b-unsloth-iq2-m`, base URL `http://127.0.0.1:11434/api`, one repetition. Code commit recorded in the JSON artifact (`97cc5dd1c1512116824b88cce09f74980b0156f5`).

| Case | Human faithfulness label | Deterministic checks | Judge faithfulness | Judge tool correctness | Latency s |
|---|---|---|---:|---:|---:|
| rag_fully_grounded | faithful | 4/4 agree | 1.0 | N/A | 67.7 |
| rag_fully_grounded_paraphrase | faithful | 4/4 agree | 1.0 | N/A | 49.1 |
| rag_partially_grounded | partial | 5/5 agree | 0.5 | N/A | 92.1 |
| rag_unsupported_claim | partial | 5/5 agree | 0.5 | N/A | 65.4 |
| rag_contradictory | unfaithful | 5/5 agree | 0.0 | N/A | 64.9 |
| rag_invalid_citation | faithful | 4/4 agree | 1.0 | N/A | 53.9 |
| rag_missing_citation | faithful | 4/4 agree | 1.0 | N/A | 31.6 |
| agent_correct_tools | not applicable | 4/4 agree | N/A | 1.0 | 23.4 |
| agent_wrong_tool_selection | not applicable | 4/4 agree | N/A | 0.0 | 38.5 |
| agent_wrong_arguments | not applicable | 4/4 agree | N/A | 0.0 | 20.4 |
| agent_wrong_tool_order | not applicable | 4/4 agree | N/A | 0.0 | 12.6 |
| rag_appropriate_abstention | not applicable | 1/1 agree | N/A | N/A | 67.5 |

Summary:

- Deterministic checks: **31/31** agree with the expected labels.
- Faithfulness: **7/7** bucket agreement (4 faithful, 2 partial, 1 unfaithful). Binary faithful-vs-not confusion: TP 4, TN 3, FP 0, FN 0; mean absolute error 0.0.
- Tool correctness: **4/4** agree. This metric is deterministic for names, order and supplied arguments and calls no model.
- Parsing failures: **0**; judge errors: **0**.
- Answer relevancy scores: eleven 1.0 and one 0.0 (the abstention). **Answer relevancy has no human label in this set** and should not be read as agreement. It scored the abstention answer 0, which is a reminder that it measures relevance to the question, not correct abstention quality.
- Judge latency per case (second run, commit `97cc5dd`): mean 48.9 s, median 51.5 s, max 92.1 s. Deterministic checks take milliseconds.

## 5. Known limitations

- The set has 12 synthetic cases and one model/run. Perfect agreement here shows the wiring and metric semantics behave as intended on these categories; it does **not** prove judge reliability on long, ambiguous, multi-document or adversarial answers.
- Answer relevancy and generated judge reasons are not calibrated and remain advisory.
- No hosted judge provider or paid model was tested. The local model has 13–92 s latency per case, unsuitable for synchronous regression gates.
- Earlier Qwen3 4B result (faithfulness 0 on the reference answer) is a documented model limitation; the same dataset should be rerun before trusting another model.
- DeepEval faithfulness depends on claim/truth extraction; compound sentences, numeric qualifiers and paraphrases can still be misjudged.
- Therefore the default gate uses deterministic metrics only. Enable `EVALBENCH_JUDGE_GATE=1` only with a calibrated judge for the target domain and reviewed thresholds.

## 6. Reproduce

```sh
LOCAL_MODEL_NAME=<installed tool model> LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434/api \
LOCAL_MODEL_API_KEY=local-no-key EVALBENCH_JUDGE=1 EVALBENCH_JUDGE_JSON=1 \
python scripts/calibrate.py
```
