# TQ-Cascade: quality-aware post-correction of tables extracted from PDFs

Extraction tools such as Camelot, pdfplumber and OCR pipelines return a table whether
or not they succeeded. Nothing in their output tells you that a header was split across
two rows or that a row collapsed into its first cell. Sending every table to a strong
LLM fixes much of that, but it is expensive and can damage tables that were already
clean.

**TQ-Cascade** scores each extracted table, spends the cheapest sufficient effort on it,
and verifies whatever comes back. It does not extract tables itself. It decides what to
do with tables that have already been extracted: accept them, repair them with
deterministic rules, hand them to a local model, escalate to a frontier model, or pass
them to a human.

This repository holds the code, data and results behind my dissertation and the
accompanying paper.

![Pipeline](results/figures/fig_pipeline.png)

## How it works

```
                       ┌─ accept (no model runs)              cost 0
   Candidate Score ────┼─ rule repair ──fail──┐               cost 0
                       ├─ local LLM ──────fail┼──┐            no fee, local compute
                       └─ frontier LLM ───fail┼──┼──► human   billed per call
                                              └──┘
```

Routing assigns a *starting* tier from a ground-truth-free quality score (TQI /
Candidate Score). A tier whose output fails validation escalates to the next one, and
only an exhausted ladder reaches a human. Every tier sees the original extraction, so a
failed tier never passes bad output downstream.

Two checks decide "fail", and neither needs ground truth:

- **Faithfulness:** no invented, dropped or altered values, and no replayed header rows.
- **Non-regression:** the correction must not lower the quality score that routing was
  based on.

## Results

80-table benchmark, local tier `qwen2.5:7b`, frontier tier `gpt-5`. Quality is mean
TEDS against ground truth (higher is better). Cost uses a nominal 0.08 per frontier
call and 0.50 per table sent to human review.

| Approach | Development set TEDS | Cost | Held-out set TEDS | Cost |
|---|---|---|---|---|
| No post-processing | 0.840 | 0.00 | 0.846 | 0.00 |
| Rules on every table | 0.895 | 0.00 | 0.900 | 0.00 |
| Local 7B model on every table | 0.857 | 0.00 | 0.848 | 0.00 |
| GPT-5 on every table | 0.942 | 6.40 | 0.941 | 6.40 |
| GPT-5 on every table, validated | 0.919 | 9.90 | 0.924 | 9.90 |
| **TQ-Cascade** | **0.901** | **1.14** | **0.909** | **3.30** |

Other findings:

- The routing score tracks true table quality closely: Spearman ρ = 0.91 with TEDS on
  the development set and 0.94 on the held-out set.
- An unvalidated local 7B model loses numeric values (only 96% preserved). The
  faithfulness checks catch this, which is why every LLM tier is validated.
- On 30 scanned tables, OCR output was already clean enough that the cascade accepted
  all of them at zero cost.

![Cost versus quality](results/figures/fig_baselines.png)

## Repository layout

```
code/tqcascade/   the package (routing, metrics, validation, correctors, cascade, experiments)
code/tests/       self-contained test suite (106 checks)
input/            source tables for the scanned-document benchmark
results/          saved model answers, experiment outputs and figures
```

| Module | Contents |
|---|---|
| `metrics.py` | TQI and Candidate Score (routing signals); TEDS, GriTS, cell-F1, numeric preservation (evaluation only) |
| `routing.py` | tier definitions, thresholds, key-value and non-table predicates, disagreement escalation |
| `validation.py` | ground-truth-free faithfulness checks on a correction |
| `correctors.py` | generic rule repairs; Ollama and OpenAI backends |
| `cascade.py` | the escalation orchestrator |
| `benchmark.py` | synthetic corruption benchmark with known ground truth |
| `scanned.py` | scanned-document benchmark (rendering, degradation, OCR) |
| `extract.py` | multi-strategy extraction from real PDFs |
| `evaluate.py`, `evaluate_holdout.py`, `evaluate_scanned.py` | the experiments |
| `select_and_ablate.py`, `threshold_cv.py`, `ablation.py` | threshold selection, cross-validation, component ablation |
| `report.py`, `figures_week2.py` | figures |
| `run_pdf.py` | run the cascade over real PDFs |

## Getting started

Python 3.11+ is required. OCR experiments also need Tesseract 5.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests:

```bash
python code/tests/test_tqcascade.py
```

Run the cascade on your own PDF (rules only, no model needed):

```bash
python code/tqcascade/run_pdf.py --input your.pdf --out results/my_run --no-llm
```

### Reproducing the reported results

All model answers are cached in `results/`, so these commands need no network and no
API key:

```bash
python code/tqcascade/evaluate.py --out results/tqcascade_eval_gpt5 --size 80 --seed 20260804 --frontier-backend openai --frontier-model gpt-5 --rule-vs-llm-size 25 --offline
python code/tqcascade/select_and_ablate.py --eval-dir results/tqcascade_eval_gpt5
python code/tqcascade/threshold_cv.py --eval-dir results/tqcascade_eval_gpt5
python code/tqcascade/evaluate_holdout.py --out results/tqcascade_holdout --size 80 --seed 20260919 --offline
python code/tqcascade/evaluate_scanned.py --out results/tqcascade_scanned_v2 --offline
python code/tqcascade/figures_week2.py --eval-dir results/tqcascade_eval_gpt5 --scanned-dir results/tqcascade_scanned_v2 --out results/regenerated_figures
```

`--rule-vs-llm-size 25` matches the 25-table rules-vs-LLM experiment reported in the
dissertation (the script's default is 30).

New model calls need [Ollama](https://ollama.com) with `qwen2.5:7b` and an
`OPENAI_API_KEY`. Drop `--offline` to make them.

## Tuning

Everything the policy decides lives in one frozen dataclass, `RoutingPolicy`, so a
threshold sweep is a loop over constructor arguments rather than an edit to the code:

```python
policy = RoutingPolicy(accept_threshold=0.85, rule_threshold=0.70, local_threshold=0.45)
```

## Limitations

- **The main benchmark is synthetic.** Its faults are modelled on failure modes named
  in the literature and seen in real runs, but they are generated rather than sampled
  from a public corpus. Read absolute numbers as comparisons between tiers and
  policies.
- **TQI has a label-column ceiling.** Because `numeric_body_ratio` counts text label
  columns, a table with one label column cannot exceed `1 - 0.3/n_columns`. A
  three-column table tops out at 0.900, so thresholds interact with column count.
- **TQI has a sparse-grid blind spot.** `row_width_consistency` measures how *equal*
  rows are, not how *full*, so a uniformly shredded grid scores 1.0 on that component.
  `sparsity_penalty` and `candidate_score_extended` address this and are reported as a
  proposed refinement.
- The real-world report used in the dissertation (Earth Resources Regulator, Victoria,
  *Annual Statistical Report FY 2023-24*, resources.vic.gov.au) is not redistributed
  here. Its extraction outputs are in `results/annual_report_run/`.

## License

[MIT](LICENSE)
