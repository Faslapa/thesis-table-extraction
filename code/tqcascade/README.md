# TQ-Cascade

A quality-aware, cost-aware cascade for post-correcting tables extracted from PDFs.

The framework does not extract tables. It decides what to do with tables that have
already been extracted — accept them, repair them deterministically, hand them to a
local model, escalate to a frontier model, or give up and ask a human — and it
verifies whatever comes back.

## Why this exists

Extraction tools return a table whether or not they succeeded. Nothing in Camelot,
pdfplumber or an OCR pipeline tells you that the header was split across two rows, or
that a row collapsed into its first cell. Sending every table to a strong LLM fixes
that but is expensive and, on already-clean tables, actively harmful. This package
scores each extraction, spends the cheapest sufficient effort on it, and checks the
result.

## The ladder

```
                       ┌─ accept (no model runs)              cost 0
   Candidate Score ────┼─ rule repair ──fail──┐               cost 0
                       ├─ local LLM ──────fail┼──┐            no fee, local compute
                       └─ frontier LLM ───fail┼──┼──► human   billed per call
                                              └──┘
```

Routing assigns a *starting* tier. A tier whose output fails validation escalates to
the next one; only an exhausted ladder reaches a human. Every tier sees the original
extraction — a failed tier never passes its bad output downstream.

Two checks decide "fail", and neither needs ground truth:

- **faithfulness** — no invented, dropped or altered values; no replayed header rows
- **non-regression** — the correction must not lower the TQI that routing was based on

## Modules

| Module | Contents |
|---|---|
| `metrics.py` | TQI and Candidate Score (routing signals); TEDS, GriTS, cell-F1, numeric preservation (evaluation only) |
| `routing.py` | tier definitions, thresholds, key-value and non-table predicates, disagreement escalation |
| `validation.py` | ground-truth-free faithfulness checks on a correction |
| `correctors.py` | generic rule repairs; Ollama and OpenAI backends |
| `cascade.py` | the escalation orchestrator |
| `benchmark.py` | synthetic corruption benchmark with known ground truth |
| `extract.py` | multi-strategy extraction from real PDFs |
| `evaluate.py` | the seven experiments |
| `report.py` | figures |
| `run_pdf.py` | run the cascade over real PDFs |

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install pandas matplotlib pdfplumber "camelot-py" opencv-python-headless
```

Camelot is optional; without it the two pdfplumber strategies still provide the
independent views that disagreement detection needs.

For the LLM tiers, run Ollama and pull the models you want to use as the local and
frontier tiers:

```bash
ollama serve
```

## Running

Tests:

```bash
./.venv/bin/python work/tests/test_tqcascade.py
```

The cascade over a real PDF:

```bash
./.venv/bin/python work/tqcascade/run_pdf.py --input inputs/pdfs/your.pdf --out outputs/run --no-llm
```

The full evaluation (slow; model calls are cached on disk, so re-runs are instant):

```bash
./.venv/bin/python work/tqcascade/evaluate.py --out outputs/tqcascade_eval --size 80
./.venv/bin/python work/tqcascade/report.py --results outputs/tqcascade_eval/results.json
```

## Tuning

Everything the policy decides lives in one frozen dataclass, `RoutingPolicy`, so a
threshold sweep is a loop over constructor arguments rather than an edit to the code:

```python
policy = RoutingPolicy(accept_threshold=0.85, rule_threshold=0.70, local_threshold=0.45)
```

## Caveats worth stating in the write-up

- The **frontier tier is a stand-in**. With no API key available, the experiments use
  `qwen2.5:14b` as a stronger tier above `qwen2.5:7b`. This measures a capability
  gradient, not GPT-4. The OpenAI backend is implemented but unexercised.
- The **benchmark is synthetic**. Its faults are modelled on the failure modes named in
  the literature and observed in the real runs, but it is generated, not sampled from
  a public corpus. Absolute numbers should be read as relative comparisons between
  tiers and policies.
- **TQI has a label-column ceiling.** Because `numeric_body_ratio` counts text label
  columns, a table with one label column cannot exceed `1 - 0.3/n_columns`. A
  three-column table tops out at 0.900. Thresholds interact with column count.
- **TQI has a sparse-grid blind spot.** `row_width_consistency` measures how *equal*
  rows are, not how *full*, so a uniformly shredded grid scores a perfect 1.0 on that
  component. `sparsity_penalty` / `candidate_score_extended` address this and are
  reported as a proposed refinement rather than folded silently into the metric.
