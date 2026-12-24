# Architecture

## Decision the system makes

For each receipt: **post automatically** or **send to review**. A document is *wrong* if any
of its header amounts (total, subtotal, tax, service, discount) differs from the source,
including a missed or invented field. The target is
`P(wrong | auto-posted) ≤ α` with confidence `1 − δ`.

The document is the unit of calibration because it is the unit of the decision, and because
fields within one receipt are correlated.

## Pipeline

```mermaid
flowchart LR
  A[Receipt image] --> B[RapidOCR<br/>words + boxes]
  B --> C[LayoutLM token<br/>classifier]
  C --> D[Field assembly +<br/>amount parsing]
  D --> E[Signals: probabilities,<br/>OCR confidence, arithmetic]
  E --> F[Score model]
  F --> G{score ≥ certified<br/>threshold?}
  G -- yes --> H[Auto-post]
  G -- no --> I[Review queue] --> J[Human correction<br/>stored as labels]
  E --> K[Drift monitor] -. alarm: stop auto-posting .-> G
```

## Data splits (document level)

| Split | Source | Docs | Used for |
|---|---|---|---|
| fit | CORD train | 550 | extractor weights |
| dev | CORD train | 50 | model selection |
| score_fit | pool | 100 | fusion score weights |
| calib / eval | pool | 298, resampled 200/98 | threshold and measurement |

The pool is drawn from the other 198 CORD train documents plus the official validation and test sets
(998 unique receipts in total; two exact duplicates were dropped).
The score is never fitted on the documents that set the threshold.
A second study swaps the roles: see [CONFIRMATION_PLAN.md](CONFIRMATION_PLAN.md).
Field-extraction F1 is also reported on the official 100-document test set.

## Components

| Component | Choice | Why |
|---|---|---|
| OCR | RapidOCR (ONNX) | runs on CPU, permissive licence, gives word boxes |
| Extractor | LayoutLM v1 base | uses 2-D position, MIT weights, small enough for a laptop |
| Baselines | keyword rules; boosted trees on layout features; LayoutLM with positions removed | each removes one capability |
| Score | boosted stumps over 12 named signals | non-linear, yet each signal's contribution is exact |
| Risk control | Learn-then-Test, exact binomial tests; grid and starting point set on the score-fitting receipts | finite-sample, distribution-free |
| Drift monitor | KS distance on three statistics, alarm level simulated for a 500-receipt stream | needs no labels; accounts for checking after every receipt |
| Tracking | MLflow (local SQLite) | params and metrics per training run |
| Serving | FastAPI + SQLite | one process, no external services |
| UI | React + TypeScript | upload, box overlay, review queue, risk explorer |
| Inference | ONNX Runtime | lets the serving image leave out PyTorch; int8 is available but OCR dominates latency |

## Deliberately left out

Kafka, Kubernetes, a feature store and a vector database: none solves a problem this system
has at this scale. No LLM API: the point is a model whose behaviour can be measured.

## Failure behaviour

- OCR finds no words, or no total is extracted: always review.
- No threshold can be certified at the requested α: everything goes to review.
- Drift alarm: auto-posting is suspended until recalibration.
- Upload is not an image, or is too large: rejected with a clear error.
