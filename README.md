# Vouch

Vouch was developed locally in October 2026 and published to GitHub in December 2026. Git wasn't used during development, so the commit history begins at publication and doesn't reflect the original timeline.

**Reads receipts, posts the ones it can stand behind, and sends the rest to a person.**

Extraction models are usually right, and wrong without warning. Vouch puts a limit on that:
you choose the error rate you can accept among automatically posted receipts, and it finds the
score threshold that statistical testing supports. If no threshold qualifies, nothing is posted.

It is an applied research project, not a finished product.

![A misread total is held for review](docs/screenshots/review.jpg)

*OCR read 83,716 as 93,716 and the model was 99.4% sure of it. The amounts do not add up, so
Vouch held the receipt.*

## Try it

With Docker, which is all you need (the first start downloads a 415 MB model):

```bash
git clone https://github.com/tharunvimalaa/vouch && cd vouch
docker compose up --build     # then open http://127.0.0.1:8000
```

Without Docker, with [uv](https://docs.astral.sh/uv/) and Node 24: `make demo`.

Click sample 5 to see a misread total held back. Click sample 4 to see a mistake that is posted: an
error limit allows some, and the app says so.

## Results

Measured from photos through real OCR on [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2),
a public set of Indonesian receipts. A receipt counts as right only if total, subtotal, tax, service
and discount are **all** right.

**Reading receipts**, on 398 receipts the models were not trained on (95% intervals):

| Vouch (LayoutLM) | Boosted trees | Keyword rules |
|---|---|---|
| **82%** right (79–85%) | 70% (65–74%) | 55% (50–59%) |

**Deciding what to post**, at a 10% error limit. These rows are different kinds of evidence:

| Evidence | Vouch posted (three models) | Wrong among posted | Using model confidence instead |
|---|---|---|---|
| **Development.** Repeated splits of the receipts used to choose the method, so optimistic | 84% / 82% / 86% | 6–7% | 81% / 79% / 57% posted |
| **Planned confirmation.** Written down first, run once on 200 new receipts | **0% / 0% / 0%: failed** | – | 10% / 51% / 0% posted |
| **Follow-up.** Repaired method on those same 200 receipts | 67% / 0% / 69% | 6.0% / – / 6.5% | 0% / 51% / 0% posted |
| **Independent confirmation of the current method** | **not done** | | |

The planned test failed because of the order in which thresholds were tried.
[The report](docs/REPORT.md#5-confirmation-study-confirm_studypy) explains the failure and the repair. The
app posts 85% of its own calibration receipts, with 6.7% wrong. That is a calibration figure and not a
measure of performance.

**Limits below 10% are experimental.** At 5% the follow-up posted nothing for any model. A dependable 5%
limit needs roughly 700 labelled receipts, and there are 298.

![Error limits against automation, development data](docs/figures/targets.png)

*Development data: repeated splits, thin lines are individual models.*

A request takes 0.68 s at the median on an Apple M3, of which OCR is 0.61 s. The
[technical report](docs/REPORT.md) covers ablations, 13 kinds of photo damage, drift detection and failures.

## How it works

```mermaid
flowchart LR
  A[Photo] --> B[OCR] --> C[LayoutLM<br/>labels each word] --> D[Amounts]
  D --> E[12 signals<br/>confidence, legibility,<br/>do the sums add up?]
  E --> F{Score above<br/>certified threshold?}
  F -- yes --> G[Post]
  F -- no --> H[Review]
  E --> I[Drift monitor] -. pauses posting .-> F
```

The score is a sum of per-signal effects, so the interface shows exactly why a receipt was held.
The policy page draws every calibration receipt, so you can watch the trade-off as you move the limit:

![Risk policy](docs/screenshots/policy.png)

Design choices are explained in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Reproduce it

Needs uv, Node 24 and about 6 GB of disk. No GPU is required, but training is much faster with Apple
MPS or CUDA.

```bash
make setup     # dependencies and UI
make data      # downloads 2.3 GB, then about 10 minutes of OCR on an M3
make model     # trains and calibrates, about 15 minutes on an M3 GPU
make serve     # http://127.0.0.1:8000
```

Rebuilt this way from a clean clone on the same laptop, the data and OCR came out identical. Training is
not bit-for-bit repeatable: the rebuilt model got 242 of 298 calibration receipts right against 244 for
the released one, and at the 10% limit posted 247 with 12 wrong against 252 with 17 wrong.

`make study` repeats every experiment. `make check` runs lint, types and tests, and `make e2e` drives
the real app in a browser. To serve your own model in Docker:
`VOUCH_MODEL=./artifacts/model docker compose up --build`. If port 8000 is taken, set `VOUCH_PORT`.

## Limits

- The certificate covers receipts like the calibration set: photos of Indonesian receipts from
  one dataset. **Recalibrate on your own documents before relying on it.**
- It limits the error rate over many receipts. It does not say that a given receipt is right.
- Bad photos break the certificate: blur, motion blur, strong rotation and heavy compression raise
  errors to 19–29%. The drift monitor catches those, but misses many milder faults such as shadows.
  Audit a sample of posted receipts.
- The statistics are established methods applied to this problem, not new ones.
- The method was [revised several times](docs/REPORT.md#11-history-of-changes), so the current version
  still needs a test on untouched data.
- There is no login. The server binds to localhost by default.

## Layout

| Path | Contents |
|---|---|
| `src/vouch/risk/control.py` | threshold certification |
| `src/vouch/extraction.py` | amounts and signals |
| `src/vouch/models/` | LayoutLM training and inference, baselines |
| `src/vouch/monitoring/` | drift monitor |
| `src/vouch/serving/` | API, storage |
| `web/` | React interface |
| `scripts/`, `experiments/results/` | experiments and their saved output |

Code and model weights are MIT licensed. CORD, including `samples/`, is CC BY 4.0. See [NOTICE.md](NOTICE.md)
and the [model card](docs/MODEL_CARD.md).
