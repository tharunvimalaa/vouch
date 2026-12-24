# Deciding when a receipt reader can be trusted: a selective-risk study

All numbers come from files in `experiments/results/`, produced by the script named in each section.
Intervals are 95%.

## Summary

Vouch reads receipt photos and posts a receipt without review only when its score passes a
threshold certified to keep errors among posted receipts below a chosen limit.

1. **Extraction.** A fine-tuned LayoutLM gets every amount right on 82% of unseen receipts, from
   photos through real OCR. Boosted trees reach 70% and keyword rules 55%.
2. **The planned confirmation failed.** The method, frozen in advance, posted nothing on new receipts
   with any of three LayoutLM models. The order in which it tested thresholds gave up too early.
3. **After a fix, a 10% limit is usable and 5% is not yet dependable.** In a follow-up on the same
   receipts, two of three models posted 67% and 69% with 6.0% and 6.5% errors; the third posted
   nothing. At 5%, all three posted nothing.
4. **The score helps most at strict limits.** It beats model confidence at 5–10%. At 15–20% they tie.
5. **Bad photos break the certificate.** Severe blur, motion blur, 6° rotation and heavy JPEG push errors
   to 19–29% at the 10% limit. The drift monitor catches those, but misses many milder faults.

**No result here is an independent confirmation of the current method.** The one planned confirmation
was run on an earlier version, which failed it.

## 1. Question and related work

Given a photo of a receipt, can its amounts be posted without a person checking, while keeping the
share of wrong postings below a limit α? A receipt is wrong if any of total, subtotal, tax, service
or discount differs from the annotation, including missed and invented fields.

The statistics are not new. Thresholds use
[Learn then Test](https://arxiv.org/abs/2110.01052).
[CaliDoc](https://arxiv.org/abs/2612.17853) bounds missed fields using gold OCR text, and
[Gurram (2026)](https://arxiv.org/abs/2608.14639) controls per-field risk for LLM output. This is an
applied study of the whole-document decision end to end: real OCR, a small local model, degraded
photos, and what happens when the guarantee meets a small calibration set.

## 2. Data and roles

CORD v2 has 1,000 receipts; two exact duplicates were dropped. No receipt has two roles in a study.

| Role | Main study | Confirmation study (roles swapped) |
|---|---|---|
| extractor training / epoch choice | 550 / 50 | 350 / 48 |
| score fitting | 100 | 100 |
| calibration | 298, or 200 per split | 300 |
| evaluation | the remaining 98 per split | 200 |

The confirmation study trains only on the main study's 398 evaluation receipts and evaluates only on
its 600 training receipts, which had never been used to measure risk.

Inspecting *training* receipts exposed two OCR faults. The line-angle classifier turned upright
amounts upside down (2,909 became 6062); disabling it and loosening label alignment raised
recoverable training receipts from 88.3% to 93.0%. Shrinking photos to 960 px lost all text on a
faint receipt, so empty reads are retried at full size. Partial losses are not detected.

## 3. Extraction and ablations (`evaluate_extractors.py`)

LayoutLM v1 was fine-tuned for 8 epochs on annotated text and real OCR output, with random digits
and page shifts. Results cover the 398 receipts no extractor trained on, averaged over three
training seeds. Differences are paired by receipt; intervals resample receipts, not seeds.

| Model | Receipts fully right | Full model's gain |
|---|---|---|
| Keyword rules | 54.8% (50.0–59.3) | 27.5 points (23.0–32.1) |
| Boosted trees, layout features | 69.6% (65.1–73.9) | 12.6 (9.0–16.5) |
| LayoutLM, trained on clean text only | 74.3% (70.2–78.2) | 8.0 (5.5–10.5) |
| LayoutLM, no positions | 78.8% (75.0–82.4) | 3.4 (1.3–5.6) |
| LayoutLM, no augmentation | 80.7% (77.0–84.3) | 1.5 (0.0–3.1) |
| **LayoutLM, full** | **82.2% (78.7–85.5)** | |

![Extractor comparison](figures/extractors.png)

- Training on real OCR output matters most. Positions help a little. The gain from augmentation is
  not established.
- On the official 100-receipt test set the full model scores 82% (seeds 81–84%). Perfect labels on
  the same OCR text would score 96%, so most remaining errors belong to the model.
- The tree baseline first scored 3% because its training had diverged. It was regularised on the dev
  split before being reported, and a test now guards against this.

## 4. Method

**Score.** Twelve signals describe a reading: model probabilities, OCR confidence, whether the
amounts add up, agreement with keyword rules, and conflicts. Boosted decision stumps, fitted on 100
receipts, turn them into one score whose per-signal contributions are exact.

**Threshold.** Candidate thresholds and the starting point are set from the score-fitting receipts.
From there, "error above this threshold exceeds α" is tested on the calibration receipts with exact
binomial tests, from strict to loose, stopping at the first failure. The last threshold that passes
is used. If the first fails, nothing is posted.

### What is and is not guaranteed

If calibration and future receipts are independent draws from the same source, then with probability
at least 90% over the calibration sample, the long-run error rate among posted receipts is at most α.
This does not need the model to be calibrated or the score to be any good. It does not say:

- **that a given receipt is right**, or that errors stay below α in every batch;
- **that a certificate, once issued, is 90% likely to be true.** The 90% covers all calibration draws,
  including those that certify nothing. When certificates are rare, a larger share of them can be
  wrong. This matters at 5%, where most draws certify nothing;
- **anything about different receipts**: another country, scanner or lighting (section 7);
- **anything if limits are shopped for.** The limit must be chosen before looking at the results. The
  slider in the interface is for exploration.

Receipts from the same shop may be related, which would weaken the independence assumption.

### Simulation with known true risk (`guarantee_study.py`)

2,000 calibration sets per case, including cases where the score is misleading. The deployed rule
gave false certificates in at most 5.8% of them, against the allowed 10%.

![Guarantee simulation](figures/guarantee.png)

An earlier version took thresholds from the calibration scores themselves. It also stayed under 10%
here, but the published proof does not cover it, so it was replaced.

## 5. Confirmation study (`confirm_study.py`)

The plan, written before training, is in [CONFIRMATION_PLAN.md](CONFIRMATION_PLAN.md), including what
would count against the method. One split, 300 calibration and 200 test receipts, three seeds.

| Policy | Posted, by seed | Wrong among posted, by seed |
|---|---|---|
| Post everything | 100% | 30% / 34% / 30% |
| Confidence above 0.90 | 62% / 55% / 66% | 9.7% / 9.2% / 13.0% |
| Confidence above 0.95 | 57% / 47% / 60% | 7.0% / 8.6% / 10.1% |
| Confidence above 0.99 | 15% / 12% / 28% | 6.7% / 8.3% / 5.4% |
| Arithmetic agrees | 61% / 59% / 61% | 8.2% / 9.4% / 8.3% |
| **Vouch as planned, 5% and 10%** | **0% / 0% / 0%** | none posted |
| Certified confidence as planned, 10% | 10% / 51% / 0% | 5.3% / 9.8% / – |

**The planned method failed.** At 10%, certified confidence did better, which the plan had named as
evidence against Vouch. These extractors are weaker than the main ones because they had 350 training
receipts instead of 550.

**Why.** Testing began with a very small top-scoring group, where two errors end it. Yet the top 200
of 300 calibration receipts held only 8–12 errors, comfortably under 10%. The rule stopped before
reaching them. The same flaw made it post almost nothing at 15–20% limits on the old pool.

**Fix.** `rule_study.py` compared five test orders on simulations and the old pool only. Starting at
the threshold that looks safest on the score-fitting receipts was chosen: simple, valid by the same
proof, and it stopped giving up at 10–20%.

**Follow-up on the same receipts.** This is not a confirmation, because the failure prompted the change.

| Limit | Policy | Posted, by seed | Wrong among posted | Posted, mean of 300 re-splits |
|---|---|---|---|---|
| 5% | Vouch | 0% / 0% / 0% | – | 17% / 0% / 16% |
| 5% | confidence | 0% / 0% / 0% | – | 2% / 2% / 1% |
| 10% | **Vouch** | **67% / 0% / 69%** | 6.0% (2.6–11.4) / – / 6.5% (3.0–12.0) | 71% / 44% / 72% |
| 10% | confidence | 0% / 51% / 0% | – / 9.8% (4.8–17.3) / – | 10% / 40% / 6% |

![Confirmation](figures/confirmation.png)

The score also carries over to the boosted trees: at 10% it posts 58% with 9.5% errors (4.8–16.3).

## 6. Risk against automation (`risk_study.py`)

Main study: 300 random splits of the 298 pool receipts, 200 to calibrate and 98 to measure. The test
order was chosen partly on this pool, so these figures are optimistic compared with section 5.
"Wrong" pools all posted receipts; splits overlap.

| Limit | Vouch posted (seeds) | Wrong | Confidence posted (seeds) | Wrong |
|---|---|---|---|---|
| 2–3% | under 1% | – | 0% | – |
| 5% | 51% / 13% / 19% | 3.3–6.1% | 9% / 2% / 0% | 6.1–7.9% |
| 7.5% | 81% / 65% / 78% | 4.3–5.0% | 55% / 42% / 9% | 5.6–10.3% |
| 10% | 84% / 82% / 86% | 6.2–6.8% | 81% / 79% / 57% | 6.2–8.0% |
| 15% | 90% / 88% / 90% | 9.8–10.6% | 89% / 87% / 89% | 10.4–10.9% |
| 20% | 96% / 95% / 93% | 12.3–15.1% | 96% / 94% / 97% | 15.1–15.5% |

![Error limits](figures/targets.png)
![Risk against coverage](figures/risk_coverage.png)

- Fixed confidence cut-offs look good here: above 0.95 posts 71–79% with 3.3–7.3% errors. But they
  promise nothing, and the same cut-off gave 7.0–10.1% in section 5.
- Choosing the threshold whose *observed* error is under 5% goes over the limit in about half of splits.
- **Ranking** (area under the risk-coverage curve, lower is better, mean of three seeds): 0.036 for
  Vouch against 0.055 for confidence, difference 0.001 to 0.034. Real but barely separated from zero.

**Signal ablation**, change in ranking error when a group is removed:

| Removed | Change (interval) |
|---|---|
| model probabilities | +0.014 (0.005 to 0.025) |
| conflicts and field count | +0.004 (0.001 to 0.008) |
| arithmetic checks | +0.004 (−0.009 to 0.012) |
| OCR confidence | +0.001 (−0.005 to 0.004) |
| agreement with rules | 0.000 (−0.001 to 0.001) |

The arithmetic checks make good explanations, but their separate value is not established.

### Why 5% is hard: calibration size

Posted calibration receipts needed for one test to pass with 80% probability:

| Limit | True error 1% | 2% | 3% | 4% | 6% |
|---|---|---|---|---|---|
| 5% | 105 | 209 | 515 | | |
| 10% | | 52 | | 104 | 245 |

At a true error of 3%, a 5% limit needs some 500 *posted* receipts, or about 700 in total. This study
has 298, so **the shipped limit is 10% and anything lower is labelled experimental** in the interface.

At 10%, the shipped policy posts 252 of its 298 calibration receipts (85%), 17 of them wrong (6.7%). At
5% it would post 221 (74%), 6 wrong (2.7%), but section 5 shows that a 5% certificate often cannot be
obtained at all. Both pairs are calibration figures, not held-out estimates.

## 7. Degraded photos (`shift_study.py`)

Thirteen simulated faults were applied to the pool and re-read by OCR. The shipped 10% threshold was
then applied unchanged. "None" is the calibration receipts themselves.

| Fault | Read correctly | Posted | Wrong among posted |
|---|---|---|---|
| None | 82% | 85% | 6.7% (4.0–10.6) |
| Low resolution | 74% | 79% | 9.4% (6.0–13.9) |
| JPEG, mild / severe | 76% / 48% | 82% / 57% | 10.7% (7.1–15.3) / **23.4%** (17.3–30.5) |
| Rotation, 2° / 6° | 63% / 37% | 70% / 43% | 14.4% (9.9–19.9) / **28.1%** (20.5–36.8) |
| Blur, mild / severe | 75% / 46% | 80% / 55% | 8.9% (5.6–13.2) / **19.4%** (13.7–26.3) |
| Motion blur | 29% | 34% | **29.0%** (20.4–38.9) |
| Low light | 67% | 69% | 9.7% (6.0–14.6) |
| Shadow | 67% | 74% | 11.8% (7.9–16.8) |
| Angled photo | 79% | 86% | 10.9% (7.4–15.4) |
| Noise | 53% | 57% | 12.9% (8.3–18.9) |
| Faded print | 53% | 58% | 11.6% (7.2–17.4) |

![Degraded photos](figures/shift.png)

- The certificate does not survive bad photos. Four faults (bold) are clearly over the limit, and six
  more have observed error above it.
- The score posts less when photos are bad, but not nearly enough less.
- Recalibrating on degraded receipts restores some automation for milder faults, but certifies nothing
  for blur or motion blur. Better photos are the remedy.
- A 5% threshold is more robust (`shift.json`): only blur and motion blur are clearly over 5% there.

## 8. Drift monitor (`drift_study.py`)

Without labels, the monitor compares the last 50 receipts with the calibration set on three
statistics (Kolmogorov–Smirnov distance) and pauses posting past an alarm level.

**False alarms.** The first version tested at 1% per check, but the service checks after every receipt.
Over a stream of 500 normal receipts it raised a false alarm 31% of the time. The alarm level is now
set by simulation for the whole stream, with a 5% target. Measured rate: 6.8% (5.1–8.7).

**Detection.** Each stream has 100 normal receipts, then 300 in which some are degraded.

![Drift detection](figures/drift.png)

- When every photo is degraded, severe blur, motion blur, severe JPEG, noise, 6° rotation and fading
  are caught within 100 receipts in at least 99% of streams, typically after 16–42.
- **Blind spots.** Within 100 receipts, shadow is caught in 23% of streams, an angled photo in 20% and
  mild blur in 9%. About 19 wrong receipts are posted during 300 shadowed ones, and 20 during 300
  angled ones.
- If only a quarter of photos are degraded, most faults go unnoticed.

The monitor is a safeguard against gross change, not a substitute for auditing some posted receipts.

## 9. Failure analysis (`error_analysis.py`)

54 of 298 pool receipts were read wrongly: 40 because of the model and 14 because of OCR. Missed
subtotals (12), wrong tax values (12) and wrong totals (11) were most common. At the 10% limit, 17 would be posted:

- five mix up tax and service charges;
- four have the wrong total. One is a dropped zero (3,850,000 read as 385,000), and one is an annotation
  gap: the photo shows the total the model found, but CORD does not label it;
- three miss a subtotal, one misses a discount, and one has a misread tax digit;
- three differ only by a tax or service line of zero.

The dropped zero is a tenfold error that passed two arithmetic checks. All errors count equally here;
a real deployment should weigh them by amount.

The eight demo samples are the first eight development receipts, not a selection. At 10%, six are
posted, and three of those are wrong: a service charge filed as tax, a missed subtotal, and a
low-resolution total off by 2. A fourth has no annotated amounts. The interface shows this.

## 10. Speed and memory (`benchmark.py`, Apple M3, 8 cores)

| Field extraction only | Median | 95th percentile | Peak memory | Fully right |
|---|---|---|---|---|
| PyTorch CPU | 41 ms | 61 ms | 852 MB | 81.9% |
| PyTorch GPU (MPS) | 27 ms | 63 ms | 586 MB | 81.9% |
| ONNX CPU (shipped) | 59 ms | 144 ms | 1,146 MB | 81.9% |
| ONNX CPU, int8 | 21 ms | 50 ms | 698 MB | 80.9% |

A whole request takes 0.68 s at the median and 1.55 s at the 95th percentile; OCR is 0.61 s of the
median. An earlier run on the same laptop gave 0.55 s, so expect variation of about 20%.

| Worker processes | Receipts per second | Peak memory per worker |
|---|---|---|
| 1 | 1.3 | 2.1 GB |
| 2 | 1.6 | 1.9 GB |
| 4 | 2.0 | 1.6 GB |

One worker's OCR already uses every core, so extra workers add little. int8 would save about 6% of a
request and costs a point of accuracy, so full precision is the default. ONNX is not faster than
PyTorch here; it lets the server run without PyTorch.

## 11. History of changes

1. The first design used a logistic score and a stricter test order. Both did badly on the pool
   (`risk_v1_preregistered.json`) and were replaced using simulation and the score-fitting receipts.
2. Thresholds were taken from calibration scores. They are now fixed beforehand, as the proof requires.
3. The confirmation study failed, and the test order was changed (section 5).
4. The drift alarm level now accounts for repeated checking (section 8).

Each change after seeing data weakens the evidence. A clean confirmation of the current method needs
receipts that have not been used here.

## 12. Limitations

- One dataset from one country, and small calibration sets.
- The current rule has no untouched confirmation.
- Photo faults are simulated and applied one at a time.
- No LLM or commercial OCR baseline was run.
- Posting is simulated, and reviewer corrections are stored but not used for recalibration.
