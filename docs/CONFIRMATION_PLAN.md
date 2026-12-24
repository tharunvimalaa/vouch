# Confirmation study: plan

Written before any model in this study was trained. The first study's method was revised after
seeing results on its pool, so those receipts cannot confirm the revision.

**Role swap.** The 600 receipts that trained the first models have never been used to measure risk.
Here they are the evaluation data, and new extractors are trained only on the other 398.

| Role | Receipts |
|---|---|
| extractor training / epoch selection | 350 / 48, from the old pool and score-fitting set |
| score fitting | 100 of the 600 |
| calibration | 300 of the 600 |
| final test, used once | 200 of the 600 |

Assignment is a seeded shuffle (seed 2026). Nothing is tuned: training settings, the 12 signals,
the boosted-stump score and the certified rule are those in the code when this file was written.
Three training seeds are run and all are reported.

**Primary question.** At limits of 5% and 10% (90% confidence), what share of the 200 test receipts
is posted, and what share of those is wrong? Exact 95% intervals are given.

**Comparisons, on the same test receipts.** Post everything; model confidence above 0.90, 0.95 and
0.99; post when the arithmetic checks pass; the highest threshold-coverage with observed calibration
error under the limit; the certified rule on model confidence; Vouch on top of boosted trees.

**What would count against the method.** Error among posted receipts whose interval lies wholly above
the limit, or certified coverage no better than certified model confidence.

**Known imperfections.** The OCR settings were chosen by inspecting receipts among these 600, and
errors on 50 of them (the old dev set) were read. Neither involved the score or the threshold.

---

# Addendum, written after the planned analysis was run

**The confirmation failed.** The frozen method certified nothing for any LayoutLM seed at 5% or 10%.
Everything above this line is unchanged; its results are in `experiments/results/confirm.json`.

**Follow-up.** Suspected cause: the test sequence starts at a very small top-scoring group, where two
errors end it. Alternative test orders are compared in `scripts/rule_study.py` on simulations and on the
*old* pool only. The one chosen there is then run on the confirmation receipts. That run is a
**follow-up, not a confirmation**: the failure on these receipts is what prompted the change.
