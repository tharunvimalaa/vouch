# Progress

## Done
- [x] Research and architecture
- [x] Data, OCR, baselines, LayoutLM with three seeds and four variants
- [x] API, review workflow, React UI, Docker, CI definition
- [x] Baseline policies: post everything, fixed confidence cut-offs, arithmetic only
- [x] Risk against coverage at seven error limits
- [x] Role-swapped confirmation study, planned in advance: **failed**, diagnosed, rule revised
- [x] Guarantee checked in simulations with known risk; assumptions stated in the report
- [x] 13 photo faults; drift monitor corrected for repeated checking and measured on streams
- [x] Paired ablations with intervals, failure analysis, latency, throughput and memory
- [x] UI: evidence from similar receipts, calibration squares, review outcomes, drift distances
- [x] Public release with a downloadable model; GitHub checks pass, including the browser test
- [x] Data, OCR, training and calibration rebuilt from a clean clone

## Not done
- [ ] Clean confirmation of the current rule: needs receipts not used here
- [ ] No LLM or commercial OCR baseline

## Decisions
- Fixed before any result: extractor `full`, seed 0; limit 5%, confidence 90%. The shipped limit is now 10%.
- Every later change to the method is listed in section 11 of `docs/REPORT.md`.
