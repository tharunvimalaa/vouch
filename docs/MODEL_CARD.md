# Model card: Vouch receipt tagger

**What it is.** LayoutLM v1 fine-tuned to label words on receipts (total, subtotal, tax, service,
discount and 14 other classes), exported to ONNX, with the decision policy calibrated for it.

**Training data.** 550 CORD v2 receipts, as annotated text and as RapidOCR output. The policy's score
was fitted on 100 more, and its threshold on another 298.

**Results.** On 398 receipts it was not trained on, this configuration gets every amount right on 82%
(95% interval 79–85%, mean of three seeds; this is seed 0). At a 10% error limit the policy posts 85%
of its own calibration receipts with 6.7% wrong. Those last two are calibration figures, not
held-out estimates. The method has no independent confirmation: see the technical report, section 5.

**Use.** Demonstration and research on receipts like CORD's: photos of Indonesian receipts. Recalibrate
on your own labelled documents before relying on the error limit.

**Do not use it** to post real transactions unattended. It misreads digits, confuses tax with service
charges, and its drift monitor misses some bad photos, notably shadows.

**Licence.** MIT. Base model by Microsoft (MIT). Trained on CORD v2 by NAVER CLOVA (CC BY 4.0). See
`NOTICE.md`.
