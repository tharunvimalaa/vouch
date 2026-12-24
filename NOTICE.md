# Third-party material

**CORD v2** (`samples/`, screenshots, and the data used for training and evaluation), by Park et al.,
"CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", NAVER CLOVA, 2019.
[Source](https://huggingface.co/datasets/naver-clova-ix/cord-v2), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: images were resized, two samples
were degraded, and amounts are drawn over them in the interface. The full dataset is not included
here; `make data` downloads it from the source.

**LayoutLM base** (`microsoft/layoutlm-base-uncased`), the starting point of the released weights,
Copyright (c) Microsoft Corporation, MIT License. The MIT permission text is in `LICENSE`.

**RapidOCR** models are downloaded by the `rapidocr` package (Apache-2.0) and are not included here.
