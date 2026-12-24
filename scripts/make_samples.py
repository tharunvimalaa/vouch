"""Write demo receipts to samples/. They come from the dev split, so none was used to fit the
extractor, the score or the threshold. They are the first eight in the shuffled split, not a
selection. Two are degraded. answers.json holds the CORD annotation of each."""

import json

from PIL import Image

from vouch.config import Settings
from vouch.data.corruptions import CORRUPTIONS
from vouch.data.io import load_processed

settings = Settings()
docs, splits = load_processed(settings.data_dir)
settings.samples_dir.mkdir(exist_ok=True)
answers = {}
for i, doc_id in enumerate(splits["dev"][:8]):
    name = f"receipt-{i + 1}" + {6: "-blur", 7: "-low_resolution"}.get(i, "")
    answers[name] = docs[doc_id].record
    image = Image.open(settings.data_dir / "processed" / "images" / f"{doc_id}.png").convert("RGB")
    fault = {6: "blur", 7: "low_resolution"}.get(i)
    if fault:
        image = CORRUPTIONS[fault](image)
    image.thumbnail((1400, 1400))
    image.save(settings.samples_dir / f"{name}.jpg", quality=88)
(settings.samples_dir / "answers.json").write_text(json.dumps(answers, indent=1) + "\n")
