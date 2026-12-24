.PHONY: demo setup data model study serve check e2e
PY = uv run python

demo:             ## run the app with the released model; needs uv and Node
	uv sync --no-default-groups
	cd web && npm ci && npm run build
	uv run --no-default-groups vouch download
	uv run --no-default-groups vouch serve
setup:            ## install Python and web dependencies, build the UI
	uv sync
	cd web && npm ci && npm run build
data:             ## download CORD (2.3 GB) and run OCR
	$(PY) scripts/prepare_data.py
model:            ## train the deployed model and calibrate its policy
	$(PY) scripts/train.py --only full --seeds 0
	$(PY) scripts/export.py
study:            ## every experiment in docs/REPORT.md (hours)
	$(PY) scripts/train.py
	$(PY) scripts/evaluate_extractors.py
	$(PY) scripts/design_study.py
	$(PY) scripts/risk_study.py
	$(PY) scripts/guarantee_study.py
	$(PY) scripts/rule_study.py
	$(PY) scripts/confirm_study.py
	$(PY) scripts/shift_study.py
	$(PY) scripts/export.py
	$(PY) scripts/drift_study.py
	$(PY) scripts/error_analysis.py
	$(PY) scripts/benchmark.py
	$(PY) scripts/figures.py
serve:
	uv run vouch serve
check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest -m "not e2e"
e2e:              ## needs `make model` and `uv run playwright install chromium`
	uv run pytest -m e2e
