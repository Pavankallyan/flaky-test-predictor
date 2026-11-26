# Flaky Test Predictor — shortcuts (see README "Make shortcuts")
PY ?= python3

.PHONY: setup test generate train score demo clean

setup: ## install dependencies (+ pytest for the test suite)
	$(PY) -m pip install -r requirements.txt pytest

test: ## run the pytest suite
	$(PY) -m pytest tests/ -q

generate: ## create data/test_history.csv + data/labels.csv
	$(PY) src/generate_data.py

train: ## train + 5-fold CV + save models/flaky_model.pkl
	$(PY) src/train.py

score: ## rank tests by P(flaky) (needs a trained model; run make train first)
	$(PY) src/score.py

demo: ## score a hand-built 3-test suite end to end
	$(PY) examples/score_walkthrough.py

clean: ## remove caches and generated data/model (both are git-ignored)
	rm -rf .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf data models
