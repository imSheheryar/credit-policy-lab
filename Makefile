.PHONY: help install eda sim dbt truth causal policy experiments dashboard tables hero all app test lint format clean

PY ?= python3
DBT_DIR := dbt_project

help:
	@echo "Credit Policy Lab - available targets"
	@echo "  install      pip install -e '.[dev]'"
	@echo "  eda          UCI download + simulator-vs-UCI calibration figure"
	@echo "  sim          run the semi-synthetic portfolio simulator -> DuckDB warehouse"
	@echo "  dbt          dbt build (staging, point-in-time features, tests)"
	@echo "  truth        Monte-Carlo ground-truth CATE grid (evaluation only)"
	@echo "  causal       nuisances, calibration, DR-Learner, CausalForest, DML, refutations"
	@echo "  policy       OPE, DR policy tree, constrained LP, guardrails, frontier, forced sims"
	@echo "  experiments  SRM lab, CUPED / ML-CUPED, switchback vs user-level A/B"
	@echo "  dashboard    export the commit-friendly Streamlit bundle (artifacts/dashboard)"
	@echo "  tables       regenerate README / report tables from artifacts"
	@echo "  hero         build the LinkedIn hero image (linkedin/hero.png)"
	@echo "  all          full pipeline from raw data to all figures (~45 min on 4 cores)"
	@echo "  app          launch the Streamlit dashboard"
	@echo "  test / lint  pytest / ruff + mypy"

install:
	pip install -e ".[dev]"
	cp -n $(DBT_DIR)/profiles.example.yml $(DBT_DIR)/profiles.yml || true

eda:
	$(PY) -m credit_policy_lab.pipelines.run_eda

sim:
	$(PY) -m credit_policy_lab.pipelines.run_sim

dbt:
	cd $(DBT_DIR) && dbt build --profiles-dir . --quiet

truth:
	$(PY) -m credit_policy_lab.pipelines.run_truth_grid

causal:
	$(PY) -m credit_policy_lab.pipelines.run_causal

policy:
	$(PY) -m credit_policy_lab.pipelines.run_policy

experiments:
	$(PY) -m credit_policy_lab.pipelines.run_experiments

dashboard:
	$(PY) -m credit_policy_lab.pipelines.export_dashboard

tables:
	$(PY) scripts/build_tables.py

hero:
	$(PY) linkedin/make_hero.py

all: eda sim dbt truth causal policy experiments dashboard tables hero
	@echo "Done. Figures in reports/figures, artifacts in artifacts/. Launch the dashboard with 'make app'."

app:
	streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest

lint:
	ruff check src app tests scripts
	mypy src

format:
	ruff check --fix src app tests
	ruff format src app tests

clean:
	rm -rf data/raw/*.parquet data/warehouse.duckdb models artifacts/*.parquet artifacts/*.json \
	       $(DBT_DIR)/target $(DBT_DIR)/logs .pytest_cache
