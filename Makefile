smoke:
	python scripts/run_experiment.py --profile smoke
standard:
	python scripts/run_experiment.py --profile standard && python scripts/make_report.py results/standard/results.json
test:
	pytest -q
repro:
	python scripts/verify_reproducibility.py
