.PHONY: up down e2e e2e-fast unit ablation

up:
	docker compose up -d --build

down:
	docker compose down

unit:
	pytest tests/unit -q

e2e:
	pytest tests/e2e -q

e2e-fast:
	pytest tests/e2e -q -m "not llm"

ablation:
	python -m eval.run_ablation --all
