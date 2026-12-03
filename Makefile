.PHONY: up down serve e2e e2e-fast unit ablation console workbench

up:
	docker compose up -d --build

down:
	docker compose down

serve:
	uvicorn api.main:create_app --factory --port 8000

unit:
	pytest tests/unit -q

e2e:
	pytest tests/e2e -q

e2e-fast:
	pytest tests/e2e -q -m "not llm"

ablation:
	python -m eval.run_ablation --all

console:  ## local demo console on :8800; needs the API running and the same HRE_JWT_SECRET
	python -m ui.server

workbench:  ## chat-style demo UI on :8800 (sources and trace panels); same requirements as console
	python -m ui.server --ui workbench
