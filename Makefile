.PHONY: up down serve e2e e2e-fast unit ablation console

up:
	docker compose up -d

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

console:  ## local live website demo on :8000 (single worker, HRE_DEMO_MODE=1)
	HRE_DEMO_MODE=1 HRE_ALLOWED_HOSTS=127.0.0.1,localhost,[::1] uvicorn api.deploy_app:app --host 127.0.0.1 --port 8000 --workers 1
