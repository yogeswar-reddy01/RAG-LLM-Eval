.PHONY: install test eval run docker
install:
	pip install -r requirements-dev.txt
test:
	pytest -q
eval:
	python scripts/run_eval.py --fail-under-hit-rate 0.9 --fail-under-abstention 1.0
run:
	uvicorn rag_platform.main:app --reload
docker:
	docker build -t rag-eval-platform . && docker run -p 8000:8000 rag-eval-platform
