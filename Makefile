# Credit Risk MLOps - local-first control plane. Everything here is $0:
# Docker Compose stack + Python CLIs. AWS targets are week-5, demo-window only.
.PHONY: install lint type test up down logs rollback rollback-drill drift-demo \
        register-gate-check aws-stop-demo clean

PY ?= python

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

type:
	mypy src

test:
	$(PY) -m pytest tests -m "not slow"

up:
	docker compose up -d --build
	@echo "API via nginx: http://localhost:8080/health  (prod/canary pools behind weights.json)"

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

drift-demo:            # headline proof 1: simulated drift event + alert + trigger
	$(PY) -m creditrisk.drift --replay demo

rollback:              # headline proof 2: revert current state to previous production
	$(PY) -m creditrisk.rollback

rollback-drill:        # seed A/B bad-canary state, then roll back, print receipt
	$(PY) -m creditrisk.rollback --simulate

# Week 3: wire this to MlflowClient once a model exists (registry.py).
register-gate-check:
	@echo "implement in week 3: python -m creditrisk.registry --check-run <run_id>"

# Free-tier hygiene: nothing on AWS may idle between demos.
aws-stop-demo:
	@echo "aws ec2 stop-instances --instance-ids <demo-instance>  # t3.micro 750h/mo ceiling"

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +
