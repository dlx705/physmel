.PHONY: help install dev lint type test smoke docker clean

PKG := physmel

help:
	@echo "install  install the package and runtime dependencies"
	@echo "dev      install with the development toolchain"
	@echo "lint     run ruff, black --check and isort --check"
	@echo "type     run mypy --strict on the package"
	@echo "test     run the full pytest suite"
	@echo "smoke    run the two-step end-to-end training smoke"
	@echo "docker   build the container image"
	@echo "clean    remove caches and build artifacts"

install:
	pip install "torch==2.1.*" torchdiffeq numpy
	pip install -e . --no-deps

dev:
	pip install -e ".[dev]" --no-deps
	pip install ruff black isort mypy pytest pre-commit

lint:
	ruff check .
	black --check .
	isort --check-only .

type:
	mypy --strict src/$(PKG)

test:
	pytest -q

smoke:
	python -m $(PKG).operations fit --config configs/experiment/_smoke.json --out runs/smoke

docker:
	docker build -t $(PKG):latest .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist src/*.egg-info runs
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
