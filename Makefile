.PHONY: install test lint run figures clean

install:
	python3 -m pip install -e ".[dev]"

run:
	digisylva-uq run-all --config configs/default.yaml

test:
	pytest

lint:
	ruff check src tests

clean:
	rm -rf outputs/tables/* outputs/figures/* outputs/spatial/*
