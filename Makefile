.PHONY: setup lint test check
setup:
	python -m pip install -e ".[dev,text]"
lint:
	ruff check .
	ruff format --check .
test:
	pytest -q
check: lint test
.PHONY: doctor
doctor:
	python -m saplex.locks
