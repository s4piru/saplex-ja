.PHONY: setup lint test test-web check
setup:
	python -m pip install -e ".[dev,text]"
lint:
	ruff check .
	ruff format --check .
test:
	pytest -q
# The web client is tested by the test runner of Node, with no package to install. The test files are prerequisites
# because node passes over a file name that matches nothing: this way a missing file stops make.
WEB_TESTS = tests/web/app.test.mjs tests/web/measure.test.mjs tests/web/page.test.mjs tests/web/protocol.test.mjs \
	tests/web/resampler.test.mjs tests/web/worklets.test.mjs
test-web: $(WEB_TESTS)
	node --test --test-reporter=spec $(WEB_TESTS)
check: lint test-web test
.PHONY: doctor
doctor:
	python -m saplex.locks
