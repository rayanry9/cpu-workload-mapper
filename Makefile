.PHONY: setup hotspot test quick eval report package clean

setup:            ## Create the environment and install dependencies
	uv sync

hotspot:          ## Build the HotSpot static library and binaries
	$(MAKE) -C extern/HotSpot

test:             ## Run the full test suite
	uv run pytest

quick:            ## Fast end-to-end benchmark smoke test
	uv run python scripts/evaluate.py --quick

eval:             ## Reproduce the full benchmark (23 floorplans x 4 suites)
	uv run python scripts/evaluate.py --all

report:           ## Compile the Typst report
	typst compile --root . report/report.typ report/report.pdf

package:          ## Build and validate dist/workload-mapper-submission.zip
	bash scripts/package_submission.sh

clean:            ## Remove caches and packaging output
	rm -rf dist .pytest_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
