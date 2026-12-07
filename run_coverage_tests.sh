#!/bin/bash
# Run the test suite under coverage and generate reports + badge.
# Used both locally and by .github/workflows/coverage.yml.
# Reports are generated even if some tests fail; the script then exits
# with the test suite's status so CI still flags the failure.
set -uo pipefail

cd "$(dirname "$0")"
OUT_DIR=tools/coverage
mkdir -p "$OUT_DIR"

# Run the tests with coverage
coverage run --source=runia_core/ -m unittest discover tests "*test*.py"
TEST_STATUS=$?

set -e
# Generate the coverage report
coverage report
# Generate HTML and XML reports
coverage html -d "$OUT_DIR/html"
coverage xml -o "$OUT_DIR/coverage.xml"
# Generate badge
genbadge coverage -i "$OUT_DIR/coverage.xml" -o "$OUT_DIR/coverage-badge.svg"

exit $TEST_STATUS
