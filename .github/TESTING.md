# Automated Testing and Coverage

## Setup

Use Python 3.11 with an activated virtual environment.
Install dependencies from the repository root:

    python -m pip install -r requirements-test.txt
    python -m pip check

## Continuous Integration

GitHub Actions runs on pull requests, pushes to main,
and manual dispatches.

The test suites run on Ubuntu and Windows:

- Data pipeline
- Panel
- Simulation
- Job profiler
- Shelly measurement tools

A failed component does not prevent the remaining component
tests from running. Test failures still fail the workflow.

No live GPU workloads, smart plug or EPiAS credentials
are required.

## Local Coverage

Run the panel tests with coverage:

    cd src/panel
    python -m pytest -q --cov=. --cov-config=../../.coveragerc --cov-report=term-missing --cov-report=html:../../test-reports/panel/html --cov-report=xml:../../test-reports/panel/coverage.xml --junitxml=../../test-reports/panel/junit.xml
    cd ../..

See [tests.yml](workflows/tests.yml) for all component commands.
The report summary helper is tested separately:

    python -m unittest discover -s .github/scripts/tests -v

Generate a summary of available local reports:

    python .github/scripts/summarize_tests.py

## Reports

Each operating system produces a separate Actions summary
and downloadable artifact containing:

- JUnit XML test results.
- Coverage XML metrics.
- HTML coverage reports.

Artifacts are retained for 30 days.
Generated local reports are excluded from version control.

## Interpreting Coverage

- Line coverage measures executed statements.
- Branch coverage measures executed decision paths.

The Actions summary reports line and branch coverage separately for each component.
Missing reports are displayed as N/A.

Coverage does not guarantee correctness. Use uncovered code
to identify missing validation, boundary and error scenarios.

No minimum coverage threshold is currently enforced.
Hardware-dependent code must not be executed solely to
increase coverage.
