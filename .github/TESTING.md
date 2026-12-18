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
- Job benchmark
- Shelly measurement tools

A failed component does not prevent the remaining component
tests from running. Test, coverage and lint failures still fail the workflow.

Ruff checks Python files in `src`, `test` and `.github/scripts` using the
standard E4/E7/E9/F rule selection. The Ruff config lists narrow,
file-specific exceptions for existing path bootstrapping, intentional
adapter re-exports and legacy style issues. All other selected rules
fail CI on violations; broader cleanup is separate.

No live GPU workloads, smart plug or EPiAS credentials
are required.

## Local Coverage

Run these commands from the repository root. The same runner is used in CI;
it selects the working directory, coverage source, report paths and floor.

    python .github/scripts/run_component_tests.py data-pipeline
    python .github/scripts/run_component_tests.py panel
    python .github/scripts/run_component_tests.py simulation
    python .github/scripts/run_component_tests.py job-profiler
    python .github/scripts/run_component_tests.py job-benchmark
    python .github/scripts/run_component_tests.py measurement

Run the CI helper tests and lint check locally:

    python -m unittest discover -s .github/scripts/tests -v
    python -m ruff check --config .github/ruff.toml src test .github/scripts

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

The runner enforces a minimum total coverage (statements and branches
combined by coverage.py) separately for each component using
`--cov-fail-under`. The Actions summary still shows line and branch
coverage in separate columns.

| Component | Initial minimum |
| --- | ---: |
| Data pipeline | 80% |
| Panel | 80% |
| Simulation | 60% |
| Job profiler | 60% |
| Job benchmark | 80% |
| Measurement | 30% |

These conservative floors are below the observed Ubuntu and Windows
coverage; raise them as coverage improves. The component configuration
in `.github/scripts/run_component_tests.py` is the source of truth.
Hardware-dependent code must not be executed solely to increase coverage.
