"""Generate a Markdown summary from JUnit and coverage XML reports."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET


REPORT_DIR = Path(__file__).resolve().parents[2] / "test-reports"

COMPONENTS = {
    "data-pipeline": "Data Pipeline",
    "panel": "Panel",
    "simulation": "Simulation",
    "job-profiler": "Job Profiler",
    "measurement": "Measurement",
}


def read_test_results(path):
    if not path.exists():
        return ["N/A"] * 5

    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))

    errors = sum(case.find("error") is not None for case in cases)
    failed = sum(
        case.find("failure") is not None and case.find("error") is None
        for case in cases
    )
    skipped = sum(
        case.find("skipped") is not None
        and case.find("failure") is None
        and case.find("error") is None
        for case in cases
    )

    total = len(cases)
    passed = total - failed - errors - skipped

    return [total, passed, failed, errors, skipped]


def percentage(covered, total):
    return f"{covered / total:.2%}" if total else "N/A"


def read_coverage(path):
    if not path.exists():
        return ["N/A"] * 3

    root = ET.parse(path).getroot()

    lines = int(root.get("lines-valid", 0))
    covered_lines = int(root.get("lines-covered", 0))
    branches = int(root.get("branches-valid", 0))
    covered_branches = int(root.get("branches-covered", 0))

    return [
        percentage(covered_lines, lines),
        percentage(covered_branches, branches),
        percentage(covered_lines + covered_branches, lines + branches),
    ]


def main():
    output = [
        "## Automated test results",
        "",
        "| Component | Cases | Passed | Failed | Errors | Skipped | Line | Branch | Combined |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for directory, name in COMPONENTS.items():
        path = REPORT_DIR / directory
        results = read_test_results(path / "junit.xml")
        coverage = read_coverage(path / "coverage.xml")
        row = [name, *results, *coverage]
        output.append("| " + " | ".join(map(str, row)) + " |")

    output.extend([
        "",
        "Coverage is measured separately for each component.",
        "Counts represent JUnit test cases; subtests may not be listed separately.",
        "N/A indicates missing reports or unavailable coverage.",
        "Detailed reports are available in the workflow artifacts.",
    ])

    summary = "\n".join(output) + "\n"
    print(summary)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write(summary)


if __name__ == "__main__":
    main()
