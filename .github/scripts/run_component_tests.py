"""Run one component's tests with the same coverage policy locally and in CI."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Component:
    directory: str
    source: str
    minimum: int
    test_paths: tuple[str, ...] = ()


# Conservative initial total-coverage floors, based on both CI platforms.
COMPONENTS = {
    "data-pipeline": Component("src/data_pipeline", ".", 80),
    "panel": Component("src/panel", ".", 80),
    "simulation": Component("src/simulation", ".", 60),
    "job-profiler": Component(".", "src/job_profiler", 60, ("src/job_profiler/tests",)),
    "job-benchmark": Component("src/job_benchmark", ".", 80),
    "measurement": Component("test/shelly-plug-test", "scripts", 30),
}


def build_command(name, root=ROOT):
    component = COMPONENTS[name]
    report = root / "test-reports" / name
    command = [
        sys.executable, "-m", "pytest", "-q",
        *component.test_paths,
        f"--cov={component.source}",
        f"--cov-config={root / '.coveragerc'}",
        f"--cov-fail-under={component.minimum}",
        "--cov-report=term-missing",
        f"--cov-report=html:{report / 'html'}",
        f"--cov-report=xml:{report / 'coverage.xml'}",
        f"--junitxml={report / 'junit.xml'}",
    ]
    return command, root / component.directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=COMPONENTS)
    args = parser.parse_args(argv)
    command, cwd = build_command(args.component)
    # Preserve pytest's exit status, including coverage failures.
    return subprocess.run(command, cwd=cwd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
