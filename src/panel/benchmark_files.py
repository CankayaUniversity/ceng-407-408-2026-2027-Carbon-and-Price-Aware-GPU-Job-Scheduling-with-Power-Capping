"""Discover offline benchmark results without running inference."""

from data_loader import REPO_ROOT
from benchmark_profiles import MAX_UPLOAD_BYTES, read_benchmark

RUNS_DIR = REPO_ROOT / "src" / "job_benchmark" / "runs"


def latest_benchmark(directory):
    """Return (filename, parsed result, rejected count) from the local runs folder.

    Sort by the producer's validated UTC timestamp, not the copy/modification
    time. The filename breaks ties. Only producer-named regular files are read,
    with the same size limit and parser as uploads.
    """
    try:
        paths = list(directory.glob("benchmark_*.json"))
    except OSError as exc:
        raise ValueError("Local benchmark results could not be listed.") from exc
    latest = None
    rejected = 0
    for path in paths:
        try:
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as file:
                result = read_benchmark(file.read(MAX_UPLOAD_BYTES + 1))
        except (OSError, ValueError):
            rejected += 1
            continue
        rank = (result["benchmark_measured_utc"], path.name)
        if latest is None or rank > latest[0]:
            latest = (rank, result)
    return (latest[0][1], latest[1], rejected) if latest else (None, None, rejected)
