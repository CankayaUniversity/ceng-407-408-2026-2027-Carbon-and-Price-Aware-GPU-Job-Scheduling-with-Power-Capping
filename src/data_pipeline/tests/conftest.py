import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checks
import raw_store


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """An empty raw store in a temporary folder. Every call starts in 2026-08."""
    monkeypatch.setattr(raw_store, "RAW_DIR", tmp_path)
    monkeypatch.setattr(raw_store, "MANIFEST_PATH", tmp_path / "MANIFEST.csv")
    for module in (raw_store, checks):
        monkeypatch.setattr(module, "START", "2026-08")
        monkeypatch.setattr(module, "CALL_START", {})
    return tmp_path
