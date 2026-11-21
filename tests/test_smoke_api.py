"""Tests for the API smoke script (scripts/smoke_api.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import smoke_api


def test_main_passes_on_offline_stack(capsys):
    assert smoke_api.main() == 0
    out = capsys.readouterr().out
    assert "ok /health 200" in out
    assert "ok /ready 200" in out
    assert "ok /run 200, two worker results, no error" in out
    assert "all checks PASS" in out
