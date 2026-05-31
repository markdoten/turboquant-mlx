"""Unit tests for serve.py streaming arg parsing — no model required."""

import sys
from pathlib import Path

# Add parent directory to path so we can import serve.py from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from serve import _parse_streaming_args


def test_no_streaming_flags_gives_none_budget():
    ns, remaining = _parse_streaming_args(["--model", "./m", "--port", "8080"])
    assert ns.cache_budget_gb is None
    assert "--model" in remaining
    assert "--port" in remaining


def test_cache_budget_parsed_and_stripped():
    ns, remaining = _parse_streaming_args(
        ["--model", "./m", "--cache-budget-gb", "8.0", "--port", "8080"]
    )
    assert ns.cache_budget_gb == 8.0
    assert "--cache-budget-gb" not in remaining
    assert "8.0" not in remaining
    assert "--model" in remaining
    assert "--port" in remaining


def test_all_streaming_flags_parsed():
    ns, remaining = _parse_streaming_args(
        [
            "--cache-budget-gb", "4.5",
            "--prefetch-workers", "4",
            "--prefetch-ahead", "1",
            "--pin-file", "/tmp/pin.json",
            "--model", "./m",
        ]
    )
    assert ns.cache_budget_gb == 4.5
    assert ns.prefetch_workers == 4
    assert ns.prefetch_ahead == 1
    assert ns.pin_file == "/tmp/pin.json"
    assert remaining == ["--model", "./m"]


def test_defaults_when_only_budget_set():
    ns, _ = _parse_streaming_args(["--cache-budget-gb", "3.0"])
    assert ns.prefetch_workers == 8
    assert ns.prefetch_ahead == 0
    assert ns.pin_file is None
