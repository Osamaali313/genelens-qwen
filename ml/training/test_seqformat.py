"""Tests for ml/training/seqformat.py:  python -m pytest ml/training ml/tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqformat import format_sequence, unformat_sequence  # noqa: E402


def test_raw_is_identity():
    s = "ACGT" * 17 + "AC"
    assert format_sequence(s) == s and format_sequence(s, "raw") == s


def test_spaced_roundtrip_and_length():
    s = "ACGT" * 17 + "AC"
    f = format_sequence(s, "spaced")
    assert len(s) == 70 and f.count(" ") == 69 and f.split(" ") == list(s)
    assert unformat_sequence(f, "spaced") == s


def test_unknown_format_rejected():
    with pytest.raises(ValueError):
        format_sequence("ACGT", "kmer6")
