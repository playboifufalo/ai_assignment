"""
Unit tests for preprocess.py helper functions.
No network access required — tests use in-memory / sample data only.

Run:
  python -m pytest tests/test_preprocess.py -v
"""

import os
import sqlite3
import sys
import tempfile

import pandas as pd
import pytest
import torch

# allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from preprocess import (
    LABEL2ID,
    clean_text,
    is_english,
    make_splits,
    normalise_label,
    save_sqlite,
    save_tensors,
)


# ─── clean_text ───────────────────────────────────────────────────────────────
class TestCleanText:
    def test_removes_url(self):
        assert "https://example.com" not in clean_text("check https://example.com now")

    def test_removes_html(self):
        assert "<br>" not in clean_text("hello <br> world")

    def test_lowercases(self):
        assert clean_text("GO BACK TO YOUR COUNTRY") == "go back to your country"

    def test_normalises_whitespace(self):
        result = clean_text("  hello   world  ")
        assert result == "hello world"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string(self):
        assert clean_text(None) == ""
        assert clean_text(42) == ""

    def test_preserves_punctuation(self):
        # We do NOT strip punctuation (transformer models benefit from it)
        result = clean_text("Hello, world!")
        assert "hello," in result


# ─── normalise_label ──────────────────────────────────────────────────────────
class TestNormaliseLabel:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("racist", "hate"),
            ("hate_speech", "hate"),
            ("hate", "hate"),
            ("hateful", "hate"),
            ("0", "hate"),
            ("offensive", "offensive"),
            ("offensive_language", "offensive"),
            ("1", "offensive"),
            ("neutral", "neutral"),
            ("neither", "neutral"),
            ("normal", "neutral"),
            ("2", "neutral"),
            ("unknown_value", "neutral"),  # fallback
        ],
    )
    def test_known_labels(self, raw, expected):
        assert normalise_label(raw) == expected

    def test_case_insensitive(self):
        assert normalise_label("HATE") == "hate"
        assert normalise_label("Offensive") == "offensive"
        assert normalise_label("NEUTRAL") == "neutral"


# ─── is_english ───────────────────────────────────────────────────────────────
class TestIsEnglish:
    def test_english_text_kept(self):
        assert is_english("go back to your country") is True

    def test_empty_text_kept(self):
        # empty / very short — benefit of the doubt
        assert is_english("") is True
        assert is_english("hi") is True

    def test_non_english_dropped(self):
        # Russian text — should be detected as non-English
        result = is_english("это тестовое предложение на русском языке")
        # langdetect may not be installed in all envs, so we only assert when it is
        try:
            from langdetect import detect  # noqa: F401
            assert result is False
        except ImportError:
            pytest.skip("langdetect not installed")


# ─── make_splits ──────────────────────────────────────────────────────────────
class TestMakeSplits:
    def _label_ids(self, n):
        # roughly balanced labels
        return [i % 3 for i in range(n)]

    def test_sizes_sum_to_n(self):
        n = 100
        train, val, test = make_splits(n, self._label_ids(n))
        assert len(train) + len(val) + len(test) == n

    def test_no_overlap(self):
        n = 100
        train, val, test = make_splits(n, self._label_ids(n))
        assert len(set(train) & set(val)) == 0
        assert len(set(train) & set(test)) == 0
        assert len(set(val) & set(test)) == 0

    def test_approximate_ratios(self):
        n = 1000
        train, val, test = make_splits(n, self._label_ids(n))
        assert abs(len(train) / n - 0.70) < 0.05
        assert abs(len(val) / n - 0.15) < 0.05
        assert abs(len(test) / n - 0.15) < 0.05

    def test_small_dataset_no_crash(self):
        # Should fall back gracefully when stratified split is not possible
        train, val, test = make_splits(6, [0, 0, 0, 0, 0, 0])
        assert len(train) + len(val) + len(test) == 6


# ─── save_sqlite ──────────────────────────────────────────────────────────────
class TestSaveSQLite:
    def _make_df(self):
        return pd.DataFrame(
            {
                "text": ["hello world", "go back", "nice day"],
                "label": ["neutral", "hate", "neutral"],
                "label_id": [0, 2, 0],
                "split": ["train", "train", "val"],
            }
        )

    def test_creates_file(self):
        df = self._make_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            save_sqlite(df, db_path)
            assert os.path.exists(db_path)

    def test_row_count(self):
        df = self._make_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            save_sqlite(df, db_path)
            con = sqlite3.connect(db_path)
            count = con.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            con.close()
            assert count == len(df)

    def test_indices_exist(self):
        df = self._make_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            save_sqlite(df, db_path)
            con = sqlite3.connect(db_path)
            rows = con.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
            con.close()
            index_names = {r[0] for r in rows}
            assert "idx_split" in index_names
            assert "idx_label" in index_names


# ─── save_tensors ─────────────────────────────────────────────────────────────
class TestSaveTensors:
    def test_saves_and_loads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            n, seq_len = 10, 16
            ids = torch.randint(0, 100, (n, seq_len))
            mask = torch.ones(n, seq_len, dtype=torch.long)
            labels = torch.randint(0, 3, (n,))
            save_tensors(tmpdir, "train", ids, mask, labels)
            loaded = torch.load(os.path.join(tmpdir, "train.pt"), weights_only=True)
            assert torch.equal(loaded["input_ids"], ids)
            assert torch.equal(loaded["labels"], labels)


# ─── label2id constant ────────────────────────────────────────────────────────
def test_label2id_values():
    assert LABEL2ID["neutral"] == 0
    assert LABEL2ID["offensive"] == 1
    assert LABEL2ID["hate"] == 2
