#!/usr/bin/env python3
"""
Preprocessing pipeline for hate-speech / racism detection.

Sources supported:
  davidson   — Davidson Hate Speech dataset (GitHub CSV, ~25 k tweets)
  hatexplain — HateXplain dataset (HuggingFace Hub)
  custom     — any local CSV with columns `text` and `label`
  all        — all three sources above

Outputs (in --output_dir):
  comments.db              SQLite DB with all cleaned, labelled rows + split column
  train.pt / val.pt / test.pt  PyTorch tensors (input_ids, attention_mask, labels)
  label2id.json            label -> integer mapping

Usage:
  python preprocess.py --sources custom --input data/sample.csv --output_dir data/processed --only_english
  python preprocess.py --sources davidson hatexplain --output_dir data/processed --only_english
  python preprocess.py --sources all --output_dir data/processed --only_english
"""

import argparse
import json
import logging
import os
import re
import sqlite3
from typing import Dict, List, Tuple

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import emoji as emoji_lib
    HAS_EMOJI = True
except ImportError:
    HAS_EMOJI = False

# ─── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── constants ────────────────────────────────────────────────────────────────
DAVIDSON_URL = (
    "https://raw.githubusercontent.com/t-davidson/"
    "hate-speech-and-offensive-language/master/data/labeled_data.csv"
)

LABEL2ID: Dict[str, int] = {"neutral": 0, "offensive": 1, "hate": 2}

# ─── text helpers ─────────────────────────────────────────────────────────────
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")


def clean_text(text: str, demojize: bool = False) -> str:
    """Minimal cleaning: remove URLs, HTML tags, normalise whitespace, lowercase."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = _URL_RE.sub("", text)
    text = _HTML_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if demojize and HAS_EMOJI:
        try:
            text = emoji_lib.demojize(text)
        except Exception:
            pass
    return text.lower()


def is_english(text: str) -> bool:
    """Return True if text is detected as English (or detection unavailable/fails)."""
    if not HAS_LANGDETECT:
        return True
    try:
        if not text or len(text.split()) < 2:
            return True  # too short to judge — keep
        return detect(text) == "en"
    except Exception:
        return True


# ─── label normalisation ──────────────────────────────────────────────────────
_HATE_SYNONYMS = {"racist", "hate_speech", "hate", "hateful", "0"}
_OFFENSIVE_SYNONYMS = {"offensive", "offensive_language", "offensive language", "1"}
_NEUTRAL_SYNONYMS = {"neutral", "neither", "normal", "non-hate", "2"}


def normalise_label(raw) -> str:
    l = str(raw).strip().lower()
    if l in _HATE_SYNONYMS:
        return "hate"
    if l in _OFFENSIVE_SYNONYMS:
        return "offensive"
    if l in _NEUTRAL_SYNONYMS:
        return "neutral"
    try:
        return {0: "hate", 1: "offensive", 2: "neutral"}[int(l)]
    except (ValueError, KeyError):
        return "neutral"


# ─── dataset loaders ──────────────────────────────────────────────────────────
def load_davidson() -> pd.DataFrame:
    log.info("Downloading Davidson dataset...")
    df = pd.read_csv(DAVIDSON_URL)
    df = df.rename(columns={"tweet": "text"})
    df["label"] = df["class"].map({0: "hate", 1: "offensive", 2: "neutral"})
    return df[["text", "label"]].copy()


def load_hatexplain() -> pd.DataFrame:
    log.info("Downloading HateXplain from HuggingFace Hub...")
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install the `datasets` package: pip install datasets")
    ds = load_dataset("hatexplain", split="train+validation+test", trust_remote_code=True)
    _he_map = {0: "hate", 1: "neutral", 2: "offensive"}
    rows = []
    for item in ds:
        text = " ".join(item["post_tokens"])
        ann_labels = item["annotators"]["label"]
        majority = max(set(ann_labels), key=ann_labels.count)
        rows.append({"text": text, "label": _he_map.get(majority, "neutral")})
    return pd.DataFrame(rows)


def load_custom(path: str) -> pd.DataFrame:
    log.info(f"Loading custom CSV: {path}")
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"CSV must have 'text' and 'label' columns. Found: {list(df.columns)}"
        )
    df["label"] = df["label"].apply(normalise_label)
    return df[["text", "label"]].copy()


# ─── tokenisation ─────────────────────────────────────────────────────────────
def tokenize_texts(
    tokenizer,
    texts: List[str],
    max_length: int,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_ids, all_mask = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        all_ids.append(enc["input_ids"])
        all_mask.append(enc["attention_mask"])
    if not all_ids:
        empty = torch.empty((0, max_length), dtype=torch.long)
        return empty, empty.clone()
    return torch.cat(all_ids), torch.cat(all_mask)


# ─── persistence ──────────────────────────────────────────────────────────────
def save_sqlite(df: pd.DataFrame, db_path: str) -> None:
    """Save the full preprocessed DataFrame to SQLite (table: comments)."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    con = sqlite3.connect(db_path)
    df.to_sql("comments", con, if_exists="replace", index=True, index_label="id")
    cur = con.cursor()
    cur.execute("CREATE INDEX IF NOT EXISTS idx_split    ON comments(split)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_label    ON comments(label)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_label_id ON comments(label_id)")
    con.commit()
    con.close()
    log.info(f"SQLite DB saved  -> {db_path}  ({len(df)} rows)")


def save_tensors(
    output_dir: str,
    split: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{split}.pt")
    torch.save(
        {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
        path,
    )
    log.info(f"Tensors saved    -> {path}  (N={input_ids.size(0)})")


# ─── split ────────────────────────────────────────────────────────────────────
def make_splits(
    n: int,
    label_ids: List[int],
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    indices = list(range(n))
    stratify = label_ids if len(set(label_ids)) > 1 else None
    try:
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=stratify
        )
        stratify_train = (
            [label_ids[i] for i in train_idx] if stratify is not None else None
        )
        val_ratio = val_size / (1.0 - test_size)
        train_idx, val_idx = train_test_split(
            train_idx,
            test_size=val_ratio,
            random_state=random_state,
            stratify=stratify_train,
        )
    except ValueError:
        log.warning("Stratified split failed — falling back to random split.")
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_state
        )
        train_idx, val_idx = train_test_split(
            train_idx,
            test_size=val_size / (1.0 - test_size),
            random_state=random_state,
        )
    return train_idx, val_idx, test_idx


# ─── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hate-speech preprocessing -> SQLite DB + PyTorch tensors"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["custom"],
        choices=["davidson", "hatexplain", "custom", "all"],
    )
    parser.add_argument("--input", default="data/sample.csv",
                        help="Path to custom CSV (used when 'custom' is in --sources)")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--only_english", action="store_true",
                        help="Drop non-English comments (uses langdetect)")
    parser.add_argument("--demojize", action="store_true",
                        help="Convert emojis to :text: tokens (requires emoji package)")
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Tokenisation batch size")
    args = parser.parse_args()

    sources = list(args.sources)
    if "all" in sources:
        sources = ["davidson", "hatexplain", "custom"]

    # ── load ──────────────────────────────────────────────────────────────────
    frames: List[pd.DataFrame] = []
    if "davidson" in sources:
        frames.append(load_davidson())
    if "hatexplain" in sources:
        frames.append(load_hatexplain())
    if "custom" in sources:
        frames.append(load_custom(args.input))

    df = pd.concat(frames, ignore_index=True)
    log.info(f"Records after merge: {len(df)}")

    # ── clean ─────────────────────────────────────────────────────────────────
    log.info("Cleaning text...")
    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .apply(lambda t: clean_text(t, demojize=args.demojize))
    )
    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)
    log.info(f"Records after empty-text removal: {len(df)}")

    # ── language filter ───────────────────────────────────────────────────────
    if args.only_english:
        log.info("Filtering English-only comments...")
        mask = df["text"].apply(is_english)
        before = len(df)
        df = df[mask].reset_index(drop=True)
        log.info(f"Removed {before - len(df)} non-English rows -> {len(df)} remaining")

    # ── label normalisation ───────────────────────────────────────────────────
    df["label"] = df["label"].apply(normalise_label)
    df["label_id"] = df["label"].map(LABEL2ID).fillna(0).astype(int)
    dist = df["label"].value_counts().to_dict()
    log.info(f"Label distribution: {dist}")

    # ── split ─────────────────────────────────────────────────────────────────
    log.info("Splitting train / val / test (70 / 15 / 15)...")
    train_idx, val_idx, test_idx = make_splits(
        len(df), df["label_id"].tolist(),
        test_size=args.test_size, val_size=args.val_size,
    )
    split_col = [""] * len(df)
    for i in train_idx:
        split_col[i] = "train"
    for i in val_idx:
        split_col[i] = "val"
    for i in test_idx:
        split_col[i] = "test"
    df["split"] = split_col

    # ── SQLite DB ─────────────────────────────────────────────────────────────
    db_path = os.path.join(args.output_dir, "comments.db")
    save_sqlite(df[["text", "label", "label_id", "split"]], db_path)

    # ── tokenise & save .pt tensors ───────────────────────────────────────────
    if not HAS_TRANSFORMERS:
        log.error(
            "transformers not installed — skipping tokenisation. "
            "Run: pip install -r requirements.txt"
        )
        return

    log.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        sub = df.iloc[idx].reset_index(drop=True)
        texts = sub["text"].tolist()
        labels = torch.tensor(sub["label_id"].tolist(), dtype=torch.long)
        log.info(f"Tokenising {split_name} ({len(texts)} samples)...")
        input_ids, attention_mask = tokenize_texts(
            tokenizer, texts, args.max_len, args.batch_size
        )
        save_tensors(args.output_dir, split_name, input_ids, attention_mask, labels)

    # ── label map ─────────────────────────────────────────────────────────────
    label_map_path = os.path.join(args.output_dir, "label2id.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL2ID, f, indent=2)
    log.info(f"Label map saved  -> {label_map_path}")

    log.info("=" * 55)
    log.info("  PREPROCESSING COMPLETE")
    log.info(f"  Total rows         : {len(df)}")
    log.info(f"  Train / Val / Test : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    log.info(f"  Label dist         : {dist}")
    log.info(f"  DB                 : {db_path}")
    log.info(f"  Tensors dir        : {args.output_dir}")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
