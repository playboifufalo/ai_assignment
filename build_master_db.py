"""
build_master_db.py
==================
Loads ALL configured data sources, runs the full preprocessing pipeline,
and saves everything into a single master SQLite database + PyTorch tensors.

Usage:
    python build_master_db.py                  # uses defaults below
    python build_master_db.py --sources all    # davidson + hatexplain + custom
    python build_master_db.py --only_english   # keep English only

The master outputs are saved to:
    data/master/
    ├── master.db         ← SQLite with ALL processed rows (all sources combined)
    ├── train.pt          ← PyTorch tensors
    ├── val.pt
    ├── test.pt
    └── label2id.json
"""

import argparse
import os
import sys

# Re-use the full pipeline from preprocess.py
from preprocess import (
    clean_text,
    normalise_label,
    is_english,
    load_davidson,
    load_hatexplain,
    load_custom,
    tokenize_texts,
    save_sqlite,
    save_tensors,
    make_splits,
)

import json
import pandas as pd
import torch
from transformers import AutoTokenizer

LABEL2ID = {"neutral": 0, "offensive": 1, "hate": 2}

SOURCES_AVAILABLE = {
    "davidson":   "https://github.com/t-davidson/hate-speech-and-offensive-language",
    "hatexplain": "https://huggingface.co/datasets/hatexplain",
    # YouTube requires a YouTube Data API v3 key — add via --youtube_key
}


def parse_args():
    p = argparse.ArgumentParser(description="Build master aggregated dataset")
    p.add_argument(
        "--sources", nargs="+",
        choices=["davidson", "hatexplain", "custom", "all"],
        default=["all"],
        help="Which sources to include (default: all)",
    )
    p.add_argument("--custom_csv",   default="data/sample.csv",
                   help="Path to custom CSV (text + label columns)")
    p.add_argument("--output_dir",   default="data/master",
                   help="Directory for master.db and .pt files")
    p.add_argument("--model_name",   default="bert-base-uncased",
                   help="HuggingFace tokenizer name")
    p.add_argument("--max_len",      type=int, default=128)
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--test_size",    type=float, default=0.15)
    p.add_argument("--val_size",     type=float, default=0.15)
    p.add_argument("--only_english", action="store_true", default=True,
                   help="Keep English-only comments (default: True)")
    p.add_argument("--demojize",     action="store_true", default=False)
    p.add_argument("--random_seed",  type=int, default=42)
    return p.parse_args()


def load_all_sources(args) -> pd.DataFrame:
    sources = args.sources
    if "all" in sources:
        sources = ["davidson", "hatexplain", "custom"]

    frames = []
    for src in sources:
        print(f"\n{'='*50}")
        print(f"  Loading source: {src}")
        print(f"{'='*50}")
        if src == "davidson":
            df = load_davidson()
            df["source"] = "davidson"
        elif src == "hatexplain":
            df = load_hatexplain()
            df["source"] = "hatexplain"
        elif src == "custom":
            df = load_custom(args.custom_csv)
            df["source"] = "custom"
        else:
            continue
        print(f"  Loaded {len(df):,} rows from {src}")
        frames.append(df)

    if not frames:
        raise RuntimeError("No data loaded — check --sources argument")

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows (all sources combined): {len(combined):,}")
    return combined


def preprocess(df: pd.DataFrame, args) -> pd.DataFrame:
    print("\n--- Cleaning text ---")
    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .apply(lambda t: clean_text(t, demojize=args.demojize))
    )
    before = len(df)
    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} empty rows → {len(df):,} remaining")

    if args.only_english:
        print("\n--- Language filtering (English only) ---")
        mask = df["text"].apply(is_english)
        before = len(df)
        df = df[mask].reset_index(drop=True)
        print(f"  Removed {before - len(df):,} non-English rows → {len(df):,} remaining")

    print("\n--- Normalising labels ---")
    df["label"]    = df["label"].apply(normalise_label)
    df["label_id"] = df["label"].map(LABEL2ID).fillna(0).astype(int)

    dist = df["label"].value_counts()
    for lbl, cnt in dist.items():
        print(f"  {lbl:<12}: {cnt:>6,}  ({cnt/len(df)*100:.1f}%)")

    return df


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load
    df = load_all_sources(args)

    # 2. Preprocess
    df = preprocess(df, args)

    # 3. Split
    print("\n--- Splitting train/val/test ---")
    train_idx, val_idx, test_idx = make_splits(
        len(df), df["label_id"].tolist(),
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_seed,
    )
    split_col = [""] * len(df)
    for i in train_idx: split_col[i] = "train"
    for i in val_idx:   split_col[i] = "val"
    for i in test_idx:  split_col[i] = "test"
    df["split"] = split_col
    print(f"  train: {len(train_idx):,}  val: {len(val_idx):,}  test: {len(test_idx):,}")

    # 4. Save to master SQLite
    db_path = os.path.join(args.output_dir, "master.db")
    print(f"\n--- Saving master SQLite → {db_path} ---")
    save_sqlite(df, db_path)

    # 5. Tokenise & save .pt tensors
    print(f"\n--- Tokenising with {args.model_name} ---")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
    for split_name, idx in split_map.items():
        sub    = df.iloc[idx].reset_index(drop=True)
        texts  = sub["text"].tolist()
        labels = torch.tensor(sub["label_id"].tolist(), dtype=torch.long)

        print(f"\n  {split_name.upper()} ({len(texts):,} samples):")
        ids, mask = tokenize_texts(tokenizer, texts, args.max_len, args.batch_size)

        pt_path = os.path.join(args.output_dir, f"{split_name}.pt")
        torch.save({"input_ids": ids, "attention_mask": mask, "labels": labels}, pt_path)
        print(f"  Saved → {pt_path}  ({os.path.getsize(pt_path)/1024/1024:.2f} MB)")

    # 6. Save label map
    label_map_path = os.path.join(args.output_dir, "label2id.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL2ID, f, indent=2)

    # 7. Summary
    print("\n" + "="*55)
    print("  MASTER DATABASE READY")
    print("="*55)
    print(f"  Total rows : {len(df):,}")
    print(f"  Output dir : {args.output_dir}/")
    for fname in sorted(os.listdir(args.output_dir)):
        fpath = os.path.join(args.output_dir, fname)
        size  = os.path.getsize(fpath)
        unit  = "MB" if size > 1024*1024 else "KB"
        val   = size/1024/1024 if unit == "MB" else size/1024
        print(f"    {fname:<22} {val:>8.1f} {unit}")
    print()

    if "source" in df.columns:
        print("  Rows per source:")
        for src, cnt in df["source"].value_counts().items():
            print(f"    {src:<15}: {cnt:,}")
    print()


if __name__ == "__main__":
    main()
