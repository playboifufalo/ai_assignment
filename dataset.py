#!/usr/bin/env python3
"""
PyTorch Dataset / DataLoader helpers for the hate-speech pipeline.

Two backend options:
  HateSpeechTensorDataset  — loads from preprocessed .pt files (fast, in-memory)
  HateSpeechSQLiteDataset  — lazy loads from SQLite DB + re-tokenises on-the-fly
                             (memory-efficient for very large corpora)

Quick usage:
  from dataset import get_dataloader
  loader = get_dataloader("data/processed", split="train", batch_size=32)
  for batch in loader:
      ids   = batch["input_ids"]       # (B, max_len)
      mask  = batch["attention_mask"]  # (B, max_len)
      label = batch["label"]           # (B,)
"""

import os
import sqlite3
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset


# ─── Tensor-based Dataset (fast, default) ────────────────────────────────────
class HateSpeechTensorDataset(Dataset):
    """Load a preprocessed split from a single .pt file."""

    def __init__(self, pt_path: str) -> None:
        data = torch.load(pt_path, weights_only=True)
        self.input_ids: torch.Tensor = data["input_ids"]
        self.attention_mask: torch.Tensor = data["attention_mask"]
        self.labels: torch.Tensor = data["labels"]

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
        }


# ─── SQLite-based Dataset (memory-efficient) ──────────────────────────────────
class HateSpeechSQLiteDataset(Dataset):
    """
    Lazy Dataset that reads raw cleaned text from SQLite and tokenises on-the-fly.
    Suitable when the dataset is too large to fit in RAM as tensors.
    """

    def __init__(
        self,
        db_path: str,
        split: str,
        tokenizer,
        max_length: int = 128,
    ) -> None:
        self.db_path = db_path
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._row_ids = self._fetch_ids()

    def _fetch_ids(self):
        con = sqlite3.connect(self.db_path)
        cur = con.cursor()
        cur.execute("SELECT id FROM comments WHERE split = ?", (self.split,))
        ids = [row[0] for row in cur.fetchall()]
        con.close()
        return ids

    def __len__(self) -> int:
        return len(self._row_ids)

    def __getitem__(self, idx: int) -> dict:
        row_id = self._row_ids[idx]
        con = sqlite3.connect(self.db_path)
        cur = con.cursor()
        cur.execute("SELECT text, label_id FROM comments WHERE id = ?", (row_id,))
        row = cur.fetchone()
        con.close()
        text, label_id = row
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label_id, dtype=torch.long),
        }


# ─── convenience factory ─────────────────────────────────────────────────────
def get_dataloader(
    data_dir: str,
    split: str,
    batch_size: int = 32,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
) -> DataLoader:
    """
    Return a DataLoader for a given split from pre-saved .pt tensors.

    Args:
        data_dir:    Directory that contains train.pt / val.pt / test.pt
        split:       'train', 'val', or 'test'
        batch_size:  Batch size (default 32)
        shuffle:     Default True for train, False otherwise
        num_workers: Parallel workers for data loading
    """
    if shuffle is None:
        shuffle = split == "train"
    pt_path = os.path.join(data_dir, f"{split}.pt")
    if not os.path.exists(pt_path):
        raise FileNotFoundError(
            f"{pt_path} not found. Run preprocess.py first to generate the tensors."
        )
    dataset = HateSpeechTensorDataset(pt_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
