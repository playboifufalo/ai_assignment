# ai_assignment — Hate Speech / Racism Detection

AI Assignment for UCLAn CY.

## Project structure

```
preprocess.py        Main preprocessing pipeline
dataset.py           PyTorch Dataset / DataLoader helpers
requirements.txt     Python dependencies
data/
  sample.csv         Small sample dataset (5 rows) for quick testing
  processed/         Generated output (created by preprocess.py)
    comments.db      SQLite database — full cleaned & labelled dataset
    train.pt         PyTorch tensors for training
    val.pt           PyTorch tensors for validation
    test.pt          PyTorch tensors for testing
    label2id.json    Label → integer mapping
tests/
  test_preprocess.py Unit tests (no network access needed)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the preprocessing pipeline

### Quick test (local sample only, no network)
```bash
python preprocess.py \
  --sources custom \
  --input data/sample.csv \
  --output_dir data/processed \
  --only_english
```

### Davidson dataset only
```bash
python preprocess.py \
  --sources davidson \
  --output_dir data/processed \
  --only_english
```

### Davidson + HateXplain (downloads from HuggingFace Hub)
```bash
python preprocess.py \
  --sources davidson hatexplain \
  --output_dir data/processed \
  --only_english
```

### All sources (Davidson + HateXplain + custom CSV)
```bash
python preprocess.py \
  --sources all \
  --input data/your_data.csv \
  --output_dir data/processed \
  --only_english \
  --demojize
```

### All CLI options
| Flag | Default | Description |
|---|---|---|
| `--sources` | `custom` | `davidson`, `hatexplain`, `custom`, `all` |
| `--input` | `data/sample.csv` | Path to custom CSV (`text`, `label` columns) |
| `--output_dir` | `data/processed` | Output directory |
| `--model_name` | `bert-base-uncased` | HuggingFace tokenizer model |
| `--max_len` | `128` | Max token length |
| `--only_english` | off | Keep only English comments (langdetect) |
| `--demojize` | off | Convert emojis to `:text:` tokens |
| `--test_size` | `0.15` | Fraction of data for test split |
| `--val_size` | `0.15` | Fraction of data for validation split |
| `--batch_size` | `64` | Tokenisation batch size |

## Output: SQLite database

The main output is `data/processed/comments.db` — a formatted database with the table `comments`:

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Row identifier |
| `text` | TEXT | Cleaned, lowercased comment |
| `label` | TEXT | Normalised label: `neutral`, `offensive`, `hate` |
| `label_id` | INTEGER | Integer: 0=neutral, 1=offensive, 2=hate |
| `split` | TEXT | `train`, `val`, or `test` |

Indexed on `split`, `label`, `label_id` for fast queries.

Quick inspect with SQLite CLI:
```bash
sqlite3 data/processed/comments.db "SELECT label, COUNT(*) FROM comments GROUP BY label"
```

## Using DataLoaders in training

```python
from dataset import get_dataloader

train_loader = get_dataloader("data/processed", split="train", batch_size=32)
val_loader   = get_dataloader("data/processed", split="val",   batch_size=64)

for batch in train_loader:
    input_ids      = batch["input_ids"]       # (B, 128)
    attention_mask = batch["attention_mask"]   # (B, 128)
    labels         = batch["label"]            # (B,)
```

## Running tests

```bash
python -m pytest tests/test_preprocess.py -v
```

## Label schema

All datasets are normalised to a unified 3-class schema:

| Label | ID | Meaning |
|---|---|---|
| `neutral` | 0 | Not hate speech |
| `offensive` | 1 | Offensive but not targeted hate |
| `hate` | 2 | Hate speech / racism |
