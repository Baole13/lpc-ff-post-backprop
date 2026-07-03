# Local Setup

## Environment

Create a Python environment and install dependencies:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

This repository was designed for reproducible notebook-style experiments. CUDA is optional; CPU execution is supported for smaller smoke runs.

## Public Corpus

The public corpus is distributed as a separate Kaggle Dataset and is not committed to this code repository.

Expected dataset contents:

- `train.jsonl`
- `valid.jsonl`
- `README.md`

To rebuild the dataset locally, run:

```bash
python scripts/make_public_corpus_dataset.py
```

The builder script uses `WikiText-103` via Hugging Face `datasets`, filters very short documents, deduplicates within split, and removes exact train/validation overlap before sampling.
