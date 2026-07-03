# LPC-FF: Local Block-wise Forward-Forward Learning

## Overview

This repository packages the public reproducibility artifacts for the LPC-FF post-backprop Kaggle project. The main artifact is a research-style Kaggle notebook backed by a lightweight `src/` code layout, public-corpus builder script, figures, and exported result tables.

## Key Results

- Controlled memory-scaling benchmarks demonstrate the strongest evidence for LPC-FF.
- Public-corpus ingestion and pretraining are implemented as executable Kaggle phases.
- A strict LPC-FF-ZO demo is included as a zero-gradient audit path.
- Instruction-tuning and benchmark-style proxy probes are included as scoped research artifacts.

## Repository Structure

```text
lpc-ff-post-backprop/
|-- README.md
|-- requirements.txt
|-- LICENSE
|-- notebooks/
|   `-- kaggle_submission.ipynb
|-- src/
|-- scripts/
|   `-- make_public_corpus_dataset.py
|-- figures/
|-- results/
`-- docs/
```

The notebook remains the primary submission artifact. The `src/` package mirrors the stable core components so the public repo has a cleaner reproducibility structure without overclaiming a full production refactor.

## Reproducing the Kaggle Notebook

- Notebook artifact: `notebooks/kaggle_submission.ipynb`
- Kaggle reproduction guide: `docs/kaggle_reproduction.md`
- Public corpus dataset: attach the public JSONL dataset described below before running Phase B/C.
- Public project publishing checklist: `docs/publish_public_repo.md`

## Local Installation

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

See `docs/local_setup.md` for details.

## Running Public-Corpus Pretraining

The public corpus is distributed separately as a Kaggle Dataset. The notebook expects `train.jsonl` and `valid.jsonl` with one JSON object per line containing a `text` field.

To rebuild the corpus locally:

```bash
python scripts/make_public_corpus_dataset.py
```

## Running LPC-FF-ZO Zero-Gradient Demo

The strict zeroth-order optimizer is implemented in `src/optim_zeroth_order.py`. In the notebook, the LPC-FF-ZO component is scoped as a strict zero-gradient audit demo or smoke test, not as the main efficiency baseline.

## Running Benchmark-Style Probes

Benchmark-style proxy probes are included in the notebook and summarized in `results/benchmark_probe_summary.csv`. These are native auditable probes, not official full-scale benchmark submissions.

## Media Gallery Assets

Key figures included in `figures/`:

- `cover_lpc_ff_memory_reduction.png`
- `memory_peak_vs_depth.png`
- `architecture_backprop_vs_lpcff.png`
- `instruction_tuning_ranking_proof.png`
- `benchmark_probe_summary.png`
- `phase_c_public_corpus_memory.png`
- `phase_c_training_loss_curves.png`

## Public Corpus Dataset

- Kaggle Dataset URL: `REPLACE_WITH_KAGGLE_DATASET_URL`
- Expected Kaggle input slug: `public-corpus-wikitext103-jsonl`

The raw corpus JSONL files are not committed to this code repository.

Recommended Kaggle input path inside the notebook:

```python
Path("/kaggle/input/public-corpus-wikitext103-jsonl")
```

## Scope and Limitations

This repository currently provides an executable scaled prototype and a target 4B deployment plan. It does not release a trained 4B checkpoint.

The current Kaggle artifact validates the local-learning mechanism and memory-scaling behavior. Full 4B edge deployment is described as the intended deployment path, not as a released checkpoint.

See:

- `docs/cpu_edge_deployment.md`
- `docs/limitations.md`

## Citation

If you use this repository, cite the Kaggle submission and link back to the public project repository.

## Public Links

- GitHub Repository URL: `REPLACE_WITH_GITHUB_PUBLIC_REPO_URL`
- Kaggle Notebook URL: `REPLACE_WITH_KAGGLE_NOTEBOOK_URL`
- Kaggle Dataset URL: `REPLACE_WITH_KAGGLE_DATASET_URL`

## Submission Notes

- Put the final GitHub repo URL into the Kaggle `Public Project Link` field.
- Keep the corpus as a separate public Kaggle Dataset rather than committing JSONL files into the code repo.
- Keep wording honest: the repository is a reproducible scaled prototype, not a released 4B conversational checkpoint.
