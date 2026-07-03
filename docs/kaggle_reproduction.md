# Kaggle Reproduction

## Inputs

Attach the public corpus dataset to the Kaggle notebook:

- Recommended dataset slug: `public-corpus-wikitext103-jsonl`

The notebook is robust to common Kaggle input mount paths and also scans `/kaggle/input` for JSONL folders.

## Notebook

Primary artifact:

- `notebooks/kaggle_submission.ipynb`

Recommended execution order:

1. Run the environment/setup cells.
2. Run the controlled benchmarks and ablations.
3. Run Phase B public-corpus ingestion.
4. Run Phase C public-corpus pretraining.
5. Run Phase D instruction tuning proof.
6. Run Phase E benchmark-style probes.
7. Run the final audit export cells.

## Expected Outputs

The notebook exports CSV/JSON artifacts to `/kaggle/working`, including:

- `phase_b_public_corpus_summary.csv`
- `phase_c_public_pretraining_results.csv`
- `phase_e_benchmark_probe_summary.csv`
- `complete_notebook_compliance_matrix.csv`

These exported files correspond to the summary assets checked into `results/` in this repository.
