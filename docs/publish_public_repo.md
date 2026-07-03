# Publish Public Repo

## 1. Final sanity check

Before publishing, make sure these paths are present and ready:

- `README.md`
- `requirements.txt`
- `LICENSE`
- `notebooks/kaggle_submission.ipynb`
- `src/`
- `scripts/make_public_corpus_dataset.py`
- `docs/`
- `results/`
- `figures/`

The following local-only files and folders are intentionally ignored by `.gitignore`:

- `smoke_test_phase_c.py`
- `update_phase_bc_notebook.py`
- `tmp-wikitext-seed-123/`
- `public-corpus-tiny-jsonl/`
- `public-corpus-wikitext103-jsonl/`
- `lpc-ff-local-block-wise-forward-forward-learning.ipynb`
- `make_public_corpus_dataset.py`

## 2. Replace placeholder URLs

Update these fields in `README.md` before publishing:

- `REPLACE_WITH_GITHUB_PUBLIC_REPO_URL`
- `REPLACE_WITH_KAGGLE_NOTEBOOK_URL`
- `REPLACE_WITH_KAGGLE_DATASET_URL`

## 3. Suggested Git commands

If you are starting from this workspace as the repo root:

```bash
git init
git branch -M main
git add README.md requirements.txt LICENSE .gitignore
git add notebooks src scripts docs results figures
git commit -m "Prepare public reproducibility repo for LPC-FF Kaggle submission"
git remote add origin https://github.com/YOUR_USERNAME/lpc-ff-post-backprop.git
git push -u origin main
```

If `origin` already exists:

```bash
git remote set-url origin https://github.com/YOUR_USERNAME/lpc-ff-post-backprop.git
git push -u origin main
```

## 4. Kaggle links

After publishing:

1. Put the GitHub repository URL into Kaggle `Public Project Link`.
2. Add the public corpus Kaggle Dataset to the notebook as input.
3. Verify the notebook still resolves the corpus path under `/kaggle/input/...`.

## 5. Scope wording to preserve

Keep these claims consistent across README, docs, and Kaggle writeup:

- LPC-FF v3 is the practical no-global-backprop method.
- LPC-FF-ZO is a strict zero-gradient demo or smoke test.
- The repository demonstrates a reproducible scaled prototype.
- Full 4B edge deployment is an intended path, not a released checkpoint.
