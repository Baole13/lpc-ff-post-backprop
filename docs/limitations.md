# Limitations

## Research Scope

- The strongest empirical evidence in this project is the controlled memory-scaling benchmark, not the public-corpus stage.
- The public-corpus pretraining phase is a small, auditable byte-level experiment designed for reproducibility inside Kaggle.
- The strict LPC-FF-ZO component is a compliance smoke test for zero-gradient auditing, not a matched efficiency baseline against AdamW or LPC-FF v3.

## Model Scope

- This repository does not claim a released 4B conversational checkpoint.
- Instruction tuning is presented as a compact proof-of-capability rather than a production conversational fine-tune.
- Benchmark-style inference probes are native proxy evaluations and should not be interpreted as official full-dataset benchmark scores.

## Reproducibility Scope

- Some results are tied to the Kaggle notebook environment and hardware profile.
- Peak memory measurements may differ across devices and software versions.
- The public corpus is distributed separately as a Kaggle Dataset to keep the code repository lightweight and auditable.
