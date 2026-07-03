# CPU / Edge Deployment Scope

This repository currently provides an executable scaled prototype and a target 4B deployment plan. It does not release a trained 4B checkpoint.

The current Kaggle artifact validates the local-learning mechanism and memory-scaling behavior. Full 4B edge deployment is described as the intended deployment path, not as a released checkpoint.

## Intended Deployment Path

1. Export trained model weights from the final training artifact.
2. Quantize the exported weights to INT8 or INT4.
3. Serve the model through a CPU inference runtime.
4. Load only the active sparse or local blocks when applicable.
5. Run candidate scoring or response ranking at inference time.

## Scope Notes

- The present repository demonstrates algorithmic behavior and reproducibility.
- The benchmark-style probes are proxy evaluations, not official full-scale benchmark submissions.
- Any future 4B deployment would require additional training, checkpoint packaging, latency profiling, and hardware-specific optimization.
