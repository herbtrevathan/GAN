# Generative Adversarial Network (GAN)

## Client-facing model training case study

This repository demonstrates how I approach **adversarial generation**: start with a reproducible baseline, inspect the model’s behavior, make a controlled optimization for a documented reason, rerun the experiment, and preserve the evidence needed to explain the result.

It is intentionally small enough to run on a laptop while still exercising real forward passes, loss calculation, backpropagation, optimization, held-out validation, final testing, and artifact generation.

## Why this architecture matters

Generator and discriminator objectives expose the stability tradeoffs unique to adversarial training.

## What a potential client can inspect

- `experiment.py` — complete executable training experiment
- `PHASES.md` and `phases/` — ten-phase development record
- `results/result.json` — machine-readable baseline and optimized metrics
- `results/baseline-vs-optimized.png` — training comparison
- `results/environment.json` — machine/software evidence
- `results/customer-report.html` — non-technical/client presentation
- `docs/OPTIMIZATION.md` — why the model was changed
- `docs/PRODUCTION-NOTES.md` — what would change for real client data

## Run it

```bash
./run.sh
```

On Apple Silicon, PyTorch automatically uses MPS when it is available. The environment is recorded with the result so hardware-specific claims remain verifiable.

## Commercial context

The point of this repository is not that this synthetic dataset is a production problem. The point is to make the **model-development process visible**: baseline, evidence, optimization, validation, artifacts, limitations, and next engineering decision.
