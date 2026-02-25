# Flower Version (A1/A2/B1/B2)

This directory provides a Flower-based implementation of the same A1/A2/B1/B2 experiments,
without changing any existing files in the main project.

It uses:
- Flower simulation + built-in `FedAvg`
- Existing project dataset loaders/evaluation/metrics
- Same core settings as the standalone runner (LoRA, LR schedule, steps, sample counts)

## Run (from repository root)

Use the same `.venv`:

```bash
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment A1 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment A2 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment B1 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment B2 --gpu 0
```

## Smoke tests

```bash
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment A2 --num-rounds 2 --samples-per-client 100 --eval-samples 50 --max-steps 5 --gpu 0
```

```bash
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment A1 --num-rounds 2 --samples-per-client 100 --eval-samples 50 --max-steps 5 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment A2 --num-rounds 2 --samples-per-client 100 --eval-samples 50 --max-steps 5 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment B1 --num-rounds 2 --samples-per-client 100 --eval-samples 50 --max-steps 5 --gpu 0
.venv/bin/python "Flower version/run_flower_experiment.py" --experiment B2 --num-rounds 2 --samples-per-client 100 --eval-samples 50 --max-steps 5 --gpu 0
```

## Results location

Results are written to the parent-level `results/` directory:
- `../results/Flower_A1_outlier_vs_iid_sentiment_<timestamp>/`
- `../results/Flower_A2_all_different_sentiment_<timestamp>/`
- `../results/Flower_B1_outlier_vs_iid_generative_<timestamp>/`
- `../results/Flower_B2_all_different_generative_<timestamp>/`

Each run writes:
- `config.json`
- `summary.json`
- `round_0/eval_metrics.json`
- `round_<k>/cosine_matrix.csv`
- `round_<k>/norms.json`
- `round_<k>/outlier_scores.json`
- `round_<k>/subspace_residual.json`
- `round_<k>/pca_2d.json`
- `round_<k>/eval_metrics.json`
- `round_<k>/train_losses.json`
