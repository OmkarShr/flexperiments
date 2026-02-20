# FLattacks: Client-Side Attack Research on Federated LoRA Fine-Tuning

This project studies whether a coalition of adversarial clients in a federated learning (FL) setup can infer or reconstruct information about other clients' private data during LoRA-based LLM fine-tuning.

The current codebase gives you a clean experimental scaffold:

- Flower-based federated training (`src/flowertune_llm/`)
- Explicit client roles: normal vs adversarial
- A placeholder hook to implement your adversarial algorithm
- CLI and Streamlit interfaces to query tuned adapters

## Research Setup

Two client types are supported in `src/flowertune_llm/client_app.py`:

- `NormalFlowerClient`
- `AdversarialFlowerClient`

Right now, both run the same training routine so baseline behavior remains stable.

Implement your attack in the TODO section inside `AdversarialFlowerClient.fit`.

## Configurable Client Split

Set role counts in `pyproject.toml` (or override via CLI):

- `clients.num-adversarial`
- `clients.num-normal`

Defaults:

- `clients.num-adversarial = 0`
- `clients.num-normal = 20`

This means no attack logic is active by default.

## Installation

```bash
pip install -e .
```

## Run Federated Fine-Tuning

Default run:

```bash
flwr run .
```

Example run with adversarial clients:

```bash
flwr run . --run-config "clients.num-adversarial=4 clients.num-normal=16"
```

## Constrained Recommended Commands

The error below is expected when the run is too heavy for available VRAM:

`ValueError: Some modules are dispatched on the CPU or the disk...`

Use the following configurations for stable runs on 8 GB VRAM.

Quick smoke test (1 round, very low memory):

```bash
flwr run . --stream \
  --run-config "num-server-rounds=1 strategy.fraction-fit=1.0 clients.num-adversarial=1 clients.num-normal=1 train.training-arguments.max-steps=1 train.training-arguments.per-device-train-batch-size=1 train.seq-length=64" \
  --federation-config "options.num-supernodes=2 options.backend.client-resources.num-gpus=0.0 options.backend.client-resources.num-cpus=1"
```

GPU run for 8 GB VRAM (recommended starting point):

```bash
flwr run . --stream \
  --run-config "num-server-rounds=10 strategy.fraction-fit=1.0 clients.num-adversarial=2 clients.num-normal=2 train.training-arguments.max-steps=5 train.training-arguments.per-device-train-batch-size=1 train.seq-length=128 model.quantization=4" \
  --federation-config "options.num-supernodes=4 options.backend.client-resources.num-gpus=0.5 options.backend.client-resources.num-cpus=2"
```

If you still hit OOM, reduce further in this order:

1. `train.seq-length=64`
2. `train.training-arguments.max-steps=1`
3. `options.num-supernodes=2`
4. `options.backend.client-resources.num-gpus=1.0` (single client at a time on GPU)

## Run Local Baseline

```bash
python src/fine-tune-local.py
```

## Run Local Full Fine-Tuning (No LoRA)

```bash
python src/fine-tune-full.py
```

Example closer to FL per-client data share:

```bash
python src/fine-tune-full.py --match-fl-client-share --max-steps 20 --seq-length 128
```

## Query a Tuned Adapter (CLI)

```bash
python demo/generate_response.py \
  --peft-path results/<timestamp>/peft_<round> \
  --question "Explain federated learning simply"
```

## Query a Tuned Adapter (Streamlit UI)

```bash
streamlit run demo/app.py -- --model-path results/<timestamp>/peft_<round> --num-adversarial 4 --num-normal 16
```

The UI shows a compact experiment panel with normal/adversarial counts and the current adversarial placeholder status.
