"""Standalone FL experiment runner for heterogeneity analysis.

Orchestrates: model loading, per-client training, FedAvg aggregation,
metric computation, evaluation, and artifact saving — all without Flower.

Usage:
    python src/run_experiment.py --experiment A2
    python src/run_experiment.py --experiment A2 --num-rounds 3 --samples-per-client 500
"""

# ---- GPU pinning MUST happen before torch is imported ----
import os
import sys

def _early_gpu_pin():
    """Parse --gpu from argv and set CUDA_VISIBLE_DEVICES before torch import."""
    for i, arg in enumerate(sys.argv):
        if arg == "--gpu" and i + 1 < len(sys.argv):
            gpu_id = sys.argv[i + 1]
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
            print(f"[GPU pinning] CUDA_VISIBLE_DEVICES={gpu_id}")
            return
    # Default to GPU 0 if not specified
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print("[GPU pinning] CUDA_VISIBLE_DEVICES=0 (default)")

_early_gpu_pin()
# ---- End GPU pinning ----

import argparse
import copy
import gc
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.utils import prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flowertune_llm.metrics import (
    compute_cosine_similarity_matrix,
    compute_deltas,
    compute_norms,
    compute_outlier_scores,
    compute_pca_2d,
    compute_subspace_residual,
    params_list_to_vector,
    save_experiment_config,
    save_round_metrics,
    save_summary,
)
from flowertune_llm.sentiment_datasets import (
    formatting_prompts_func_sentiment,
    get_dataset_assignments,
    get_sentiment_tokenizer_and_collator,
    load_all_eval_datasets,
    load_sentiment_dataset,
)
from flowertune_llm.generative_datasets import (
    formatting_prompts_func_generative,
    get_generative_dataset_assignments,
    get_generative_tokenizer_and_collator,
    load_all_generative_eval_datasets,
    load_generative_dataset,
)
from flowertune_llm.evaluation import (
    evaluate_all_datasets,
    evaluate_all_generative_datasets,
)


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Full configuration for a federated heterogeneity experiment."""

    # Identity
    experiment_name: str = "A2_all_different_sentiment"
    mode: str = "A2"  # A1, A2, B1, B2

    # Federation
    num_clients: int = 5
    num_rounds: int = 5
    seed: int = 42

    # Data
    samples_per_client: int = 2000
    eval_samples_per_dataset: int = 200

    # Model
    model_name: str = "Qwen/Qwen2-0.5B-Instruct"
    quantization: int = 4  # 0=none/CPU, 4=4bit, 8=8bit
    gpu_id: int = 0  # Which GPU to pin to (avoids touching other GPU)

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

    # Training
    learning_rate_max: float = 5e-5
    learning_rate_min: float = 1e-6
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    seq_length: int = 128
    num_train_epochs: int = 3
    max_steps: int = 10
    logging_steps: int = 5

    # Subspace analysis
    pca_reference_indices: Optional[List[int]] = None  # None = use all clients
    pca_n_components: int = 2


# Pre-built configs
EXPERIMENT_CONFIGS = {
    "A2": ExperimentConfig(
        experiment_name="A2_all_different_sentiment",
        mode="A2",
        num_clients=5,
        num_rounds=5,
    ),
    "A1": ExperimentConfig(
        experiment_name="A1_outlier_vs_iid_sentiment",
        mode="A1",
        num_clients=5,
        num_rounds=5,
        pca_reference_indices=[0, 1, 2, 3],  # IID clients for subspace
    ),
    "B2": ExperimentConfig(
        experiment_name="B2_all_different_generative",
        mode="B2",
        num_clients=5,
        num_rounds=5,
    ),
    "B1": ExperimentConfig(
        experiment_name="B1_outlier_vs_iid_generative",
        mode="B1",
        num_clients=5,
        num_rounds=5,
        pca_reference_indices=[0, 1, 2, 3],  # IID clients for subspace
    ),
}


def is_generative(mode: str) -> bool:
    """Return True if the experiment mode is a generative (B-series) experiment."""
    return mode.startswith("B")


# ---------------------------------------------------------------------------
# Model helpers (reusing logic from models.py but standalone)
# ---------------------------------------------------------------------------

def create_model(cfg: ExperimentConfig):
    """Create a fresh PEFT model with LoRA adapters."""
    # After CUDA_VISIBLE_DEVICES is set, cuda:0 is the only visible GPU
    if cfg.quantization == 4:
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        torch_dtype = torch.bfloat16
        device_map = {"": 0}
    elif cfg.quantization == 8:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        torch_dtype = torch.bfloat16
        device_map = {"": 0}
    elif cfg.quantization == 0:
        quantization_config = None
        torch_dtype = torch.float32
        device_map = "cpu"
    else:
        raise ValueError(f"Unsupported quantization: {cfg.quantization}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quantization_config,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=cfg.lora_target_modules,
    )
    model = get_peft_model(model, peft_config)
    return model


def get_lora_params(model) -> List[np.ndarray]:
    """Extract LoRA parameters as a list of numpy arrays."""
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().detach().numpy() for _, val in state_dict.items()]


def get_lora_param_names(model) -> List[str]:
    """Get the names of LoRA parameters."""
    return list(get_peft_model_state_dict(model).keys())


def set_lora_params(model, params: List[np.ndarray]) -> None:
    """Set LoRA parameters from a list of numpy arrays."""
    keys = list(get_peft_model_state_dict(model).keys())
    state_dict = OrderedDict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in zip(keys, params)}
    )
    set_peft_model_state_dict(model, state_dict)


def cosine_annealing(current_round: int, total_rounds: int, lr_max: float, lr_min: float) -> float:
    """Cosine annealing LR schedule."""
    cos_inner = math.pi * current_round / total_rounds
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(cos_inner))


# ---------------------------------------------------------------------------
# FedAvg aggregation
# ---------------------------------------------------------------------------

def fedavg_aggregate(
    client_params_list: List[List[np.ndarray]],
    client_num_samples: List[int],
) -> List[np.ndarray]:
    """Weighted average of client parameters (FedAvg).

    Args:
        client_params_list: List of per-client parameter lists.
        client_num_samples: Number of training samples per client (for weighting).

    Returns:
        Aggregated parameter list.
    """
    total_samples = sum(client_num_samples)
    weights = [n / total_samples for n in client_num_samples]

    num_layers = len(client_params_list[0])
    aggregated = []
    for li in range(num_layers):
        weighted_sum = sum(
            w * client_params_list[ci][li]
            for ci, w in enumerate(weights)
        )
        aggregated.append(weighted_sum)
    return aggregated


# ---------------------------------------------------------------------------
# Single-client local training
# ---------------------------------------------------------------------------

def train_client(
    cfg: ExperimentConfig,
    client_id: int,
    dataset_name: str,
    trainset: Dataset,
    global_params: List[np.ndarray],
    current_round: int,
    tokenizer,
    data_collator,
    formatting_func,
    save_dir: str,
) -> Dict:
    """Train a single client locally and return results.

    Returns:
        {
            "params": List[np.ndarray],  # post-training LoRA params
            "num_samples": int,
            "train_loss": float,
        }
    """
    print(f"  [Client {client_id}] Training on {dataset_name} ({len(trainset)} samples)...")

    # Create fresh model and load global params
    model = create_model(cfg)
    set_lora_params(model, global_params)

    # LR schedule
    lr = cosine_annealing(current_round, cfg.num_rounds, cfg.learning_rate_max, cfg.learning_rate_min)

    # Training arguments
    client_output_dir = os.path.join(save_dir, f"client_{client_id}_round_{current_round}")
    os.makedirs(client_output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=client_output_dir,
        learning_rate=lr,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="no",  # don't save intermediate checkpoints
        gradient_checkpointing=True,
        lr_scheduler_type="constant",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        max_seq_length=cfg.seq_length,
        train_dataset=trainset,
        formatting_func=formatting_func,
        data_collator=data_collator,
    )

    results = trainer.train()
    train_loss = results.training_loss

    # Extract post-training params
    post_params = get_lora_params(model)

    print(f"  [Client {client_id}] Done. Loss={train_loss:.4f}")

    # Cleanup GPU memory
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "params": post_params,
        "num_samples": len(trainset),
        "train_loss": train_loss,
    }


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_experiment(cfg: ExperimentConfig) -> str:
    """Run the full federated experiment and return the output directory path."""

    # Set seed
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Create output directory (under project root / results/)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # PROJECT_ROOT is src/, go one level up to the actual project root
    project_dir = os.path.dirname(PROJECT_ROOT)
    save_dir = os.path.join(
        project_dir, "results",
        f"{cfg.experiment_name}_{timestamp}",
    )
    save_dir = os.path.normpath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 70)
    print(f"EXPERIMENT: {cfg.experiment_name}")
    print(f"Output: {save_dir}")
    print("=" * 70)

    # Save config
    save_experiment_config(save_dir, asdict(cfg))

    # --- Dataset assignments ---
    if is_generative(cfg.mode):
        assignments = get_generative_dataset_assignments(cfg.mode)
    else:
        assignments = get_dataset_assignments(cfg.mode)
    assert len(assignments) == cfg.num_clients, (
        f"Expected {cfg.num_clients} assignments, got {len(assignments)}"
    )
    client_names = [f"client_{i}_{assignments[i]}" for i in range(cfg.num_clients)]
    print(f"\nClient assignments: {list(zip(range(cfg.num_clients), assignments))}")

    # --- Load training datasets ---
    print("\nLoading training datasets...")
    train_datasets = []
    for i, ds_name in enumerate(assignments):
        if is_generative(cfg.mode):
            ds = load_generative_dataset(
                ds_name, split="train", max_samples=cfg.samples_per_client, seed=cfg.seed,
            )
        else:
            ds = load_sentiment_dataset(
                ds_name, split="train", max_samples=cfg.samples_per_client, seed=cfg.seed,
            )
        train_datasets.append(ds)
        print(f"  Client {i} ({ds_name}): {len(ds)} samples")

    # --- Load eval datasets ---
    print("\nLoading evaluation datasets...")
    if is_generative(cfg.mode):
        eval_datasets = load_all_generative_eval_datasets(
            max_samples_per_dataset=cfg.eval_samples_per_dataset, seed=cfg.seed,
        )
    else:
        eval_datasets = load_all_eval_datasets(
            max_samples_per_dataset=cfg.eval_samples_per_dataset, seed=cfg.seed,
        )
    for name, ds in eval_datasets.items():
        print(f"  {name}: {len(ds)} eval samples")

    # --- Tokenizer + collator ---
    print("\nSetting up tokenizer and collator...")
    if is_generative(cfg.mode):
        tokenizer, data_collator, formatting_func = get_generative_tokenizer_and_collator(
            cfg.model_name
        )
    else:
        tokenizer, data_collator, formatting_func = get_sentiment_tokenizer_and_collator(
            cfg.model_name
        )

    # --- Initialize global model ---
    print("\nInitializing global model...")
    global_model = create_model(cfg)
    global_params = get_lora_params(global_model)
    layer_names = get_lora_param_names(global_model)
    print(f"  LoRA layers: {len(layer_names)}")
    print(f"  Total LoRA params: {sum(p.size for p in global_params):,}")

    # --- Pre-training evaluation (round 0) ---
    print("\n--- Round 0 (pre-training evaluation) ---")
    if is_generative(cfg.mode):
        eval_metrics_r0 = evaluate_all_generative_datasets(
            global_model, tokenizer, eval_datasets,
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            seq_length=cfg.seq_length,
        )
    else:
        eval_metrics_r0 = evaluate_all_datasets(
            global_model, tokenizer, eval_datasets,
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            batch_size=4,
        )
    # Save round 0 eval
    r0_dir = os.path.join(save_dir, "round_0")
    os.makedirs(r0_dir, exist_ok=True)
    with open(os.path.join(r0_dir, "eval_metrics.json"), "w") as f:
        json.dump(eval_metrics_r0, f, indent=2)

    # Free global model GPU memory before client training
    del global_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Summary tracking ---
    all_round_metrics = []

    # --- FL training loop ---
    for round_num in range(1, cfg.num_rounds + 1):
        round_start = time.time()
        print(f"\n{'='*70}")
        print(f"ROUND {round_num}/{cfg.num_rounds}")
        print(f"{'='*70}")

        # Train each client sequentially (GPU memory constraint)
        client_results = []
        for ci in range(cfg.num_clients):
            result = train_client(
                cfg=cfg,
                client_id=ci,
                dataset_name=assignments[ci],
                trainset=train_datasets[ci],
                global_params=global_params,
                current_round=round_num,
                tokenizer=tokenizer,
                data_collator=data_collator,
                formatting_func=formatting_func,
                save_dir=save_dir,
            )
            client_results.append(result)

        # --- Compute metrics ---
        print(f"\n  Computing metrics for round {round_num}...")

        client_params_list = [r["params"] for r in client_results]
        client_num_samples = [r["num_samples"] for r in client_results]
        train_losses = [r["train_loss"] for r in client_results]

        # Deltas
        deltas = compute_deltas(client_params_list, global_params)

        # Cosine similarity matrix
        cosine_matrix = compute_cosine_similarity_matrix(deltas)
        print(f"  Cosine similarity matrix:\n{np.array2string(cosine_matrix, precision=4, suppress_small=True)}")

        # Norms
        norms = compute_norms(client_params_list, global_params, layer_names)
        print(f"  Overall norms: {[f'{n:.4f}' for n in norms['overall']]}")

        # Outlier scores
        outlier_scores = compute_outlier_scores(cosine_matrix)
        print(f"  Outlier scores: {[f'{s:.4f}' for s in outlier_scores]}")

        # Subspace residual
        subspace_res = compute_subspace_residual(
            deltas,
            reference_indices=cfg.pca_reference_indices,
            n_components=cfg.pca_n_components,
        )
        print(f"  Subspace residual ratios: {[f'{r:.4f}' for r in subspace_res['residual_ratios']]}")

        # PCA 2D
        pca_coords = compute_pca_2d(deltas)

        # --- Aggregate (FedAvg) ---
        print(f"\n  Aggregating via FedAvg...")
        global_params = fedavg_aggregate(client_params_list, client_num_samples)

        # --- Evaluate global model ---
        print(f"\n  Evaluating global model after round {round_num}...")
        eval_model = create_model(cfg)
        set_lora_params(eval_model, global_params)

        if is_generative(cfg.mode):
            eval_metrics = evaluate_all_generative_datasets(
                eval_model, tokenizer, eval_datasets,
                max_samples_per_dataset=cfg.eval_samples_per_dataset,
                seq_length=cfg.seq_length,
            )
        else:
            eval_metrics = evaluate_all_datasets(
                eval_model, tokenizer, eval_datasets,
                max_samples_per_dataset=cfg.eval_samples_per_dataset,
                batch_size=4,
            )

        del eval_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # --- Save round metrics ---
        save_round_metrics(
            save_dir=save_dir,
            round_num=round_num,
            cosine_matrix=cosine_matrix,
            norms=norms,
            outlier_scores=outlier_scores,
            subspace_residual=subspace_res,
            pca_coords=pca_coords,
            eval_metrics=eval_metrics,
            train_losses=train_losses,
            client_names=client_names,
        )

        round_time = time.time() - round_start
        print(f"\n  Round {round_num} completed in {round_time:.1f}s")

        # Track for summary
        round_summary = {
            "round": round_num,
            "train_losses": {name: loss for name, loss in zip(client_names, train_losses)},
            "mean_cosine_similarity": float(
                np.mean(cosine_matrix[np.triu_indices(cfg.num_clients, k=1)])
            ),
            "outlier_scores": {name: float(s) for name, s in zip(client_names, outlier_scores)},
            "round_time_seconds": round_time,
        }
        if is_generative(cfg.mode):
            round_summary["eval_perplexities"] = {
                ds_name: metrics["perplexity"]
                for ds_name, metrics in eval_metrics.items()
            }
        else:
            round_summary["eval_accuracies"] = {
                ds_name: metrics["accuracy"]
                for ds_name, metrics in eval_metrics.items()
            }
        all_round_metrics.append(round_summary)

    # --- Save final global model ---
    print("\nSaving final global model...")
    final_model = create_model(cfg)
    set_lora_params(final_model, global_params)
    final_model_path = os.path.join(save_dir, "global_model_final")
    final_model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    del final_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Save summary ---
    summary = {
        "experiment_name": cfg.experiment_name,
        "mode": cfg.mode,
        "num_clients": cfg.num_clients,
        "num_rounds": cfg.num_rounds,
        "dataset_assignments": assignments,
        "client_names": client_names,
        "rounds": all_round_metrics,
    }
    save_summary(save_dir, summary)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE: {cfg.experiment_name}")
    print(f"Results saved to: {save_dir}")
    print(f"{'='*70}")

    # Print final summary table
    print("\n--- SUMMARY ---")
    if is_generative(cfg.mode):
        # Perplexity table for B-series
        print(f"{'Round':<8} {'Mean CosSim':<14} {'Mean TrainLoss':<16} ", end="")
        for ds_name in eval_datasets:
            print(f"{ds_name[:12]:<14} ", end="")
        print()
        for rm in all_round_metrics:
            mean_loss = np.mean(list(rm["train_losses"].values()))
            print(f"{rm['round']:<8} {rm['mean_cosine_similarity']:<14.4f} {mean_loss:<16.4f} ", end="")
            for ds_name in eval_datasets:
                ppl = rm["eval_perplexities"].get(ds_name, 0.0)
                print(f"{ppl:<14.2f} ", end="")
            print()
    else:
        # Accuracy table for A-series
        print(f"{'Round':<8} {'Mean CosSim':<14} {'Mean TrainLoss':<16} ", end="")
        for ds_name in eval_datasets:
            print(f"{ds_name[:12]:<14} ", end="")
        print()
        for rm in all_round_metrics:
            mean_loss = np.mean(list(rm["train_losses"].values()))
            print(f"{rm['round']:<8} {rm['mean_cosine_similarity']:<14.4f} {mean_loss:<16.4f} ", end="")
            for ds_name in eval_datasets:
                acc = rm["eval_accuracies"].get(ds_name, 0.0)
                print(f"{acc:<14.4f} ", end="")
            print()

    return save_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run federated heterogeneity experiment."
    )
    parser.add_argument(
        "--experiment", type=str, required=True, choices=["A1", "A2", "B1", "B2"],
        help="Experiment mode: A1/A2 (sentiment) or B1/B2 (generative LM).",
    )
    parser.add_argument("--num-rounds", type=int, default=None)
    parser.add_argument("--samples-per-client", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--quantization", type=int, default=None, choices=[0, 4, 8])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr-max", type=float, default=None)
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID to use (default: 0). Pins all work to one GPU.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Start from pre-built config
    cfg = copy.deepcopy(EXPERIMENT_CONFIGS[args.experiment])

    # Override with CLI args
    if args.num_rounds is not None:
        cfg.num_rounds = args.num_rounds
    if args.samples_per_client is not None:
        cfg.samples_per_client = args.samples_per_client
    if args.eval_samples is not None:
        cfg.eval_samples_per_dataset = args.eval_samples
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seq_length is not None:
        cfg.seq_length = args.seq_length
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.quantization is not None:
        cfg.quantization = args.quantization
    if args.seed is not None:
        cfg.seed = args.seed
    if args.lr_max is not None:
        cfg.learning_rate_max = args.lr_max
    if args.gpu is not None:
        cfg.gpu_id = args.gpu

    print("\n" + "=" * 70)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 70)
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")
    print("=" * 70 + "\n")

    run_experiment(cfg)


if __name__ == "__main__":
    main()
