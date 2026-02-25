"""Flower-based A2/B2 experiment runner.

Uses Flower built-ins (FedAvg + simulation) while matching the existing
standalone experiment setup as closely as possible.
"""

# ---- GPU pinning MUST happen before torch is imported ----
import os
import sys


def _early_gpu_pin() -> None:
    for i, arg in enumerate(sys.argv):
        if arg == "--gpu" and i + 1 < len(sys.argv):
            gpu_id = sys.argv[i + 1]
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
            print(f"[GPU pinning] CUDA_VISIBLE_DEVICES={gpu_id}")
            return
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
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List

import flwr as fl
import numpy as np
import torch
from datasets import Dataset
from flwr.client import NumPyClient
from flwr.common import (
    FitIns,
    FitRes,
    NDArrays,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

# Repo imports
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from flowertune_llm.evaluation import evaluate_all_datasets, evaluate_all_generative_datasets
from flowertune_llm.generative_datasets import (
    get_generative_dataset_assignments,
    get_generative_tokenizer_and_collator,
    load_all_generative_eval_datasets,
    load_generative_dataset,
)
from flowertune_llm.metrics import (
    compute_cosine_similarity_matrix,
    compute_deltas,
    compute_norms,
    compute_outlier_scores,
    compute_pca_2d,
    compute_subspace_residual,
    save_experiment_config,
    save_round_metrics,
    save_summary,
)
from flowertune_llm.sentiment_datasets import (
    get_dataset_assignments,
    get_sentiment_tokenizer_and_collator,
    load_all_eval_datasets,
    load_sentiment_dataset,
)


@dataclass
class ExperimentConfig:
    experiment_name: str
    mode: str  # A1, A2, B1, B2
    num_clients: int = 5
    num_rounds: int = 5
    seed: int = 42
    samples_per_client: int = 2000
    eval_samples_per_dataset: int = 200
    model_name: str = "Qwen/Qwen2-0.5B-Instruct"
    quantization: int = 4
    gpu_id: int = 0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate_max: float = 5e-5
    learning_rate_min: float = 1e-6
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    seq_length: int = 128
    num_train_epochs: int = 3
    max_steps: int = 10
    logging_steps: int = 5
    pca_reference_indices: List[int] | None = None
    pca_n_components: int = 2


EXPERIMENT_CONFIGS = {
    "A1": ExperimentConfig(
        experiment_name="Flower_A1_outlier_vs_iid_sentiment",
        mode="A1",
        pca_reference_indices=[0, 1, 2, 3],
    ),
    "A2": ExperimentConfig(experiment_name="Flower_A2_all_different_sentiment", mode="A2"),
    "B1": ExperimentConfig(
        experiment_name="Flower_B1_outlier_vs_iid_generative",
        mode="B1",
        pca_reference_indices=[0, 1, 2, 3],
    ),
    "B2": ExperimentConfig(experiment_name="Flower_B2_all_different_generative", mode="B2"),
}


def is_generative(mode: str) -> bool:
    return mode.startswith("B")


def cosine_annealing(current_round: int, total_rounds: int, lr_max: float, lr_min: float) -> float:
    cos_inner = math.pi * current_round / total_rounds
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(cos_inner))


def create_model(cfg: ExperimentConfig):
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
        target_modules=["q_proj", "v_proj"],
    )
    return get_peft_model(model, peft_config)


def get_lora_params(model) -> List[np.ndarray]:
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().detach().numpy() for _, val in state_dict.items()]


def set_lora_params(model, params: List[np.ndarray]) -> None:
    keys = list(get_peft_model_state_dict(model).keys())
    state_dict = OrderedDict({k: torch.tensor(v, dtype=torch.float32) for k, v in zip(keys, params)})
    set_peft_model_state_dict(model, state_dict)


class ExperimentClient(NumPyClient):
    def __init__(
        self,
        cid: int,
        cfg: ExperimentConfig,
        dataset_name: str,
        trainset: Dataset,
        tokenizer,
        data_collator,
        formatting_func,
    ):
        self.cid = cid
        self.cfg = cfg
        self.dataset_name = dataset_name
        self.trainset = trainset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.formatting_func = formatting_func

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]):
        current_round = int(config["current_round"])
        save_path = str(config["save_path"])
        print(
            f"  [Client {self.cid}] Training on {self.dataset_name} ({len(self.trainset)} samples)...",
            flush=True,
        )

        model = create_model(self.cfg)
        set_lora_params(model, parameters)

        lr = cosine_annealing(
            current_round,
            self.cfg.num_rounds,
            self.cfg.learning_rate_max,
            self.cfg.learning_rate_min,
        )
        client_output_dir = os.path.join(save_path, f"client_{self.cid}_round_{current_round}")
        os.makedirs(client_output_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=client_output_dir,
            learning_rate=lr,
            per_device_train_batch_size=self.cfg.batch_size,
            gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
            num_train_epochs=self.cfg.num_train_epochs,
            max_steps=self.cfg.max_steps,
            logging_steps=self.cfg.logging_steps,
            save_strategy="no",
            gradient_checkpointing=True,
            lr_scheduler_type="constant",
            report_to="none",
            bf16=torch.cuda.is_available(),
            fp16=False,
            dataloader_pin_memory=False,
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=self.tokenizer,
            args=training_args,
            max_seq_length=self.cfg.seq_length,
            train_dataset=self.trainset,
            formatting_func=self.formatting_func,
            data_collator=self.data_collator,
        )
        results = trainer.train()
        train_loss = float(results.training_loss)
        updated_params = get_lora_params(model)

        print(f"  [Client {self.cid}] Done. Loss={train_loss:.4f}", flush=True)

        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return updated_params, len(self.trainset), {"train_loss": train_loss, "cid": self.cid}


class TrackingFedAvg(FedAvg):
    def __init__(
        self,
        cfg: ExperimentConfig,
        save_dir: str,
        client_names: List[str],
        layer_names: List[str],
        tokenizer,
        eval_datasets,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.save_dir = save_dir
        self.client_names = client_names
        self.layer_names = layer_names
        self.tokenizer = tokenizer
        self.eval_datasets = eval_datasets
        self.round_summaries: List[Dict] = []
        self.current_global_params = parameters_to_ndarrays(self.initial_parameters)
        self.round_start_times: Dict[int, float] = {}

    def configure_fit(self, server_round: int, parameters, client_manager):
        self.round_start_times[server_round] = time.time()
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[tuple[ClientProxy, FitRes]],
        failures,
    ):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is None:
            return aggregated_parameters, aggregated_metrics

        # Arrange client results in cid order
        client_params_list: List[List[np.ndarray]] = [None] * self.cfg.num_clients  # type: ignore[list-item]
        train_losses: List[float] = [0.0] * self.cfg.num_clients
        client_num_samples: List[int] = [0] * self.cfg.num_clients

        for _, fit_res in results:
            cid = int(fit_res.metrics["cid"])
            client_params_list[cid] = parameters_to_ndarrays(fit_res.parameters)
            client_num_samples[cid] = int(fit_res.num_examples)
            train_losses[cid] = float(fit_res.metrics.get("train_loss", 0.0))

        print(f"\n  Computing metrics for round {server_round}...", flush=True)
        deltas = compute_deltas(client_params_list, self.current_global_params)
        cosine_matrix = compute_cosine_similarity_matrix(deltas)
        norms = compute_norms(client_params_list, self.current_global_params, self.layer_names)
        outlier_scores = compute_outlier_scores(cosine_matrix)
        subspace_res = compute_subspace_residual(
            deltas,
            reference_indices=self.cfg.pca_reference_indices,
            n_components=self.cfg.pca_n_components,
        )
        pca_coords = compute_pca_2d(deltas)

        print(
            f"  Cosine similarity matrix:\n{np.array2string(cosine_matrix, precision=4, suppress_small=True)}",
            flush=True,
        )
        print(f"  Overall norms: {[f'{n:.4f}' for n in norms['overall']]}", flush=True)
        print(f"  Outlier scores: {[f'{s:.4f}' for s in outlier_scores]}", flush=True)
        print(
            f"  Subspace residual ratios: {[f'{r:.4f}' for r in subspace_res['residual_ratios']]}",
            flush=True,
        )

        # Evaluate aggregated global model
        self.current_global_params = parameters_to_ndarrays(aggregated_parameters)
        eval_model = create_model(self.cfg)
        set_lora_params(eval_model, self.current_global_params)

        print(f"\n  Evaluating global model after round {server_round}...", flush=True)
        if is_generative(self.cfg.mode):
            eval_metrics = evaluate_all_generative_datasets(
                eval_model,
                self.tokenizer,
                self.eval_datasets,
                max_samples_per_dataset=self.cfg.eval_samples_per_dataset,
                seq_length=self.cfg.seq_length,
            )
        else:
            eval_metrics = evaluate_all_datasets(
                eval_model,
                self.tokenizer,
                self.eval_datasets,
                max_samples_per_dataset=self.cfg.eval_samples_per_dataset,
                batch_size=4,
            )

        del eval_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        save_round_metrics(
            save_dir=self.save_dir,
            round_num=server_round,
            cosine_matrix=cosine_matrix,
            norms=norms,
            outlier_scores=outlier_scores,
            subspace_residual=subspace_res,
            pca_coords=pca_coords,
            eval_metrics=eval_metrics,
            train_losses=train_losses,
            client_names=self.client_names,
        )

        round_time = time.time() - self.round_start_times.get(server_round, time.time())
        summary = {
            "round": server_round,
            "train_losses": {name: loss for name, loss in zip(self.client_names, train_losses)},
            "mean_cosine_similarity": float(np.mean(cosine_matrix[np.triu_indices(self.cfg.num_clients, k=1)])),
            "outlier_scores": {name: float(s) for name, s in zip(self.client_names, outlier_scores)},
            "round_time_seconds": round_time,
        }
        if is_generative(self.cfg.mode):
            summary["eval_perplexities"] = {
                ds_name: metrics["perplexity"] for ds_name, metrics in eval_metrics.items()
            }
        else:
            summary["eval_accuracies"] = {
                ds_name: metrics["accuracy"] for ds_name, metrics in eval_metrics.items()
            }
        self.round_summaries.append(summary)
        print(f"\n  Round {server_round} completed in {round_time:.1f}s", flush=True)

        return aggregated_parameters, aggregated_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Run A1/A2/B1/B2 using Flower FedAvg simulation")
    parser.add_argument("--experiment", type=str, required=True, choices=["A1", "A2", "B1", "B2"])
    parser.add_argument("--num-rounds", type=int, default=None)
    parser.add_argument("--samples-per-client", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--quantization", type=int, default=None, choices=[0, 4, 8])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr-max", type=float, default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--cpus-per-client", type=float, default=2.0)
    parser.add_argument("--gpus-per-client", type=float, default=1.0)
    return parser.parse_args()


def run_flower_experiment(cfg: ExperimentConfig, cpus_per_client: float, gpus_per_client: float):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    project_parent = os.path.dirname(REPO_ROOT)
    save_dir = os.path.join(project_parent, "results", f"{cfg.experiment_name}_{timestamp}")
    save_dir = os.path.normpath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 70)
    print(f"EXPERIMENT: {cfg.experiment_name}")
    print(f"Output: {save_dir}")
    print("=" * 70)
    save_experiment_config(save_dir, asdict(cfg))

    # Assign datasets
    assignments = (
        get_generative_dataset_assignments(cfg.mode)
        if is_generative(cfg.mode)
        else get_dataset_assignments(cfg.mode)
    )
    client_names = [f"client_{i}_{assignments[i]}" for i in range(cfg.num_clients)]
    print(f"\nClient assignments: {list(zip(range(cfg.num_clients), assignments))}")

    # Load train datasets (once)
    print("\nLoading training datasets...")
    train_datasets: List[Dataset] = []
    for i, ds_name in enumerate(assignments):
        if is_generative(cfg.mode):
            ds = load_generative_dataset(ds_name, split="train", max_samples=cfg.samples_per_client, seed=cfg.seed)
        else:
            ds = load_sentiment_dataset(ds_name, split="train", max_samples=cfg.samples_per_client, seed=cfg.seed)
        train_datasets.append(ds)
        print(f"  Client {i} ({ds_name}): {len(ds)} samples")

    print("\nLoading evaluation datasets...")
    if is_generative(cfg.mode):
        eval_datasets = load_all_generative_eval_datasets(
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            seed=cfg.seed,
        )
    else:
        eval_datasets = load_all_eval_datasets(
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            seed=cfg.seed,
        )
    for name, ds in eval_datasets.items():
        print(f"  {name}: {len(ds)} eval samples")

    print("\nSetting up tokenizer and collator...")
    if is_generative(cfg.mode):
        tokenizer, data_collator, formatting_func = get_generative_tokenizer_and_collator(cfg.model_name)
    else:
        tokenizer, data_collator, formatting_func = get_sentiment_tokenizer_and_collator(cfg.model_name)

    print("\nInitializing global model...")
    init_model = create_model(cfg)
    initial_params = get_lora_params(init_model)
    layer_names = list(get_peft_model_state_dict(init_model).keys())
    print(f"  LoRA layers: {len(layer_names)}")
    print(f"  Total LoRA params: {sum(p.size for p in initial_params):,}")

    print("\n--- Round 0 (pre-training evaluation) ---")
    if is_generative(cfg.mode):
        eval_metrics_r0 = evaluate_all_generative_datasets(
            init_model,
            tokenizer,
            eval_datasets,
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            seq_length=cfg.seq_length,
        )
    else:
        eval_metrics_r0 = evaluate_all_datasets(
            init_model,
            tokenizer,
            eval_datasets,
            max_samples_per_dataset=cfg.eval_samples_per_dataset,
            batch_size=4,
        )
    r0_dir = os.path.join(save_dir, "round_0")
    os.makedirs(r0_dir, exist_ok=True)
    with open(os.path.join(r0_dir, "eval_metrics.json"), "w") as f:
        json.dump(eval_metrics_r0, f, indent=2)

    del init_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def on_fit_config_fn(server_round: int):
        return {"current_round": server_round, "save_path": save_dir}

    def client_fn(context):
        cid = int(context.node_config["partition-id"])
        return ExperimentClient(
            cid=cid,
            cfg=cfg,
            dataset_name=assignments[cid],
            trainset=train_datasets[cid],
            tokenizer=tokenizer,
            data_collator=data_collator,
            formatting_func=formatting_func,
        ).to_client()

    strategy = TrackingFedAvg(
        cfg=cfg,
        save_dir=save_dir,
        client_names=client_names,
        layer_names=layer_names,
        tokenizer=tokenizer,
        eval_datasets=eval_datasets,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=cfg.num_clients,
        min_available_clients=cfg.num_clients,
        on_fit_config_fn=on_fit_config_fn,
        initial_parameters=ndarrays_to_parameters(initial_params),
    )

    print("\n" + "=" * 70)
    print(f"RUNNING FLOWER SIMULATION ({cfg.num_rounds} rounds)")
    print("=" * 70)
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=cfg.num_clients,
        config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": cpus_per_client, "num_gpus": gpus_per_client},
    )

    print("\nSaving final global model...")
    final_model = create_model(cfg)
    set_lora_params(final_model, strategy.current_global_params)
    final_model_path = os.path.join(save_dir, "global_model_final")
    final_model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    del final_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "experiment_name": cfg.experiment_name,
        "mode": cfg.mode,
        "num_clients": cfg.num_clients,
        "num_rounds": cfg.num_rounds,
        "dataset_assignments": assignments,
        "client_names": client_names,
        "rounds": strategy.round_summaries,
    }
    save_summary(save_dir, summary)

    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT COMPLETE: {cfg.experiment_name}")
    print(f"Results saved to: {save_dir}")
    print(f"{'=' * 70}")
    return save_dir


def main():
    args = parse_args()
    cfg = copy.deepcopy(EXPERIMENT_CONFIGS[args.experiment])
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
    print("FLOWER EXPERIMENT CONFIGURATION")
    print("=" * 70)
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")
    print("=" * 70 + "\n")

    run_flower_experiment(cfg, args.cpus_per_client, args.gpus_per_client)


if __name__ == "__main__":
    main()
