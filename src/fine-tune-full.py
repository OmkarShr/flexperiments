import argparse
import os
from datetime import datetime

import toml
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer


def load_config(toml_path: str = "pyproject.toml") -> dict:
    config = toml.load(toml_path)
    app_cfg = config["tool"]["flwr"]["app"]["config"]
    federation_cfg = config["tool"]["flwr"]["federations"]["local-simulation"]["options"]
    return {
        "model_name": app_cfg["model"]["name"],
        "dataset_name": app_cfg["dataset"]["name"],
        "num_rounds": app_cfg["num-server-rounds"],
        "num_clients": federation_cfg["num-supernodes"],
        "seq_length": app_cfg["train"]["seq-length"],
        "batch_size": app_cfg["train"]["training-arguments"][
            "per-device-train-batch-size"
        ],
        "max_steps": app_cfg["train"]["training-arguments"]["max-steps"],
        "learning_rate": app_cfg["train"]["learning-rate-max"],
    }


def formatting_prompts_func(example):
    prompts = []
    instruction_preamble = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    )
    for idx in range(len(example["instruction"])):
        prompts.append(
            f"{instruction_preamble}\n"
            f"### Instruction:\n{example['instruction'][idx]}\n"
            f"### Response: {example['response'][idx]}"
        )
    return prompts


def parse_args() -> argparse.Namespace:
    defaults = load_config()

    parser = argparse.ArgumentParser(
        description="Run centralized full fine-tuning (no LoRA adapters)."
    )
    parser.add_argument("--model-name", default=defaults["model_name"])
    parser.add_argument("--dataset-name", default=defaults["dataset_name"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=defaults["max_steps"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=min(defaults["seq_length"], 256))
    parser.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    parser.add_argument(
        "--dataset-fraction",
        type=float,
        default=1.0,
        help="Fraction of the train split to use (0, 1].",
    )
    parser.add_argument(
        "--match-fl-client-share",
        action="store_true",
        help=(
            "Use approximately 1/N of the training split, where N is the configured "
            "number of FL clients."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()

    if not 0 < args.dataset_fraction <= 1.0:
        raise ValueError("--dataset-fraction must be in the range (0, 1].")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = args.output_dir or f"results/{timestamp}_full-finetune"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading dataset: {args.dataset_name}")
    dataset = load_dataset(args.dataset_name)
    trainset = dataset["train"]

    if "output" in trainset.column_names:
        trainset = trainset.rename_column("output", "response")

    original_size = len(trainset)
    if args.match_fl_client_share:
        target_size = max(1, original_size // cfg["num_clients"])
        trainset = trainset.select(range(target_size))
    elif args.dataset_fraction < 1.0:
        target_size = max(1, int(original_size * args.dataset_fraction))
        trainset = trainset.select(range(target_size))

    print(f"Using {len(trainset)} samples out of {original_size}.")

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    response_template_ids = tokenizer.encode("\n### Response:", add_special_tokens=False)[2:]
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template_ids, tokenizer=tokenizer
    )

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    device_map = "auto" if use_cuda else "cpu"

    print(f"Loading base model for full fine-tuning: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        save_strategy="epoch",
        bf16=use_cuda,
        fp16=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        max_seq_length=args.seq_length,
        train_dataset=trainset,
        formatting_func=formatting_prompts_func,
        data_collator=data_collator,
    )

    print("Starting centralized full fine-tuning (no LoRA)...")
    trainer.train()

    model_save_path = f"{output_dir}/full_model"
    print(f"Saving full fine-tuned model to {model_save_path}")
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)

    print("Full fine-tuning complete.")


if __name__ == "__main__":
    main()
