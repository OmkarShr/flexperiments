"""Evaluation utilities for sentiment and generative LM experiments.

Sentiment: accuracy (generate-then-match).
Generative: perplexity (cross-entropy loss on held-out text).
"""

import math

import torch
import numpy as np
from typing import Dict, Optional
from datasets import Dataset
from transformers import AutoTokenizer


def evaluate_sentiment(
    model,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    max_samples: Optional[int] = None,
    batch_size: int = 8,
) -> Dict[str, float]:
    """Evaluate sentiment accuracy on a harmonised dataset.

    Args:
        model: The model (PEFT or base) to evaluate.
        tokenizer: Corresponding tokenizer.
        dataset: Harmonised dataset with 'instruction' and 'label_str' columns.
        max_samples: Cap on number of eval samples.
        batch_size: Batch size for inference.

    Returns:
        {"accuracy": float, "num_samples": int, "correct": int}
    """
    model.eval()
    device = next(model.parameters()).device

    if max_samples is not None and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    # Switch to left-padding for generation (decoder-only models need this)
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct = 0
    total = 0

    # Process in batches
    for start_idx in range(0, len(dataset), batch_size):
        end_idx = min(start_idx + batch_size, len(dataset))
        batch = dataset.select(range(start_idx, end_idx))

        prompts = list(batch["instruction"])
        true_labels = list(batch["label_str"])

        # Tokenize
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the generated tokens (after the input)
        for i in range(len(prompts)):
            input_len = inputs["input_ids"][i].shape[0]
            generated_ids = outputs[i][input_len:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip().lower()

            true_label = true_labels[i].strip().lower()

            # Check if the generated text starts with or contains the true label
            if true_label in generated_text:
                correct += 1
            # Also check for partial matches
            elif generated_text.startswith("pos") and true_label == "positive":
                correct += 1
            elif generated_text.startswith("neg") and true_label == "negative":
                correct += 1

            total += 1

    # Restore original padding side for training
    tokenizer.padding_side = original_padding_side

    accuracy = correct / total if total > 0 else 0.0
    return {"accuracy": accuracy, "num_samples": total, "correct": correct}


def evaluate_all_datasets(
    model,
    tokenizer: AutoTokenizer,
    eval_datasets: Dict[str, Dataset],
    max_samples_per_dataset: int = 200,
    batch_size: int = 8,
) -> Dict[str, Dict]:
    """Evaluate on all sentiment eval datasets.

    Args:
        model: Model to evaluate.
        tokenizer: Tokenizer.
        eval_datasets: Dict of {dataset_name: harmonised Dataset}.
        max_samples_per_dataset: Max samples per dataset.
        batch_size: Batch size for inference.

    Returns:
        {dataset_name: {"accuracy": float, "num_samples": int, "correct": int}, ...}
    """
    results = {}
    for name, ds in eval_datasets.items():
        print(f"    Evaluating on {name} ({min(len(ds), max_samples_per_dataset)} samples)...")
        results[name] = evaluate_sentiment(
            model, tokenizer, ds,
            max_samples=max_samples_per_dataset,
            batch_size=batch_size,
        )
        print(f"    {name}: accuracy={results[name]['accuracy']:.4f} "
              f"({results[name]['correct']}/{results[name]['num_samples']})")
    return results


# ---------------------------------------------------------------------------
# Generative LM evaluation (perplexity)
# ---------------------------------------------------------------------------

def evaluate_perplexity(
    model,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    max_samples: Optional[int] = None,
    seq_length: int = 128,
) -> Dict[str, float]:
    """Evaluate perplexity on a generative dataset.

    Tokenises each text, chunks into seq_length windows, computes
    cross-entropy loss, and returns exp(mean_loss) as perplexity.

    Args:
        model: The model (PEFT or base) to evaluate.
        tokenizer: Corresponding tokenizer.
        dataset: Dataset with 'text' column.
        max_samples: Cap on number of eval samples.
        seq_length: Sequence length for chunking.

    Returns:
        {"perplexity": float, "loss": float, "num_chunks": int}
    """
    model.eval()
    device = next(model.parameters()).device

    if max_samples is not None and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    total_loss = 0.0
    total_chunks = 0

    for example in dataset:
        text = example["text"]
        if not text or len(text.strip()) < 10:
            continue

        encodings = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=seq_length,
            padding=False,
        )

        input_ids = encodings["input_ids"].to(device)

        # Skip very short sequences (need at least 2 tokens for next-token pred)
        if input_ids.shape[1] < 2:
            continue

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss

        if loss is not None and not torch.isnan(loss) and not torch.isinf(loss):
            total_loss += loss.item()
            total_chunks += 1

    if total_chunks == 0:
        return {"perplexity": float("inf"), "loss": float("inf"), "num_chunks": 0}

    avg_loss = total_loss / total_chunks
    perplexity = math.exp(min(avg_loss, 100))  # cap to avoid overflow

    return {"perplexity": perplexity, "loss": avg_loss, "num_chunks": total_chunks}


def evaluate_all_generative_datasets(
    model,
    tokenizer: AutoTokenizer,
    eval_datasets: Dict[str, Dataset],
    max_samples_per_dataset: int = 200,
    seq_length: int = 128,
) -> Dict[str, Dict]:
    """Evaluate perplexity on all generative eval datasets.

    Args:
        model: Model to evaluate.
        tokenizer: Tokenizer.
        eval_datasets: Dict of {dataset_name: Dataset with 'text' column}.
        max_samples_per_dataset: Max samples per dataset.
        seq_length: Sequence length for chunking.

    Returns:
        {dataset_name: {"perplexity": float, "loss": float, "num_chunks": int}, ...}
    """
    results = {}
    for name, ds in eval_datasets.items():
        print(f"    Evaluating perplexity on {name} ({min(len(ds), max_samples_per_dataset)} samples)...")
        results[name] = evaluate_perplexity(
            model, tokenizer, ds,
            max_samples=max_samples_per_dataset,
            seq_length=seq_length,
        )
        print(f"    {name}: perplexity={results[name]['perplexity']:.2f} "
              f"(loss={results[name]['loss']:.4f}, chunks={results[name]['num_chunks']})")
    return results
