"""Multi-dataset loader for sentiment analysis experiments.

Supports: rotten_tomatoes, imdb, amazon_polarity, yelp_polarity, glue/sst2.
All datasets are harmonised to a unified prompt format:
    Input:  "Review: {text}\nSentiment:"
    Target: "positive" or "negative"
"""

from typing import Dict, List, Optional, Tuple, Callable
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from trl import DataCollatorForCompletionOnlyLM


# ---------------------------------------------------------------------------
# Per-dataset column/label configuration
# ---------------------------------------------------------------------------

DATASET_CONFIGS: Dict[str, Dict] = {
    "rotten_tomatoes": {
        "hf_name": "rotten_tomatoes",
        "hf_subset": None,
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},
        "train_split": "train",
        "eval_split": "validation",
    },
    "imdb": {
        "hf_name": "imdb",
        "hf_subset": None,
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},
        "train_split": "train",
        "eval_split": "test",
    },
    "amazon_polarity": {
        "hf_name": "amazon_polarity",
        "hf_subset": None,
        "text_col": "content",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},
        "train_split": "train",
        "eval_split": "test",
    },
    "yelp_polarity": {
        "hf_name": "yelp_polarity",
        "hf_subset": None,
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},  # 0-indexed in HF
        "train_split": "train",
        "eval_split": "test",
    },
    "sst2": {
        "hf_name": "glue",
        "hf_subset": "sst2",
        "text_col": "sentence",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},
        "train_split": "train",
        "eval_split": "validation",
    },
}


# ---------------------------------------------------------------------------
# Dataset loading + harmonisation
# ---------------------------------------------------------------------------

def load_sentiment_dataset(
    name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load a sentiment dataset and harmonise columns.

    Returns a HuggingFace Dataset with columns: ["text", "label_str", "instruction", "response"]
    where 'instruction' = "Review: {text}\\nSentiment:" and 'response' = "positive"/"negative".
    """
    if name not in DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_CONFIGS.keys())}"
        )

    cfg = DATASET_CONFIGS[name]

    # Determine actual split name
    if split == "train":
        actual_split = cfg["train_split"]
    elif split in ("eval", "validation", "test", "dev"):
        actual_split = cfg["eval_split"]
    else:
        actual_split = split

    # Load
    if cfg["hf_subset"]:
        ds = load_dataset(cfg["hf_name"], cfg["hf_subset"], split=actual_split)
    else:
        ds = load_dataset(cfg["hf_name"], split=actual_split)

    # Subsample if requested
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    # Harmonise columns
    text_col = cfg["text_col"]
    label_col = cfg["label_col"]
    label_map = cfg["label_map"]

    def _harmonise(example):
        text = example[text_col]
        # Truncate very long reviews to ~512 chars to keep seq lengths manageable
        if len(text) > 512:
            text = text[:512]
        label_int = example[label_col]
        label_str = label_map.get(label_int, "unknown")
        return {
            "text": text,
            "label_str": label_str,
            "instruction": f"Review: {text}\nSentiment:",
            "response": f" {label_str}",
        }

    ds = ds.map(_harmonise, remove_columns=ds.column_names)
    return ds


def load_all_eval_datasets(
    max_samples_per_dataset: int = 500,
    seed: int = 42,
) -> Dict[str, Dataset]:
    """Load evaluation splits for all sentiment datasets.

    Returns dict mapping dataset name -> harmonised Dataset.
    """
    eval_sets = {}
    for name in DATASET_CONFIGS:
        eval_sets[name] = load_sentiment_dataset(
            name, split="eval", max_samples=max_samples_per_dataset, seed=seed
        )
    return eval_sets


# ---------------------------------------------------------------------------
# Tokenizer + data collator for sentiment SFT
# ---------------------------------------------------------------------------

def formatting_prompts_func_sentiment(example):
    """Format examples for SFT training with sentiment prompt template.

    Expected columns: 'instruction', 'response'.
    """
    output_texts = []
    for i in range(len(example["instruction"])):
        text = f"{example['instruction'][i]}{example['response'][i]}"
        output_texts.append(text)
    return output_texts


def get_sentiment_tokenizer_and_collator(
    model_name: str,
) -> Tuple[AutoTokenizer, DataCollatorForCompletionOnlyLM, Callable]:
    """Return tokenizer, data collator, and formatting function for sentiment SFT.

    The response template is "\\nSentiment:" so the model only trains on predicting
    the sentiment label (positive/negative) after the prompt.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token

    # The response template: model should predict everything after "\nSentiment:"
    response_template = "\nSentiment:"
    response_template_ids = tokenizer.encode(
        response_template, add_special_tokens=False
    )
    # Sometimes the tokenizer prepends extra tokens; take only the relevant suffix
    # We try from index 1 onwards to skip potential BOS/space tokens
    if len(response_template_ids) > 2:
        response_template_ids = response_template_ids[1:]

    data_collator = DataCollatorForCompletionOnlyLM(
        response_template_ids, tokenizer=tokenizer
    )

    return tokenizer, data_collator, formatting_prompts_func_sentiment


# ---------------------------------------------------------------------------
# Experiment-mode dataset assignment helpers
# ---------------------------------------------------------------------------

# A2: all-different
A2_ASSIGNMENTS = [
    "rotten_tomatoes",
    "imdb",
    "amazon_polarity",
    "yelp_polarity",
    "sst2",
]

# A1: outlier vs IID cluster (client 5 = outlier)
A1_ASSIGNMENTS = [
    "rotten_tomatoes",
    "rotten_tomatoes",
    "rotten_tomatoes",
    "rotten_tomatoes",
    "amazon_polarity",
]


def get_dataset_assignments(mode: str) -> List[str]:
    """Return the list of dataset names assigned to each client for a given mode."""
    if mode == "A2":
        return A2_ASSIGNMENTS
    elif mode == "A1":
        return A1_ASSIGNMENTS
    else:
        raise ValueError(f"Unknown mode '{mode}'. Available: A1, A2")
