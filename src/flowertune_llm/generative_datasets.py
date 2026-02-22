"""Multi-dataset loader for generative (causal LM) experiments.

Supports: wikitext-2, arxiv, pubmed, billsum, code (python).

Each dataset is normalised to a single 'text' column containing raw text.
Training is standard next-token prediction (no prompt template needed).

Dataset sources (compatible with datasets >= 3.x, no legacy scripts):
  - wikitext-2:  wikitext / wikitext-2-raw-v1
  - arxiv:       ccdv/arxiv-summarization (article column)
  - pubmed:      ccdv/pubmed-summarization (article column)
  - billsum:     billsum (text column)
  - code:        Nan-Do/code-search-net-python (code column)
"""

from typing import Callable, Dict, List, Optional, Tuple

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# Per-dataset configuration
# ---------------------------------------------------------------------------

GENERATIVE_DATASET_CONFIGS: Dict[str, Dict] = {
    "wikitext2": {
        "hf_name": "wikitext",
        "hf_subset": "wikitext-2-raw-v1",
        "text_col": "text",
        "train_split": "train",
        "eval_split": "validation",
    },
    "arxiv": {
        "hf_name": "ccdv/arxiv-summarization",
        "hf_subset": None,
        "text_col": "article",
        "train_split": "train",
        "eval_split": "validation",
    },
    "pubmed": {
        "hf_name": "ccdv/pubmed-summarization",
        "hf_subset": None,
        "text_col": "article",
        "train_split": "train",
        "eval_split": "validation",
    },
    "billsum": {
        "hf_name": "billsum",
        "hf_subset": None,
        "text_col": "text",
        "train_split": "train",
        "eval_split": "test",
    },
    "code_search_net": {
        "hf_name": "Nan-Do/code-search-net-python",
        "hf_subset": None,
        "text_col": "code",
        "train_split": "train",
        "eval_split": "train",  # only train split exists; we carve eval from it
        "eval_offset": 400000,  # take eval samples from this offset to avoid train overlap
    },
}


# ---------------------------------------------------------------------------
# Dataset loading + normalisation
# ---------------------------------------------------------------------------

def load_generative_dataset(
    name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load a generative LM dataset and normalise to a single 'text' column.

    Returns a HuggingFace Dataset with column: ["text"].
    Empty/whitespace-only rows are filtered out.
    """
    if name not in GENERATIVE_DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {list(GENERATIVE_DATASET_CONFIGS.keys())}"
        )

    cfg = GENERATIVE_DATASET_CONFIGS[name]

    # Determine actual split name
    if split == "train":
        actual_split = cfg["train_split"]
    elif split in ("eval", "validation", "test", "dev"):
        actual_split = cfg["eval_split"]
    else:
        actual_split = split

    # Load from HuggingFace
    if cfg["hf_subset"]:
        ds = load_dataset(cfg["hf_name"], cfg["hf_subset"], split=actual_split)
    else:
        ds = load_dataset(cfg["hf_name"], split=actual_split)

    # For datasets where eval_split == train_split (e.g. code_search_net),
    # carve eval samples from a different region to avoid overlap with training data
    is_eval = split in ("eval", "validation", "test", "dev")
    eval_offset = cfg.get("eval_offset")
    if is_eval and eval_offset is not None:
        # Take samples starting from eval_offset
        end_idx = min(eval_offset + (max_samples or 500), len(ds))
        if eval_offset < len(ds):
            ds = ds.select(range(eval_offset, end_idx))
        else:
            # Dataset smaller than offset; take from the end
            ds = ds.select(range(max(0, len(ds) - (max_samples or 500)), len(ds)))

    # Normalise: keep only the text column, renamed to "text"
    text_col = cfg["text_col"]

    def _normalise(example):
        text = str(example[text_col]).strip()
        # Truncate very long texts to ~2048 chars to keep memory reasonable
        if len(text) > 2048:
            text = text[:2048]
        return {"text": text}

    ds = ds.map(_normalise, remove_columns=ds.column_names)

    # Filter out empty rows
    ds = ds.filter(lambda x: len(x["text"]) > 10)

    # Subsample if requested (for training or when eval didn't use offset logic)
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    return ds


def load_all_generative_eval_datasets(
    max_samples_per_dataset: int = 200,
    seed: int = 42,
) -> Dict[str, Dataset]:
    """Load evaluation splits for all generative datasets.

    Returns dict mapping dataset name -> normalised Dataset with 'text' column.
    """
    eval_sets = {}
    for name in GENERATIVE_DATASET_CONFIGS:
        print(f"  Loading eval set: {name}...")
        eval_sets[name] = load_generative_dataset(
            name, split="eval", max_samples=max_samples_per_dataset, seed=seed
        )
    return eval_sets


# ---------------------------------------------------------------------------
# Tokenizer setup for generative SFT
# ---------------------------------------------------------------------------

def formatting_prompts_func_generative(example):
    """Format examples for SFT training — just return raw text.

    SFTTrainer with formatting_func expects a list of strings.
    """
    return example["text"]


def get_generative_tokenizer_and_collator(
    model_name: str,
) -> Tuple[AutoTokenizer, None, Callable]:
    """Return tokenizer, data collator (None), and formatting function for generative SFT.

    For causal LM, we don't need DataCollatorForCompletionOnlyLM — the default
    collator will train on all tokens (standard next-token prediction).
    Returning None for data_collator makes SFTTrainer use its default.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, None, formatting_prompts_func_generative


# ---------------------------------------------------------------------------
# Experiment-mode dataset assignment helpers
# ---------------------------------------------------------------------------

# B2: all-different generative
B2_ASSIGNMENTS = [
    "wikitext2",
    "arxiv",
    "pubmed",
    "billsum",
    "code_search_net",
]

# B1: outlier vs IID (clients 0-3 = wikitext2, client 4 = code_search_net)
B1_ASSIGNMENTS = [
    "wikitext2",
    "wikitext2",
    "wikitext2",
    "wikitext2",
    "code_search_net",
]


def get_generative_dataset_assignments(mode: str) -> List[str]:
    """Return the list of dataset names assigned to each client for B-series modes."""
    if mode == "B2":
        return B2_ASSIGNMENTS
    elif mode == "B1":
        return B1_ASSIGNMENTS
    else:
        raise ValueError(f"Unknown generative mode '{mode}'. Available: B1, B2")
