"""flowertune-llm: A Flower / FlowerTune app."""

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from flwr.common.config import unflatten_dict
from flwr.common.typing import NDArrays, Scalar
from omegaconf import DictConfig

from transformers import TrainingArguments
from trl import SFTTrainer

from flowertune_llm.dataset import (
    get_tokenizer_and_data_collator_and_propt_formatting,
    load_data,
    replace_keys,
)
from flowertune_llm.models import (
    cosine_annealing,
    get_model,
    set_parameters,
    get_parameters,
)

# Avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["RAY_DISABLE_DOCKER_CPU_WARNING"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)


# pylint: disable=too-many-arguments
# pylint: disable=too-many-instance-attributes
class FlowerClient(NumPyClient):
    """Standard Flower client for CNN training."""

    def __init__(
        self,
        model_cfg: DictConfig,
        train_cfg: DictConfig,
        trainset,
        tokenizer,
        formatting_prompts_func,
        data_collator,
        num_rounds,
    ):  # pylint: disable=too-many-arguments
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.train_cfg = train_cfg
        self.training_argumnets = TrainingArguments(**train_cfg.training_arguments)
        self.tokenizer = tokenizer
        self.formatting_prompts_func = formatting_prompts_func
        self.data_collator = data_collator
        self.num_rounds = num_rounds
        self.trainset = trainset

        # instantiate model
        self.model = get_model(model_cfg)
        # Ensure model is on the correct device
        self.model.to(self.device)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict]:
        """Implement distributed fit function for a given client."""
        set_parameters(self.model, parameters)

        if self.device.type == "cpu":
            # Ensure optimizer updates only parameters that require gradients
            for param in self.model.parameters():
                param.requires_grad = True

        new_lr = cosine_annealing(
            int(config["current_round"]),
            self.num_rounds,
            self.train_cfg.learning_rate_max,
            self.train_cfg.learning_rate_min,
        )

        self.training_argumnets.learning_rate = new_lr
        self.training_argumnets.output_dir = config["save_path"]

        # Construct trainer
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=self.training_argumnets,
            max_seq_length=self.train_cfg.seq_length,
            train_dataset=self.trainset,
            formatting_func=self.formatting_prompts_func,
            data_collator=self.data_collator,
        )

        # Do local training
        results = trainer.train()

        return (
            get_parameters(self.model),
            len(self.trainset),
            {"train_loss": results.training_loss},
        )


@dataclass(frozen=True)
class ClientRoleConfig:
    """Effective client role split used in a simulation run."""

    num_adversarial: int
    num_normal: int


def resolve_client_role_config(
    configured_num_adversarial: int,
    configured_num_normal: int,
    num_partitions: int,
) -> ClientRoleConfig:
    """Resolve role counts while preserving runtime compatibility.

    If configured counts don't match the current number of partitions, we keep the
    configured adversarial count and derive the normal count from runtime partitions.
    """

    if configured_num_adversarial < 0 or configured_num_normal < 0:
        raise ValueError("Client role counts must be non-negative.")

    if configured_num_adversarial > num_partitions:
        raise ValueError(
            "clients.num-adversarial cannot exceed the runtime number of partitions. "
            f"Got clients.num-adversarial={configured_num_adversarial}, "
            f"num-partitions={num_partitions}."
        )

    configured_total = configured_num_adversarial + configured_num_normal
    if configured_total != num_partitions:
        warnings.warn(
            "Configured client counts do not match runtime partitions. "
            f"Got adversarial+normal={configured_total}, num-partitions={num_partitions}. "
            "Using clients.num-adversarial as-is and deriving clients.num-normal from "
            "runtime partitions.",
            UserWarning,
            stacklevel=2,
        )

    return ClientRoleConfig(
        num_adversarial=configured_num_adversarial,
        num_normal=num_partitions - configured_num_adversarial,
    )


class NormalFlowerClient(FlowerClient):
    """Federated client used for standard (non-adversarial) local training."""


class AdversarialFlowerClient(FlowerClient):
    """Federated client placeholder for attack-side local training."""

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict]:
        """Run adversarial-local training.

        TODO(flattacks): Replace this with the adversarial client algorithm.
        Keep the return contract unchanged so the server can aggregate updates.
        """

        return super().fit(parameters, config)


def client_fn(context: Context) -> FlowerClient:
    """Create a Flower client representing a single organization."""
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    num_rounds = context.run_config["num-server-rounds"]
    cfg = DictConfig(replace_keys(unflatten_dict(context.run_config)))

    role_cfg = resolve_client_role_config(
        configured_num_adversarial=cfg.clients.num_adversarial,
        configured_num_normal=cfg.clients.num_normal,
        num_partitions=num_partitions,
    )

    # Let's get the client partition
    client_trainset = load_data(partition_id, num_partitions, cfg.dataset.name)
    (
        tokenizer,
        data_collator,
        formatting_prompts_func,
    ) = get_tokenizer_and_data_collator_and_propt_formatting(cfg.model.name)

    client_cls = (
        AdversarialFlowerClient
        if partition_id < role_cfg.num_adversarial
        else NormalFlowerClient
    )

    return client_cls(
        cfg.model,
        cfg.train,
        client_trainset,
        tokenizer,
        formatting_prompts_func,
        data_collator,
        num_rounds,
    ).to_client()


# Flower ClientApp
app = ClientApp(client_fn)
