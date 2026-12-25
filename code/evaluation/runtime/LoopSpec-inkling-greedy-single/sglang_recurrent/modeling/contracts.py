"""Lightweight state and construction contracts for recurrent models."""

from dataclasses import dataclass
from typing import Any

import torch

@dataclass
class RecurrentState:
    """Tensors transferred between the pre, recurrent, and post executors.

    Executors may replace the hidden field as recurrence advances.
    This object contains no KV cache; ForwardBatch and the runtime
    provide the attention metadata and cache storage separately.
    """

    hidden: torch.Tensor

    positions: torch.Tensor

    injected: torch.Tensor | None = None

@dataclass(frozen=True)
class RecurrentModelSpec:
    """Construction-time description of a recurrent checkpoint."""

    family: str
    block_layout: str | None = None

def build_recurrent_spec(config: Any) -> RecurrentModelSpec:
    """Return the model family and Raven decoder layout from an HF config.

    Reads model_type and, for Raven, head_dim. Ouro has no layout variant.
    Raises ValueError for an unsupported model_type.
    """
    if config.model_type == "ouro":
        return RecurrentModelSpec("ouro")
    if config.model_type != "huginn_raven":
        raise ValueError(
            f"unsupported recurrent model type: {config.model_type}"
        )

    layout = "olmo_post" if config.head_dim == 128 else "raven_pre"
    return RecurrentModelSpec("raven", layout)

def recurrence_count(config: Any) -> int:
    """Return the fixed number of recurrent iterations used during serving.

    Reads total_ut_steps for Ouro and mean_recurrence for Raven from an HF config,
    converting the value to int. This is an iteration count, not a layer count;
    it does not sample Raven's training-time recurrence distribution.
    """
    if config.model_type == "ouro":
        return int(config.total_ut_steps)
    if config.model_type == "inkling2_loop":
        return int(config.text_config.loop_config["num_passes"])
    return int(config.mean_recurrence)

__all__ = [
    "RecurrentModelSpec",
    "RecurrentState",
    "build_recurrent_spec",
    "recurrence_count",
]
