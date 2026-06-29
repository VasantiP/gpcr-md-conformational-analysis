"""Model registry — maps string names to model classes.

Adding a new model:
    1. Implement it as a nn.Module in its own file under src/models/
    2. Import it here and add an entry to MODEL_REGISTRY.
    3. Add a corresponding config YAML under configs/.

That's it — no changes to the trainer or entry point needed.
"""
from __future__ import annotations

import torch.nn as nn


def _lazy_import():
    """Import model classes — deferred to avoid slow imports at module load."""
    from src.models.transformer import ResAttnTransformer
    from src.models.mamba import MambaClassifier
    from src.models.tcn import TCN
    return {
        "transformer": ResAttnTransformer,
        "mamba":       MambaClassifier,
        "tcn":         TCN,
    }


def get_model(name: str, **kwargs) -> nn.Module:
    """Instantiate a model by name with the provided keyword arguments.

    Args:
        name: One of "transformer", "mamba", "tcn".
        **kwargs: Passed directly to the model constructor.

    Returns:
        An instantiated nn.Module.

    Raises:
        KeyError: If name is not in the registry.
    """
    registry = _lazy_import()
    if name not in registry:
        raise KeyError(
            f"Unknown model {name!r}. Available: {sorted(registry.keys())}"
        )
    return registry[name](**kwargs)


def list_models() -> list[str]:
    """Return names of all registered models."""
    return sorted(_lazy_import().keys())