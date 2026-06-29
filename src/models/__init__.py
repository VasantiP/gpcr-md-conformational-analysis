"""src.models — model implementations and registry.

Public API:
    get_model    instantiate a model by name
    list_models  list all registered model names
"""
from src.models.registry import get_model, list_models

__all__ = [
    "get_model",
    "list_models",
]