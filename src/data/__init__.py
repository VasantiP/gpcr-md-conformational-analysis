"""src.data — data loading and split management.

Public API:
    MDChunkDataset         unified dataset class
    MDTrajectoryDataModule LightningDataModule
    get_loader             look up a loader by name
    LOADER_REGISTRY        dict of all available loaders
"""
from src.data.dataset import MDChunkDataset
from src.data.datamodule import MDTrajectoryDataModule
from src.data.loaders import get_loader, LOADER_REGISTRY

__all__ = [
    "MDChunkDataset",
    "MDTrajectoryDataModule",
    "get_loader",
    "LOADER_REGISTRY",
]