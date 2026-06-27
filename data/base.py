from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class DatasetConfig:
    """Configuration for dataset loading."""
    name: str
    version: str = "1.0.0"
    root: str = "./data"
    download: bool = True


class Dataset(ABC):
    """Abstract base class for all datasets."""
    config: DatasetConfig

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

    @property
    @abstractmethod
    def name(self) -> str:
        """The name of the dataset."""
        ...

    @property
    @abstractmethod
    def version(self) -> str:
        """The version of the dataset."""
        ...

    @property
    @abstractmethod
    def splits(self) -> list[str]:
        """Available data splits (train, val, test)."""
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        ...

    @abstractmethod
    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a data sample at the given index.
        
        Returns:
            A dictionary with keys: image, question, answer, metadata
        """
        ...

    def get_split(self, split: str) -> "Dataset":
        """Get a specific split of the dataset."""
        from .wrappers import SplitWrapper
        return SplitWrapper(self, split)

    def shuffle(self, seed: int = 42) -> "Dataset":
        """Randomly shuffle the dataset."""
        from .wrappers import ShuffleWrapper
        return ShuffleWrapper(self, seed)

    def take(self, n: int) -> "Dataset":
        """Take the first n samples."""
        from .wrappers import TakeWrapper
        return TakeWrapper(self, n)
