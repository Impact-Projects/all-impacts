import hashlib
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image


class MockDataset:
    """Mock dataset for testing."""
    def __init__(self, config, data):
        self.config = config
        self._data = data

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def version(self) -> str:
        return self.config.version

    @property
    def splits(self) -> list[str]:
        return ["train"]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._data[idx]
