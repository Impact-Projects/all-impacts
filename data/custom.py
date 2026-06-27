import csv
import json
import os
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .base import Dataset, DatasetConfig


class CustomDataset(Dataset):
    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def version(self) -> str:
        return self.config.version

    @property
    def splits(self) -> list[str]:
        return self.config.splits

    def _load(self) -> None:
        root = Path(self.config.root)
        if not root.exists():
            raise FileNotFoundError(f"Custom dataset root not found: {root}")
        json_files = list(root.glob("**/*.json"))
        csv_files = list(root.glob("**/*.csv"))
        if json_files:
            self._load_json(json_files[0])
        elif csv_files:
            self._load_csv(csv_files[0])
        else:
            raise FileNotFoundError(f"No JSON or CSV files found in {root}")

    def _load_json(self, path: Path) -> None:
        with open(str(path), "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                self._data.append(self._normalize_entry(item))
        elif isinstance(data, dict):
            for key, item in data.items():
                entry = self._normalize_entry(item)
                entry.setdefault("metadata", {})["id"] = key
                self._data.append(entry)

    def _load_csv(self, path: Path) -> None:
        with open(str(path), "r", newline="") as f:
            reader = csv.DictReader(f)
            required = {"image", "question", "answer"}
            for row in reader:
                if required.issubset(row.keys()):
                    self._data.append({
                        "image": row["image"],
                        "question": row["question"],
                        "answer": row["answer"],
                        "metadata": {k: v for k, v in row.items() if k not in required},
                    })

    def _normalize_entry(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "image": item.get("image") or item.get("image_path") or item.get("img", ""),
            "question": item.get("question") or item.get("text") or item.get("prompt", ""),
            "answer": item.get("answer") or item.get("label") or item.get("response", ""),
            "metadata": {
                k: v for k, v in item.items()
                if k not in ("image", "image_path", "img", "question", "text", "prompt", "answer", "label", "response")
            },
        }

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        img_src = entry.get("image", "")
        if img_src and os.path.isabs(img_src) and os.path.exists(img_src):
            try:
                image = Image.open(img_src).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224))
        else:
            root = Path(self.config.root)
            candidate = root / str(img_src)
            if candidate.exists():
                try:
                    image = Image.open(str(candidate)).convert("RGB")
                except Exception:
                    image = Image.new("RGB", (224, 224))
            else:
                image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": str(entry.get("question", "")),
            "answer": str(entry.get("answer", "")),
            "metadata": {
                **entry.get("metadata", {}),
                "dataset": self.name,
            },
        }
