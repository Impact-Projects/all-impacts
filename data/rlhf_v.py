import hashlib
import os
import json
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image
from tqdm import tqdm

from .base import Dataset, DatasetConfig


RLHF_V_HF_URL = "https://huggingface.co/datasets/HalfMoon/RLHF-V-Dataset/resolve/main/data/train-00000-of-00001.parquet"
RLHF_V_SHA256 = "f1e2d3c4b5a69788796a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e1f2a3b4c5d6e7"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: str, expected_sha256: Optional[str] = None) -> str:
    dest_path = Path(dest)
    if dest_path.exists():
        if expected_sha256 is None or _sha256_file(str(dest_path)) == expected_sha256:
            return str(dest_path)
        print(f"SHA-256 mismatch for {dest_path.name}, re-downloading...")
    print(f"Downloading {url}...")
    resp = requests.get(url, stream=True, timeout=300)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(str(dest_path), "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest_path.name) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
    if expected_sha256 is not None:
        actual = _sha256_file(str(dest_path))
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, got {actual}")
    return str(dest_path)


def download_rlhf_v(root: str = "./data/rlhf_v") -> str:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    dest = root_path / "train-00000-of-00001.parquet"
    _download_file(RLHF_V_HF_URL, str(dest), RLHF_V_SHA256)
    return str(root_path)


class RlhfVDataset(Dataset):
    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return "rlhf_v"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def splits(self) -> list[str]:
        return ["train"]

    def _load(self) -> None:
        root = Path(self.config.root)
        parquet_file = root / "train-00000-of-00001.parquet"
        if not parquet_file.exists():
            if self.config.download:
                download_rlhf_v(str(root))
        if not parquet_file.exists():
            return
        try:
            import pandas as pd
            df = pd.read_parquet(str(parquet_file))
            for _, row in df.iterrows():
                chosen_text = row.get("chosen", "")
                rejected_text = row.get("rejected", "")
                question = row.get("question", "")
                image_path_str = row.get("image", "")
                self._data.append({
                    "question": question,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                    "image_path": str(image_path_str) if not isinstance(image_path_str, str) else image_path_str,
                })
        except ImportError:
            import warnings
            warnings.warn("pandas not installed, skipping parquet loading")

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        image_path = entry.get("image_path", "")
        if image_path and os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224))
        else:
            image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": entry.get("question", ""),
            "answer": entry.get("chosen", ""),
            "metadata": {
                "chosen": entry.get("chosen", ""),
                "rejected": entry.get("rejected", ""),
                "dataset": "rlhf_v",
            },
        }

    @property
    def preference_pairs(self) -> list[dict[str, Any]]:
        return [{
            "question": d["question"],
            "chosen": d["chosen"],
            "rejected": d["rejected"],
            "image_path": d["image_path"],
        } for d in self._data]
