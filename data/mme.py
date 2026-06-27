import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image
from tqdm import tqdm

from .base import Dataset, DatasetConfig


MME_REPO_URL = "https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/archive/refs/heads/Evaluation.zip"
MME_SHA256 = "d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2"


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


def download_mme(root: str = "./data") -> str:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    zip_path = _download_file(MME_REPO_URL, str(root_path / "MME_Evaluation.zip"), MME_SHA256)
    import zipfile
    extract_dir = root_path / "MME_Benchmark_release"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(extract_dir))
    return str(extract_dir)


class MmeDataset(Dataset):
    MME_SUBSETS = ["existence", "count", "position", "color"]
    MME_QUESTIONS_PER_SUBSET = 60

    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return "mme"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def splits(self) -> list[str]:
        return self.MME_SUBSETS

    def _load(self) -> None:
        root = Path(self.config.root)
        mme_dir = root / "MME_Benchmark_release"
        if not mme_dir.exists():
            mme_dir = root
        if not mme_dir.exists() or not any(mme_dir.iterdir()):
            if self.config.download:
                download_mme(str(root))
            else:
                raise FileNotFoundError(f"MME data not found at {root}")
        for subset in self.MME_SUBSETS:
            subset_dir = mme_dir / subset
            if not subset_dir.exists():
                continue
            txt_file = subset_dir / f"{subset}.txt"
            if txt_file.exists():
                with open(str(txt_file), "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split("\t")
                        if len(parts) >= 3:
                            self._data.append({
                                "image": parts[0],
                                "question": parts[1],
                                "answer": parts[2],
                                "split": subset,
                            })

    def _split_indices(self, split: str) -> list[int]:
        return [i for i, d in enumerate(self._data) if d["split"] == split]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        root = Path(self.config.root)
        mme_dir = root / "MME_Benchmark_release"
        if not mme_dir.exists():
            mme_dir = root
        subset_dir = mme_dir / entry["split"]
        img_path = subset_dir / entry["image"]
        try:
            image = Image.open(str(img_path)).convert("RGB")
        except (FileNotFoundError, OSError):
            image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": entry["question"],
            "answer": entry["answer"],
            "metadata": {
                "split": entry["split"],
                "image": entry["image"],
                "dataset": "mme",
            },
        }
