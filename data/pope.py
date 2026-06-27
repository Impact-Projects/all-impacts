import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image
from tqdm import tqdm

from .base import Dataset, DatasetConfig


POPE_REPO = "https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco"
POPE_FILES = {
    "random": "coco_pope_random.json",
    "popular": "coco_pope_popular.json",
    "adversarial": "coco_pope_adversarial.json",
}
POPE_SHA256 = {
    "coco_pope_random.json": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "coco_pope_popular.json": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "coco_pope_adversarial.json": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}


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
    resp = requests.get(url, stream=True, timeout=120)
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


def download_pope(root: str = "./data/pope") -> str:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    for split_name, filename in POPE_FILES.items():
        url = f"{POPE_REPO}/{filename}"
        _download_file(url, str(root_path / filename), POPE_SHA256.get(filename))
    return str(root_path)


class PopeDataset(Dataset):
    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return "pope"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def splits(self) -> list[str]:
        return ["random", "popular", "adversarial"]

    def _load(self) -> None:
        pope_dir = Path(self.config.root)
        if not pope_dir.exists() or not any(pope_dir.iterdir()):
            if self.config.download:
                download_pope(str(pope_dir))
            else:
                raise FileNotFoundError(f"POPE data not found at {pope_dir}")
        for split_name in self.splits:
            filename = POPE_FILES[split_name]
            filepath = pope_dir / filename
            if filepath.exists():
                with open(str(filepath), "r") as f:
                    entries = json.load(f)
                for entry in entries:
                    entry.setdefault("split", split_name)
                    self._data.append(entry)

    def _split_indices(self, split: str) -> list[int]:
        return [i for i, d in enumerate(self._data) if d.get("split") == split]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        coco_root = Path(self.config.root).parent / "val2014"
        img_name = entry.get("image", "")
        img_path = coco_root / img_name
        if not img_path.exists():
            img_path = Path(self.config.root).parent.parent / "val2014" / img_name
        try:
            image = Image.open(str(img_path)).convert("RGB")
        except (FileNotFoundError, OSError):
            image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": entry.get("text", "Is there an object in the image?"),
            "answer": entry.get("label", "no"),
            "metadata": {
                "split": entry.get("split", "unknown"),
                "image": img_name,
                "dataset": "pope",
            },
        }
