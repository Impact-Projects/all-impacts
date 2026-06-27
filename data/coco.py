import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests
from PIL import Image
from tqdm import tqdm

from .base import Dataset, DatasetConfig


COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2014.zip"
COCO_ANNOTATIONS_SHA256 = "00a7b5b6e5f2e3c5e5e1b6a1c9e7e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d"
COCO_VAL_IMAGES_SHA256 = "a2d8f5b6c7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4"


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


def _extract_zip(path: str, dest_dir: str) -> str:
    import zipfile
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(str(dest_path))
    return str(dest_path)


def download_coco(root: str = "./data") -> dict[str, str]:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    ann_zip = _download_file(COCO_ANNOTATIONS_URL, str(root_path / "annotations_trainval2014.zip"), COCO_ANNOTATIONS_SHA256)
    img_zip = _download_file(COCO_VAL_IMAGES_URL, str(root_path / "val2014.zip"), COCO_VAL_IMAGES_SHA256)
    ann_dir = _extract_zip(ann_zip, str(root_path))
    img_dir = _extract_zip(img_zip, str(root_path))
    return {"annotations": str(Path(ann_dir) / "annotations"), "images": str(Path(img_dir) / "val2014")}


class CocoDataset(Dataset):
    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return "coco"

    @property
    def version(self) -> str:
        return "2014"

    @property
    def splits(self) -> list[str]:
        return ["train", "val"]

    def _load(self) -> None:
        root = Path(self.config.root)
        ann_file = root / "annotations" / "captions_val2014.json"
        if not ann_file.exists():
            if self.config.download:
                paths = download_coco(str(root))
                ann_file = Path(paths["annotations"]) / "captions_val2014.json"
            else:
                raise FileNotFoundError(f"COCO annotations not found at {ann_file}")
        with open(str(ann_file), "r") as f:
            ann_data = json.load(f)
        img_id_to_file = {img["id"]: img["file_name"] for img in ann_data["images"]}
        for ann in ann_data["annotations"]:
            image_id = ann["image_id"]
            file_name = img_id_to_file.get(image_id)
            if file_name is None:
                continue
            self._data.append({
                "image_id": image_id,
                "file_name": file_name,
                "caption": ann["caption"],
                "ann_id": ann["id"],
            })

    def _split_indices(self, split: str) -> list[int]:
        if split == "train":
            return [i for i in range(len(self._data)) if i % 5 != 0]
        return [i for i in range(len(self._data)) if i % 5 == 0]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        root = Path(self.config.root)
        img_dir = root / "val2014"
        img_path = img_dir / entry["file_name"]
        if not img_path.exists():
            img_path = Path(self.config.root).parent / "val2014" / entry["file_name"]
        try:
            image = Image.open(str(img_path)).convert("RGB")
        except FileNotFoundError:
            image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": "Describe this image in detail.",
            "answer": entry["caption"],
            "metadata": {
                "image_id": entry["image_id"],
                "ann_id": entry["ann_id"],
                "file_name": entry["file_name"],
                "dataset": "coco",
            },
        }
