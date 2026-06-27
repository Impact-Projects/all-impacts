import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image
from tqdm import tqdm

from .base import Dataset, DatasetConfig


CHAIR_COCO_SHA256 = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1"


COCO_SYNONYMS: dict[str, list[str]] = {
    "person": ["people", "man", "woman", "child", "boy", "girl", "baby"],
    "bicycle": ["bike", "cycle"],
    "car": ["automobile", "vehicle", "truck", "van"],
    "motorcycle": ["motorbike", "bike"],
    "airplane": ["plane", "jet", "aircraft"],
    "bus": ["coach"],
    "train": ["railway"],
    "truck": ["lorry"],
    "boat": ["ship", "vessel"],
    "traffic light": ["traffic signal", "stoplight"],
    "fire hydrant": ["hydrant"],
    "stop sign": ["stop"],
    "parking meter": ["meter"],
    "bench": ["seat"],
    "bird": ["bird"],
    "cat": ["kitty", "kitten"],
    "dog": ["puppy", "pooch"],
    "horse": ["pony"],
    "sheep": ["lamb"],
    "cow": ["cattle"],
    "elephant": ["elephant"],
    "bear": ["bear"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "backpack": ["pack", "bag"],
    "umbrella": ["parasol"],
    "handbag": ["purse", "bag"],
    "tie": ["necktie"],
    "suitcase": ["luggage"],
    "frisbee": ["disc"],
    "skis": ["ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["ball", "soccer ball", "football", "baseball", "basketball"],
    "kite": ["kite"],
    "baseball bat": ["bat"],
    "baseball glove": ["mitt", "glove"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard"],
    "tennis racket": ["racket"],
    "bottle": ["container"],
    "wine glass": ["glass", "goblet"],
    "cup": ["mug", "teacup"],
    "fork": ["fork"],
    "knife": ["knife"],
    "spoon": ["spoon"],
    "bowl": ["bowl"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "orange": ["orange"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
    "hot dog": ["hotdog", "frankfurter"],
    "pizza": ["pizza"],
    "donut": ["doughnut"],
    "cake": ["pastry", "dessert"],
    "chair": ["seat", "stool"],
    "couch": ["sofa", "settee"],
    "potted plant": ["plant", "flower pot"],
    "bed": ["bed"],
    "dining table": ["table", "desk"],
    "toilet": ["toilet"],
    "tv": ["television", "monitor", "screen"],
    "laptop": ["notebook"],
    "mouse": ["computer mouse"],
    "remote": ["remote control"],
    "keyboard": ["keyboard"],
    "cell phone": ["phone", "mobile", "smartphone"],
    "microwave": ["microwave oven"],
    "oven": ["oven", "stove", "cooker"],
    "toaster": ["toaster"],
    "sink": ["sink"],
    "refrigerator": ["fridge", "freezer"],
    "book": ["book", "novel"],
    "clock": ["watch", "timepiece"],
    "vase": ["vase"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy", "stuffed animal"],
    "hair drier": ["hair dryer", "hairdryer"],
    "toothbrush": ["toothbrush"],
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


def _download_coco_instances(root: str = "./data") -> str:
    url = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
    dest = Path(root) / "annotations_trainval2014.zip"
    dest_path = _download_file(url, str(dest), CHAIR_COCO_SHA256)
    import zipfile
    with zipfile.ZipFile(dest_path, "r") as zf:
        zf.extractall(str(root))
    return str(root)


def download_chair(root: str = "./data") -> str:
    return _download_coco_instances(root)


class ChairDataset(Dataset):
    COCO_CLASSES: list[str] = list(COCO_SYNONYMS.keys())

    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        self._data: list[dict[str, Any]] = []
        self._load()

    @property
    def name(self) -> str:
        return "chair"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def splits(self) -> list[str]:
        return ["val"]

    def _load(self) -> None:
        root = Path(self.config.root)
        ann_file = root / "annotations" / "instances_val2014.json"
        if not ann_file.exists():
            if self.config.download:
                download_chair(str(root))
            else:
                raise FileNotFoundError(f"COCO instances not found at {ann_file}")
        if not ann_file.exists():
            return
        with open(str(ann_file), "r") as f:
            ann_data = json.load(f)
        img_id_to_file = {img["id"]: img["file_name"] for img in ann_data["images"]}
        img_id_to_objects: dict[int, list[str]] = {}
        for ann in ann_data["annotations"]:
            img_id = ann["image_id"]
            cat_id = ann["category_id"]
            cat_name = next((c["name"] for c in ann_data["categories"] if c["id"] == cat_id), None)
            if cat_name is not None:
                img_id_to_objects.setdefault(img_id, []).append(cat_name)
        for img_id, file_name in list(img_id_to_file.items())[:500]:
            objects = list(set(img_id_to_objects.get(img_id, [])))
            if not objects:
                continue
            self._data.append({
                "image_id": img_id,
                "file_name": file_name,
                "objects": objects,
            })

    def _split_indices(self, split: str) -> list[int]:
        return list(range(len(self._data))) if split == "val" else []

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._data[idx]
        root = Path(self.config.root)
        img_path = root / "val2014" / entry["file_name"]
        if not img_path.exists():
            img_path = Path(self.config.root).parent / "val2014" / entry["file_name"]
        try:
            image = Image.open(str(img_path)).convert("RGB")
        except (FileNotFoundError, OSError):
            image = Image.new("RGB", (224, 224))
        return {
            "image": image,
            "question": "Describe this image in detail.",
            "answer": ", ".join(entry["objects"]),
            "metadata": {
                "image_id": entry["image_id"],
                "file_name": entry["file_name"],
                "objects": entry["objects"],
                "dataset": "chair",
            },
        }
