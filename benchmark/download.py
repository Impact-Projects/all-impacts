import logging
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Optional

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent.resolve()
DATA_DIR = HERE / "data"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download_file(url: str, dest_path: Path, desc: str = "", timeout: int = 120) -> None:
    if dest_path.exists():
        logger.info("Already exists, skipping: %s", dest_path.name)
        return
    logger.info("Downloading %s from %s", dest_path.name, url)
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest_path, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc=desc or dest_path.name) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))


def _extract_zip(zip_path: Path, extract_dir: Path, desc: str = "") -> None:
    if extract_dir.exists() and any(extract_dir.iterdir()):
        logger.info("Already extracted: %s", extract_dir)
        return
    logger.info("Extracting %s -> %s", zip_path.name, extract_dir)
    _ensure_dir(extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for m in tqdm(members, desc=desc or f"Extracting {zip_path.name}"):
            zf.extract(m, extract_dir)


def download_coco(data_dir: Optional[Path] = None) -> Dict[str, str]:
    base = _ensure_dir((data_dir or DATA_DIR) / "coco")
    images_dir = _ensure_dir(base / "val2014")
    ann_dir = _ensure_dir(base / "annotations")
    img_zip = base / "val2014.zip"
    _download_file("https://images.cocodataset.org/zips/val2014.zip", img_zip, desc="COCO val2014 images")
    _extract_zip(img_zip, base, desc="Extracting val2014 images")
    ann_zip = base / "annotations_trainval2014.zip"
    _download_file("https://images.cocodataset.org/annotations/annotations_trainval2014.zip",
                   ann_zip, desc="COCO annotations")
    _extract_zip(ann_zip, ann_dir, desc="Extracting annotations")
    logger.info("COCO download complete: images=%s, annotations=%s", images_dir, ann_dir)
    return {"images": str(images_dir), "annotations": str(ann_dir)}


def download_pope(data_dir: Optional[Path] = None) -> str:
    pope_dir = _ensure_dir((data_dir or DATA_DIR) / "pope")
    base_url = "https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco"
    files = ["coco_pope_random.json", "coco_pope_popular.json", "coco_pope_adversarial.json"]
    for fname in files:
        _download_file(f"{base_url}/{fname}", pope_dir / fname, desc=f"POPE {fname}")
    logger.info("POPE download complete: %s", pope_dir)
    return str(pope_dir)


def download_mme(data_dir: Optional[Path] = None) -> str:
    mme_dir = _ensure_dir((data_dir or DATA_DIR) / "MME_Benchmark_release")
    subsets = ["existence", "count", "position", "color"]
    base = "https://raw.githubusercontent.com/BradyFU/Awesome-Multimodal-Large-Language-Models/Evaluation/MME"
    for subset in subsets:
        subset_dir = _ensure_dir(mme_dir / subset)
        txt_url = f"{base}/{subset}/{subset}.txt"
        _download_file(txt_url, subset_dir / f"{subset}.txt", desc=f"MME {subset}.txt")
        images_url = f"{base}/{subset}/images.zip"
        images_zip = mme_dir / f"{subset}_images.zip"
        _download_file(images_url, images_zip, desc=f"MME {subset} images")
        _extract_zip(images_zip, mme_dir, desc=f"Extracting {subset} images")
    logger.info("MME download complete: %s", mme_dir)
    return str(mme_dir)


def download_all(data_dir: Optional[Path] = None) -> Dict[str, str]:
    dd = data_dir or DATA_DIR
    _ensure_dir(dd)
    paths: Dict[str, str] = {}
    try:
        coco = download_coco(dd)
        paths.update(coco)
    except Exception as e:
        logger.error("COCO download failed: %s", e)
    try:
        paths["pope"] = download_pope(dd)
    except Exception as e:
        logger.error("POPE download failed: %s", e)
    try:
        paths["mme"] = download_mme(dd)
    except Exception as e:
        logger.error("MME download failed: %s", e)
    env_file = dd / "paths.env"
    with open(env_file, "w") as f:
        for k, v in paths.items():
            f.write(f"{k.upper()}_DIR={v}\n")
    logger.info("Paths written to %s", env_file)
    return paths


def get_data_dirs(data_dir: Optional[Path] = None) -> Dict[str, str]:
    dd = data_dir or DATA_DIR
    env_file = dd / "paths.env"
    env: Dict[str, str] = {}
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    env[k] = v
    result: Dict[str, str] = {}
    result["coco_img"] = env.get("COCO_IMG_DIR", str(dd / "coco" / "val2014"))
    result["coco_ann"] = env.get("COCO_ANN_DIR", str(dd / "coco" / "annotations"))
    result["pope"] = env.get("POPE_ANN_DIR", str(dd / "pope"))
    result["mme"] = env.get("MME_DIR", str(dd / "MME_Benchmark_release"))
    return result


def clear_cache(data_dir: Optional[Path] = None) -> None:
    dd = data_dir or DATA_DIR
    if dd.exists():
        shutil.rmtree(dd)
        logger.info("Cleared cache: %s", dd)
