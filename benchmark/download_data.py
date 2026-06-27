import logging
import os
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("download_data")

BENCHMARK_DIR = Path(__file__).parent.resolve()
DATA_DIR = BENCHMARK_DIR / "data"


def _ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download_file(url, dest_path, desc=""):
    if dest_path.exists():
        logger.info("Already exists, skipping: %s", dest_path.name)
        return

    logger.info("Downloading %s from %s", dest_path.name, url)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(dest_path, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc=desc or dest_path.name) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))


def _extract_zip(zip_path, extract_dir, desc=""):
    if extract_dir.exists() and any(extract_dir.iterdir()):
        logger.info("Already extracted: %s", extract_dir)
        return

    logger.info("Extracting %s → %s", zip_path.name, extract_dir)
    _ensure_dir(extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for m in tqdm(members, desc=desc or f"Extracting {zip_path.name}"):
            zf.extract(m, extract_dir)


def download_coco():
    """COCO val2014 images + annotations."""
    logger.info("=" * 50)
    logger.info("COCO val2014")
    logger.info("=" * 50)

    coco_dir = _ensure_dir(DATA_DIR / "coco")
    images_dir = _ensure_dir(coco_dir / "val2014")
    ann_dir = _ensure_dir(coco_dir / "annotations")

    img_zip = coco_dir / "val2014.zip"
    _download_file(
        "https://images.cocodataset.org/zips/val2014.zip",
        img_zip,
        desc="COCO val2014 images",
    )
    _extract_zip(img_zip, coco_dir, desc="Extracting val2014 images")

    ann_zip = coco_dir / "annotations_trainval2014.zip"
    _download_file(
        "https://images.cocodataset.org/annotations/annotations_trainval2014.zip",
        ann_zip,
        desc="COCO annotations",
    )
    _extract_zip(ann_zip, ann_dir, desc="Extracting annotations")

    return {
        "images": str(images_dir),
        "annotations": str(ann_dir),
    }


def download_pope():
    """POPE annotation files from AoiDragon/POPE GitHub."""
    logger.info("=" * 50)
    logger.info("POPE annotations")
    logger.info("=" * 50)

    pope_dir = _ensure_dir(DATA_DIR / "pope")

    base = "https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco"
    files = [
        "coco_pope_random.json",
        "coco_pope_popular.json",
        "coco_pope_adversarial.json",
    ]

    for fname in files:
        dest = pope_dir / fname
        _download_file(f"{base}/{fname}", dest, desc=f"POPE {fname}")

    return str(pope_dir)


def download_mme():
    """MME benchmark files from BradyFU/Awesome-Multimodal-Large-Language-Models."""
    logger.info("=" * 50)
    logger.info("MME benchmark")
    logger.info("=" * 50)

    mme_dir = _ensure_dir(DATA_DIR / "MME_Benchmark_release")

    subsets = ["existence", "count", "position", "color"]
    base = "https://raw.githubusercontent.com/BradyFU/Awesome-Multimodal-Large-Language-Models/Evaluation/MME"

    for subset in subsets:
        subset_dir = _ensure_dir(mme_dir / subset)
        txt_url = f"{base}/{subset}/{subset}.txt"
        txt_dest = subset_dir / f"{subset}.txt"
        _download_file(txt_url, txt_dest, desc=f"MME {subset}.txt")

        images_url = f"{base}/{subset}/images.zip"
        images_zip = mme_dir / f"{subset}_images.zip"
        _download_file(images_url, images_zip, desc=f"MME {subset} images")
        _extract_zip(images_zip, mme_dir, desc=f"Extracting {subset} images")

    return str(mme_dir)


def main():
    logger.info("=" * 60)
    logger.info("LMDD Stack — Benchmark Data Downloader")
    logger.info("=" * 60)
    logger.info("Data directory: %s", DATA_DIR)

    _ensure_dir(DATA_DIR)

    try:
        coco_paths = download_coco()
        pope_path = download_pope()
        mme_path = download_mme()
    except Exception as e:
        logger.error("Download failed: %s", e)
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("All downloads complete!")
    logger.info("  COCO images:      %s", coco_paths["images"])
    logger.info("  COCO annotations: %s", coco_paths["annotations"])
    logger.info("  POPE:             %s", pope_path)
    logger.info("  MME:              %s", mme_path)
    logger.info("=" * 60)

    env_file = DATA_DIR / "paths.env"
    with open(env_file, "w") as f:
        f.write(f"COCO_IMG_DIR={coco_paths['images']}\n")
        f.write(f"COCO_ANN_DIR={coco_paths['annotations']}\n")
        f.write(f"POPE_ANN_DIR={pope_path}\n")
        f.write(f"MME_DIR={mme_path}\n")
    logger.info("Paths written to %s", env_file)


if __name__ == "__main__":
    main()
