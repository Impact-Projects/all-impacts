import json
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from PIL import Image

from benchmark.config import CHAIRConfig, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)

COCO_CATEGORIES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

COCO_SYNONYMS: Dict[str, List[str]] = {
    "person": ["people", "man", "woman", "child", "boy", "girl", "guy", "lady", "men", "women", "kid", "kids"],
    "bicycle": ["bike", "bikes", "bicycles"],
    "car": ["cars", "vehicle", "auto", "automobile"],
    "motorcycle": ["motorbike", "bike"],
    "airplane": ["plane", "aircraft", "jet"],
    "bus": ["buses"],
    "train": ["trains"],
    "truck": ["trucks"],
    "boat": ["boats", "ship", "vessel"],
    "traffic light": ["traffic signal", "traffic lights", "street light"],
    "fire hydrant": ["hydrant"],
    "stop sign": ["stop signal"],
    "bench": ["benches", "seat"],
    "bird": ["birds"],
    "cat": ["cats", "kitty", "kitten"],
    "dog": ["dogs", "puppy"],
    "horse": ["horses"],
    "sheep": ["sheep"],
    "cow": ["cows"],
    "elephant": ["elephants"],
    "bear": ["bears"],
    "zebra": ["zebras"],
    "giraffe": ["giraffes"],
    "backpack": ["bag", "pack"],
    "umbrella": ["umbrellas"],
    "handbag": ["purse", "bag"],
    "tie": ["neck tie"],
    "suitcase": ["luggage"],
    "frisbee": ["disc"],
    "skis": ["ski"],
    "snowboard": ["snowboards"],
    "sports ball": ["ball", "soccer ball", "football", "baseball", "basketball", "volleyball", "tennis ball"],
    "kite": ["kites"],
    "baseball bat": ["bat"],
    "baseball glove": ["mitt", "glove"],
    "skateboard": ["skate boards"],
    "surfboard": ["surf board"],
    "tennis racket": ["racket"],
    "bottle": ["bottles"],
    "wine glass": ["glass", "wineglass"],
    "cup": ["cups", "mug"],
    "fork": ["forks"],
    "knife": ["knives"],
    "spoon": ["spoons"],
    "bowl": ["bowls"],
    "banana": ["bananas"],
    "apple": ["apples"],
    "sandwich": ["sandwiches"],
    "orange": ["oranges"],
    "broccoli": ["broccolis"],
    "carrot": ["carrots"],
    "hot dog": ["hotdog", "hot dogs"],
    "pizza": ["pizzas"],
    "donut": ["donuts", "doughnut"],
    "cake": ["cakes"],
    "chair": ["chairs"],
    "couch": ["sofa", "sofas", "couch"],
    "potted plant": ["plant", "pottedplant"],
    "bed": ["beds"],
    "dining table": ["table", "diningtable"],
    "toilet": ["toilets"],
    "tv": ["tv monitor", "television", "screen"],
    "laptop": ["computer", "notebook"],
    "mouse": ["computer mouse"],
    "remote": ["remote control"],
    "keyboard": ["keyboards"],
    "cell phone": ["phone", "mobile phone", "cellphone"],
    "microwave": ["microwave oven"],
    "oven": ["ovens"],
    "toaster": ["toasters"],
    "sink": ["sinks"],
    "refrigerator": ["fridge"],
    "book": ["books"],
    "clock": ["clocks"],
    "vase": ["vases"],
    "scissors": ["scissor"],
    "teddy bear": ["teddy", "stuffed bear"],
    "hair drier": ["hair dryer", "blow dryer"],
    "toothbrush": ["tooth brush"],
}


@dataclass
class CHAIRResult:
    chair_i: float
    chair_s: float
    num_images: int
    total_hallucinated_objects: int
    total_mentioned_objects: int
    hallucinated_captions: int
    total_captions: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "CHAIR_I": round(self.chair_i * 100, 2),
            "CHAIR_S": round(self.chair_s * 100, 2),
            "num_images": self.num_images,
            "total_hallucinated_objects": self.total_hallucinated_objects,
            "total_mentioned_objects": self.total_mentioned_objects,
            "hallucinated_captions": self.hallucinated_captions,
            "total_captions": self.total_captions,
        }


def _extract_objects(text: str) -> Set[int]:
    text_lower = text.lower()
    found: Set[int] = set()
    for idx, obj in enumerate(COCO_CATEGORIES):
        if obj in text_lower:
            found.add(idx)
        for syn in COCO_SYNONYMS.get(obj, []):
            if syn in text_lower:
                found.add(idx)
    return found


def _load_coco_annotations(ann_path: str) -> Dict[int, Dict[str, Any]]:
    with open(ann_path, "r") as f:
        data = json.load(f)
    image_to_objects: Dict[int, Dict[str, Any]] = {}
    for img in data["images"]:
        image_to_objects[img["id"]] = {"file_name": img["file_name"], "objects": []}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id in image_to_objects:
            image_to_objects[img_id]["objects"].append(ann["category_id"])
    return image_to_objects


class CHAIRRunner:
    def __init__(self, config: Optional[CHAIRConfig] = None) -> None:
        self.config = config or CHAIRConfig()

    def run(self, pipeline: Any, config: Optional[CHAIRConfig] = None) -> BenchmarkResult:
        cfg = config or self.config
        coco_img_dir = cfg.coco_img_dir
        coco_ann_dir = cfg.coco_ann_dir
        if not coco_img_dir or not coco_ann_dir:
            raise ValueError("CHAIR requires coco_img_dir and coco_ann_dir in config")
        logger.info("Running CHAIR benchmark (%d samples)...", cfg.num_samples)
        ann_path = os.path.join(coco_ann_dir, "instances_val2014.json")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"CHAIR annotations not found: {ann_path}")
        image_to_objects = _load_coco_annotations(ann_path)
        image_ids = list(image_to_objects.keys())
        if len(image_ids) > cfg.num_samples:
            rng = random.Random(cfg.seed)
            image_ids = rng.sample(image_ids, cfg.num_samples)
        chair_i_values: List[float] = []
        total_hallucinated = 0
        total_mentioned = 0
        hallucinated_captions = 0
        total_captions = 0
        errors = 0
        for img_id in image_ids:
            img_info = image_to_objects[img_id]
            img_path = os.path.join(coco_img_dir, img_info["file_name"])
            if not os.path.exists(img_path):
                errors += 1
                continue
            image = Image.open(img_path).convert("RGB")
            ground_truth = set(img_info["objects"])
            caption = pipeline.generate(image, "Describe this image in detail.",
                                        max_new_tokens=cfg.max_new_tokens)
            mentioned = _extract_objects(caption)
            if len(mentioned) == 0:
                errors += 1
                continue
            hallucinated = mentioned - ground_truth
            chair_i = len(hallucinated) / len(mentioned)
            chair_i_values.append(chair_i)
            total_hallucinated += len(hallucinated)
            total_mentioned += len(mentioned)
            total_captions += 1
            if len(hallucinated) > 0:
                hallucinated_captions += 1
        chair_i = sum(chair_i_values) / len(chair_i_values) if chair_i_values else 0.0
        chair_s = hallucinated_captions / total_captions if total_captions > 0 else 0.0
        result = CHAIRResult(
            chair_i=chair_i,
            chair_s=chair_s,
            num_images=len(chair_i_values),
            total_hallucinated_objects=total_hallucinated,
            total_mentioned_objects=total_mentioned,
            hallucinated_captions=hallucinated_captions,
            total_captions=total_captions,
        )
        logger.info("CHAIR — CHAIR_I: %.2f, CHAIR_S: %.2f (%d images)",
                    chair_i * 100, chair_s * 100, len(chair_i_values))
        return BenchmarkResult(
            run_id=cfg.run_id,
            benchmark_type=BenchmarkType.CHAIR,
            model_id=cfg.model_id,
            metrics=result.to_dict(),
            config=cfg,
            samples=len(chair_i_values),
            errors=errors,
        )

    def compute_metrics(self, ground_truth: Set[int], caption: str) -> CHAIRResult:
        mentioned = _extract_objects(caption)
        hallucinated = mentioned - ground_truth if ground_truth else mentioned
        chair_i = len(hallucinated) / len(mentioned) if mentioned else 0.0
        chair_s = 1.0 if len(hallucinated) > 0 else 0.0
        return CHAIRResult(
            chair_i=chair_i,
            chair_s=chair_s,
            num_images=1,
            total_hallucinated_objects=len(hallucinated),
            total_mentioned_objects=len(mentioned),
            hallucinated_captions=1 if len(hallucinated) > 0 else 0,
            total_captions=1,
        )
