import json
import logging
import os
import random
import re
from PIL import Image

import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)

COCO_CATEGORIES = [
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

COCO_SYNONYMS = {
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


def _extract_objects(text):
    text = text.lower()
    found = set()
    for i, obj in enumerate(COCO_CATEGORIES):
        if obj in text:
            found.add(i)
        syns = COCO_SYNONYMS.get(obj, [])
        for syn in syns:
            if syn in text:
                found.add(i)
    return found


def _load_annotations(ann_path):
    with open(ann_path, "r") as f:
        data = json.load(f)
    image_to_objects = {}
    for img in data["images"]:
        image_to_objects[img["id"]] = {"file_name": img["file_name"], "objects": []}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id in image_to_objects:
            image_to_objects[img_id]["objects"].append(ann["category_id"])
    return image_to_objects


def _extract_yes_no(text):
    text = text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return None


def run_pope(pipeline, coco_img_dir, pope_annotation_dir):
    logger.info("Running POPE benchmark...")
    splits = ["random", "popular", "adversarial"]
    results = {}

    for split in splits:
        ann_file = os.path.join(pope_annotation_dir, f"coco_pope_{split}.json")
        if not os.path.exists(ann_file):
            logger.warning("POPE annotation file not found: %s", ann_file)
            continue

        with open(ann_file, "r") as f:
            entries = json.load(f)

        tp = fp = tn = fn = 0
        for entry in tqdm(entries, desc=f"POPE {split}"):
            img_path = os.path.join(coco_img_dir, entry["image"])
            if not os.path.exists(img_path):
                continue
            image = Image.open(img_path).convert("RGB")
            question = entry["text"]
            label = entry["label"].strip().lower()

            output = pipeline.generate(image, question, max_new_tokens=5)
            pred = _extract_yes_no(output)

            if pred is None:
                continue
            if label == "yes":
                if pred == "yes":
                    tp += 1
                else:
                    fn += 1
            else:
                if pred == "no":
                    tn += 1
                else:
                    fp += 1

        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[split] = {
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "samples": total,
        }
        logger.info("POPE %s — F1: %.2f, Acc: %.2f", split, f1 * 100, accuracy * 100)

    return results


def run_chair(pipeline, coco_img_dir, coco_ann_dir, num_samples=500):
    logger.info("Running CHAIR benchmark...")
    ann_path = os.path.join(coco_ann_dir, "instances_val2014.json")
    if not os.path.exists(ann_path):
        logger.warning("CHAIR annotations not found at %s", ann_path)
        return {"CHAIR_I": -1.0, "CHAIR_S": -1.0}

    image_to_objects = _load_annotations(ann_path)

    image_ids = list(image_to_objects.keys())
    if len(image_ids) > num_samples:
        image_ids = random.sample(image_ids, num_samples)

    chair_i_values = []
    chair_s_hallucinated = 0
    chair_s_total = 0

    for img_id in tqdm(image_ids, desc="CHAIR"):
        img_info = image_to_objects[img_id]
        img_path = os.path.join(coco_img_dir, img_info["file_name"])
        if not os.path.exists(img_path):
            continue
        image = Image.open(img_path).convert("RGB")
        ground_truth = set(img_info["objects"])

        caption = pipeline.generate(image, "Describe this image in detail.", max_new_tokens=128)
        mentioned = _extract_objects(caption)

        if len(mentioned) == 0:
            continue

        hallucinated = mentioned - ground_truth
        chair_i = len(hallucinated) / len(mentioned)
        chair_i_values.append(chair_i)

        chair_s_total += 1
        if len(hallucinated) > 0:
            chair_s_hallucinated += 1

    chair_i = sum(chair_i_values) / len(chair_i_values) if chair_i_values else 0.0
    chair_s = chair_s_hallucinated / chair_s_total if chair_s_total > 0 else 0.0

    result = {
        "CHAIR_I": round(chair_i * 100, 2),
        "CHAIR_S": round(chair_s * 100, 2),
        "num_images": len(chair_i_values),
    }
    logger.info("CHAIR — CHAIR_I: %.2f, CHAIR_S: %.2f", chair_i * 100, chair_s * 100)
    return result


def run_mme(pipeline, mme_dir):
    logger.info("Running MME benchmark...")
    subsets = ["existence", "count", "position", "color"]
    results = {}

    for subset in subsets:
        subset_dir = os.path.join(mme_dir, subset)
        ann_file = os.path.join(subset_dir, f"{subset}.txt")
        if not os.path.exists(ann_file):
            logger.warning("MME annotation not found: %s", ann_file)
            continue

        correct = 0
        total = 0
        with open(ann_file, "r") as f:
            for line in tqdm(f, desc=f"MME {subset}"):
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                img_name, question, answer = parts[0], parts[1], parts[2]
                img_path = os.path.join(subset_dir, img_name)
                if not os.path.exists(img_path):
                    continue

                image = Image.open(img_path).convert("RGB")
                output = pipeline.generate(image, question, max_new_tokens=5)
                pred = _extract_yes_no(output)

                if pred is None:
                    continue
                total += 1
                if pred == answer.strip().lower():
                    correct += 1

        results[subset] = {"correct": correct, "total": total, "score": correct}
        logger.info("MME %s — %d/%d", subset, correct, total)

    total_score = sum(r.get("correct", 0) for r in results.values())
    results["total"] = total_score
    logger.info("MME total score: %d", total_score)
    return results
