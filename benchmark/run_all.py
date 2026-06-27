import json
import logging
import os
import sys
from pathlib import Path

from benchmark.config import POPEConfig, CHAIRConfig, MMEConfig
from benchmark.download import get_data_dirs
from benchmark.runner import BenchmarkRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s \u2014 %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("benchmark")


def main() -> None:
    logger.info("=" * 60)
    logger.info("LMDD Stack \u2014 Full Benchmark Suite")
    logger.info("=" * 60)

    data_dirs = get_data_dirs()
    pope_cfg = POPEConfig(
        model_id="llava-1.5-7b",
        coco_img_dir=data_dirs["coco_img"],
        pope_annotation_dir=data_dirs["pope"],
    )
    chair_cfg = CHAIRConfig(
        model_id="llava-1.5-7b",
        coco_img_dir=data_dirs["coco_img"],
        coco_ann_dir=data_dirs["coco_ann"],
        num_samples=500,
    )
    mme_cfg = MMEConfig(
        model_id="llava-1.5-7b",
        mme_dir=data_dirs["mme"],
    )

    from model import load_model
    from core.pipeline import LMDDPipeline
    from core.ARA.ara import ARA
    from core.LIME.lime import LIME
    from core.MAD import MAD
    from core.AVCR.avcr import AVCR

    logger.info("Loading model...")
    model, processor, hook_handles = load_model(iris_checkpoint=None)

    logger.info("Initializing all components...")
    ara = ARA(model)
    lime = LIME()
    mad = MAD(processor, processor.tokenizer)
    avcr = AVCR(model, processor)
    pipeline = LMDDPipeline(model, processor, ara, lime, mad, avcr)

    runner = BenchmarkRunner()
    results = runner.run_all_standard(pipeline, pope_cfg, chair_cfg, mme_cfg)

    output_path = "results.json"
    output_data = {k: v.to_dict() if hasattr(v, 'to_dict') else str(v) for k, v in results.items()}
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    logger.info("=" * 60)
    logger.info("Benchmark complete. Full results:")
    for name, run in results.items():
        if run.result:
            logger.info("  %s: %s", name.upper(), json.dumps(run.result.metrics, indent=2))
    logger.info("Saved to %s", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
