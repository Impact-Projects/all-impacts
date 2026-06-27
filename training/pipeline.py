from __future__ import annotations
import gc
import json
import logging
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from transformers import AutoProcessor, PreTrainedModel

from .checkpoint import CheckpointManager
from .config import (
    CheckpointConfig,
    DPOConfig,
    DatasetConfig,
    EvalConfig,
    HPOConfig,
    LoRAConfig,
    SFTConfig,
    TrainingConfig,
    load_config_from_dict,
    load_config_from_json,
    load_config_from_yaml,
)
from .data import (
    DataAugmenter,
    create_dataloaders,
    load_rlhf_v_dataset,
    load_image_text_dataset,
    split_dataset,
)
from .dpo import DPOTrainer, update_ref_model
from .eval import Evaluator
from .hpo import HPOSearcher, run_hpo, run_hpo_trial
from .lora import LoRAManager
from .metrics import MetricsTracker
from .preference import PreferenceGenerator
from .schedulers import get_scheduler, get_num_warmup_steps
from .sft import SFTTrainer

logger = logging.getLogger(__name__)


@dataclass
class StageResult:
    stage: str
    success: bool
    metrics: Optional[MetricsTracker] = None
    error: Optional[str] = None
    duration_seconds: float = 0.0


@dataclass
class PipelineResult:
    success: bool
    stages: List[StageResult] = field(default_factory=list)
    best_metrics: Dict[str, float] = field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    error: Optional[str] = None
    total_duration_seconds: float = 0.0
    hpo_results: Optional[HPOSearcher] = None


class TrainingPipeline:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu"
        )
        self._setup_logging()

        self.model: Optional[PreTrainedModel] = None
        self.ref_model: Optional[PreTrainedModel] = None
        self.processor: Optional[AutoProcessor] = None

        self.lora_manager = LoRAManager(config.lora)
        self.checkpoint_manager = CheckpointManager(config.checkpoint)
        self.metrics_tracker = MetricsTracker()
        self.data_augmenter = DataAugmenter()

        self._sft_trainer: Optional[SFTTrainer] = None
        self._dpo_trainer: Optional[DPOTrainer] = None
        self._pref_generator: Optional[PreferenceGenerator] = None
        self._evaluator: Optional[Evaluator] = None

        self._stage_results: List[StageResult] = []
        self._start_time: float = 0.0

    def _setup_logging(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        )

    def _set_seed(self, seed: int) -> None:
        import random
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def load_base_model(self) -> Tuple[PreTrainedModel, AutoProcessor]:
        from transformers import LlavaForConditionalGeneration, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = LlavaForConditionalGeneration.from_pretrained(
            self.config.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16 if self.config.bf16 else (torch.float16 if self.config.fp16 else torch.float32),
        )
        processor = AutoProcessor.from_pretrained(self.config.model_id)

        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

        self.model = model
        self.processor = processor
        logger.info("Base model loaded: %s", self.config.model_id)
        return model, processor

    def prepare_for_training(self) -> None:
        if self.model is None:
            self.load_base_model()
        assert self.model is not None

        self.model = self.lora_manager.apply_lora(self.model, prepare_for_kbit=True)
        if self.config.freeze_vision_tower:
            self.lora_manager.freeze_vision_tower(self.model)

        trainable, total = self.lora_manager.count_trainable_params(self.model)
        logger.info("Trainable params: %d / %d (%.2f%%)", trainable, total, 100.0 * trainable / max(1, total))

    def create_ref_model(self) -> PreTrainedModel:
        assert self.model is not None
        assert self.processor is not None

        from transformers import LlavaForConditionalGeneration, BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        ref_model = LlavaForConditionalGeneration.from_pretrained(
            self.config.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16 if self.config.bf16 else (torch.float16 if self.config.fp16 else torch.float32),
        )
        ref_model = self.lora_manager.apply_lora(ref_model, prepare_for_kbit=True)
        ref_model.load_state_dict(self.model.state_dict(), strict=False)
        self.lora_manager.freeze_all(ref_model)
        ref_model = ref_model.cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.ref_model = ref_model
        logger.info("Reference model created and frozen")
        return ref_model

    def load_dataset(self) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
        samples = load_rlhf_v_dataset(
            split=self.config.dataset.dataset_split,
            max_samples=self.config.dataset.max_samples,
        )
        if self.config.dataset.val_split_ratio > 0.0:
            train_samples, val_samples = split_dataset(
                samples, self.config.dataset.val_split_ratio, seed=self.config.seed
            )
            logger.info(
                "Dataset loaded: %d train, %d val samples",
                len(train_samples), len(val_samples),
            )
            return train_samples, val_samples
        logger.info("Dataset loaded: %d samples", len(samples))
        return samples, None

    def run_sft_stage(
        self,
        train_samples: List[Dict[str, Any]],
        val_samples: Optional[List[Dict[str, Any]]] = None,
    ) -> StageResult:
        start = time.time()
        assert self.model is not None
        assert self.processor is not None

        logger.info("=== Stage: SFT Warmup ===")
        try:
            trainer = SFTTrainer(self.model, self.processor, self.config)
            self._sft_trainer = trainer
            metrics = trainer.train(train_samples, val_samples)
            duration = time.time() - start
            result = StageResult(
                stage="sft",
                success=True,
                metrics=metrics,
                duration_seconds=duration,
            )
            logger.info("SFT stage completed in %.2fs", duration)
        except Exception as exc:
            duration = time.time() - start
            logger.error("SFT stage failed: %s", exc)
            result = StageResult(
                stage="sft",
                success=False,
                error=str(exc),
                duration_seconds=duration,
            )

        self._stage_results.append(result)
        return result

    def generate_preference_pairs(
        self,
        samples: List[Dict[str, Any]],
        num_candidates: int = 5,
    ) -> List[Dict[str, Any]]:
        assert self.model is not None
        assert self.ref_model is not None
        assert self.processor is not None

        generator = PreferenceGenerator(
            model=self.model,
            ref_model=self.ref_model,
            processor=self.processor,
            config=self.config.dataset,
            num_candidates=num_candidates,
            max_new_tokens=self.config.dataset.max_new_tokens,
        )
        self._pref_generator = generator
        pairs = generator.generate_pairs(samples)
        logger.info("Generated %d preference pairs", len(pairs))
        return pairs

    def run_dpo_stage(
        self,
        pairs: List[Dict[str, Any]],
        val_pairs: Optional[List[Dict[str, Any]]] = None,
        round_idx: int = 0,
    ) -> StageResult:
        start = time.time()
        assert self.model is not None
        assert self.ref_model is not None
        assert self.processor is not None

        round_name = f"dpo_round_{round_idx + 1}"
        logger.info("=== Stage: DPO %s ===", round_name)
        try:
            trainer = DPOTrainer(self.model, self.ref_model, self.processor, self.config)
            self._dpo_trainer = trainer
            metrics = trainer.train(pairs, val_pairs)
            duration = time.time() - start
            result = StageResult(
                stage=round_name,
                success=True,
                metrics=metrics,
                duration_seconds=duration,
            )
            logger.info("DPO %s completed in %.2fs", round_name, duration)
        except Exception as exc:
            duration = time.time() - start
            logger.error("DPO %s failed: %s", round_name, exc)
            result = StageResult(
                stage=round_name,
                success=False,
                error=str(exc),
                duration_seconds=duration,
            )

        self._stage_results.append(result)
        return result

    def update_ref_model_from_policy(self) -> None:
        assert self.model is not None
        assert self.ref_model is not None
        self.ref_model = update_ref_model(self.model, self.ref_model, self.lora_manager)
        logger.info("Reference model synchronized with current policy")

    def save_final_model(self) -> str:
        assert self.model is not None
        assert self.processor is not None

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = output_dir / "final_model"
        self.model.save_pretrained(str(model_dir))
        self.processor.save_pretrained(str(model_dir))
        logger.info("Final model saved to %s", model_dir)

        results_file = output_dir / "training_results.json"
        results: Dict[str, Any] = {
            "config": self.config.model_dump() if hasattr(self.config, "model_dump") else str(self.config),
            "stages": [
                {
                    "stage": s.stage,
                    "success": s.success,
                    "duration_seconds": s.duration_seconds,
                    "error": s.error,
                }
                for s in self._stage_results
            ],
            "best_metrics": self._collect_best_metrics(),
            "total_duration_seconds": time.time() - self._start_time,
        }
        with open(str(results_file), "w") as f:
            json.dump(results, f, indent=2, default=str)

        return str(model_dir)

    def _collect_best_metrics(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for sr in self._stage_results:
            if sr.metrics is not None:
                summary = sr.metrics.eval_summary()
                loss_summary = sr.metrics.loss_summary()
                metrics.update(summary)
                metrics[f"{sr.stage}_final_loss"] = loss_summary.get("loss", 0.0)
        return metrics

    def run(
        self,
        train_samples: Optional[List[Dict[str, Any]]] = None,
        val_samples: Optional[List[Dict[str, Any]]] = None,
    ) -> PipelineResult:
        self._start_time = time.time()
        self._set_seed(self.config.seed)

        if self.config.hpo.enabled:
            return self._run_with_hpo(train_samples, val_samples)

        try:
            if self.model is None:
                self.load_base_model()

            self.prepare_for_training()

            if train_samples is None:
                train_samples, val_samples = self.load_dataset()

            sft_result = self.run_sft_stage(train_samples, val_samples)
            if not sft_result.success:
                return self._build_pipeline_result(error=f"SFT stage failed: {sft_result.error}")

            self.create_ref_model()

            for round_idx in range(self.config.dpo.num_dpo_rounds):
                pairs = self.generate_preference_pairs(train_samples[:64], num_candidates=5)
                if not pairs:
                    logger.warning("No preference pairs generated in round %d, skipping", round_idx + 1)
                    continue

                val_pairs = None
                if val_samples:
                    val_pairs = self.generate_preference_pairs(val_samples[:16], num_candidates=3)

                dpo_result = self.run_dpo_stage(pairs, val_pairs, round_idx=round_idx)
                if not dpo_result.success:
                    return self._build_pipeline_result(error=f"DPO round {round_idx + 1} failed: {dpo_result.error}")

                if round_idx < self.config.dpo.num_dpo_rounds - 1:
                    self.update_ref_model_from_policy()

            checkpoint_path = self.save_final_model()

            result = self._build_pipeline_result(
                success=True,
                checkpoint_path=checkpoint_path,
            )
        except Exception as exc:
            logger.error("Pipeline failed: %s\n%s", exc, traceback.format_exc())
            result = self._build_pipeline_result(error=str(exc))

        result.total_duration_seconds = time.time() - self._start_time
        logger.info(
            "Pipeline %s in %.2fs",
            "succeeded" if result.success else "failed",
            result.total_duration_seconds,
        )
        return result

    def _run_with_hpo(
        self,
        train_samples: Optional[List[Dict[str, Any]]] = None,
        val_samples: Optional[List[Dict[str, Any]]] = None,
    ) -> PipelineResult:
        logger.info("=== Running with HPO (%s) ===", self.config.hpo.method)

        def trial_train_fn(params: Dict[str, Any]) -> Dict[str, float]:
            config_copy = self._override_config(params)
            pipeline = TrainingPipeline(config_copy)
            pipeline._set_seed(config_copy.seed + params.get("_seed_offset", 0))
            pipeline.load_base_model()
            pipeline.prepare_for_training()
            ts, vs = train_samples, val_samples
            if ts is None:
                ts, vs = pipeline.load_dataset()

            sft_result = pipeline.run_sft_stage(ts, vs)
            if not sft_result.success:
                return {"eval_loss": 999.0}

            pipeline.create_ref_model()
            pairs = pipeline.generate_preference_pairs(ts[:32], num_candidates=3)
            if not pairs:
                return {"eval_loss": 999.0}

            dpo_result = pipeline.run_dpo_stage(pairs, vs[:8] if vs else None, round_idx=0)
            if not dpo_result.success or dpo_result.metrics is None:
                return {"eval_loss": 999.0}

            loss_summary = dpo_result.metrics.loss_summary()
            return {"eval_loss": loss_summary.get("moving_avg", 999.0)}

        hpo_searcher = run_hpo(
            self.config.hpo,
            trial_train_fn,
        )

        best_params = hpo_searcher.best_params
        logger.info("Best HPO params: %s", best_params)

        final_config = self._override_config(best_params)
        self.config = final_config
        result = self.run(train_samples, val_samples)
        result.hpo_results = hpo_searcher
        return result

    def _override_config(self, params: Dict[str, Any]) -> TrainingConfig:
        sft_dict = self.config.sft.model_dump() if hasattr(self.config.sft, "model_dump") else {}
        dpo_dict = self.config.dpo.model_dump() if hasattr(self.config.dpo, "model_dump") else {}

        for key, val in params.items():
            if key in ("beta", "lambda_cvp", "margin", "learning_rate", "num_epochs"):
                dpo_dict[key] = val
            elif key in ("learning_rate", "num_epochs"):
                sft_dict[key] = val

        overridden = self.config.model_dump() if hasattr(self.config, "model_dump") else {}
        overridden["sft"] = sft_dict
        overridden["dpo"] = dpo_dict
        overridden["hpo"] = self.config.hpo.model_dump() if hasattr(self.config.hpo, "model_dump") else {"enabled": False}
        overridden["hpo"]["enabled"] = False
        return load_config_from_dict(overridden)

    def _build_pipeline_result(
        self,
        success: bool = False,
        checkpoint_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> PipelineResult:
        return PipelineResult(
            success=success,
            stages=self._stage_results,
            best_metrics=self._collect_best_metrics(),
            checkpoint_path=checkpoint_path,
            error=error,
            total_duration_seconds=time.time() - self._start_time,
        )

    def load_checkpoint_and_resume(self, checkpoint_path: str) -> None:
        assert self.model is not None
        metadata = self.checkpoint_manager.load(self.model, checkpoint_path=checkpoint_path)
        resume_step = metadata.get("step", 0)
        logger.info("Resuming from step %d", resume_step)
