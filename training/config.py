from __future__ import annotations
import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class SFTConfig(BaseModel):
    learning_rate: float = Field(default=2e-5, ge=1e-8, le=1.0, description="Peak learning rate for SFT")
    num_epochs: int = Field(default=1, ge=1, le=100, description="Number of SFT epochs")
    batch_size: int = Field(default=4, ge=1, le=4096, description="Per-device batch size")
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=1024, description="Gradient accumulation steps")
    max_grad_norm: float = Field(default=1.0, ge=0.0, le=100.0, description="Max gradient clipping norm")
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0, description="Weight decay for optimizer")
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0, description="Ratio of total steps for warmup")
    lr_scheduler_type: Literal["cosine", "linear", "constant", "cosine_with_restarts"] = Field(default="cosine", description="LR scheduler type")
    label_smoothing: float = Field(default=0.0, ge=0.0, le=1.0, description="Label smoothing factor")
    min_lr_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum LR as ratio of peak")
    early_stopping_patience: int = Field(default=0, ge=0, le=100, description="Patience for early stopping (0=disabled)")
    early_stopping_threshold: float = Field(default=0.001, ge=0.0, le=1.0, description="Min improvement threshold")

    @field_validator("gradient_accumulation_steps")
    @classmethod
    def _validate_accum(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"gradient_accumulation_steps must be positive, got {v}")
        return v

    class Config:
        frozen = True
        use_enum_values = True


class DPOLossType(str, Enum):
    SIGMOID = "sigmoid"
    IPO = "ipo"
    KTO = "kto"


class DPOConfig(BaseModel):
    beta: float = Field(default=0.1, ge=0.001, le=1.0, description="DPO temperature parameter controlling how much we penalize preferring rejected over chosen; lower beta = stronger penalty per unit difference")
    lambda_cvp: float = Field(default=0.1, ge=0.0, le=10.0, description="CVP loss weight; controls the contribution of contrastive visual preference loss to total loss")
    margin: float = Field(default=0.5, ge=0.0, le=10.0, description="CVP margin hyperparameter; minimum margin between chosen and rejected log-probabilities enforced by CVP loss")
    learning_rate: float = Field(default=5e-7, ge=1e-10, le=1.0, description="Peak learning rate for DPO training")
    num_epochs: int = Field(default=2, ge=1, le=100, description="Number of DPO epochs per round")
    batch_size: int = Field(default=4, ge=1, le=4096, description="Per-device batch size for DPO")
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=1024, description="Gradient accumulation steps for DPO")
    max_grad_norm: float = Field(default=1.0, ge=0.0, le=100.0, description="Max gradient clipping norm for DPO")
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0, description="Weight decay for DPO optimizer")
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0, description="LR warmup ratio for DPO")
    lr_scheduler_type: Literal["cosine", "linear", "constant", "cosine_with_restarts"] = Field(default="cosine", description="LR scheduler type for DPO")
    min_lr_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum LR as ratio of peak for DPO")
    num_dpo_rounds: int = Field(default=2, ge=1, le=10, description="Number of DPO rounds with ref model updates")
    dpo_loss_type: DPOLossType = Field(default=DPOLossType.SIGMOID, description="DPO loss variant: sigmoid (original DPO), ipo (identity preference optimization), kto (Kahneman-Tversky optimization)")
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.5, description="Label smoothing for DPO loss")
    reference_free: bool = Field(default=False, description="If True, disable reference model in DPO loss")
    early_stopping_patience: int = Field(default=0, ge=0, le=100, description="Patience for early stopping")

    @field_validator("lambda_cvp")
    @classmethod
    def _validate_lambda_cvp(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError(f"lambda_cvp must be non-negative, got {v}")
        return v

    class Config:
        frozen = True
        use_enum_values = True


class LoRAConfig(BaseModel):
    r: int = Field(default=16, ge=1, le=1024, description="LoRA rank hyperparameter")
    lora_alpha: int = Field(default=32, ge=1, le=4096, description="LoRA scaling parameter")
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0, description="Dropout probability for LoRA layers")
    target_modules: List[str] = Field(default_factory=lambda: ["q_proj", "v_proj"], description="Target modules for LoRA adaptation")
    bias: Literal["none", "all", "lora_only"] = Field(default="none", description="Bias configuration for LoRA")
    use_rslora: bool = Field(default=False, description="Use LoRA with rank-stabilized scaling")
    init_lora_weights: bool = Field(default=True, description="Initialize LoRA weights with Kaiming uniform")
    modules_to_save: Optional[List[str]] = Field(default=None, description="Extra modules to save beyond LoRA")
    layers_to_transform: Optional[List[int]] = Field(default=None, description="Specific layers to apply LoRA")
    fan_in_fan_out: bool = Field(default=False, description="Set fan_in_fan_out for embedding layers")
    enable_lora: Optional[List[str]] = Field(default=None, description="Enable LoRA for specific weight types")
    use_dora: bool = Field(default=False, description="Use DoRA (weight-decomposed low-rank adaptation)")
    base_model_name_or_path: Optional[str] = Field(default=None, description="Base model for LoRA config")
    revision: Optional[str] = Field(default=None, description="Model revision identifier")

    @field_validator("target_modules")
    @classmethod
    def _validate_target_modules(cls, v: List[str]) -> List[str]:
        allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                    "fc1", "fc2", "dense", "dense_h_to_4h", "dense_4h_to_h"}
        for mod in v:
            if mod not in allowed and not mod.startswith("layers."):
                pass
        return v

    class Config:
        frozen = True


class DatasetConfig(BaseModel):
    dataset_name: str = Field(default="HalfMoon/RLHF-V-Dataset", description="HuggingFace dataset identifier")
    dataset_path: Optional[str] = Field(default=None, description="Local dataset path")
    dataset_split: str = Field(default="train", description="Dataset split to load")
    val_split_ratio: float = Field(default=0.1, ge=0.0, le=0.5, description="Validation split ratio")
    val_split_seed: int = Field(default=42, ge=0, description="Seed for validation split")
    max_samples: Optional[int] = Field(default=None, description="Maximum samples to load")
    max_val_samples: Optional[int] = Field(default=None, description="Maximum validation samples")
    max_seq_length: int = Field(default=1024, ge=64, le=32768, description="Maximum sequence length after tokenization")
    max_new_tokens: int = Field(default=128, ge=1, le=4096, description="Maximum tokens to generate during preference collection")
    image_token: str = Field(default="<image>", description="Image placeholder token string")
    cache_dir: Optional[str] = Field(default=None, description="Dataset cache directory")
    num_workers: int = Field(default=0, ge=0, le=32, description="Dataloader worker count")
    prefetch_factor: Optional[int] = Field(default=None, description="Dataloader prefetch factor")
    shuffle_buffer_size: int = Field(default=1000, ge=1, description="Shuffle buffer size for streaming")
    image_key: str = Field(default="image", description="Key for image data in dataset")
    question_key: str = Field(default="question", description="Key for question text in dataset")
    answer_key: str = Field(default="chosen", description="Key for answer/chosen response in dataset")
    rejected_key: Optional[str] = Field(default=None, description="Key for rejected response in dataset")
    streaming: bool = Field(default=False, description="Enable dataset streaming")
    image_size: Tuple[int, int] = Field(default=(336, 336), description="Image resize dimensions (H, W)")
    image_mean: Optional[Tuple[float, float, float]] = Field(default=None, description="Image normalization mean")
    image_std: Optional[Tuple[float, float, float]] = Field(default=None, description="Image normalization std")
    pad_to_multiple_of: Optional[int] = Field(default=None, description="Pad sequences to multiple of this")

    @field_validator("val_split_ratio")
    @classmethod
    def _validate_split(cls, v: float) -> float:
        if v < 0.0 or v >= 1.0:
            raise ValueError(f"val_split_ratio must be in [0, 1), got {v}")
        return v

    class Config:
        frozen = True


class EvalConfig(BaseModel):
    eval_frequency: int = Field(default=100, ge=1, description="Evaluate every N training steps")
    eval_batch_size: int = Field(default=2, ge=1, le=4096, description="Batch size for evaluation")
    eval_max_new_tokens: int = Field(default=64, ge=1, le=4096, description="Max tokens for eval generation")
    eval_num_samples: Optional[int] = Field(default=None, description="Number of eval samples (None = all)")
    eval_metrics: List[str] = Field(default_factory=lambda: ["loss", "accuracy", "reward"], description="Metrics to compute during eval")
    compute_bleu: bool = Field(default=False, description="Compute BLEU score during eval")
    compute_rouge: bool = Field(default=False, description="Compute ROUGE score during eval")
    eval_on_start: bool = Field(default=True, description="Evaluate before training begins")
    eval_on_end: bool = Field(default=True, description="Evaluate after training completes")
    eval_steps: Optional[List[int]] = Field(default=None, description="Explicit step numbers for evaluation")
    generation_kwargs: Dict[str, Any] = Field(default_factory=lambda: {
        "do_sample": False,
        "num_beams": 1,
    }, description="Generation kwargs for eval")
    log_generated_texts: bool = Field(default=False, description="Log generated text samples during eval")
    num_generated_texts: int = Field(default=5, ge=1, le=100, description="Number of generated texts to log")

    class Config:
        frozen = True


class CheckpointConfig(BaseModel):
    save_steps: int = Field(default=500, ge=1, description="Save checkpoint every N steps")
    save_total_limit: int = Field(default=5, ge=1, le=1000, description="Maximum checkpoints to keep per stage")
    save_best: bool = Field(default=True, description="Track and save best checkpoint based on metric")
    best_metric: str = Field(default="eval_loss", description="Metric to track for best checkpoint")
    best_metric_mode: Literal["min", "max"] = Field(default="min", description="Whether to minimize or maximize best metric")
    checkpoint_dir: str = Field(default="./checkpoints", description="Base directory for checkpoints")
    resume_from: Optional[str] = Field(default=None, description="Path to resume checkpoint")
    save_optimizer: bool = Field(default=True, description="Save optimizer state in checkpoint")
    save_scheduler: bool = Field(default=True, description="Save scheduler state in checkpoint")
    save_trainer_state: bool = Field(default=True, description="Save trainer state in checkpoint")
    keep_checkpoint_every_n_steps: Optional[int] = Field(default=None, description="Keep a checkpoint every N steps regardless of limit")
    overwrite_output_dir: bool = Field(default=False, description="Overwrite output directory")
    load_best_model_at_end: bool = Field(default=False, description="Load best checkpoint after training")
    checkpoint_format: Literal["pt", "safetensors"] = Field(default="pt", description="Checkpoint tensor format")
    save_only_model: bool = Field(default=False, description="Save only model weights, not optimizer/scheduler")

    @field_validator("checkpoint_dir")
    @classmethod
    def _validate_dir(cls, v: str) -> str:
        if v.strip() == "":
            raise ValueError("checkpoint_dir cannot be empty")
        return v

    class Config:
        frozen = True


class HPOSearchSpaceType(str, Enum):
    FLOAT = "float"
    INT = "int"
    LOG = "log"
    CATEGORICAL = "categorical"


class HPOConfig(BaseModel):
    enabled: bool = Field(default=False, description="Enable hyperparameter optimization")
    method: Literal["grid", "random", "bayesian"] = Field(default="random", description="HPO search method")
    n_trials: int = Field(default=20, ge=1, le=100000, description="Number of HPO trials")
    n_jobs: int = Field(default=1, ge=1, le=64, description="Number of parallel jobs")
    max_concurrent: int = Field(default=1, ge=1, le=16, description="Max concurrent trials")
    early_stopping_rounds: int = Field(default=5, ge=1, description="Rounds without improvement before stopping")
    early_stopping_threshold: float = Field(default=0.001, ge=0.0, le=1.0, description="Min relative improvement threshold")
    random_seed: int = Field(default=42, ge=0, description="Random seed for HPO")
    search_space: Dict[str, Any] = Field(default_factory=lambda: {
        "beta": {"low": 0.01, "high": 0.5, "type": "float"},
        "lambda_cvp": {"low": 0.01, "high": 1.0, "type": "float"},
        "margin": {"low": 0.1, "high": 2.0, "type": "float"},
        "dpo_lr": {"low": 1e-7, "high": 5e-6, "type": "log"},
    }, description="Search space definition for HPO")
    optimize_metric: str = Field(default="eval_loss", description="Metric to optimize")
    optimize_mode: Literal["min", "max"] = Field(default="min", description="Optimization direction")
    hp_base_dir: str = Field(default="./hpo_results", description="Base directory for HPO results")
    seed_per_trial: bool = Field(default=True, description="Use different seed per trial")
    trial_timeout_seconds: int = Field(default=7200, ge=60, description="Max seconds per trial")
    resume_hpo: bool = Field(default=False, description="Resume previous HPO run")

    @field_validator("search_space")
    @classmethod
    def _validate_search_space(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        for param, spec in v.items():
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"Search space parameter '{param}' must have 'low' and 'high'")
            if spec.get("low", 0) >= spec.get("high", 0):
                raise ValueError(f"Search space parameter '{param}' must have low < high")
        return v

    class Config:
        frozen = True


class TrainingConfig(BaseModel):
    sft: SFTConfig = Field(default_factory=SFTConfig, description="SFT training configuration")
    dpo: DPOConfig = Field(default_factory=DPOConfig, description="DPO training configuration")
    lora: LoRAConfig = Field(default_factory=LoRAConfig, description="LoRA adapter configuration")
    dataset: DatasetConfig = Field(default_factory=DatasetConfig, description="Dataset configuration")
    eval: EvalConfig = Field(default_factory=EvalConfig, description="Evaluation configuration")
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig, description="Checkpoint configuration")
    hpo: HPOConfig = Field(default_factory=HPOConfig, description="Hyperparameter optimization configuration")
    output_dir: str = Field(default="./output", description="Base output directory for results")
    experiment_name: str = Field(default="iris-training", description="Experiment name for tracking")
    seed: int = Field(default=42, ge=0, description="Global random seed")
    log_every_n_steps: int = Field(default=10, ge=1, description="Log metrics every N steps")
    use_wandb: bool = Field(default=False, description="Enable Weights & Biases logging")
    wandb_project: Optional[str] = Field(default=None, description="W&B project name")
    wandb_run_name: Optional[str] = Field(default=None, description="W&B run name")
    wandb_tags: Optional[List[str]] = Field(default=None, description="W&B tags")
    wandb_notes: Optional[str] = Field(default=None, description="W&B notes")
    device: str = Field(default="auto", description="Device to use ('auto', 'cuda', 'cpu')")
    fp16: bool = Field(default=True, description="Use FP16 mixed precision training")
    bf16: bool = Field(default=False, description="Use BF16 mixed precision training")
    dataloader_pin_memory: bool = Field(default=True, description="Pin memory in dataloader")
    model_id: str = Field(default="llava-hf/llava-1.5-7b-hf", description="Model identifier for base model")
    freeze_vision_tower: bool = Field(default=True, description="Freeze vision encoder during training")
    kl_loss_weight: float = Field(default=0.0, ge=0.0, le=100.0, description="KL divergence loss weight")
    noise_augmentation: bool = Field(default=True, description="Enable pixel noise augmentation")
    noise_scale: float = Field(default=0.05, ge=0.0, le=1.0, description="Gaussian noise scale for augmentation")
    mixup_alpha: float = Field(default=0.0, ge=0.0, le=1.0, description="Mixup alpha (0 = disabled)")
    enable_timing: bool = Field(default=True, description="Log timing information")
    local_rank: int = Field(default=-1, ge=-1, description="Local rank for distributed training")
    deepspeed_config: Optional[str] = Field(default=None, description="Path to DeepSpeed config file")
    gradient_checkpointing: bool = Field(default=False, description="Enable gradient checkpointing")
    optimizer_type: str = Field(default="adamw", description="Optimizer type (adamw, adamw_8bit, etc.)")
    save_on_each_eval: bool = Field(default=False, description="Save checkpoint on each evaluation")
    skip_sft: bool = Field(default=False, description="Skip SFT warmup stage")
    skip_dpo: bool = Field(default=False, description="Skip DPO training stage")

    @model_validator(mode="after")
    def _validate_device(self) -> TrainingConfig:
        if self.device == "auto":
            pass
        return self

    @model_validator(mode="after")
    def _validate_precision(self) -> TrainingConfig:
        if self.fp16 and self.bf16:
            raise ValueError("Cannot enable both fp16 and bf16")
        return self

    class Config:
        frozen = True


def load_config_from_dict(data: Dict[str, Any]) -> TrainingConfig:
    sub_configs = {}
    for key in ("sft", "dpo", "lora", "dataset", "eval", "checkpoint", "hpo"):
        sub_data = data.get(key, {})
        if sub_data is None:
            sub_data = {}
        sub_configs[key] = sub_data
    top_level = {k: v for k, v in data.items() if k not in ("sft", "dpo", "lora", "dataset", "eval", "checkpoint", "hpo")}
    return TrainingConfig(**sub_configs, **top_level)


def load_config_from_yaml(path: str) -> TrainingConfig:
    import yaml
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError(f"Empty YAML file: {path}")
    return load_config_from_dict(data)


def load_config_from_json(path: str) -> TrainingConfig:
    import json
    with open(path, "r") as f:
        data = json.load(f)
    return load_config_from_dict(data)


def save_config_to_yaml(config: TrainingConfig, path: str) -> None:
    import yaml
    data = config.model_dump() if hasattr(config, "model_dump") else _config_to_dict(config)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)


def save_config_to_json(config: TrainingConfig, path: str) -> None:
    import json
    data = config.model_dump() if hasattr(config, "model_dump") else _config_to_dict(config)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _config_to_dict(config: TrainingConfig) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for field_name in ("sft", "dpo", "lora", "dataset", "eval", "checkpoint", "hpo", "output_dir",
                        "experiment_name", "seed", "log_every_n_steps", "use_wandb", "wandb_project",
                        "wandb_run_name", "device", "fp16", "bf16", "dataloader_pin_memory", "model_id",
                        "freeze_vision_tower", "kl_loss_weight"):
        result[field_name] = getattr(config, field_name, None)
    return result


def validate_config_dict(data: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if "model_id" in data and not isinstance(data["model_id"], str):
        errors.append("model_id must be a string")
    if "output_dir" in data and not isinstance(data["output_dir"], str):
        errors.append("output_dir must be a string")
    if "seed" in data and (not isinstance(data["seed"], int) or data["seed"] < 0):
        errors.append("seed must be a non-negative integer")
    return errors
