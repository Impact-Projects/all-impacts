from __future__ import annotations
import copy
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
from peft import LoraConfig as PefTLoraConfig
from peft import TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel
from peft.utils.merge_utils import merge_lora_weights
from transformers import PreTrainedModel

from .config import LoRAConfig

logger = logging.getLogger(__name__)


class LoRAManager:
    def __init__(self, config: LoRAConfig) -> None:
        self.config = config
        self._adapter_name: str = "default"

    def create_peft_config(self, task_type: TaskType = TaskType.CAUSAL_LM) -> PefTLoraConfig:
        return PefTLoraConfig(
            r=self.config.r,
            lora_alpha=self.config.lora_alpha,
            target_modules=list(self.config.target_modules),
            lora_dropout=self.config.lora_dropout,
            bias=self.config.bias,
            task_type=task_type,
            layers_to_transform=self.config.layers_to_transform,
            modules_to_save=list(self.config.modules_to_save) if self.config.modules_to_save else None,
            init_lora_weights=self.config.init_lora_weights,
            use_rslora=self.config.use_rslora,
        )

    def apply_lora(
        self,
        model: PreTrainedModel,
        prepare_for_kbit: bool = True,
    ) -> PeftModel:
        if prepare_for_kbit:
            model = prepare_model_for_kbit_training(model)
        peft_config = self.create_peft_config()
        model = get_peft_model(model, peft_config)
        logger.info(
            "Applied LoRA: r=%d, alpha=%d, targets=%s, params=%d",
            self.config.r,
            self.config.lora_alpha,
            self.config.target_modules,
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        return model

    @staticmethod
    def freeze_vision_tower(model: PreTrainedModel) -> None:
        for name, param in model.named_parameters():
            if "vision_tower" in name:
                param.requires_grad = False
        logger.info("Frozen vision_tower parameters")

    @staticmethod
    def freeze_all(model: PreTrainedModel) -> PreTrainedModel:
        for param in model.parameters():
            param.requires_grad = False
        return model

    @staticmethod
    def get_trainable_params(model: PreTrainedModel) -> List[nn.Parameter]:
        return [p for p in model.parameters() if p.requires_grad]

    @staticmethod
    def get_trainable_param_names(model: PreTrainedModel) -> List[str]:
        return [n for n, p in model.named_parameters() if p.requires_grad]

    @staticmethod
    def freeze_except_lora(model: PreTrainedModel) -> None:
        for name, param in model.named_parameters():
            if "lora" not in name:
                param.requires_grad = False

    @staticmethod
    def count_trainable_params(model: PreTrainedModel) -> Tuple[int, int]:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return trainable, total

    @staticmethod
    def merge_and_unload(model: PeftModel) -> PreTrainedModel:
        merged = model.merge_and_unload()
        logger.info("Merged LoRA weights and unloaded adapter")
        return merged

    @staticmethod
    def copy_adapter(source: PeftModel, target: PeftModel) -> PeftModel:
        target.load_state_dict(source.state_dict(), strict=False)
        return target

    @staticmethod
    def disable_adapters(model: PeftModel) -> None:
        model.disable_adapter_layers()

    @staticmethod
    def enable_adapters(model: PeftModel) -> None:
        model.enable_adapter_layers()

    def add_adapter(
        self, model: PeftModel, adapter_name: str, set_active: bool = False
    ) -> PeftModel:
        peft_config = self.create_peft_config()
        model.add_adapter(adapter_name, peft_config)
        if set_active:
            model.set_adapter(adapter_name)
        return model

    @staticmethod
    def delete_adapter(model: PeftModel, adapter_name: str) -> PeftModel:
        model.delete_adapter(adapter_name)
        return model

    @staticmethod
    def set_adapter(model: PeftModel, adapter_name: str) -> None:
        model.set_adapter(adapter_name)

    @staticmethod
    def get_active_adapter(model: PeftModel) -> Optional[str]:
        active = model.active_adapter
        if isinstance(active, list) and len(active) > 0:
            return str(active[0])
        if isinstance(active, str):
            return active
        return None

    @staticmethod
    def save_adapter(model: PeftModel, path: str) -> None:
        model.save_pretrained(path)

    @staticmethod
    def load_adapter(
        model: PeftModel, path: str, adapter_name: str = "default"
    ) -> PeftModel:
        model.load_adapter(path, adapter_name=adapter_name)
        return model
