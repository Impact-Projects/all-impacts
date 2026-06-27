from typing import Any, Optional
from .base import Dataset, DatasetConfig


BUILTIN_DATASETS: dict[str, str] = {
    "coco": "data.coco.CocoDataset",
    "pope": "data.pope.PopeDataset",
    "chair": "data.chair.ChairDataset",
    "mme": "data.mme.MmeDataset",
    "rlhf_v": "data.rlhf_v.RlhfVDataset",
}


class DatasetRegistry:
    _datasets: dict[str, type[Dataset]] = {}
    _initialized: bool = False

    @classmethod
    def register(cls, name: str, dataset_cls: type[Dataset]) -> None:
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"{dataset_cls.__name__} must inherit from Dataset")
        cls._datasets[name] = dataset_cls

    @classmethod
    def get(cls, name: str) -> Optional[type[Dataset]]:
        return cls._datasets.get(name)

    @classmethod
    def list_datasets(cls) -> list[str]:
        return sorted(cls._datasets.keys())

    @classmethod
    def load(cls, name: str, **kwargs: Any) -> Dataset:
        dataset_cls = cls.get(name)
        if dataset_cls is None:
            raise KeyError(f"Dataset '{name}' not registered. Available: {cls.list_datasets()}")
        config = kwargs.pop("config", None)
        if config is None:
            config = DatasetConfig(name=name, **kwargs)
        return dataset_cls(config)

    @classmethod
    def discover_builtins(cls) -> None:
        if cls._initialized:
            return
        cls._initialized = True
        for name, import_path in BUILTIN_DATASETS.items():
            if name not in cls._datasets:
                parts = import_path.split(".")
                module_path = ".".join(parts[:-1])
                class_name = parts[-1]
                try:
                    import importlib
                    mod = importlib.import_module(module_path)
                    cls_ = getattr(mod, class_name)
                    cls.register(name, cls_)
                except (ImportError, AttributeError) as e:
                    import logging
                    logging.getLogger(__name__).warning("Failed to load builtin dataset %s: %s", import_path, e)

    @classmethod
    def unregister(cls, name: str) -> None:
        cls._datasets.pop(name, None)

    @classmethod
    def clear(cls) -> None:
        cls._datasets.clear()
        cls._initialized = False
