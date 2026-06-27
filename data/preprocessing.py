from typing import Callable, Optional

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


TransformFn = Callable[[Image.Image], Image.Image]


def resize(size: tuple[int, int] = (224, 224)) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        return TF.resize(img, size, TF.InterpolationMode.BILINEAR)
    return _apply


def pad_to_square(fill: int = 0) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_top = (max_side - h) // 2
        pad_right = max_side - w - pad_left
        pad_bottom = max_side - h - pad_top
        return TF.pad(img, (pad_left, pad_top, pad_right, pad_bottom), fill=fill)
    return _apply


def center_crop(size: tuple[int, int] = (224, 224)) -> TransformFn:
    return T.CenterCrop(size)


def normalize(mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
              std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)) -> Callable[[Image.Image], torch.Tensor]:
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return transform


class PreprocessingPipeline:
    def __init__(self, target_size: tuple[int, int] = (224, 224)) -> None:
        self.target_size = target_size
        self._transforms: list[TransformFn] = [
            pad_to_square(fill=0),
            resize(target_size),
        ]
        self._to_tensor = normalize()

    def add_transform(self, transform: TransformFn) -> "PreprocessingPipeline":
        self._transforms.append(transform)
        return self

    def image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        for transform in self._transforms:
            image = transform(image)
        return self._to_tensor(image)

    def batch(self, images: list[Image.Image]) -> torch.Tensor:
        tensors = [self.image_to_tensor(img) for img in images]
        return torch.stack(tensors)
