import math
import random
from typing import Any, Callable, Optional

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


TransformFn = Callable[[Image.Image], Image.Image]


def gaussian_noise(std: float = 0.01) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        tensor = TF.to_tensor(img)
        noise = torch.randn_like(tensor) * std
        noisy = torch.clamp(tensor + noise, 0.0, 1.0)
        return TF.to_pil_image(noisy)
    return _apply


def random_crop(scale: tuple[float, float] = (0.8, 1.0), ratio: tuple[float, float] = (0.75, 1.33)) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        crop_params = T.RandomResizedCrop.get_params(img, scale=scale, ratio=ratio)
        i, j, h, w = crop_params
        return TF.resized_crop(img, i, j, h, w, img.size, TF.InterpolationMode.BILINEAR)
    return _apply


def horizontal_flip(p: float = 0.5) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        if random.random() < p:
            return TF.hflip(img)
        return img
    return _apply


def color_jitter(brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.2, hue: float = 0.1) -> TransformFn:
    transform = T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)
    def _apply(img: Image.Image) -> Image.Image:
        return transform(img)
    return _apply


def random_rotation(degrees: float = 10.0) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        angle = random.uniform(-degrees, degrees)
        return TF.rotate(img, angle, fill=0)
    return _apply


def random_affine(degrees: float = 5.0, translate: tuple[float, float] = (0.05, 0.05), scale: tuple[float, float] = (0.95, 1.05)) -> TransformFn:
    def _apply(img: Image.Image) -> Image.Image:
        w, h = img.size
        angle = random.uniform(-degrees, degrees)
        max_dx = translate[0] * w
        max_dy = translate[1] * h
        tx = random.uniform(-max_dx, max_dx)
        ty = random.uniform(-max_dy, max_dy)
        sx = random.uniform(scale[0], scale[1])
        sy = random.uniform(scale[0], scale[1])
        return TF.affine(img, angle, (tx, ty), (sx, sy), 0, fill=0)
    return _apply


class AugmentationPipeline:
    def __init__(self, transforms: Optional[list[TransformFn]] = None) -> None:
        self.transforms = transforms or [
            horizontal_flip(p=0.5),
            color_jitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            random_crop(scale=(0.9, 1.0)),
            random_rotation(degrees=5.0),
        ]

    def add_transform(self, transform: TransformFn) -> "AugmentationPipeline":
        self.transforms.append(transform)
        return self

    def __call__(self, image: Image.Image) -> Image.Image:
        for transform in self.transforms:
            image = transform(image)
        return image
