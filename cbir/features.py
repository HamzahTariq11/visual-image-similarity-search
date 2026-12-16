from dataclasses import dataclass
from functools import cached_property
from math import fsum
from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .settings import Settings


DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)
GROUPS = ("Structure", "Texture", "Colour")


def normalize(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).copy()
    values[~np.isfinite(values)] = 0
    norms = np.linalg.norm(values.astype(np.float64), axis=-1, keepdims=True)
    np.divide(values, norms, out=values, where=norms > 0)
    return values


def weights_for(weights: tuple[float, ...]) -> tuple[float, float, float]:
    if len(weights) != 3 or any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Provide three finite, nonnegative weights.")
    largest = max(weights)
    if not largest:
        raise ValueError("At least one weight must be positive.")
    scaled = tuple(w / largest for w in weights)
    total = fsum(scaled)
    return tuple(w / total for w in scaled)


@dataclass(frozen=True)
class Features:
    deep: np.ndarray
    texture: np.ndarray
    colour: np.ndarray

    def groups(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.deep, self.texture, self.colour

    def __getitem__(self, index) -> "Features":
        return Features(*(group[index] for group in self.groups()))

    @property
    def dimensions(self) -> tuple[int, int, int]:
        return tuple(group.shape[-1] for group in self.groups())

    def fuse(self, weights: tuple[float, ...] = DEFAULT_WEIGHTS) -> np.ndarray:
        scales = np.sqrt(weights_for(weights), dtype=np.float32)
        return normalize(np.concatenate(
            [normalize(group) * scale for group, scale in zip(self.groups(), scales, strict=True)], axis=-1
        ))


class Extractor:
    def __init__(self, settings: Settings, gabor_wavelengths=(4, 6, 9, 12)):
        self.settings = settings
        self.lock = RLock()
        self.kernels = []
        for wavelength in gabor_wavelengths:
            sigma = 0.56 * wavelength
            size = 2 * int(np.ceil(2.5 * sigma)) + 1
            for degrees in (0, 45, 90, 135):
                pair = []
                for phase in (0, np.pi / 2):
                    kernel = cv2.getGaborKernel(
                        (size, size), sigma, np.deg2rad(degrees), wavelength, 0.65, phase,
                        ktype=cv2.CV_32F,
                    )
                    pair.append(normalize((kernel - kernel.mean()).ravel()).reshape(kernel.shape))
                self.kernels.append(pair)
        cv2.setNumThreads(1)

    @cached_property
    def model(self):
        import torch
        from transformers import AutoImageProcessor, Dinov2Model

        torch.set_num_threads(self.settings.threads)
        device = self.settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu" and torch.backends.mps.is_available():
                device = "mps"
        source = self.settings.model
        local = self.settings.storage / "models" / source.rsplit("/", 1)[-1] / self.settings.revision
        cache = self.settings.storage / "models" / "hub"
        kwargs = {"revision": self.settings.revision, "cache_dir": cache}
        if (local / "model.safetensors").is_file():
            source, kwargs = local, {"local_files_only": True}
        elif Path(source).is_dir():
            kwargs = {"local_files_only": True}
        processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **kwargs)
        model = Dinov2Model.from_pretrained(source, use_safetensors=True, **kwargs).to(device).eval()
        return torch, device, processor, model

    @property
    def dimensions(self) -> tuple[int, int, int]:
        return self.model[3].config.hidden_size, 32, 64

    def gabor(self, image: Image.Image) -> np.ndarray:
        side = self.settings.texture_resolution
        gray = np.asarray(image.convert("L").resize((side, side), Image.Resampling.LANCZOS))
        gray = gray.astype(np.float32) / 255
        # Derive contrast from spatial changes. A tiny floor stabilizes almost flat fields.
        gray -= gray.mean()
        gray /= max(float(gray.std()), 1 / 255)
        values = []
        for real, imaginary in self.kernels:
            magnitude = cv2.magnitude(
                cv2.filter2D(gray, cv2.CV_32F, real),
                cv2.filter2D(gray, cv2.CV_32F, imaginary),
            )
            border = real.shape[0] // 2
            inner = magnitude[border:-border, border:-border]
            values.extend((inner.mean(), inner.std()))
        return normalize(values)

    def hsv(self, image: Image.Image, joint: bool = False) -> np.ndarray:
        hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)
        saturation = hsv[..., 1].astype(np.float32) / 255
        if joint:
            hue_bin = hsv[..., 0].astype(np.int32) * 12 // 180
            sat_bin = (saturation * 4).astype(np.int32).clip(0, 3)
            val_bin = hsv[..., 2].astype(np.int32) * 4 // 256
            # Collapse hue for the approximately achromatic quarter of saturation.
            hue_bin[sat_bin == 0] = 0
            histogram = np.bincount(
                (hue_bin * 16 + sat_bin * 4 + val_bin).ravel(), minlength=192,
            )
            return normalize(np.sqrt(histogram))
        histograms = []
        for channel, bins, maximum in ((0, 32, 180), (1, 16, 256), (2, 16, 256)):
            units = hsv[..., channel].astype(np.int32) * bins // maximum
            confidence = saturation.ravel() if channel == 0 else None
            histogram = np.bincount(units.ravel(), weights=confidence, minlength=bins).astype(np.float32)
            if channel == 0:
                # Hue has low confidence in desaturated pixels.
                histogram /= units.size
            else:
                histogram /= histogram.sum()
            histograms.append(np.sqrt(histogram))
        return normalize(np.concatenate(histograms))

    def deep(self, images: list[Image.Image], include_patches: bool = False):
        with self.lock:
            torch, device, processor, model = self.model
            side = self.settings.resolution
            inputs = processor(
                images=images, size={"shortest_edge": round(side * 256 / 224)},
                crop_size={"height": side, "width": side}, return_tensors="pt",
            )
            with torch.inference_mode():
                tokens = model(pixel_values=inputs.pixel_values.to(device)).last_hidden_state
                cls = normalize(tokens[:, 0].cpu().numpy())
                patch = normalize(tokens[:, 1:].mean(1).cpu().numpy()) if include_patches else None
        return cls, patch

    def extract(self, images: list[Image.Image], timings: dict | None = None) -> Features:
        groups = []
        for name, compute in (
            ("deep", lambda: self.deep(images)[0]),
            ("texture", lambda: np.stack([self.gabor(image) for image in images])),
            ("colour", lambda: np.stack([self.hsv(image) for image in images])),
        ):
            started = perf_counter()
            groups.append(compute())
            if timings is not None:
                timings[name] = timings.get(name, 0.0) + perf_counter() - started
        return Features(*groups)
