"""Corruption backends for the robustness evaluation.

Two backends are supported:

* ``medmnistc_api``: the official `medmnistc` package. It is the preferred
  backend but requires ImageMagick/Wand, which is often unavailable on Windows.
* ``cv2_fallback``: a local re-implementation using the same severity
  parameters as MedMNIST-C for RetinaMNIST. It needs only OpenCV and NumPy.

The backend actually used is written into every result row, so the paper can
state exactly which implementation produced the numbers.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
from PIL import Image

# Severity parameters copied from medmnistc/corruptions/registry.py for RetinaMNIST.
# They are used only by the OpenCV fallback backend.
RETINAMNIST_PARAMS: Dict[str, List[Any]] = {
    "pixelate": [0.80, 0.60, 0.50, 0.40, 0.35],
    "jpeg_compression": [30, 25, 20, 10, 5],
    "gaussian_noise": [0.04, 0.08, 0.12, 0.16, 0.20],
    "speckle_noise": [0.10, 0.15, 0.20, 0.25, 0.30],
    "defocus_blur": [(4, 0.1), (5, 0.2), (6, 0.3), (7, 0.4), (8, 0.5)],
    "motion_blur": [(8, 5), (15, 5), (15, 8), (15, 12), (20, 15)],
    "brightness_down": [0.9, 0.8, 0.7, 0.6, 0.5],
    "contrast_down": [0.9, 0.8, 0.7, 0.6, 0.4],
}

CATEGORY_TO_CORRUPTIONS: Dict[str, List[str]] = {
    "digital": ["pixelate", "jpeg_compression"],
    "noise": ["gaussian_noise", "speckle_noise", "impulse_noise", "shot_noise"],
    "blur": ["defocus_blur", "motion_blur", "zoom_blur", "gaussian_blur"],
    "color": ["brightness_up", "brightness_down", "contrast_up", "contrast_down", "saturate"],
    "task": ["stain_deposit", "bubble", "black_corner", "characters", "gamma_corr_up", "gamma_corr_down"],
}


def _name_seed(name: str) -> int:
    """Deterministic hash (Python's built-in hash is randomized per process)."""
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name))


class Cv2FallbackCorruptor:
    """OpenCV-based implementation of the RetinaMNIST-C corruptions."""

    def __init__(self, dataset_name: str = "retinamnist") -> None:
        import cv2  # lazy import: keeps --help usable without OpenCV

        self.cv2 = cv2
        self.dataset_name = dataset_name.lower()
        if self.dataset_name != "retinamnist":
            raise ValueError(
                "cv2_fallback currently implements RetinaMNIST-C parameters only. "
                "Install medmnistc for other datasets."
            )
        self.params = RETINAMNIST_PARAMS
        self.available = list(self.params.keys())
        self.source = "cv2_fallback_v1"

    def apply(self, image: Image.Image, name: str, severity: int, index: int = 0) -> Image.Image:
        if name not in self.params:
            raise KeyError(f"Unknown corruption '{name}'. Available: {self.available}")
        cv2 = self.cv2
        level = int(np.clip(int(severity) - 1, 0, len(self.params[name]) - 1))
        param = self.params[name][level]
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]
        rng = np.random.default_rng(1_000_003 + index * 101 + level * 17 + _name_seed(name))

        if name == "gaussian_noise":
            out = arr.astype(np.float32) / 255.0
            out = out + rng.normal(scale=float(param), size=out.shape)
            out = np.clip(out, 0, 1)

        elif name == "speckle_noise":
            base = arr.astype(np.float32) / 255.0
            out = base + base * rng.normal(scale=float(param), size=base.shape)
            out = np.clip(out, 0, 1)

        elif name == "pixelate":
            small = max(1, int(round(min(h, w) * float(param))))
            down = cv2.resize(arr, (small, small), interpolation=cv2.INTER_LINEAR)
            out = cv2.resize(down, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0

        elif name == "jpeg_compression":
            ok, encoded = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), int(param)])
            if not ok:
                raise RuntimeError("JPEG encoding failed in cv2 fallback")
            out = cv2.imdecode(encoded, cv2.IMREAD_COLOR).astype(np.float32) / 255.0

        elif name == "defocus_blur":
            radius, alias = float(param[0]), float(param[1])
            kernel = max(1, int(2 * radius + 1))
            sigma = max(0.1, radius * alias)
            out = cv2.GaussianBlur(arr, (kernel, kernel), sigmaX=sigma).astype(np.float32) / 255.0

        elif name == "motion_blur":
            length = max(1, int(param[0]))
            kernel = np.zeros((length, length), dtype=np.float32)
            kernel[(length - 1) // 2, :] = 1.0
            kernel /= kernel.sum()
            out = cv2.filter2D(arr.astype(np.float32), -1, kernel) / 255.0
            out = np.clip(out, 0, 1)

        elif name == "brightness_down":
            out = np.clip(arr.astype(np.float32) * float(param) / 255.0, 0, 1)

        elif name == "contrast_down":
            out = np.clip((arr.astype(np.float32) - 127.5) * float(param) / 255.0 + 0.5, 0, 1)

        else:  # pragma: no cover - guarded by the membership check above
            raise KeyError(name)

        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), mode="RGB")


class MedMnistcCorruptor:
    """Wrapper around the official medmnistc corruption objects."""

    def __init__(self, dataset_name: str = "retinamnist") -> None:
        from medmnistc.corruptions.registry import CORRUPTIONS_DS  # type: ignore

        self.dataset_name = dataset_name.lower()
        if self.dataset_name not in CORRUPTIONS_DS:
            raise KeyError(
                f"medmnistc has no corruption registry for '{self.dataset_name}'. "
                f"Available: {sorted(CORRUPTIONS_DS)}"
            )
        self.registry = CORRUPTIONS_DS[self.dataset_name]
        self.available = list(self.registry.keys())
        self.source = "medmnistc_api_v0.1.0"

    def apply(self, image: Image.Image, name: str, severity: int, index: int = 0) -> Image.Image:
        if name not in self.registry:
            raise KeyError(f"Unknown corruption '{name}'. Available: {self.available}")
        level = int(np.clip(int(severity) - 1, 0, len(self.registry[name].severity_params) - 1))
        result = self.registry[name].apply(image.convert("RGB"), severity=level)
        if isinstance(result, Image.Image):
            return result.convert("RGB")
        return Image.fromarray(np.asarray(result, dtype=np.uint8), mode="RGB")


def build_corruptor(dataset_name: str, source: str = "auto"):
    """Create a corruptor, falling back to OpenCV when medmnistc is unusable.

    ``source`` accepts ``auto``, ``medmnistc_api`` or ``cv2_fallback``.
    """
    dataset_name = dataset_name.lower()
    source = (source or "auto").lower()
    if source == "cv2_fallback":
        return Cv2FallbackCorruptor(dataset_name)

    if source in ("auto", "medmnistc_api"):
        try:
            return MedMnistcCorruptor(dataset_name)
        except Exception as exc:  # ImportError, missing ImageMagick, bad registry...
            if source == "medmnistc_api":
                print(f"[warn] medmnistc unavailable ({exc}); using cv2_fallback.")
            else:
                print(f"[info] medmnistc unavailable ({exc}); using cv2_fallback.")
            return Cv2FallbackCorruptor(dataset_name)

    raise ValueError(f"Unknown corruption source '{source}'.")


def resolve_corruptions(selected: Any, available: Sequence[str]) -> List[str]:
    """Expand ``all``, category names and comma-separated strings to names."""
    if selected is None:
        return list(available)
    if isinstance(selected, str):
        selected = [selected]
    requested: List[str] = []
    for item in selected:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                requested.append(part)

    resolved: List[str] = []
    for item in requested:
        if item.lower() == "all":
            resolved.extend(available)
        elif item.lower() in CATEGORY_TO_CORRUPTIONS:
            resolved.extend(c for c in CATEGORY_TO_CORRUPTIONS[item.lower()] if c in available)
        elif item in available:
            resolved.append(item)
        else:
            raise ValueError(
                f"Unknown corruption group/name '{item}'. "
                f"Available names: {list(available)}; groups: {sorted(CATEGORY_TO_CORRUPTIONS)}"
            )
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(resolved))
