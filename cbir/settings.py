from dataclasses import dataclass
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    storage: Path = ROOT / "storage"
    model: str = "facebook/dinov2-small"
    revision: str = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    device: str = "auto"
    resolution: int = 168
    texture_resolution: int = 160
    batch_size: int = 16
    threads: int = 4

    @property
    def feature_version(self) -> str:
        return f"1:{self.model}@{self.revision}:{self.resolution}:{self.texture_resolution}"


def load_settings(path: Path | None = None) -> Settings:
    path = path or Path(os.environ.get("CBIR_CONFIG", ROOT / "config.yaml"))
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    values["storage"] = ROOT / values.get("storage", "storage")
    settings = Settings(**values)
    if min(settings.batch_size, settings.threads) < 1:
        raise ValueError("Batch size and thread count must be positive.")
    if settings.resolution < 28 or settings.resolution % 14:
        raise ValueError("DINOv2 resolution must be a multiple of 14 and at least 28.")
    if settings.texture_resolution < 37:
        raise ValueError("Texture resolution must be at least 37 pixels.")
    if settings.device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("Device must be auto, cpu, cuda or mps.")
    return settings
