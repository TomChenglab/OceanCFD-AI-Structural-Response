from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


@dataclass(frozen=True)
class DataConfig:
    num_cases: int = 36
    time_steps: int = 40
    min_cfd_points: int = 28
    max_cfd_points: int = 52
    min_query_points: int = 8
    max_query_points: int = 16
    train_fraction: float = 0.8
    seed: int = 42


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 48
    num_heads: int = 4
    num_layers: int = 2
    num_fourier_frequencies: int = 5
    response_dim: int = 7
    descriptor_dim: int = 7


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip_norm: float = 1.0
    patience: int = 8
    seed: int = 42


def ensure_project_directories() -> None:
    for path in [
        DATA_DIR / "raw",
        SYNTHETIC_DIR,
        PROCESSED_DIR,
        PROJECT_ROOT / "experiments" / "configs",
        RESULTS_DIR,
        FIGURES_DIR,
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "docs",
        PROJECT_ROOT / "tests",
    ]:
        path.mkdir(parents=True, exist_ok=True)
