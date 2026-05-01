from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_std(values: np.ndarray | float, eps: float = 1.0e-6) -> np.ndarray | float:
    return np.maximum(values, eps)


DESCRIPTOR_NAMES = [
    "wave_height",
    "wave_period",
    "wave_direction",
    "current_velocity",
    "fluid_density",
    "stiffness",
    "damping_ratio",
]

DEFAULT_STRUCTURAL_STIFFNESS = 1.0e7
DEFAULT_DAMPING_RATIO = 0.05


def descriptor_vector(descriptors: dict[str, float] | np.ndarray | list[float]) -> np.ndarray:
    if isinstance(descriptors, dict):
        values = []
        for key in DESCRIPTOR_NAMES:
            if key == "stiffness":
                values.append(descriptors.get(key, DEFAULT_STRUCTURAL_STIFFNESS))
            elif key == "damping_ratio":
                values.append(descriptors.get(key, DEFAULT_DAMPING_RATIO))
            else:
                values.append(descriptors[key])
        return np.asarray(values, dtype=np.float32)
    values = np.asarray(descriptors, dtype=np.float32).reshape(-1)
    if values.size == 5:
        values = np.concatenate(
            [
                values,
                np.asarray([DEFAULT_STRUCTURAL_STIFFNESS, DEFAULT_DAMPING_RATIO], dtype=np.float32),
            ]
        )
    return values.astype(np.float32)


def descriptor_dict(descriptors: dict[str, float] | np.ndarray | list[float]) -> dict[str, float]:
    if isinstance(descriptors, dict):
        vector = descriptor_vector(descriptors)
    else:
        vector = descriptor_vector(descriptors)
    return {name: float(vector[index]) for index, name in enumerate(DESCRIPTOR_NAMES)}


def second_difference(values: np.ndarray, dt: float) -> np.ndarray:
    diff = np.zeros_like(values)
    if values.shape[0] < 3:
        return diff
    diff[1:-1] = (values[2:] - 2.0 * values[1:-1] + values[:-2]) / max(dt * dt, 1.0e-8)
    diff[0] = diff[1]
    diff[-1] = diff[-2]
    return diff


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if math.isclose(ss_tot, 0.0):
        return 0.0
    return 1.0 - ss_res / ss_tot


def npz_cases(path: str | Path) -> list[dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    return list(data["cases"])


def pad_array(array: np.ndarray, target_shape: tuple[int, ...], value: float = 0.0) -> np.ndarray:
    out = np.full(target_shape, value, dtype=np.float32)
    slices = tuple(slice(0, min(s, t)) for s, t in zip(array.shape, target_shape))
    out[slices] = array[slices]
    return out


def flatten_case_values(cases: Iterable[dict[str, Any]], key: str) -> np.ndarray:
    arrays = [np.asarray(case[key], dtype=np.float32).reshape(-1, np.asarray(case[key]).shape[-1]) for case in cases]
    return np.concatenate(arrays, axis=0)
