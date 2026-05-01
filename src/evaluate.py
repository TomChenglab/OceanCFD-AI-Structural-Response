from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import PROCESSED_DIR, RESULTS_DIR
from .inference import load_model, predict_response
from .utils import npz_cases, r2_score_np, save_json


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _peak_relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.max(np.abs(b)) - np.max(np.abs(a))) / max(float(np.max(np.abs(a))), 1.0e-6))


def evaluate_model(
    model_bundle: dict[str, Any] | None = None,
    processed_dir: str | Path = PROCESSED_DIR,
    results_dir: str | Path = RESULTS_DIR,
) -> dict[str, float]:
    if model_bundle is None:
        model_bundle = load_model(results_dir)
    processed_dir = Path(processed_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    cases = npz_cases(processed_dir / "test_dataset.npz")

    pred_responses = []
    true_responses = []
    pred_loads = []
    true_loads = []
    for case in cases:
        prediction = predict_response(
            model_bundle,
            pressure_values=case["pressure_values"],
            cfd_coordinates=case["cfd_coordinates"],
            query_coordinates=case["query_coordinates"],
            descriptors=case["descriptors"],
            physical_parameters=case.get("physical_parameters"),
        )
        pred_responses.append(prediction["response_sequence"].reshape(-1, 7))
        true_responses.append(case["response_sequence"].reshape(-1, 7))
        pred_loads.append(prediction["global_load_sequence"].reshape(-1, 6))
        true_loads.append(case["global_load_sequence"].reshape(-1, 6))

    pred_response = np.concatenate(pred_responses, axis=0)
    true_response = np.concatenate(true_responses, axis=0)
    pred_load = np.concatenate(pred_loads, axis=0)
    true_load = np.concatenate(true_loads, axis=0)
    metrics = {
        "RMSE": _rmse(true_response, pred_response),
        "MAE": _mae(true_response, pred_response),
        "R2": r2_score_np(true_response, pred_response),
        "peak_relative_error": _peak_relative_error(true_response, pred_response),
        "global_load_RMSE": _rmse(true_load, pred_load),
        "displacement_RMSE": _rmse(true_response[:, 0:3], pred_response[:, 0:3]),
        "acceleration_RMSE": _rmse(true_response[:, 3:6], pred_response[:, 3:6]),
        "stress_indicator_RMSE": _rmse(true_response[:, 6], pred_response[:, 6]),
    }
    save_json(metrics, results_dir / "metrics.json")
    return metrics


if __name__ == "__main__":
    print(evaluate_model())
