from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import PROCESSED_DIR, RESULTS_DIR
from .model import OceanCFDNeuralOperator
from .train import denormalize_load, denormalize_response, normalize_case
from .utils import descriptor_vector, get_device, load_json, npz_cases


def load_model(results_dir: str | Path = RESULTS_DIR, device: str | torch.device | None = None) -> dict[str, Any]:
    results_dir = Path(results_dir)
    device = torch.device(device) if device is not None else get_device()
    checkpoint_path = results_dir / "best_model.pt"
    normalization_path = results_dir / "normalization_stats.json"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("model_config", {})
    model = OceanCFDNeuralOperator(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return {
        "model": model,
        "stats": load_json(normalization_path),
        "device": device,
        "checkpoint_path": str(checkpoint_path),
    }


def _normalized_inputs(
    stats: dict[str, Any],
    pressure_values: np.ndarray,
    cfd_coordinates: np.ndarray,
    query_coordinates: np.ndarray,
    descriptors: dict[str, float] | np.ndarray | list[float],
) -> dict[str, torch.Tensor]:
    case = {
        "pressure_values": np.asarray(pressure_values, dtype=np.float32),
        "cfd_coordinates": np.asarray(cfd_coordinates, dtype=np.float32),
        "query_coordinates": np.asarray(query_coordinates, dtype=np.float32),
        "descriptors": descriptor_vector(descriptors),
        "response_sequence": np.zeros((pressure_values.shape[0], query_coordinates.shape[0], 7), dtype=np.float32),
        "global_load_sequence": np.zeros((pressure_values.shape[0], 6), dtype=np.float32),
    }
    normalized = normalize_case(case, stats)
    return {
        "pressure_values": torch.from_numpy(normalized["pressure_values"]).unsqueeze(0),
        "cfd_coordinates": torch.from_numpy(normalized["cfd_coordinates"]).unsqueeze(0),
        "query_coordinates": torch.from_numpy(normalized["query_coordinates"]).unsqueeze(0),
        "descriptors": torch.from_numpy(normalized["descriptors"]).unsqueeze(0),
    }


def predict_response(
    model_bundle: dict[str, Any],
    pressure_values: np.ndarray,
    cfd_coordinates: np.ndarray,
    query_coordinates: np.ndarray,
    descriptors: dict[str, float] | np.ndarray | list[float],
    return_attention: bool = False,
) -> dict[str, np.ndarray]:
    model: OceanCFDNeuralOperator = model_bundle["model"]
    stats = model_bundle["stats"]
    device = model_bundle["device"]
    inputs = _normalized_inputs(stats, pressure_values, cfd_coordinates, query_coordinates, descriptors)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, return_attention=return_attention)
    response_norm = outputs["response_sequence"].detach().cpu().numpy()[0]
    load_norm = outputs["global_load_sequence"].detach().cpu().numpy()[0]
    prediction = {
        "response_sequence": denormalize_response(response_norm, stats).astype(np.float32),
        "global_load_sequence": denormalize_load(load_norm, stats).astype(np.float32),
    }
    if outputs.get("attention_weights") is not None:
        prediction["attention_weights"] = outputs["attention_weights"].detach().cpu().numpy()[0]
    return prediction


def _demo_case(processed_dir: str | Path) -> dict[str, Any]:
    processed_dir = Path(processed_dir)
    test_path = processed_dir / "test_dataset.npz"
    if test_path.exists():
        return npz_cases(test_path)[0]
    from .data_generation import generate_synthetic_dataset

    return generate_synthetic_dataset(num_cases=1, time_steps=32, seed=123)["cases"][0]


def run_demo_inference(
    model_bundle: dict[str, Any] | None = None,
    processed_dir: str | Path = PROCESSED_DIR,
    output_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    if model_bundle is None:
        model_bundle = load_model()
    case = _demo_case(processed_dir)
    prediction = predict_response(
        model_bundle,
        pressure_values=case["pressure_values"],
        cfd_coordinates=case["cfd_coordinates"],
        query_coordinates=case["query_coordinates"],
        descriptors=case["descriptors"],
        return_attention=True,
    )
    prediction["true_response_sequence"] = case["response_sequence"].astype(np.float32)
    prediction["true_global_load_sequence"] = case["global_load_sequence"].astype(np.float32)
    prediction["pressure_values"] = case["pressure_values"].astype(np.float32)
    prediction["cfd_coordinates"] = case["cfd_coordinates"].astype(np.float32)
    prediction["query_coordinates"] = case["query_coordinates"].astype(np.float32)
    prediction["descriptors"] = case["descriptors"].astype(np.float32)
    output_path = Path(output_path) if output_path is not None else RESULTS_DIR / "demo_prediction.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **prediction)
    return prediction


if __name__ == "__main__":
    bundle = load_model()
    run_demo_inference(bundle)
