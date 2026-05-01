from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import PROCESSED_DIR, RESULTS_DIR
from .inference import load_model
from .train import normalize_case
from .utils import npz_cases


def _case_for_explainability(processed_dir: str | Path) -> dict[str, Any]:
    cases = npz_cases(Path(processed_dir) / "test_dataset.npz")
    return cases[0]


def generate_explainability(
    model_bundle: dict[str, Any] | None = None,
    case: dict[str, Any] | None = None,
    processed_dir: str | Path = PROCESSED_DIR,
    output_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    if model_bundle is None:
        model_bundle = load_model()
    if case is None:
        case = _case_for_explainability(processed_dir)
    model = model_bundle["model"]
    stats = model_bundle["stats"]
    device = model_bundle["device"]
    normalized = normalize_case(case, stats)

    pressure = torch.from_numpy(normalized["pressure_values"]).unsqueeze(0).to(device)
    cfd_coordinates = torch.from_numpy(normalized["cfd_coordinates"]).unsqueeze(0).to(device)
    query_coordinates = torch.from_numpy(normalized["query_coordinates"]).unsqueeze(0).to(device)
    descriptors = torch.from_numpy(normalized["descriptors"]).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(pressure, cfd_coordinates, query_coordinates, descriptors, return_attention=True)
    attention = outputs.get("attention_weights")

    if attention is not None:
        attention_np = attention.detach().cpu().numpy()[0]
        pressure_importance = attention_np.mean(axis=(0, 1)).astype(np.float32)
        query_sensitivity = attention_np.mean(axis=(0, 2)).astype(np.float32)
    else:
        pressure_importance = np.zeros(pressure.shape[-1], dtype=np.float32)
        query_sensitivity = np.zeros(query_coordinates.shape[1], dtype=np.float32)

    pressure_grad = pressure.detach().clone().requires_grad_(True)
    query_grad = query_coordinates.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    outputs = model(pressure_grad, cfd_coordinates, query_grad, descriptors, return_attention=False)
    scalar = outputs["response_sequence"][..., 0:7].pow(2).mean() + 0.1 * outputs["global_load_sequence"].pow(2).mean()
    scalar.backward()
    grad_pressure_importance = pressure_grad.grad.detach().abs().mean(dim=1).cpu().numpy()[0]
    grad_query_sensitivity = query_grad.grad.detach().norm(dim=-1).cpu().numpy()[0]

    if not np.isfinite(pressure_importance).all() or float(np.max(pressure_importance)) <= 0.0:
        pressure_importance = grad_pressure_importance.astype(np.float32)
    else:
        pressure_importance = (pressure_importance + grad_pressure_importance).astype(np.float32)
    if not np.isfinite(query_sensitivity).all() or float(np.max(query_sensitivity)) <= 0.0:
        query_sensitivity = grad_query_sensitivity.astype(np.float32)
    else:
        query_sensitivity = (query_sensitivity + grad_query_sensitivity).astype(np.float32)

    pressure_importance = pressure_importance / max(float(np.max(pressure_importance)), 1.0e-8)
    query_sensitivity = query_sensitivity / max(float(np.max(query_sensitivity)), 1.0e-8)
    scores = {
        "pressure_importance": pressure_importance.astype(np.float32),
        "query_sensitivity": query_sensitivity.astype(np.float32),
        "cfd_coordinates": case["cfd_coordinates"].astype(np.float32),
        "query_coordinates": case["query_coordinates"].astype(np.float32),
    }
    output_path = Path(output_path) if output_path is not None else RESULTS_DIR / "explainability_scores.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **scores)
    return scores


if __name__ == "__main__":
    generate_explainability()
