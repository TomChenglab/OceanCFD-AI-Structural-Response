from pathlib import Path

import numpy as np

from src.data_generation import generate_synthetic_dataset, split_and_save_dataset
from src.explainability import generate_explainability
from src.inference import load_model, predict_response, run_demo_inference
from src.train import train_model


def test_inference_and_explainability_outputs_are_non_empty(tmp_path):
    dataset = generate_synthetic_dataset(
        num_cases=6,
        time_steps=16,
        min_cfd_points=10,
        max_cfd_points=13,
        min_query_points=4,
        max_query_points=5,
        output_path=tmp_path / "data" / "synthetic" / "dataset.npz",
        seed=13,
    )
    split_and_save_dataset(dataset, tmp_path / "data" / "processed", train_fraction=0.67)
    train_model(
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "experiments" / "results",
        epochs=1,
        batch_size=2,
        hidden_dim=24,
        num_layers=1,
        num_heads=4,
        seed=13,
    )

    model_bundle = load_model(tmp_path / "experiments" / "results")
    prediction_path = tmp_path / "experiments" / "results" / "demo_prediction.npz"
    prediction = run_demo_inference(
        model_bundle=model_bundle,
        processed_dir=tmp_path / "data" / "processed",
        output_path=prediction_path,
    )

    assert prediction_path.exists()
    assert prediction["response_sequence"].ndim == 3
    assert prediction["global_load_sequence"].shape[-1] == 6

    case = np.load(tmp_path / "data" / "processed" / "test_dataset.npz", allow_pickle=True)["cases"][0]
    direct = predict_response(
        model_bundle,
        pressure_values=case["pressure_values"],
        cfd_coordinates=case["cfd_coordinates"],
        query_coordinates=case["query_coordinates"],
        descriptors=case["descriptors"],
    )
    assert direct["response_sequence"].shape[1] == case["query_coordinates"].shape[0]

    scores = generate_explainability(
        model_bundle=model_bundle,
        case=case,
        output_path=tmp_path / "experiments" / "results" / "explainability_scores.npz",
    )
    assert Path(tmp_path / "experiments" / "results" / "explainability_scores.npz").exists()
    assert scores["pressure_importance"].size > 0
    assert scores["query_sensitivity"].size > 0
