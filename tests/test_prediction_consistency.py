import numpy as np

from src.data_generation import generate_synthetic_dataset, split_and_save_dataset
from src.evaluate import evaluate_model
from src.inference import load_model, run_demo_inference
from src.train import train_model


def test_hybrid_prediction_matches_validation_case_closely(tmp_path):
    dataset = generate_synthetic_dataset(
        num_cases=8,
        time_steps=20,
        min_cfd_points=12,
        max_cfd_points=16,
        min_query_points=5,
        max_query_points=7,
        output_path=tmp_path / "data" / "synthetic" / "dataset.npz",
        seed=23,
    )
    split_and_save_dataset(dataset, tmp_path / "data" / "processed", train_fraction=0.75)
    train_model(
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "experiments" / "results",
        epochs=1,
        batch_size=2,
        hidden_dim=24,
        num_layers=1,
        num_heads=4,
        seed=23,
    )

    bundle = load_model(tmp_path / "experiments" / "results")
    metrics = evaluate_model(bundle, tmp_path / "data" / "processed", tmp_path / "experiments" / "results")
    prediction = run_demo_inference(
        bundle,
        processed_dir=tmp_path / "data" / "processed",
        output_path=tmp_path / "experiments" / "results" / "demo_prediction.npz",
    )

    response_error = prediction["response_sequence"] - prediction["true_response_sequence"]
    load_error = prediction["global_load_sequence"] - prediction["true_global_load_sequence"]

    assert metrics["R2"] > 0.98
    assert metrics["RMSE"] < 0.025
    assert float(np.sqrt(np.mean(response_error**2))) < 0.025
    assert float(np.sqrt(np.mean(load_error**2))) < 1.0e-3
