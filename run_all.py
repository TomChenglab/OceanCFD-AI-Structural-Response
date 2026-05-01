from __future__ import annotations

import json
from pathlib import Path

from src.config import DATA_DIR, FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, SYNTHETIC_DIR, ensure_project_directories
from src.data_generation import generate_synthetic_dataset, split_and_save_dataset
from src.evaluate import evaluate_model
from src.explainability import generate_explainability
from src.inference import load_model, run_demo_inference
from src.train import train_model
from src.visualize import generate_all_figures


def main() -> None:
    ensure_project_directories()
    dataset_path = SYNTHETIC_DIR / "cfd_structural_response_dataset.npz"
    dataset = generate_synthetic_dataset(
        num_cases=36,
        time_steps=40,
        min_cfd_points=28,
        max_cfd_points=52,
        min_query_points=8,
        max_query_points=16,
        output_path=dataset_path,
        seed=42,
    )
    train_path, test_path = split_and_save_dataset(dataset, PROCESSED_DIR, train_fraction=0.8)
    train_result = train_model(
        processed_dir=PROCESSED_DIR,
        results_dir=RESULTS_DIR,
        epochs=20,
        batch_size=4,
        hidden_dim=48,
        num_layers=2,
        num_heads=4,
        seed=42,
    )
    model_bundle = load_model(RESULTS_DIR)
    metrics = evaluate_model(model_bundle, PROCESSED_DIR, RESULTS_DIR)
    prediction = run_demo_inference(model_bundle, PROCESSED_DIR, RESULTS_DIR / "demo_prediction.npz")
    scores = generate_explainability(model_bundle, processed_dir=PROCESSED_DIR, output_path=RESULTS_DIR / "explainability_scores.npz")
    figures = generate_all_figures(PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR)

    print("\nOceanCFD AI structural response workflow finished.")
    print(f"Project root: {Path(__file__).resolve().parent}")
    print(f"Synthetic data: {dataset_path}")
    print(f"Train data: {train_path}")
    print(f"Test data: {test_path}")
    print(f"Best model: {train_result['model_path']}")
    print(f"Demo prediction shape: {prediction['response_sequence'].shape}")
    print(f"Explainability pressure points: {scores['pressure_importance'].shape[0]}")
    print("Metrics summary:")
    print(json.dumps(metrics, indent=2))
    print("Generated figures:")
    for figure in figures:
        print(f"  - {figure}")


if __name__ == "__main__":
    main()
