from pathlib import Path

import numpy as np

from src.data_generation import generate_synthetic_dataset, split_and_save_dataset
from src.train import train_model


def test_training_pipeline_runs_one_epoch(tmp_path):
    dataset = generate_synthetic_dataset(
        num_cases=6,
        time_steps=18,
        min_cfd_points=10,
        max_cfd_points=14,
        min_query_points=4,
        max_query_points=6,
        output_path=tmp_path / "data" / "synthetic" / "dataset.npz",
        seed=11,
    )
    split_and_save_dataset(dataset, tmp_path / "data" / "processed", train_fraction=0.67)

    result = train_model(
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "experiments" / "results",
        epochs=1,
        batch_size=2,
        hidden_dim=24,
        num_layers=1,
        num_heads=4,
        seed=11,
    )

    assert Path(result["model_path"]).exists()
    assert Path(result["normalization_path"]).exists()
    assert np.isfinite(result["final_train_loss"])
    assert np.isfinite(result["final_val_loss"])
