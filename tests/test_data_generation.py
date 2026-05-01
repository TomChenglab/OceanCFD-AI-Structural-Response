from pathlib import Path

import numpy as np

from src.data_generation import (
    generate_cfd_pressure_field,
    generate_structural_response,
    generate_synthetic_dataset,
    split_and_save_dataset,
)


def test_data_generation_creates_variable_point_dataset(tmp_path):
    dataset_path = tmp_path / "synthetic" / "dataset.npz"
    dataset = generate_synthetic_dataset(
        num_cases=4,
        time_steps=24,
        min_cfd_points=12,
        max_cfd_points=18,
        min_query_points=5,
        max_query_points=8,
        output_path=dataset_path,
        seed=7,
    )

    assert dataset_path.exists()
    assert len(dataset["cases"]) == 4
    point_counts = {case["pressure_values"].shape[1] for case in dataset["cases"]}
    query_counts = {case["query_coordinates"].shape[0] for case in dataset["cases"]}
    assert len(point_counts) > 1
    assert len(query_counts) > 1

    case = dataset["cases"][0]
    assert case["pressure_values"].shape[0] == 24
    assert case["cfd_coordinates"].shape[1] == 3
    assert case["response_sequence"].shape[-1] == 7
    assert case["global_load_sequence"].shape[-1] == 6


def test_pressure_and_response_generators_have_physical_shapes():
    rng = np.random.default_rng(3)
    coordinates = rng.normal(size=(14, 3)).astype(np.float32)
    time = np.linspace(0.0, 8.0, 20, dtype=np.float32)
    descriptors = {
        "wave_height": 3.0,
        "wave_period": 6.5,
        "wave_direction": 0.4,
        "current_velocity": 0.8,
        "fluid_density": 1025.0,
        "stiffness": 7.0e6,
        "damping_ratio": 0.05,
    }
    pressure = generate_cfd_pressure_field(coordinates, time, descriptors, rng)
    query = rng.normal(size=(6, 3)).astype(np.float32)
    response, loads = generate_structural_response(pressure, coordinates, query, time, descriptors)

    assert pressure.shape == (20, 14)
    assert response.shape == (20, 6, 7)
    assert loads.shape == (20, 6)
    assert np.isfinite(response).all()
    assert np.isfinite(loads).all()


def test_split_and_save_dataset_writes_processed_files(tmp_path):
    dataset = generate_synthetic_dataset(
        num_cases=5,
        time_steps=16,
        min_cfd_points=10,
        max_cfd_points=14,
        min_query_points=4,
        max_query_points=6,
        output_path=tmp_path / "synthetic" / "dataset.npz",
        seed=9,
    )
    train_path, test_path = split_and_save_dataset(dataset, tmp_path / "processed", train_fraction=0.6)

    assert Path(train_path).exists()
    assert Path(test_path).exists()
    train = np.load(train_path, allow_pickle=True)
    test = np.load(test_path, allow_pickle=True)
    assert len(train["cases"]) == 3
    assert len(test["cases"]) == 2
