import torch

from src.model import OceanCFDNeuralOperator


def test_model_forward_outputs_expected_shapes_for_variable_queries():
    model = OceanCFDNeuralOperator(hidden_dim=32, num_heads=4, num_layers=1, num_fourier_frequencies=3)
    pressure = torch.randn(2, 12, 17)
    cfd_coordinates = torch.randn(2, 17, 3)
    query_coordinates = torch.randn(2, 6, 3)
    descriptors = torch.randn(2, 5)

    outputs = model(pressure, cfd_coordinates, query_coordinates, descriptors, return_attention=True)

    assert outputs["response_sequence"].shape == (2, 12, 6, 7)
    assert outputs["global_load_sequence"].shape == (2, 12, 6)
    assert outputs["attention_weights"] is not None


def test_model_forward_supports_different_cfd_and_query_counts():
    model = OceanCFDNeuralOperator(hidden_dim=32, num_heads=4, num_layers=1, num_fourier_frequencies=3)
    pressure = torch.randn(1, 10, 23)
    cfd_coordinates = torch.randn(1, 23, 3)
    query_coordinates = torch.randn(1, 9, 3)
    descriptors = torch.randn(1, 5)

    outputs = model(pressure, cfd_coordinates, query_coordinates, descriptors)

    assert outputs["response_sequence"].shape[:3] == (1, 10, 9)
    assert outputs["global_load_sequence"].shape == (1, 10, 6)
