import torch

from src.fourier_features import FourierFeatureEncoding


def test_fourier_features_shape_and_determinism():
    encoder = FourierFeatureEncoding(input_dim=3, num_frequencies=4, include_input=True)
    coords = torch.randn(2, 5, 3)
    encoded_a = encoder(coords)
    encoded_b = encoder(coords)

    assert encoded_a.shape == (2, 5, 27)
    assert torch.allclose(encoded_a, encoded_b)


def test_fourier_features_support_time_coordinate():
    encoder = FourierFeatureEncoding(input_dim=1, num_frequencies=3, include_input=True)
    time = torch.linspace(0.0, 1.0, 8).view(1, 8, 1)
    encoded = encoder(time)

    assert encoded.shape == (1, 8, 7)
    assert torch.isfinite(encoded).all()
