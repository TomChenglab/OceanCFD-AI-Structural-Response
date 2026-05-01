from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import PROCESSED_DIR, SYNTHETIC_DIR
from .utils import descriptor_vector, second_difference

G = 9.81


def _sample_cylindrical_cfd_points(
    num_points: int,
    rng: np.random.Generator,
    radius: float = 3.0,
    height: float = 32.0,
) -> np.ndarray:
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_points)
    z = rng.uniform(-height, 1.5, size=num_points)
    radial_jitter = rng.normal(0.0, 0.04, size=num_points)
    r = radius * (1.0 + radial_jitter)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _sample_query_points(
    num_points: int,
    rng: np.random.Generator,
    radius: float = 2.7,
    height: float = 32.0,
) -> np.ndarray:
    z = np.linspace(-height, 2.0, num_points)
    theta = rng.uniform(-0.15, 0.15, size=num_points)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _random_descriptors(rng: np.random.Generator) -> dict[str, float]:
    return {
        "wave_height": float(rng.uniform(1.2, 6.5)),
        "wave_period": float(rng.uniform(4.8, 10.5)),
        "wave_direction": float(rng.uniform(-np.pi, np.pi)),
        "current_velocity": float(rng.uniform(0.1, 1.4)),
        "fluid_density": float(rng.uniform(1018.0, 1032.0)),
        "stiffness": float(rng.uniform(4.5e6, 1.6e7)),
        "damping_ratio": float(rng.uniform(0.025, 0.09)),
    }


def generate_cfd_pressure_field(
    cfd_coordinates: np.ndarray,
    time: np.ndarray,
    descriptors: dict[str, float],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a directionally propagating multi-frequency pressure field."""
    rng = np.random.default_rng() if rng is None else rng
    coords = np.asarray(cfd_coordinates, dtype=np.float32)
    t = np.asarray(time, dtype=np.float32)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    theta = np.arctan2(y, x)
    direction = descriptors["wave_direction"]
    heading = np.cos(theta - direction)
    along_wave = x * np.cos(direction) + y * np.sin(direction)
    depth_factor = np.exp(np.clip(z, -40.0, 2.0) / 22.0)

    height = descriptors["wave_height"]
    period = descriptors["wave_period"]
    current = descriptors["current_velocity"]
    rho = descriptors["fluid_density"]
    omega = 2.0 * np.pi / period
    k = omega**2 / G

    focus_center = float(rng.uniform(0.38, 0.62) * (t[-1] - t[0]) + t[0])
    focus_width = float(rng.uniform(0.16, 0.28) * (t[-1] - t[0]))
    envelope = 0.65 + 0.55 * np.exp(-((t - focus_center) ** 2) / (2.0 * focus_width**2))

    pressure = np.zeros((t.size, coords.shape[0]), dtype=np.float32)
    harmonic_set = [(1.0, 1.0), (0.34, 1.65), (0.18, 2.35)]
    phase_offsets = rng.uniform(0.0, 2.0 * np.pi, size=len(harmonic_set))
    for i, (amp, freq_scale) in enumerate(harmonic_set):
        phase = freq_scale * (k * along_wave[None, :] - omega * t[:, None]) + phase_offsets[i]
        directional_spread = 0.55 + 0.45 * np.cos(theta[None, :] - direction) ** 2
        pressure += (
            amp
            * rho
            * G
            * height
            * 0.5
            * envelope[:, None]
            * depth_factor[None, :]
            * directional_spread
            * np.cos(phase)
        ).astype(np.float32)

    orbital_velocity = 0.5 * height * omega * depth_factor[None, :] * np.sin(k * along_wave[None, :] - omega * t[:, None])
    relative_velocity = orbital_velocity + current * np.cos(theta[None, :] - direction)
    dynamic_pressure = 0.5 * rho * relative_velocity * np.abs(relative_velocity)
    stagnation_shape = 0.28 + 0.72 * np.maximum(heading, 0.0) ** 2
    pressure += (dynamic_pressure * stagnation_shape[None, :]).astype(np.float32)

    circumferential_gradient = 0.08 * rho * G * height * np.sin(theta[None, :] - direction)
    pressure += (circumferential_gradient * depth_factor[None, :]).astype(np.float32)
    pressure += rng.normal(0.0, 0.015 * rho * G * height, size=pressure.shape).astype(np.float32)
    return pressure.astype(np.float32)


def generate_structural_response(
    pressure_values: np.ndarray,
    cfd_coordinates: np.ndarray,
    query_coordinates: np.ndarray,
    time: np.ndarray,
    descriptors: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Map pressure to delayed displacement, acceleration, stress, force, and moment trends."""
    pressure = np.asarray(pressure_values, dtype=np.float32)
    cfd = np.asarray(cfd_coordinates, dtype=np.float32)
    query = np.asarray(query_coordinates, dtype=np.float32)
    t = np.asarray(time, dtype=np.float32)
    dt = float(np.mean(np.diff(t))) if t.size > 1 else 1.0
    rho = descriptors["fluid_density"]
    current = descriptors["current_velocity"]
    stiffness = descriptors["stiffness"]
    damping = descriptors["damping_ratio"]
    direction = descriptors["wave_direction"]

    radii = np.linalg.norm(cfd[:, :2], axis=1)
    theta = np.arctan2(cfd[:, 1], cfd[:, 0])
    normals = np.stack([np.cos(theta), np.sin(theta), 0.10 * np.ones_like(theta)], axis=1).astype(np.float32)
    point_area = (2.0 * np.pi * max(float(np.mean(radii)), 1.0) * 34.0) / max(cfd.shape[0], 1)
    local_forces = pressure[:, :, None] * normals[None, :, :] * point_area
    forces = local_forces.sum(axis=1)
    current_force = np.array([np.cos(direction), np.sin(direction), 0.0], dtype=np.float32)
    forces += (0.35 * rho * current * abs(current) * point_area * cfd.shape[0]) * current_force[None, :]

    moments = np.cross(cfd[None, :, :], local_forces).sum(axis=1)
    global_load = np.concatenate([forces, moments], axis=1).astype(np.float32)

    response = np.zeros((t.size, query.shape[0], 7), dtype=np.float32)
    load_scale = np.maximum(np.max(np.abs(forces), axis=0), 1.0e-6)
    normalized_forcing = forces / load_scale[None, :]
    structural_period = np.clip(0.72 * descriptors["wave_period"] * (1.0e7 / stiffness) ** 0.12, 2.5, 10.0)
    omega_n = 2.0 * np.pi / structural_period
    omega_d = omega_n * np.sqrt(max(1.0 - damping**2, 0.05))
    tau = np.arange(t.size, dtype=np.float32) * dt
    impulse = np.exp(-damping * omega_n * tau) * np.sin(omega_d * tau + 0.18) / max(omega_d, 1.0e-6)
    impulse = impulse.astype(np.float32)
    disp_base = np.zeros((t.size, 3), dtype=np.float32)
    for component in range(3):
        convolved = np.convolve(normalized_forcing[:, component], impulse, mode="full")[: t.size]
        disp_base[:, component] = convolved.astype(np.float32)
    phase_delay = max(1, int(round(0.08 * descriptors["wave_period"] / max(dt, 1.0e-6))))
    disp_base = np.roll(disp_base, phase_delay, axis=0)
    disp_base[:phase_delay] *= np.linspace(0.0, 1.0, phase_delay, endpoint=False, dtype=np.float32)[:, None]
    max_abs_disp = max(float(np.nanmax(np.abs(disp_base))), 1.0e-6)
    disp_base = 0.45 * np.nan_to_num(disp_base / max_abs_disp, nan=0.0, posinf=0.0, neginf=0.0)
    acc_base = second_difference(disp_base, dt)

    z_min = float(np.min(query[:, 2]))
    z_max = float(np.max(query[:, 2]))
    eta = (query[:, 2] - z_min) / max(z_max - z_min, 1.0e-6)
    mode_shape = (0.18 + 0.82 * eta**1.7).astype(np.float32)
    torsion_shape = (0.3 + 0.7 * np.sin(np.pi * eta)).astype(np.float32)

    pressure_gradient = np.gradient(pressure, axis=1).astype(np.float32)
    local_pressure_index = np.zeros((t.size, query.shape[0]), dtype=np.float32)
    for j, q in enumerate(query):
        distance = np.linalg.norm(cfd - q[None, :], axis=1)
        weights = np.exp(-distance / max(float(np.std(distance)), 1.0))
        weights = weights / max(float(np.sum(weights)), 1.0e-6)
        local_pressure_index[:, j] = np.abs(pressure_gradient).dot(weights)

    bending = np.linalg.norm(moments[:, :2], axis=1)
    bending_norm = bending / max(float(np.max(bending)), 1.0e-6)
    local_pressure_norm = local_pressure_index / max(float(np.max(local_pressure_index)), 1.0e-6)
    for j in range(query.shape[0]):
        response[:, j, 0:3] = disp_base * mode_shape[j]
        response[:, j, 1] += 0.06 * disp_base[:, 0] * torsion_shape[j]
        response[:, j, 3:6] = acc_base * mode_shape[j]
        response[:, j, 6] = 0.72 * bending_norm * mode_shape[j] + 0.28 * local_pressure_norm[:, j]

    return response.astype(np.float32), global_load.astype(np.float32)


def generate_synthetic_dataset(
    num_cases: int = 36,
    time_steps: int = 40,
    min_cfd_points: int = 28,
    max_cfd_points: int = 52,
    min_query_points: int = 8,
    max_query_points: int = 16,
    output_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output_path = Path(output_path) if output_path is not None else SYNTHETIC_DIR / "cfd_structural_response_dataset.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for case_id in range(num_cases):
        descriptors = _random_descriptors(rng)
        duration = max(3.2 * descriptors["wave_period"], 12.0)
        time = np.linspace(0.0, duration, time_steps, dtype=np.float32)
        num_cfd = int(rng.integers(min_cfd_points, max_cfd_points + 1))
        num_query = int(rng.integers(min_query_points, max_query_points + 1))
        cfd_coordinates = _sample_cylindrical_cfd_points(num_cfd, rng)
        query_coordinates = _sample_query_points(num_query, rng)
        pressure_values = generate_cfd_pressure_field(cfd_coordinates, time, descriptors, rng)
        response_sequence, global_load_sequence = generate_structural_response(
            pressure_values, cfd_coordinates, query_coordinates, time, descriptors
        )
        cases.append(
            {
                "case_id": case_id,
                "time": time,
                "pressure_values": pressure_values,
                "cfd_coordinates": cfd_coordinates,
                "query_coordinates": query_coordinates,
                "descriptors": descriptor_vector(descriptors),
                "descriptor_names": np.array(
                    ["wave_height", "wave_period", "wave_direction", "current_velocity", "fluid_density"],
                    dtype=object,
                ),
                "physical_parameters": {
                    "stiffness": descriptors["stiffness"],
                    "damping_ratio": descriptors["damping_ratio"],
                },
                "response_sequence": response_sequence,
                "global_load_sequence": global_load_sequence,
            }
        )
    np.savez_compressed(output_path, cases=np.array(cases, dtype=object))
    return {"cases": cases, "output_path": str(output_path)}


def split_and_save_dataset(
    dataset: dict[str, Any] | str | Path,
    processed_dir: str | Path | None = None,
    train_fraction: float = 0.8,
) -> tuple[str, str]:
    if isinstance(dataset, (str, Path)):
        cases = list(np.load(dataset, allow_pickle=True)["cases"])
    else:
        cases = list(dataset["cases"])
    processed_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_index = int(round(len(cases) * train_fraction))
    split_index = min(max(split_index, 1), len(cases) - 1)
    train_cases = cases[:split_index]
    test_cases = cases[split_index:]
    train_path = processed_dir / "train_dataset.npz"
    test_path = processed_dir / "test_dataset.npz"
    np.savez_compressed(train_path, cases=np.array(train_cases, dtype=object))
    np.savez_compressed(test_path, cases=np.array(test_cases, dtype=object))
    return str(train_path), str(test_path)


if __name__ == "__main__":
    generated = generate_synthetic_dataset()
    split_and_save_dataset(generated)
