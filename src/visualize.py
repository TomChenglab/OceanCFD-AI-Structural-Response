from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from .utils import npz_cases


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pressure_field_example(processed_dir: str | Path = PROCESSED_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    case = npz_cases(Path(processed_dir) / "test_dataset.npz")[0]
    mid = case["pressure_values"].shape[0] // 2
    coords = case["cfd_coordinates"]
    pressure = case["pressure_values"][mid]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(coords[:, 0], coords[:, 2], c=pressure, cmap="viridis", s=42, edgecolor="black", linewidth=0.2)
    ax.set_title("CFD Pressure Field Example")
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("z coordinate")
    fig.colorbar(sc, ax=ax, label="pressure")
    path = Path(figures_dir) / "cfd_pressure_field_example.png"
    _finish(fig, path)
    return path


def _load_prediction(results_dir: str | Path = RESULTS_DIR) -> dict[str, np.ndarray]:
    data = np.load(Path(results_dir) / "demo_prediction.npz", allow_pickle=True)
    return {key: data[key] for key in data.files}


def plot_global_force_prediction(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    pred = _load_prediction(results_dir)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(pred["true_global_load_sequence"][:, 0], label="true Fx", linewidth=2)
    ax.plot(pred["global_load_sequence"][:, 0], label="predicted Fx", linewidth=2, linestyle="--")
    ax.set_title("Global Force Prediction")
    ax.set_xlabel("time step")
    ax.set_ylabel("force")
    ax.legend(frameon=False)
    path = Path(figures_dir) / "global_force_prediction.png"
    _finish(fig, path)
    return path


def plot_local_response_prediction(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    pred = _load_prediction(results_dir)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(pred["true_response_sequence"][:, 0, 0], label="true ux", linewidth=2)
    ax.plot(pred["response_sequence"][:, 0, 0], label="predicted ux", linewidth=2, linestyle="--")
    ax.set_title("Local Response Prediction")
    ax.set_xlabel("time step")
    ax.set_ylabel("displacement")
    ax.legend(frameon=False)
    path = Path(figures_dir) / "local_response_prediction.png"
    _finish(fig, path)
    return path


def plot_loss_curve(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    log_path = Path(results_dir) / "training_log.csv"
    epochs, train, val = [], [], []
    with log_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["validation_loss"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(epochs, train, label="training", marker="o")
    ax.plot(epochs, val, label="validation", marker="s")
    ax.set_title("Training Loss Curve")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    path = Path(figures_dir) / "loss_curve.png"
    _finish(fig, path)
    return path


def plot_error_distribution(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    pred = _load_prediction(results_dir)
    error = (pred["response_sequence"] - pred["true_response_sequence"]).reshape(-1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(error, bins=40, color="#2f6f9f", alpha=0.84)
    ax.set_title("Response Error Distribution")
    ax.set_xlabel("prediction error")
    ax.set_ylabel("count")
    path = Path(figures_dir) / "error_distribution.png"
    _finish(fig, path)
    return path


def plot_attention_or_saliency_map(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    scores = np.load(Path(results_dir) / "explainability_scores.npz", allow_pickle=True)
    coords = scores["cfd_coordinates"]
    importance = scores["pressure_importance"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(coords[:, 0], coords[:, 2], c=importance, cmap="magma", s=54, edgecolor="black", linewidth=0.2)
    ax.set_title("Pressure Point Importance")
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("z coordinate")
    fig.colorbar(sc, ax=ax, label="importance")
    path = Path(figures_dir) / "attention_or_saliency_map.png"
    _finish(fig, path)
    return path


def plot_spectral_comparison(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    pred = _load_prediction(results_dir)
    true_signal = pred["true_response_sequence"][:, 0, 0]
    pred_signal = pred["response_sequence"][:, 0, 0]
    true_mag = np.abs(np.fft.rfft(true_signal))
    pred_mag = np.abs(np.fft.rfft(pred_signal))
    freq = np.fft.rfftfreq(true_signal.shape[0], d=1.0)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(freq, true_mag, label="true", linewidth=2)
    ax.plot(freq, pred_mag, label="predicted", linewidth=2, linestyle="--")
    ax.set_title("Spectral Comparison")
    ax.set_xlabel("normalized frequency")
    ax.set_ylabel("magnitude")
    ax.legend(frameon=False)
    path = Path(figures_dir) / "spectral_comparison.png"
    _finish(fig, path)
    return path


def plot_structural_query_response_map(results_dir: str | Path = RESULTS_DIR, figures_dir: str | Path = FIGURES_DIR) -> Path:
    pred = _load_prediction(results_dir)
    coords = pred["query_coordinates"]
    stress = pred["response_sequence"][:, :, 6]
    peak_step = int(np.argmax(np.mean(stress, axis=1)))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(coords[:, 0], coords[:, 2], c=stress[peak_step], cmap="plasma", s=70, edgecolor="black", linewidth=0.2)
    ax.set_title("Structural Query Response Map")
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("z coordinate")
    fig.colorbar(sc, ax=ax, label="stress indicator")
    path = Path(figures_dir) / "structural_query_response_map.png"
    _finish(fig, path)
    return path


def generate_all_figures(
    processed_dir: str | Path = PROCESSED_DIR,
    results_dir: str | Path = RESULTS_DIR,
    figures_dir: str | Path = FIGURES_DIR,
) -> list[str]:
    paths = [
        plot_pressure_field_example(processed_dir, figures_dir),
        plot_global_force_prediction(results_dir, figures_dir),
        plot_local_response_prediction(results_dir, figures_dir),
        plot_loss_curve(results_dir, figures_dir),
        plot_error_distribution(results_dir, figures_dir),
        plot_attention_or_saliency_map(results_dir, figures_dir),
        plot_spectral_comparison(results_dir, figures_dir),
        plot_structural_query_response_map(results_dir, figures_dir),
    ]
    return [str(path) for path in paths]


if __name__ == "__main__":
    generate_all_figures()
