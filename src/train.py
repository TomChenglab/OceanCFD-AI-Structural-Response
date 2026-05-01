from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import ModelConfig, PROCESSED_DIR, RESULTS_DIR, TrainingConfig
from .losses import total_training_loss
from .model import OceanCFDNeuralOperator
from .utils import get_device, load_json, npz_cases, safe_std, save_json, set_seed


def compute_normalization_stats(cases: list[dict[str, Any]]) -> dict[str, Any]:
    pressure = np.concatenate([case["pressure_values"].reshape(-1) for case in cases]).astype(np.float32)
    cfd_coordinates = np.concatenate([case["cfd_coordinates"] for case in cases], axis=0).astype(np.float32)
    query_coordinates = np.concatenate([case["query_coordinates"] for case in cases], axis=0).astype(np.float32)
    descriptors = np.stack([case["descriptors"] for case in cases]).astype(np.float32)
    response = np.concatenate([case["response_sequence"].reshape(-1, case["response_sequence"].shape[-1]) for case in cases])
    loads = np.concatenate([case["global_load_sequence"] for case in cases], axis=0).astype(np.float32)
    stats = {
        "pressure_mean": float(pressure.mean()),
        "pressure_std": float(safe_std(pressure.std())),
        "cfd_coordinate_mean": cfd_coordinates.mean(axis=0).tolist(),
        "cfd_coordinate_std": safe_std(cfd_coordinates.std(axis=0)).tolist(),
        "query_coordinate_mean": query_coordinates.mean(axis=0).tolist(),
        "query_coordinate_std": safe_std(query_coordinates.std(axis=0)).tolist(),
        "descriptor_mean": descriptors.mean(axis=0).tolist(),
        "descriptor_std": safe_std(descriptors.std(axis=0)).tolist(),
        "response_mean": response.mean(axis=0).tolist(),
        "response_std": safe_std(response.std(axis=0)).tolist(),
        "load_mean": loads.mean(axis=0).tolist(),
        "load_std": safe_std(loads.std(axis=0)).tolist(),
    }
    return stats


def _as_np(stats: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(stats[key], dtype=np.float32)


def normalize_case(case: dict[str, Any], stats: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "pressure_values": ((case["pressure_values"] - stats["pressure_mean"]) / stats["pressure_std"]).astype(np.float32),
        "cfd_coordinates": (
            (case["cfd_coordinates"] - _as_np(stats, "cfd_coordinate_mean")) / _as_np(stats, "cfd_coordinate_std")
        ).astype(np.float32),
        "query_coordinates": (
            (case["query_coordinates"] - _as_np(stats, "query_coordinate_mean")) / _as_np(stats, "query_coordinate_std")
        ).astype(np.float32),
        "descriptors": ((case["descriptors"] - _as_np(stats, "descriptor_mean")) / _as_np(stats, "descriptor_std")).astype(
            np.float32
        ),
        "response_sequence": (
            (case["response_sequence"] - _as_np(stats, "response_mean")) / _as_np(stats, "response_std")
        ).astype(np.float32),
        "global_load_sequence": ((case["global_load_sequence"] - _as_np(stats, "load_mean")) / _as_np(stats, "load_std")).astype(
            np.float32
        ),
    }


def denormalize_response(response: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return response * _as_np(stats, "response_std") + _as_np(stats, "response_mean")


def denormalize_load(loads: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return loads * _as_np(stats, "load_std") + _as_np(stats, "load_mean")


class CFDResponseDataset(Dataset):
    def __init__(self, cases: list[dict[str, Any]], stats: dict[str, Any]) -> None:
        self.cases = cases
        self.stats = stats

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return normalize_case(self.cases[index], self.stats)


def collate_variable_cases(items: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    batch = len(items)
    max_time = max(item["pressure_values"].shape[0] for item in items)
    max_cfd = max(item["pressure_values"].shape[1] for item in items)
    max_query = max(item["query_coordinates"].shape[0] for item in items)
    response_dim = items[0]["response_sequence"].shape[-1]

    pressure = np.zeros((batch, max_time, max_cfd), dtype=np.float32)
    cfd_coordinates = np.zeros((batch, max_cfd, 3), dtype=np.float32)
    query_coordinates = np.zeros((batch, max_query, 3), dtype=np.float32)
    descriptors = np.zeros((batch, items[0]["descriptors"].shape[0]), dtype=np.float32)
    response = np.zeros((batch, max_time, max_query, response_dim), dtype=np.float32)
    loads = np.zeros((batch, max_time, 6), dtype=np.float32)
    cfd_mask = np.zeros((batch, max_cfd), dtype=bool)
    query_mask = np.zeros((batch, max_query), dtype=bool)

    for i, item in enumerate(items):
        steps, num_cfd = item["pressure_values"].shape
        num_query = item["query_coordinates"].shape[0]
        pressure[i, :steps, :num_cfd] = item["pressure_values"]
        cfd_coordinates[i, :num_cfd] = item["cfd_coordinates"]
        query_coordinates[i, :num_query] = item["query_coordinates"]
        descriptors[i] = item["descriptors"]
        response[i, :steps, :num_query] = item["response_sequence"]
        loads[i, :steps] = item["global_load_sequence"]
        cfd_mask[i, :num_cfd] = True
        query_mask[i, :num_query] = True

    return {
        "pressure_values": torch.from_numpy(pressure),
        "cfd_coordinates": torch.from_numpy(cfd_coordinates),
        "query_coordinates": torch.from_numpy(query_coordinates),
        "descriptors": torch.from_numpy(descriptors),
        "response_sequence": torch.from_numpy(response),
        "global_load_sequence": torch.from_numpy(loads),
        "cfd_mask": torch.from_numpy(cfd_mask),
        "query_mask": torch.from_numpy(query_mask),
    }


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def train_model(
    processed_dir: str | Path = PROCESSED_DIR,
    results_dir: str | Path = RESULTS_DIR,
    epochs: int = TrainingConfig.epochs,
    batch_size: int = TrainingConfig.batch_size,
    learning_rate: float = TrainingConfig.learning_rate,
    hidden_dim: int = ModelConfig.hidden_dim,
    num_layers: int = ModelConfig.num_layers,
    num_heads: int = ModelConfig.num_heads,
    num_fourier_frequencies: int = ModelConfig.num_fourier_frequencies,
    seed: int = TrainingConfig.seed,
) -> dict[str, Any]:
    set_seed(seed)
    processed_dir = Path(processed_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_cases = npz_cases(processed_dir / "train_dataset.npz")
    val_path = processed_dir / "test_dataset.npz"
    val_cases = npz_cases(val_path) if val_path.exists() else train_cases[-max(1, len(train_cases) // 5) :]
    stats = compute_normalization_stats(train_cases)
    normalization_path = results_dir / "normalization_stats.json"
    save_json(stats, normalization_path)

    train_loader = DataLoader(
        CFDResponseDataset(train_cases, stats),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_variable_cases,
    )
    val_loader = DataLoader(
        CFDResponseDataset(val_cases, stats),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_variable_cases,
    )

    device = get_device()
    model = OceanCFDNeuralOperator(
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        num_fourier_frequencies=num_fourier_frequencies,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=TrainingConfig.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val = float("inf")
    best_model_path = results_dir / "best_model.pt"
    log_rows: list[dict[str, float]] = []
    patience_count = 0
    final_train = float("nan")
    final_val = float("nan")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["pressure_values"],
                batch["cfd_coordinates"],
                batch["query_coordinates"],
                batch["descriptors"],
                cfd_mask=batch["cfd_mask"],
                query_mask=batch["query_mask"],
            )
            loss, _ = total_training_loss(outputs, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TrainingConfig.grad_clip_norm)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = _move_batch(batch, device)
                outputs = model(
                    batch["pressure_values"],
                    batch["cfd_coordinates"],
                    batch["query_coordinates"],
                    batch["descriptors"],
                    cfd_mask=batch["cfd_mask"],
                    query_mask=batch["query_mask"],
                )
                loss, _ = total_training_loss(outputs, batch)
                val_losses.append(float(loss.detach().cpu()))

        final_train = float(np.mean(train_losses))
        final_val = float(np.mean(val_losses))
        log_rows.append({"epoch": epoch, "train_loss": final_train, "validation_loss": final_val})
        print(f"Epoch {epoch:03d} | train loss {final_train:.6f} | validation loss {final_val:.6f}")

        if final_val < best_val:
            best_val = final_val
            patience_count = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.architecture_config(),
                    "best_validation_loss": best_val,
                },
                best_model_path,
            )
        else:
            patience_count += 1
            if patience_count >= TrainingConfig.patience:
                break

    log_path = results_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "validation_loss"])
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Final train loss: {final_train:.6f}")
    print(f"Final validation loss: {final_val:.6f}")
    return {
        "model_path": str(best_model_path),
        "training_log_path": str(log_path),
        "normalization_path": str(normalization_path),
        "final_train_loss": final_train,
        "final_val_loss": final_val,
        "device": str(device),
    }


def load_normalization_stats(results_dir: str | Path = RESULTS_DIR) -> dict[str, Any]:
    return load_json(Path(results_dir) / "normalization_stats.json")


if __name__ == "__main__":
    train_model()
