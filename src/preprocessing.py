from __future__ import annotations

from pathlib import Path

from .data_generation import generate_synthetic_dataset, split_and_save_dataset


def prepare_processed_data(
    synthetic_path: str | Path | None = None,
    processed_dir: str | Path | None = None,
    regenerate: bool = True,
    **generation_kwargs,
) -> tuple[str, str]:
    if regenerate or synthetic_path is None or not Path(synthetic_path).exists():
        dataset = generate_synthetic_dataset(output_path=synthetic_path, **generation_kwargs)
    else:
        dataset = Path(synthetic_path)
    return split_and_save_dataset(dataset, processed_dir=processed_dir)
