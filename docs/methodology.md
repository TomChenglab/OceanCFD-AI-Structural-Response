# Methodology

## Data Flow

1. `generate_synthetic_dataset()` creates variable-size CFD pressure and structural response cases.
2. `split_and_save_dataset()` writes training and testing `.npz` files.
3. `train_model()` computes normalization statistics from training data and saves them for inference.

## Training Flow

1. Load processed cases.
2. Normalize pressure, coordinates, descriptors, response, and global loads.
3. Pad variable CFD and query counts within each batch.
4. Train `OceanCFDNeuralOperator` using masked response losses.
5. Save the best validation checkpoint and training log.

## Inference Flow

1. Load `best_model.pt` and `normalization_stats.json`.
2. Normalize user-supplied pressure, coordinates, query points, and descriptors.
3. Run the neural operator.
4. Denormalize predictions and save them to `demo_prediction.npz` when using the demo path.

## Evaluation Flow

1. Predict every test case.
2. Concatenate variable-size response arrays.
3. Compute RMSE, MAE, R2, peak relative error, and task-specific RMSE values.
4. Save metrics to `metrics.json`.

## Visualization Flow

The figure module reads processed data, demo prediction, training log, and explainability scores to generate all requested publication-style images under `figures/`.
