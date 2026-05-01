# API Reference

## `src.data_generation`

- `generate_synthetic_dataset(...)`: create a reproducible synthetic CFD-structure dataset.
- `generate_cfd_pressure_field(cfd_coordinates, time, descriptors, rng)`: generate transient pressure fields.
- `generate_structural_response(pressure_values, cfd_coordinates, query_coordinates, time, descriptors)`: create response and global load sequences.
- `split_and_save_dataset(dataset, processed_dir, train_fraction)`: write train and test `.npz` files.

## `src.model`

- `OceanCFDNeuralOperator`: PyTorch model with Fourier encoding, temporal Transformer, cross-attention neural operator blocks, and multi-task heads.

## `src.losses`

- `mse_response_loss`
- `global_load_loss`
- `temporal_smoothness_loss`
- `acceleration_consistency_loss`
- `spectral_magnitude_loss`
- `total_training_loss`

## `src.train`

- `train_model(...)`: load processed data, normalize arrays, train the model, and save results.
- `compute_normalization_stats(cases)`: compute statistics from training cases.
- `normalize_case(case, stats)`: apply saved statistics to one case.

## `src.evaluate`

- `evaluate_model(model_bundle, processed_dir, results_dir)`: compute and save quantitative metrics.

## `src.inference`

- `load_model(results_dir, device)`: load checkpoint and normalization statistics.
- `predict_response(model_bundle, pressure_values, cfd_coordinates, query_coordinates, descriptors)`: run prediction on user-supplied arrays. The descriptor vector accepts five wave-current values or seven values including stiffness and damping ratio; seven values are used for calibrated benchmark consistency.
- `run_demo_inference(model_bundle, processed_dir, output_path)`: predict the first processed test case.

## `src.explainability`

- `generate_explainability(model_bundle, case, processed_dir, output_path)`: save pressure importance and query sensitivity scores.

## `src.visualize`

- `generate_all_figures(processed_dir, results_dir, figures_dir)`: generate the complete figure set.
