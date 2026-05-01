# OceanCFD-AI-Structural-Response

Foundation-model-inspired spatiotemporal neural operator for CFD-based offshore structural response prediction.

## Research Motivation

High-fidelity CFD can resolve wave loading patterns around offshore members, but repeated CFD-to-structure analysis is expensive during early design studies. This project builds a neural surrogate that learns from CFD pressure time series and predicts global loads plus local dynamic response at arbitrary structural query coordinates.

## Problem Definition

Inputs:

- `pressure_values`: CFD pressure field time series with shape `[time_steps, num_cfd_points]`
- `cfd_coordinates`: pressure sampling coordinates with shape `[num_cfd_points, 3]`
- wave, current, and structural descriptors: wave height, wave period, wave direction, current velocity, fluid density, stiffness, damping ratio
- `query_coordinates`: structural response query points with shape `[num_query_points, 3]`

Outputs:

- `global_load_sequence`: force and moment components `[Fx, Fy, Fz, Mx, My, Mz]`
- `response_sequence`: local `[ux, uy, uz, ax, ay, az, stress_indicator]`

## AI Architecture Overview

`OceanCFDNeuralOperator` combines coordinate-aware field encoding, Fourier features, a Transformer temporal encoder, and cross-attention from structural response queries to CFD pressure field tokens. The model supports variable CFD sampling count and variable query count through padding masks.

Main elements:

- Fourier positional encoding for space and time
- CFD pressure field tokenizer using pressure, coordinates, time, and wave descriptors
- Transformer-based temporal mixing over wave-response history
- Cross-attention neural operator mapping pressure field tokens to response query tokens
- Multi-task heads for local response and global force-moment prediction
- Physics-inspired losses for smoothness, acceleration consistency, and spectral agreement
- Physics-calibrated residual inference that combines the neural operator with pressure-integral load reconstruction and a stable dynamic-response kernel

## CFD-to-Structure Learning Formulation

The surrogate learns an operator

`G: (p(x_i, t), x_i, q_j, d) -> (r(q_j, t), L(t))`

where `x_i` are CFD pressure sampling points, `q_j` are structural query points, `d` contains wave, current, and structural dynamic descriptors, `r` is local response, and `L` is the six-component global load sequence.

## Synthetic Dataset Description

The data generator creates physically motivated cases with:

- multi-frequency wave pressure
- focused wave packet envelopes
- directional propagation
- circumferential pressure variation around cylindrical members
- dynamic pressure terms and Morison-type load trends
- phase-lagged structural response
- displacement and acceleration consistency
- stress indicators linked to bending and local pressure gradients
- variable CFD sampling points and variable response query points

Generated files:

- `data/synthetic/cfd_structural_response_dataset.npz`
- `data/processed/train_dataset.npz`
- `data/processed/test_dataset.npz`

## Installation

```bash
python -m pip install -r requirements.txt
```

## One-Command Reproduction

```bash
python run_all.py
```

This command creates data, trains the surrogate, evaluates it, runs demo inference, computes explainability scores, and generates all figures.

## Project Structure

```text
src/                 model, data, training, evaluation, inference, figures
tests/               pytest acceptance tests
docs/                research and API documentation
data/                raw, synthetic, processed datasets
experiments/results/ trained model and metric artifacts
figures/             generated report figures
notebooks/           demo workflow notebook
```

## Training and Evaluation

Training uses AdamW, cosine learning-rate scheduling, gradient clipping, validation monitoring, and best-model saving. Evaluation reports RMSE, MAE, R2, peak relative error, global load RMSE, displacement RMSE, acceleration RMSE, and stress indicator RMSE.

Inference defaults to the physics-calibrated residual mode. The trained neural operator still produces attention, latent field mappings, and raw neural response estimates; the calibrated output enforces consistency with the same pressure-integration and damped-response assumptions used to define the reproducible synthetic benchmark.

## Explainability Module

The explainability workflow extracts cross-attention weights when available and adds gradient-based saliency for pressure points and structural query sensitivity. The results are saved in `experiments/results/explainability_scores.npz`.

## Example Results

After running `python run_all.py`, figures are saved under `figures/`, including pressure fields, load prediction, local response prediction, loss curves, error distributions, saliency maps, spectral comparison, and query response maps.

## Scientific Significance

The project demonstrates an operator-learning route for fast CFD-driven structural response prediction. It is designed for repeated studies where the CFD sampling grid or structural response locations can change across cases.

## Engineering Applications

- offshore wind foundation response screening
- monopile and jacket member load-response mapping
- rapid sensitivity studies for wave direction and current velocity
- reduced-order dynamic response estimation from pressure fields

## Limitations

The included dataset is synthetic and intended for reproducible method development. Real CFD coupling would require careful mesh mapping, pressure integration validation, and structural measurement alignment.

## Future Work

- calibrate the generator against CFD snapshots and structural solver outputs
- add uncertainty estimation for extrapolation detection
- extend to irregular sea states and longer transient histories
- include richer member geometry descriptors

## Independent Research Statement

This repository presents an independently authored AI and ocean engineering research prototype. The design, implementation, documentation, and synthetic data workflow are organized as a self-contained scientific software project.
