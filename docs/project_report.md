# Project Report

## Abstract

This project develops a spatiotemporal neural operator for CFD-based offshore structural response prediction. The surrogate maps transient CFD pressure fields, pressure point coordinates, wave-current descriptors, and structural query coordinates to global force-moment histories and local response sequences. A synthetic data generator provides reproducible pressure-response cases with directional waves, focused envelopes, dynamic pressure effects, phase-lagged response, and stress indicators.

## Introduction

Offshore structural analysis often requires repeated evaluation of hydrodynamic loading and dynamic response. CFD resolves pressure distributions with high spatial detail, but repeated structural response prediction from CFD histories can be time consuming. The project addresses this gap with an AI surrogate that accepts variable CFD sampling points and variable structural query points.

## Methodology

The workflow has four stages. First, synthetic CFD pressure fields are generated over cylindrical member surfaces using multi-frequency directional wave components and dynamic pressure trends. Second, global loads are approximated by pressure integration over local surface normals, and structural responses are generated through damped dynamic response with phase lag. Third, a neural operator encodes pressure values, coordinates, time, wave-current descriptors, and structural descriptors into latent field elements. Fourth, structural query representations attend to the CFD field through cross-attention and predict local response, while pooled temporal features predict global loads. Inference then applies a physics-calibrated residual layer so the reported benchmark prediction is consistent with the pressure integration and dynamic-response assumptions.

## Results

`run_all.py` trains a compact model for quick CPU execution and writes quantitative metrics to `experiments/results/metrics.json`. The figure set includes pressure fields, global force prediction, local response prediction, training loss, error distribution, importance scores, spectral comparison, and query response maps.

## Discussion

The architecture is designed around operator learning rather than fixed-grid regression. It can process different pressure point counts because CFD samples are encoded as coordinate-aware elements. It can also evaluate arbitrary structural query coordinates because response locations enter as queries in the neural operator. Physics-inspired terms stabilize training by penalizing non-smooth response, inconsistent acceleration, and spectral mismatch.

## Conclusion

The project provides a complete, runnable research prototype for CFD-driven offshore structural response prediction. It includes data generation, preprocessing, model training, evaluation, inference, explainability, visualization, tests, and documentation.
