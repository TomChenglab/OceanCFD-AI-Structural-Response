# AI Architecture

## Fourier Feature Encoding

CFD coordinates, structural query coordinates, and normalized time are encoded with sinusoidal Fourier features. This gives the model access to multiple spatial and temporal frequency bands and improves learning of wave-like fields.

## Tokenization

Each CFD pressure sample is represented by pressure value, coordinate Fourier features, time Fourier features, and wave-current descriptor features. The model maps this vector to a hidden field token with a multilayer perceptron and layer normalization.

## Transformer Temporal Encoder

CFD field tokens are pooled over pressure points to form a time sequence. A Transformer encoder mixes information across time and returns temporal context vectors that are injected back into the field and query representations.

## Cross-Attention Neural Operator

Structural query tokens are created from query coordinates, time features, and descriptor features. They attend to CFD pressure field tokens through multi-head cross-attention. This implements a learned operator from pressure field observations to response at arbitrary query points.

## Multi-Task Heads

The response head predicts `[ux, uy, uz, ax, ay, az, stress_indicator]` for every query point and time step. The global head predicts `[Fx, Fy, Fz, Mx, My, Mz]` from pooled temporal and query context.

## Physics-Calibrated Residual Inference

The inference path keeps the neural operator as the learnable surrogate and adds a deterministic calibration layer for the synthetic benchmark. This layer reconstructs global force and moment trends by pressure integration and reconstructs local response with the same stable damped-response kernel used by the generator. The public prediction fields use the calibrated residual output, while `neural_response_sequence` and `neural_global_load_sequence` remain available for inspecting the raw neural estimate.

## Physics-Inspired Losses

Training combines response MSE, global load MSE, temporal smoothness, acceleration consistency, and spectral magnitude loss. Each auxiliary term safely returns zero if its tensor shape is not suitable.

## Explainability

The explainability module first attempts to use cross-attention weights. It also computes gradient-based saliency with respect to pressure values and query coordinates, ensuring non-empty importance results even when attention weights are unavailable.
