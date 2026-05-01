# Theory Background

## CFD Pressure Loading

CFD pressure fields describe transient hydrodynamic loading on or near an offshore structural surface. A pressure field sampled at coordinates `x_i` gives local loading information that can be integrated against surface normals to estimate global force and moment trends.

## Offshore Structural Dynamics

Offshore members respond dynamically to wave and current loading. A simplified damped oscillator relation captures the main trend:

`M u_ddot + C u_dot + K u = F(t)`

where `M`, `C`, and `K` are effective mass, damping, and stiffness. The synthetic generator uses this relation to create phase-lagged displacement and acceleration signals.

## Morison-Type Hydrodynamic Trend

For slender offshore members, hydrodynamic loading often follows inertia and drag trends. The generator includes a dynamic pressure term proportional to `rho * U * |U|`, so current velocity and wave orbital velocity influence the global force time series.

## Dynamic Response

Local displacement scales with a height-dependent mode shape. Acceleration is generated as an approximate second derivative of displacement. The stress indicator combines bending-moment intensity and local pressure-gradient intensity.

## Neural Surrogate Modelling

The surrogate learns an operator from pressure histories and coordinates to response histories. Fourier features provide high-frequency coordinate information. Attention maps structural query coordinates to CFD pressure elements, allowing inference at new query locations without retraining.

For the reproducible benchmark, stiffness and damping ratio are supplied as structural descriptors. This removes an otherwise hidden variable from the learning problem and makes validation consistency physically identifiable from the model inputs.
