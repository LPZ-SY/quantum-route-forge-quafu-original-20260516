# Originality Notes

This repository is implemented as an original project with its own:

- problem framing ("synthetic dispatch hotspots"),
- data generation pipeline,
- BQM design and penalty configuration,
- routing post-processing flow,
- code architecture (module boundaries, CLI, and web interface).

## Method Outline

### Stage 1: BQM Assignment

Decision variables:
- `x_{customer,vehicle} in {0,1}`

Objective and constraints encoded into a single BQM:
- exactly-one assignment per customer (quadratic equality penalty),
- vehicle capacity inequality (slack-based inequality penalty),
- load-balance regularization,
- compactness affinity to encourage geographically coherent clusters.

Solver modes:
- `quantum`: real task submission through Quafu cloud (`pyquafu`), with returned `task_id`
- fallback / baseline: local `dimod.SimulatedAnnealingSampler`

Quantum-assisted mechanism:
- generate a QAOA-style partition circuit on selected high-impact customers,
- obtain a measured bitstring from Quafu,
- convert that bitstring into soft vehicle preference hints,
- solve the full constrained BQM with those hints integrated.

### Stage 2: Route Refinement

For each vehicle cluster:
- nearest-neighbor initialization,
- 2-opt local search pass(es).

This keeps the quantum core focused on combinational assignment while route ordering is refined classically.
