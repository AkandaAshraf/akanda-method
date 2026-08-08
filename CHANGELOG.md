# Changelog

## 0.2.0 — 2026-08-06

- `evaluate_matrix()`: fully vectorized all-pairs evaluation with identical
  results to `evaluate()`, on CPU (NumPy) or CUDA GPU (CuPy);
  `device="auto"/"cpu"/"gpu"`, `dtype="float64"/"float32"`.
- `[gpu]` optional dependency extra (`pip install akanda-method[gpu]`).
- Benchmarks: SNAP email-Eu-core-temporal and TGB tgbl-flight (16.7k
  airports, 138.5M candidate pairs per predictor) — see `benchmarks/` and
  `docs/USAGE.md`.
- GCN augmentation (companion paper arXiv:1905.09087) implemented and
  evaluated on Cora, incl. validation-based threshold selection and depth
  sweeps (`examples/gcn_augmentation_demo.py`,
  `examples/gcn_future_directions.py`; PyTorch required for these examples).
- Distance-exponent studies answering the Physica A paper's §6 open
  question: single-dataset sweep and the six-dataset study with
  family-endpoint baselines (`examples/gravity_exponent_demo.py`,
  `examples/gravity_exponent_study.py`).
- 352 tests (212 new equivalence/GPU-parity tests).
- Dropped unused scipy dependency.

## 0.1.0 — 2026-08-05

- Initial release: the gravitational link-prediction model (Eq. 2/3 of the
  Physica A paper), 3 centralities, 12 similarity measures + shortest path,
  paper evaluation protocol (temporal split, AUC-PR, random baseline),
  karate-club example, 140 tests.
- Complete LaTeX sources of both papers archived under `docs/paper/`.
