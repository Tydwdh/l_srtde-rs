# Changelog

## 0.3.0 - 2026-12-24

- Implement canonical dual-population L-SRTDE (`top_pop` elite pool and circular `new_pop` front pool) with strict-improvement `success_rate` adaptation, rank-exponential donor sampling, `actual_cr`-based `M_CR` weighted Lehmer updates, and non-lagging LPSR down to 4 individuals (`20 * dim` default initial population).
- Add switchable `ExecutionMode` (`Batch`, `SteadyState`, `MiniBatch(k)`), modular `Strategies` toggles (`CrossoverSpace`, `BoundaryHandling`, `StagnationPerturbation`, `PopulationReduction`, `LocalSearch`), `Strategies::canonical()`, and corresponding builder methods on `Lsrtde`.
- Enable late-stage `LocalSearch::Mts` (`MTS-LS1` coordinate polish at 85% budget) by default following rotated/shifted ablations across `D = 10, 30, 50`.
- Harden the C ABI (`lsrtde_minimize`) with `catch_unwind` panic trapping (`LSRTDE_PANIC`) and `pop_size_init * dim` overflow protection; expand C/Python `ctypes` docs and benchmarks (`benches/ablation.rs`, `benches/throughput.rs`).
- Optimize solver throughput with flat SoA population storage (`FlatPop`), `Xoshiro256++` (`FastRng`), analytical `O(1)` rank sampling, `O(N)` steady-state incremental rank updates, fused Rayon batch generation/evaluation, SIMD-friendly Jacobi eigendecomposition, and thin LTO.
- Move `rand_distr` to `[dev-dependencies]`.

## 0.2.0 - 2026-07-12

- Unify the native Rust and C ABI solver paths.
- Process every trial vector that was evaluated in a soft-budget batch.
- Reject non-finite objective values and bounds with overflowing widths.
- Mark the raw-pointer C ABI entry point as `unsafe` for Rust callers.
- Reuse FFI evaluation buffers and remove the per-generation population clone.
- Add regression tests, release benchmarks, and updated API documentation.

## 0.1.3

- Add the Chinese documentation entry.
