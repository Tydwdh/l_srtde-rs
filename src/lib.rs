//! # L-SRTDE
//!
//! A Rust implementation of **Linear population size reduction Success
//! RaTe-based adaptive Differential Evolution (L-SRTDE)** for continuous
//! numerical optimization.
//!
//! This crate uses **generational batch evaluation** by default with a
//! dual-population architecture (`top_pop` elite pool and `new_pop` circular
//! front pool), and also supports [`ExecutionMode::SteadyState`] for strict
//! sequential reference alignment:
//!
//! - In [`ExecutionMode::Batch`] (default), trial vectors for each
//!   generation are generated in parallel with `rayon`, native Rust
//!   [`Problem::evaluate`] calls run in parallel, and the C ABI
//!   [`ffi::lsrtde_minimize`] invokes `evaluate_batch` synchronously on the
//!   calling thread.
//! - [`ExecutionMode::SteadyState`] and [`ExecutionMode::MiniBatch`] eliminate
//!   generational update lag for higher final precision under identical
//!   evaluation budgets (for example, when single evaluations are inexpensive or
//!   multiple runs execute in parallel across seeds).
//! - Scaling factor `F` and elite pool size `p` adapt from the strict
//!   generation success rate `SR`, while crossover rate memory `M_CR` updates
//!   via a weighted Lehmer mean over actual crossover fractions (`actual_cr`).
//! - By default, [`Strategies::default`] enables late-stage
//!   [`LocalSearch::Mts`] (one-shot MTS-LS1 polish at 85% budget), while keeping
//!   crossover, boundary repair, stagnation handling, and LPSR at their
//!   canonical settings ([`Strategies::canonical`] disables MTS-LS1 too).
//!
//! ## Chinese Documentation
//!
//! 简体中文说明见
//! [README.zh-CN.md](https://github.com/Tydwdh/l_srtde-rs/blob/main/README.zh-CN.md)。
//!
//! ## Evaluation Budget Semantics
//!
//! In [`ExecutionMode::Batch`], `with_max_evaluations()` configures a soft
//! budget, not a strict hard limit: the initial population is always evaluated
//! in full and each generation evaluates a full batch of `N` trial vectors in
//! parallel (plus at most remaining-budget MTS-LS1 steps once 85% of the
//! budget is reached), so total calls to [`Problem::evaluate`] may exceed the
//! configured value by up to one generation. In [`ExecutionMode::SteadyState`]
//! and [`ExecutionMode::MiniBatch`], evaluation stops strictly at
//! `max_evaluations` once the initial population is evaluated.
//!
//! ## Quick Start
//!
//! ```rust
//! use l_srtde::{Lsrtde, Problem};
//!
//! struct SphereProblem {
//!     dim: usize,
//! }
//!
//! impl Problem for SphereProblem {
//!     fn dimension(&self) -> usize {
//!         self.dim
//!     }
//!
//!     fn get_bounds(&self, _index: usize) -> (f64, f64) {
//!         (-100.0, 100.0)
//!     }
//!
//!     fn evaluate(&self, genome: &[f64]) -> f64 {
//!         genome.iter().map(|x| x * x).sum()
//!     }
//! }
//!
//! let problem = SphereProblem { dim: 100 };
//! let solver = Lsrtde::new(&problem)
//!     .with_max_evaluations(1_000_000)
//!     .with_seed(42);
//!
//! let solution = solver.run().unwrap();
//! assert!(solution.fitness < 1e-5);
//! ```

mod config;
pub mod ffi;
mod solver;

pub use config::{
    BoundaryHandling, CrossoverSpace, ExecutionMode, LocalSearch, Lsrtde, LsrtdeError,
    PopulationReduction, Problem, Solution, StagnationPerturbation, Strategies,
};

#[doc(hidden)]
pub use ffi::{
    LSRTDE_CALLBACK_ERROR, LSRTDE_INVALID_BOUNDS, LSRTDE_INVALID_DIMENSION,
    LSRTDE_NONFINITE_FITNESS, LSRTDE_NULL_BOUNDS, LSRTDE_NULL_CALLBACK, LSRTDE_NULL_CONFIG,
    LSRTDE_NULL_OUTPUT, LSRTDE_OK, LSRTDE_PANIC, LSRTDE_POPULATION_OVERFLOW,
    LSRTDE_POPULATION_TOO_SMALL, LsrtdeConfig, LsrtdeEvaluateBatchFn, lsrtde_error_message,
    lsrtde_minimize,
};

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::ThreadId;

    use crate::config::{MIN_POPULATION_SIZE, RunSettings, Strategies, ValidatedConfig};
    use crate::ffi::validate_ffi_problem_config;
    use crate::solver::{
        NativeEvaluator, compute_improvement_weights, jacobi_eigenvectors,
        run_validated_with_observer, update_memory_cr,
    };
    use crate::{
        BoundaryHandling, CrossoverSpace, ExecutionMode, LSRTDE_CALLBACK_ERROR,
        LSRTDE_INVALID_BOUNDS, LSRTDE_INVALID_DIMENSION, LSRTDE_NONFINITE_FITNESS,
        LSRTDE_NULL_BOUNDS, LSRTDE_NULL_CALLBACK, LSRTDE_NULL_CONFIG, LSRTDE_NULL_OUTPUT,
        LSRTDE_OK, LSRTDE_PANIC, LSRTDE_POPULATION_OVERFLOW, LSRTDE_POPULATION_TOO_SMALL,
        LocalSearch, Lsrtde, LsrtdeConfig, LsrtdeError, PopulationReduction, Problem,
        StagnationPerturbation, lsrtde_error_message, lsrtde_minimize,
    };

    struct SphereProblem {
        dim: usize,
    }

    impl Problem for SphereProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-100.0, 100.0)
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            genome.iter().map(|x| x * x).sum()
        }
    }

    struct CountingProblem {
        dim: usize,
        evals: AtomicUsize,
    }

    impl CountingProblem {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                evals: AtomicUsize::new(0),
            }
        }

        fn evaluations(&self) -> usize {
            self.evals.load(Ordering::Relaxed)
        }
    }

    impl Problem for CountingProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-1.0, 1.0)
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            genome.iter().map(|x| x * x).sum()
        }
    }

    struct InvalidBoundsProblem {
        dim: usize,
        bounds: (f64, f64),
    }

    impl Problem for InvalidBoundsProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            self.bounds
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            genome.iter().sum()
        }
    }

    struct NonFiniteProblem {
        dim: usize,
    }

    impl Problem for NonFiniteProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-1.0, 1.0)
        }

        fn evaluate(&self, _genome: &[f64]) -> f64 {
            f64::NAN
        }
    }

    struct ShiftedRosenbrockProblem {
        shift: Vec<f64>,
        bounds: (f64, f64),
    }

    impl Problem for ShiftedRosenbrockProblem {
        fn dimension(&self) -> usize {
            self.shift.len()
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            self.bounds
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            let mut sum = 0.0;
            for i in 0..genome.len() - 1 {
                let z_i = genome[i] - self.shift[i];
                let z_next = genome[i + 1] - self.shift[i + 1];
                let t1 = z_i * z_i - z_next;
                let t2 = z_i - 1.0;
                sum += 100.0 * t1 * t1 + t2 * t2;
            }
            sum
        }
    }

    struct ShiftedRastriginProblem {
        shift: Vec<f64>,
        offset: f64,
    }

    impl Problem for ShiftedRastriginProblem {
        fn dimension(&self) -> usize {
            self.shift.len()
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-5.12, 5.12)
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            let mut sum = self.offset;
            for (x, s) in genome.iter().zip(&self.shift) {
                let z = x - s;
                sum += z * z - 10.0 * (2.0 * std::f64::consts::PI * z).cos() + 10.0;
            }
            sum
        }
    }

    struct ConstantProblem {
        dim: usize,
        value: f64,
    }

    impl Problem for ConstantProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-10.0, 10.0)
        }

        fn evaluate(&self, _genome: &[f64]) -> f64 {
            self.value
        }
    }

    struct SteppedSphereProblem {
        dim: usize,
    }

    impl Problem for SteppedSphereProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-10.0, 10.0)
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            let r2: f64 = genome.iter().map(|x| x * x).sum();
            (r2 * 4.0).floor() / 4.0
        }
    }

    struct HighOffsetSphereProblem {
        dim: usize,
        offset: f64,
    }

    impl Problem for HighOffsetSphereProblem {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn get_bounds(&self, _index: usize) -> (f64, f64) {
            (-10.0, 10.0)
        }

        fn evaluate(&self, genome: &[f64]) -> f64 {
            self.offset + genome.iter().map(|x| x * x).sum::<f64>()
        }
    }

    #[test]
    fn rejects_zero_dimension() {
        let problem = SphereProblem { dim: 0 };
        assert_eq!(
            Lsrtde::new(&problem).run().unwrap_err(),
            LsrtdeError::ZeroDimension
        );
    }

    #[test]
    fn rejects_zero_memory_size() {
        let problem = SphereProblem { dim: 10 };
        assert_eq!(
            Lsrtde::new(&problem).with_memory_size(0).run().unwrap_err(),
            LsrtdeError::ZeroMemorySize
        );
    }

    #[test]
    fn rejects_population_size_one() {
        let problem = SphereProblem { dim: 1 };
        assert_eq!(
            Lsrtde::new(&problem)
                .with_pop_size_multiplier(1)
                .run()
                .unwrap_err(),
            LsrtdeError::PopulationTooSmall {
                population_size: 1,
                minimum: MIN_POPULATION_SIZE,
            }
        );
    }

    #[test]
    fn rejects_population_size_two() {
        let problem = SphereProblem { dim: 1 };
        assert_eq!(
            Lsrtde::new(&problem)
                .with_pop_size_multiplier(2)
                .run()
                .unwrap_err(),
            LsrtdeError::PopulationTooSmall {
                population_size: 2,
                minimum: MIN_POPULATION_SIZE,
            }
        );
    }

    #[test]
    fn rejects_population_size_three() {
        let problem = SphereProblem { dim: 1 };
        assert_eq!(
            Lsrtde::new(&problem)
                .with_pop_size_multiplier(3)
                .run()
                .unwrap_err(),
            LsrtdeError::PopulationTooSmall {
                population_size: 3,
                minimum: MIN_POPULATION_SIZE,
            }
        );
    }

    #[test]
    fn accepts_population_size_four() {
        let problem = SphereProblem { dim: 1 };
        let solution = Lsrtde::new(&problem)
            .with_pop_size_multiplier(4)
            .with_max_evaluations(10)
            .with_seed(1)
            .run()
            .unwrap();
        assert!(solution.fitness.is_finite());
        assert_eq!(solution.genome.len(), 1);
    }

    #[test]
    fn rejects_bounds_with_lower_ge_upper() {
        let problem = InvalidBoundsProblem {
            dim: 3,
            bounds: (1.0, 1.0),
        };
        assert_eq!(
            Lsrtde::new(&problem).run().unwrap_err(),
            LsrtdeError::InvalidBounds {
                index: 0,
                lower: 1.0,
                upper: 1.0,
            }
        );
    }

    #[test]
    fn rejects_non_finite_bounds() {
        let problem = InvalidBoundsProblem {
            dim: 3,
            bounds: (f64::NEG_INFINITY, 1.0),
        };
        assert_eq!(
            Lsrtde::new(&problem).run().unwrap_err(),
            LsrtdeError::InvalidBounds {
                index: 0,
                lower: f64::NEG_INFINITY,
                upper: 1.0,
            }
        );
    }

    #[test]
    fn rejects_bounds_with_non_finite_width() {
        let problem = InvalidBoundsProblem {
            dim: 1,
            bounds: (f64::MIN, f64::MAX),
        };
        assert_eq!(
            Lsrtde::new(&problem).run().unwrap_err(),
            LsrtdeError::InvalidBounds {
                index: 0,
                lower: f64::MIN,
                upper: f64::MAX,
            }
        );
    }

    #[test]
    fn rejects_nonfinite_native_fitness() {
        let problem = NonFiniteProblem { dim: 3 };
        assert_eq!(
            Lsrtde::new(&problem).run().unwrap_err(),
            LsrtdeError::NonFiniteFitness
        );
    }

    #[test]
    fn computes_improvement_weights_without_overflow_and_preserves_ratios() {
        let extreme = compute_improvement_weights(&[(f64::MAX, -f64::MAX), (f64::MAX, 0.0)])
            .expect("extreme valid improvements should produce weights");
        assert!(extreme.iter().all(|w| w.is_finite()));
        assert!((extreme[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((extreme[1] - 1.0 / 3.0).abs() < 1e-12);

        let shifted =
            compute_improvement_weights(&[(1e12 + 3.0, 1e12 + 1.0), (1e12 + 1.0, 1e12 + 0.0)])
                .expect("high-offset improvements should preserve ratios");
        assert!((shifted[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((shifted[1] - 1.0 / 3.0).abs() < 1e-12);

        let cross_zero = compute_improvement_weights(&[(1e-10, -1e-10), (100.0, 0.0)])
            .expect("cross-zero tiny improvement should not dominate large improvement");
        assert!(cross_zero[0] < 1e-11);
        assert!((cross_zero[1] - 1.0).abs() < 1e-11);
    }

    #[test]
    fn skips_memory_cr_update_when_sum_w_cr_is_below_threshold() {
        let mut memory_cr = vec![1.0, 1.0];
        let mut memory_iter = 0;

        update_memory_cr(
            &mut memory_cr,
            &mut memory_iter,
            &[0.0, 0.0],
            &[(10.0, 5.0), (8.0, 4.0)],
        );

        assert_eq!(memory_iter, 0);
        assert_eq!(memory_cr[0], 1.0);

        update_memory_cr(
            &mut memory_cr,
            &mut memory_iter,
            &[0.2, 0.8],
            &[(10.0, 9.0), (10.0, 7.0)],
        );

        let expected_new_cr = 0.49 / 0.65;
        let expected_mem0 = 0.5 * (expected_new_cr + 1.0);
        assert_eq!(memory_iter, 1);
        assert!((memory_cr[0] - expected_mem0).abs() < 1e-12);
    }

    #[test]
    fn max_evaluations_is_a_soft_budget() {
        let problem = CountingProblem::new(10);
        let solution = Lsrtde::new(&problem).with_max_evaluations(5).run().unwrap();
        assert!(solution.fitness.is_finite());
        assert_eq!(problem.evaluations(), 200);
    }

    #[test]
    fn soft_budget_processes_the_complete_evaluated_batch() {
        let problem = CountingProblem::new(1);
        let solution = Lsrtde::new(&problem)
            .with_pop_size_multiplier(4)
            .with_max_evaluations(5)
            .with_seed(7)
            .run()
            .unwrap();
        assert!(solution.fitness.is_finite());
        assert_eq!(problem.evaluations(), 8);
    }

    #[test]
    fn steady_state_mode_respects_exact_budget_and_converges() {
        let problem = CountingProblem::new(2);
        let solution = Lsrtde::new(&problem)
            .with_execution_mode(ExecutionMode::SteadyState)
            .with_pop_size_multiplier(4)
            .with_max_evaluations(25)
            .with_seed(7)
            .run()
            .unwrap();
        assert!(solution.fitness.is_finite());
        assert_eq!(problem.evaluations(), 25);

        let sphere = SphereProblem { dim: 10 };
        let sphere_sol = Lsrtde::new(&sphere)
            .with_execution_mode(ExecutionMode::SteadyState)
            .with_max_evaluations(50_000)
            .with_seed(42)
            .run()
            .unwrap();
        assert!(
            sphere_sol.fitness < 1e-6,
            "steady-state sphere did not converge: {}",
            sphere_sol.fitness
        );
    }

    #[test]
    fn mini_batch_mode_respects_exact_budget() {
        let problem = CountingProblem::new(3);
        let solution = Lsrtde::new(&problem)
            .with_execution_mode(ExecutionMode::MiniBatch(7))
            .with_pop_size_multiplier(10)
            .with_max_evaluations(101)
            .with_seed(3)
            .run()
            .unwrap();
        assert!(solution.fitness.is_finite());
        assert_eq!(problem.evaluations(), 101);
    }

    #[test]
    fn jacobi_produces_orthonormal_diagonalizing_basis() {
        let n = 5;
        let base = [
            4.0, 1.0, 0.5, 0.0, 0.2, //
            1.0, 3.0, 0.3, 0.1, 0.0, //
            0.5, 0.3, 2.0, 0.4, 0.1, //
            0.0, 0.1, 0.4, 1.5, 0.3, //
            0.2, 0.0, 0.1, 0.3, 1.0,
        ];
        let mut a = base.to_vec();
        let v = jacobi_eigenvectors(&mut a, n);

        for i in 0..n {
            for j in 0..n {
                let dot: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-12,
                    "V not orthonormal at ({i},{j})"
                );
            }
        }
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let mut acc = 0.0;
                for p in 0..n {
                    for q in 0..n {
                        acc += v[p * n + i] * base[p * n + q] * v[q * n + j];
                    }
                }
                assert!(
                    acc.abs() < 1e-10,
                    "V^T A V not diagonal at ({i},{j}): {acc}"
                );
            }
        }
    }

    #[test]
    fn all_strategy_variants_run_and_stay_within_bounds() {
        struct BoundaryOptimum;
        impl Problem for BoundaryOptimum {
            fn dimension(&self) -> usize {
                6
            }
            fn get_bounds(&self, _index: usize) -> (f64, f64) {
                (-5.0, 5.0)
            }
            fn evaluate(&self, genome: &[f64]) -> f64 {
                assert!(genome.iter().all(|x| (-5.0..=5.0).contains(x)));
                genome.iter().map(|x| (x - 4.9) * (x - 4.9)).sum()
            }
        }

        let problem = BoundaryOptimum;
        let base = Strategies::canonical();
        let variants = [
            base,
            Strategies::default(),
            Strategies {
                crossover: CrossoverSpace::Eigen,
                ..base
            },
            Strategies {
                boundary: BoundaryHandling::Midpoint,
                ..base
            },
            Strategies {
                boundary: BoundaryHandling::Adaptive,
                ..base
            },
            Strategies {
                perturbation: StagnationPerturbation::HeavyTail,
                ..base
            },
            Strategies {
                reduction: PopulationReduction::NonLinear,
                ..base
            },
            Strategies {
                local_search: LocalSearch::Mts,
                ..base
            },
        ];

        for mode in [ExecutionMode::Batch, ExecutionMode::SteadyState] {
            for strategies in variants {
                let solution = Lsrtde::new(&problem)
                    .with_execution_mode(mode)
                    .with_strategies(strategies)
                    .with_max_evaluations(20_000)
                    .with_seed(11)
                    .run()
                    .unwrap();
                assert!(
                    solution.fitness < 1e-6,
                    "{mode:?} {strategies:?} did not converge: {}",
                    solution.fitness
                );
            }
        }
    }

    #[test]
    fn converges_on_shifted_rosenbrock() {
        let shift = vec![1.5, -2.0, 0.75, -1.25, 2.0];
        let problem = ShiftedRosenbrockProblem {
            shift: shift.clone(),
            bounds: (-10.0, 10.0),
        };

        for (mode, seed) in [(ExecutionMode::SteadyState, 5), (ExecutionMode::Batch, 3)] {
            let solution = Lsrtde::new(&problem)
                .with_execution_mode(mode)
                .with_max_evaluations(100_000)
                .with_pop_size_multiplier(20)
                .with_seed(seed)
                .run()
                .unwrap();

            assert!(
                solution.fitness < 1e-6,
                "{mode:?} shifted Rosenbrock did not converge: fitness = {}",
                solution.fitness
            );
            for (x, s) in solution.genome.iter().zip(&shift) {
                assert!(
                    (x - (s + 1.0)).abs() < 1e-3,
                    "{mode:?} genome drifted from shifted optimum: got {x}, expected {}",
                    s + 1.0
                );
            }
        }
    }

    #[test]
    fn converges_on_shifted_rastrigin_with_large_offset() {
        let shift: Vec<f64> = (0..10)
            .map(|i| if i % 2 == 0 { 1.3 } else { -1.7 })
            .collect();
        let offset = 1000.0;
        let problem = ShiftedRastriginProblem {
            shift: shift.clone(),
            offset,
        };

        let solution = Lsrtde::new(&problem)
            .with_max_evaluations(120_000)
            .with_pop_size_multiplier(20)
            .with_seed(42)
            .run()
            .unwrap();

        assert!(solution.fitness >= offset);
        assert!(
            solution.fitness - offset < 1e-4,
            "shifted Rastrigin (+1000.0) did not converge: fitness = {}",
            solution.fitness
        );
        for (x, s) in solution.genome.iter().zip(&shift) {
            assert!(
                (x - s).abs() < 1e-2,
                "genome did not reach shifted optimum: got {x}, expected {s}"
            );
        }

        let high_offset_problem = HighOffsetSphereProblem {
            dim: 6,
            offset: 1e12,
        };
        let config = ValidatedConfig {
            n_vars: 6,
            pop_size_init: 36,
            bounds: vec![(-10.0, 10.0); 6],
        };
        let settings = RunSettings {
            max_evaluations: 2_000,
            memory_size: 5,
            seed: Some(99),
            execution_mode: ExecutionMode::Batch,
            strategies: Strategies::default(),
        };
        let mut evaluator = NativeEvaluator {
            problem: &high_offset_problem,
        };
        let mut memory_changed = false;
        let sol = run_validated_with_observer(
            config,
            settings,
            &mut evaluator,
            |_, _| true,
            |_, _, _, memory_cr| {
                if memory_cr.iter().any(|&v| (v - 1.0).abs() > 1e-12) {
                    memory_changed = true;
                }
            },
        )
        .unwrap();
        assert!(sol.fitness >= 1e12);
        assert!(
            memory_changed,
            "memory_cr failed to update under 1e12 objective offset"
        );
    }

    #[test]
    fn handles_flat_plateau_ties_without_rate_or_population_inflation() {
        let problem = ConstantProblem {
            dim: 6,
            value: 42.0,
        };
        let pop_init = 36;
        let config = ValidatedConfig {
            n_vars: 6,
            pop_size_init: pop_init,
            bounds: vec![(-10.0, 10.0); 6],
        };
        let settings = RunSettings {
            max_evaluations: 500,
            memory_size: 5,
            seed: Some(123),
            execution_mode: ExecutionMode::Batch,
            strategies: Strategies::default(),
        };
        let mut evaluator = NativeEvaluator { problem: &problem };
        let mut observed_top_lens = Vec::new();
        let mut observed_new_lens = Vec::new();
        let mut observed_rates = Vec::new();
        let mut observed_memories = Vec::new();

        let sol = run_validated_with_observer(
            config,
            settings,
            &mut evaluator,
            |_, _| true,
            |top_len, new_len, sr, memory_cr| {
                observed_top_lens.push(top_len);
                observed_new_lens.push(new_len);
                observed_rates.push(sr);
                observed_memories.push(memory_cr.to_vec());
            },
        )
        .unwrap();

        assert_eq!(sol.fitness, 42.0);
        assert!(!observed_top_lens.is_empty());
        assert_eq!(observed_top_lens, observed_new_lens);
        assert!(observed_rates.iter().all(|&sr| sr == 0.0));
        assert!(observed_memories.iter().all(|m| m == &[1.0; 5]));
        for window in observed_top_lens.windows(2) {
            assert!(
                window[1] <= window[0],
                "population expanded during plateau: {:?}",
                observed_top_lens
            );
        }
        assert!(*observed_top_lens.first().unwrap() <= pop_init);
        assert!(*observed_top_lens.last().unwrap() >= MIN_POPULATION_SIZE);
        assert!(*observed_top_lens.last().unwrap() < pop_init);

        let stepped = SteppedSphereProblem { dim: 5 };
        let stepped_sol = Lsrtde::new(&stepped)
            .with_max_evaluations(10_000)
            .with_pop_size_multiplier(10)
            .with_seed(7)
            .run()
            .unwrap();
        assert_eq!(stepped_sol.fitness, 0.0);
    }

    unsafe extern "C" fn sphere_batch_callback(
        points: *const f64,
        point_count: usize,
        dim: usize,
        fitness_out: *mut f64,
        user_data: *mut c_void,
    ) -> i32 {
        if !user_data.is_null() {
            let expected_thread = unsafe { &*(user_data as *const ThreadId) };
            assert_eq!(
                std::thread::current().id(),
                *expected_thread,
                "evaluate_batch must run synchronously on the calling thread"
            );
        }

        let points = unsafe { std::slice::from_raw_parts(points, point_count * dim) };
        let fitness_out = unsafe { std::slice::from_raw_parts_mut(fitness_out, point_count) };

        for (i, fitness) in fitness_out.iter_mut().enumerate() {
            let start = i * dim;
            *fitness = points[start..start + dim].iter().map(|x| x * x).sum();
        }

        LSRTDE_OK
    }

    unsafe extern "C" fn failing_batch_callback(
        _points: *const f64,
        _point_count: usize,
        _dim: usize,
        _fitness_out: *mut f64,
        _user_data: *mut c_void,
    ) -> i32 {
        1
    }

    unsafe extern "C" fn nonfinite_batch_callback(
        _points: *const f64,
        point_count: usize,
        _dim: usize,
        fitness_out: *mut f64,
        _user_data: *mut c_void,
    ) -> i32 {
        let fitness_out = unsafe { std::slice::from_raw_parts_mut(fitness_out, point_count) };
        for fitness in fitness_out {
            *fitness = f64::NAN;
        }
        LSRTDE_OK
    }

    fn ffi_config(lower: &[f64], upper: &[f64]) -> LsrtdeConfig {
        LsrtdeConfig {
            dim: lower.len(),
            lower_bounds: lower.as_ptr(),
            upper_bounds: upper.as_ptr(),
            max_evaluations: 10_000,
            memory_size: 5,
            pop_size_multiplier: 8,
            seed: 42,
            use_seed: 1,
        }
    }

    unsafe fn call_lsrtde(
        config: *const LsrtdeConfig,
        evaluate_batch: Option<crate::LsrtdeEvaluateBatchFn>,
        user_data: *mut c_void,
        best_genome_out: *mut f64,
        best_fitness_out: *mut f64,
    ) -> i32 {
        unsafe {
            lsrtde_minimize(
                config,
                evaluate_batch,
                user_data,
                best_genome_out,
                best_fitness_out,
            )
        }
    }

    #[test]
    fn ffi_minimizes_sphere_with_batch_callback_on_calling_thread() {
        let lower = vec![-5.0; 3];
        let upper = vec![5.0; 3];
        let config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = f64::INFINITY;
        let caller_thread = std::thread::current().id();

        let status = unsafe {
            call_lsrtde(
                &config,
                Some(sphere_batch_callback),
                (&raw const caller_thread).cast_mut().cast(),
                best_genome.as_mut_ptr(),
                &mut best_fitness,
            )
        };

        assert_eq!(status, LSRTDE_OK);
        assert!(best_fitness.is_finite());
        assert!(best_fitness < 1e-2, "best_fitness was {best_fitness}");
        assert_eq!(best_genome.len(), config.dim);
    }

    #[test]
    fn ffi_rejects_null_pointers() {
        let lower = vec![-1.0; 3];
        let upper = vec![1.0; 3];
        let mut config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = 0.0;

        assert_eq!(
            unsafe {
                call_lsrtde(
                    ptr::null(),
                    Some(sphere_batch_callback),
                    ptr::null_mut(),
                    best_genome.as_mut_ptr(),
                    &mut best_fitness,
                )
            },
            LSRTDE_NULL_CONFIG,
        );

        config.lower_bounds = ptr::null();
        assert_eq!(
            unsafe {
                call_lsrtde(
                    &config,
                    Some(sphere_batch_callback),
                    ptr::null_mut(),
                    best_genome.as_mut_ptr(),
                    &mut best_fitness,
                )
            },
            LSRTDE_NULL_BOUNDS,
        );

        config.lower_bounds = lower.as_ptr();
        assert_eq!(
            unsafe {
                call_lsrtde(
                    &config,
                    None,
                    ptr::null_mut(),
                    best_genome.as_mut_ptr(),
                    &mut best_fitness,
                )
            },
            LSRTDE_NULL_CALLBACK,
        );

        assert_eq!(
            unsafe {
                call_lsrtde(
                    &config,
                    Some(sphere_batch_callback),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut best_fitness,
                )
            },
            LSRTDE_NULL_OUTPUT,
        );
    }

    #[test]
    fn ffi_rejects_invalid_bounds() {
        let lower = vec![1.0; 3];
        let upper = vec![1.0; 3];
        let config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = 0.0;

        let status = unsafe {
            call_lsrtde(
                &config,
                Some(sphere_batch_callback),
                ptr::null_mut(),
                best_genome.as_mut_ptr(),
                &mut best_fitness,
            )
        };

        assert_eq!(status, LSRTDE_INVALID_BOUNDS);
    }

    #[test]
    fn ffi_rejects_bounds_with_non_finite_width() {
        let lower = vec![f64::MIN; 3];
        let upper = vec![f64::MAX; 3];
        let config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = 0.0;

        let status = unsafe {
            call_lsrtde(
                &config,
                Some(sphere_batch_callback),
                ptr::null_mut(),
                best_genome.as_mut_ptr(),
                &mut best_fitness,
            )
        };

        assert_eq!(status, LSRTDE_INVALID_BOUNDS);
    }

    #[test]
    fn ffi_stops_when_callback_returns_error() {
        let lower = vec![-1.0; 3];
        let upper = vec![1.0; 3];
        let config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = 0.0;

        let status = unsafe {
            call_lsrtde(
                &config,
                Some(failing_batch_callback),
                ptr::null_mut(),
                best_genome.as_mut_ptr(),
                &mut best_fitness,
            )
        };

        assert_eq!(status, LSRTDE_CALLBACK_ERROR);
    }

    #[test]
    fn ffi_rejects_nonfinite_callback_fitness() {
        let lower = vec![-1.0; 3];
        let upper = vec![1.0; 3];
        let config = ffi_config(&lower, &upper);
        let mut best_genome = vec![0.0; config.dim];
        let mut best_fitness = 0.0;

        let status = unsafe {
            call_lsrtde(
                &config,
                Some(nonfinite_batch_callback),
                ptr::null_mut(),
                best_genome.as_mut_ptr(),
                &mut best_fitness,
            )
        };

        assert_eq!(status, LSRTDE_NONFINITE_FITNESS);
    }

    #[test]
    fn ffi_rejects_buffer_capacity_overflow_and_reports_error_messages() {
        let huge_dim = 1usize << (usize::BITS as usize / 2);
        assert_eq!(
            validate_ffi_problem_config(huge_dim, &[], &[], 4).unwrap_err(),
            LSRTDE_POPULATION_OVERFLOW
        );

        let byte_overflow_dim = 1usize << ((usize::BITS as usize / 2) - 1);
        assert_eq!(
            validate_ffi_problem_config(byte_overflow_dim, &[], &[], 8).unwrap_err(),
            LSRTDE_POPULATION_OVERFLOW
        );

        let dummy_lower = -1.0_f64;
        let dummy_upper = 1.0_f64;
        let mut best_genome = 0.0_f64;
        let mut best_fitness = 0.0_f64;
        let overflow_config = LsrtdeConfig {
            dim: huge_dim,
            lower_bounds: &dummy_lower,
            upper_bounds: &dummy_upper,
            max_evaluations: 100,
            memory_size: 5,
            pop_size_multiplier: 4,
            seed: 1,
            use_seed: 1,
        };
        assert_eq!(
            unsafe {
                call_lsrtde(
                    &overflow_config,
                    Some(sphere_batch_callback),
                    ptr::null_mut(),
                    &mut best_genome,
                    &mut best_fitness,
                )
            },
            LSRTDE_POPULATION_OVERFLOW
        );

        let small_config = LsrtdeConfig {
            dim: 1,
            lower_bounds: &dummy_lower,
            upper_bounds: &dummy_upper,
            max_evaluations: 100,
            memory_size: 5,
            pop_size_multiplier: 3,
            seed: 1,
            use_seed: 1,
        };
        assert_eq!(
            unsafe {
                call_lsrtde(
                    &small_config,
                    Some(sphere_batch_callback),
                    ptr::null_mut(),
                    &mut best_genome,
                    &mut best_fitness,
                )
            },
            LSRTDE_POPULATION_TOO_SMALL
        );

        let unknown_msg = unsafe { CStr::from_ptr(lsrtde_error_message(999)) }
            .to_str()
            .unwrap();
        let known_codes = [
            LSRTDE_OK,
            LSRTDE_NULL_CONFIG,
            LSRTDE_NULL_BOUNDS,
            LSRTDE_NULL_CALLBACK,
            LSRTDE_NULL_OUTPUT,
            LSRTDE_INVALID_DIMENSION,
            LSRTDE_POPULATION_OVERFLOW,
            LSRTDE_POPULATION_TOO_SMALL,
            LSRTDE_INVALID_BOUNDS,
            LSRTDE_CALLBACK_ERROR,
            LSRTDE_NONFINITE_FITNESS,
            LSRTDE_PANIC,
        ];
        for code in known_codes {
            let ptr = lsrtde_error_message(code);
            assert!(!ptr.is_null());
            let msg = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert!(!msg.is_empty());
            assert_ne!(msg, unknown_msg, "code {code} fell through to unknown");
        }
        assert!(
            unsafe { CStr::from_ptr(lsrtde_error_message(LSRTDE_PANIC)) }
                .to_str()
                .unwrap()
                .contains("panic")
        );
    }
}
