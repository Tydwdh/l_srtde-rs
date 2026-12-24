use core::fmt;
use std::error::Error;

use crate::solver::{NativeEvaluator, run_validated_with_evaluator};

pub(crate) const DEFAULT_MAX_EVALUATIONS: usize = 100_000;
pub(crate) const DEFAULT_MEMORY_SIZE: usize = 5;
pub(crate) const DEFAULT_POP_SIZE_MULTIPLIER: usize = 20;
pub(crate) const MIN_POPULATION_SIZE: usize = 4;

/// Controls whether trial evaluation and population updates run in generational
/// parallel batches or serial steady-state order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionMode {
    /// Generates and evaluates all trial vectors of a generation in parallel
    /// via `rayon`, then updates `new_pop` and `top_pop` together.
    #[default]
    Batch,
    /// Evaluates each trial vector sequentially and updates `new_pop`
    /// immediately upon improvement so subsequent trials in the same generation
    /// observe the new solution right away (matching the original sequential
    /// L-SRTDE reference behavior).
    SteadyState,
    /// Splits each generation into consecutive chunks of the given size.
    /// Trials inside a chunk are generated and evaluated in parallel, and the
    /// populations are updated after every chunk. `MiniBatch(1)` is equivalent
    /// to [`ExecutionMode::SteadyState`].
    MiniBatch(usize),
}

/// Coordinate system used by binomial crossover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrossoverSpace {
    /// Standard coordinate-wise binomial crossover (original L-SRTDE).
    #[default]
    Standard,
    /// With probability `0.4` per trial while `top_pop.len() > dimension`,
    /// performs binomial crossover in the eigen-coordinate system of the
    /// `top_pop` covariance matrix (falls back to `Standard` when smaller).
    Eigen,
}

/// Repair strategy for mutant coordinates that leave the search box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundaryHandling {
    /// Uniform random re-initialization inside the bounds (original L-SRTDE).
    #[default]
    Random,
    /// Midpoint between the violated bound and the target coordinate.
    Midpoint,
    /// Random re-initialization with probability `1 - progress`, otherwise
    /// midpoint repair (explores early, converges late).
    Adaptive,
}

/// Optional heavy-tailed perturbation when the global best stagnates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StagnationPerturbation {
    /// No perturbation (original L-SRTDE).
    #[default]
    Off,
    /// After 30 generations without global-best improvement and with
    /// `success_rate <= 0.01`, applies rank-scaled Cauchy perturbations
    /// (`0.1x` to `1.0x` population sigma) to the worst fifth of `new_pop`,
    /// accepting replacements only upon improvement while leaving elites
    /// untouched.
    HeavyTail,
}

/// Population size reduction schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PopulationReduction {
    /// Linear population size reduction (original L-SRTDE).
    #[default]
    Linear,
    /// Non-linear reduction `N(r) = N_init + (N_min - N_init) * r^(1 - r)`.
    NonLinear,
}

/// Optional late-stage local search (memetic hybridization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LocalSearch {
    /// No local search (original L-SRTDE).
    Off,
    /// Runs one MTS-LS1 coordinate search from the global best once 85% of
    /// the budget is consumed, using up to 5% of the total budget.
    ///
    /// Enabled by default after showing consistent improvements on coupled
    /// valleys with zero regressions across `D = 10, 30, 50`.
    #[default]
    Mts,
}

/// Switchable algorithm components.
///
/// [`Strategies::default()`] keeps canonical L-SRTDE crossover, boundary
/// repair, stagnation handling, and linear reduction while enabling
/// [`LocalSearch::Mts`] (zero regressions across rotated/shifted ablations).
/// Use [`Strategies::canonical()`] to reproduce unmodified CEC 2024 L-SRTDE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Strategies {
    pub crossover: CrossoverSpace,
    pub boundary: BoundaryHandling,
    pub perturbation: StagnationPerturbation,
    pub reduction: PopulationReduction,
    pub local_search: LocalSearch,
}

impl Strategies {
    /// Unmodified Stanovov & Semenkin (CEC 2024) L-SRTDE strategy defaults
    /// (`Standard` crossover, `Random` boundary repair, `Off` perturbation,
    /// `Linear` LPSR, and `Off` local search).
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            crossover: CrossoverSpace::Standard,
            boundary: BoundaryHandling::Random,
            perturbation: StagnationPerturbation::Off,
            reduction: PopulationReduction::Linear,
            local_search: LocalSearch::Off,
        }
    }
}

/// Defines an optimization problem that can be solved by [`Lsrtde`].
///
/// The solver uses `rayon` internally when running in [`ExecutionMode::Batch`],
/// so implementations must be `Sync`.
///
/// # Examples
///
/// ```rust
/// use l_srtde::Problem;
///
/// struct SphereProblem {
///     dim: usize,
/// }
///
/// impl Problem for SphereProblem {
///     fn dimension(&self) -> usize {
///         self.dim
///     }
///
///     fn get_bounds(&self, _index: usize) -> (f64, f64) {
///         (-100.0, 100.0)
///     }
///
///     fn evaluate(&self, genome: &[f64]) -> f64 {
///         genome.iter().map(|x| x * x).sum()
///     }
/// }
/// ```
pub trait Problem: Sync {
    /// Returns the dimensionality of the decision vector.
    fn dimension(&self) -> usize;

    /// Returns the lower and upper bound for one dimension.
    fn get_bounds(&self, index: usize) -> (f64, f64);

    /// Evaluates one candidate solution.
    ///
    /// Lower values are considered better.
    fn evaluate(&self, genome: &[f64]) -> f64;
}

/// The best solution found by the solver.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Best candidate vector.
    pub genome: Vec<f64>,
    /// Objective value for the candidate vector.
    pub fitness: f64,
}

/// Errors returned by the solver.
#[derive(Debug, Clone, PartialEq)]
pub enum LsrtdeError {
    ZeroDimension,
    ZeroMemorySize,
    NonFiniteFitness,
    PopulationSizeOverflow,
    PopulationTooSmall {
        population_size: usize,
        minimum: usize,
    },
    InvalidBounds {
        index: usize,
        lower: f64,
        upper: f64,
    },
}

impl fmt::Display for LsrtdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "problem dimension must be greater than zero"),
            Self::ZeroMemorySize => write!(f, "memory_size must be greater than zero"),
            Self::NonFiniteFitness => {
                write!(f, "objective evaluation returned a non-finite fitness")
            }
            Self::PopulationSizeOverflow => write!(
                f,
                "initial population size overflowed usize when computing dimension * multiplier"
            ),
            Self::PopulationTooSmall {
                population_size,
                minimum,
            } => write!(
                f,
                "initial population size {population_size} is too small; expected at least {minimum}"
            ),
            Self::InvalidBounds {
                index,
                lower,
                upper,
            } => write!(
                f,
                "invalid bounds at dimension {index}: expected finite lower < upper with finite width, got ({lower}, {upper})"
            ),
        }
    }
}

impl Error for LsrtdeError {}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RunSettings {
    pub max_evaluations: usize,
    pub memory_size: usize,
    pub seed: Option<u64>,
    pub execution_mode: ExecutionMode,
    pub strategies: Strategies,
}

#[derive(Debug)]
pub(crate) struct ValidatedConfig {
    pub n_vars: usize,
    pub pop_size_init: usize,
    pub bounds: Vec<(f64, f64)>,
}

/// L-SRTDE solver.
pub struct Lsrtde<'a, P: Problem> {
    problem: &'a P,
    max_evaluations: usize,
    memory_size: usize,
    pop_size_multiplier: usize,
    seed: Option<u64>,
    execution_mode: ExecutionMode,
    strategies: Strategies,
}

impl<'a, P: Problem> Lsrtde<'a, P> {
    /// Creates a solver with default parameters.
    pub fn new(problem: &'a P) -> Self {
        Self {
            problem,
            max_evaluations: DEFAULT_MAX_EVALUATIONS,
            memory_size: DEFAULT_MEMORY_SIZE,
            pop_size_multiplier: DEFAULT_POP_SIZE_MULTIPLIER,
            seed: None,
            execution_mode: ExecutionMode::default(),
            strategies: Strategies::default(),
        }
    }

    /// Sets the evaluation budget.
    ///
    /// In [`ExecutionMode::Batch`] (the default), this is a soft budget: the
    /// initial population and each generation are evaluated in full batches, so
    /// total evaluations may exceed `n` by up to one generation's population.
    /// In [`ExecutionMode::SteadyState`] and [`ExecutionMode::MiniBatch`],
    /// once `n >= initial_population_size`, the solver stops at exactly `n`
    /// evaluations.
    pub fn with_max_evaluations(mut self, n: usize) -> Self {
        self.max_evaluations = n;
        self
    }

    /// Sets the size of the adaptive CR memory.
    pub fn with_memory_size(mut self, size: usize) -> Self {
        self.memory_size = size;
        self
    }

    /// Sets the initial population size multiplier (default: `20`).
    ///
    /// The initial population size is `dimension * pop_size_multiplier`, which
    /// must be at least `4` so that all four mutation indices (`target`,
    /// `pbest`, `r1`, `r2`) can be chosen distinctly.
    pub fn with_pop_size_multiplier(mut self, multiplier: usize) -> Self {
        self.pop_size_multiplier = multiplier;
        self
    }

    /// Sets the RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Selects batch parallel or sequential steady-state execution.
    pub fn with_execution_mode(mut self, mode: ExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    /// Replaces all switchable algorithm components at once.
    pub fn with_strategies(mut self, strategies: Strategies) -> Self {
        self.strategies = strategies;
        self
    }

    /// Selects the crossover coordinate system.
    pub fn with_crossover_space(mut self, crossover: CrossoverSpace) -> Self {
        self.strategies.crossover = crossover;
        self
    }

    /// Selects the boundary repair strategy.
    pub fn with_boundary_handling(mut self, boundary: BoundaryHandling) -> Self {
        self.strategies.boundary = boundary;
        self
    }

    /// Selects the stagnation perturbation mechanism.
    pub fn with_stagnation_perturbation(mut self, perturbation: StagnationPerturbation) -> Self {
        self.strategies.perturbation = perturbation;
        self
    }

    /// Selects the population size reduction schedule.
    pub fn with_population_reduction(mut self, reduction: PopulationReduction) -> Self {
        self.strategies.reduction = reduction;
        self
    }

    /// Selects the late-stage local search.
    pub fn with_local_search(mut self, local_search: LocalSearch) -> Self {
        self.strategies.local_search = local_search;
        self
    }

    /// Runs the solver until the budget is exhausted or the callback stops the
    /// search.
    #[inline]
    pub fn run(&self) -> Result<Solution, LsrtdeError> {
        self.run_with_callback(|_, _| true)
    }

    /// Runs the solver and invokes a callback once per generation.
    ///
    /// The callback receives the current best solution and the number of
    /// objective evaluations accounted for so far. Returning `false` stops the
    /// search early.
    pub fn run_with_callback<F>(&self, mut callback: F) -> Result<Solution, LsrtdeError>
    where
        F: FnMut(&Solution, usize) -> bool,
    {
        let config = self.validate_config()?;
        let settings = RunSettings {
            max_evaluations: self.max_evaluations,
            memory_size: self.memory_size,
            seed: self.seed,
            execution_mode: self.execution_mode,
            strategies: self.strategies,
        };
        let mut evaluator = NativeEvaluator {
            problem: self.problem,
        };
        run_validated_with_evaluator(config, settings, &mut evaluator, |solution, evaluations| {
            callback(solution, evaluations)
        })
    }

    fn validate_config(&self) -> Result<ValidatedConfig, LsrtdeError> {
        let n_vars = self.problem.dimension();
        if n_vars == 0 {
            return Err(LsrtdeError::ZeroDimension);
        }

        if self.memory_size == 0 {
            return Err(LsrtdeError::ZeroMemorySize);
        }

        let pop_size_init = self
            .pop_size_multiplier
            .checked_mul(n_vars)
            .ok_or(LsrtdeError::PopulationSizeOverflow)?;

        if pop_size_init < MIN_POPULATION_SIZE {
            return Err(LsrtdeError::PopulationTooSmall {
                population_size: pop_size_init,
                minimum: MIN_POPULATION_SIZE,
            });
        }

        let mut bounds = Vec::with_capacity(n_vars);
        for index in 0..n_vars {
            let (lower, upper) = self.problem.get_bounds(index);
            if !lower.is_finite()
                || !upper.is_finite()
                || lower >= upper
                || !(upper - lower).is_finite()
            {
                return Err(LsrtdeError::InvalidBounds {
                    index,
                    lower,
                    upper,
                });
            }
            bounds.push((lower, upper));
        }

        Ok(ValidatedConfig {
            n_vars,
            pop_size_init,
            bounds,
        })
    }
}
