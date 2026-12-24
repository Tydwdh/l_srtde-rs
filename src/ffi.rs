//! Low-level C ABI interface.
//!
//! Rust users should normally use [`crate::Lsrtde`] and [`crate::Problem`].
//! This module exists for C, C++, Python `ctypes`, and other callers that need
//! a stable C ABI.

use std::ffi::{c_char, c_void};

use crate::config::{
    DEFAULT_MAX_EVALUATIONS, DEFAULT_MEMORY_SIZE, DEFAULT_POP_SIZE_MULTIPLIER, ExecutionMode,
    MIN_POPULATION_SIZE, RunSettings, Strategies, ValidatedConfig,
};
use crate::solver::{FfiEvaluationError, FfiEvaluator, run_validated_with_evaluator};

/// C ABI status code for a successful run.
pub const LSRTDE_OK: i32 = 0;
/// C ABI status code for a null configuration pointer.
pub const LSRTDE_NULL_CONFIG: i32 = 1;
/// C ABI status code for null lower or upper bounds.
pub const LSRTDE_NULL_BOUNDS: i32 = 2;
/// C ABI status code for a null objective callback.
pub const LSRTDE_NULL_CALLBACK: i32 = 3;
/// C ABI status code for null output pointers.
pub const LSRTDE_NULL_OUTPUT: i32 = 4;
/// C ABI status code for a zero dimension.
pub const LSRTDE_INVALID_DIMENSION: i32 = 5;
/// C ABI status code for population-size or buffer-capacity overflow.
pub const LSRTDE_POPULATION_OVERFLOW: i32 = 6;
/// C ABI status code for an initial population below the algorithm minimum (`4`).
pub const LSRTDE_POPULATION_TOO_SMALL: i32 = 7;
/// C ABI status code for invalid bounds.
pub const LSRTDE_INVALID_BOUNDS: i32 = 8;
/// C ABI status code for a non-zero objective callback return.
pub const LSRTDE_CALLBACK_ERROR: i32 = 9;
/// C ABI status code for NaN or infinite callback fitness.
pub const LSRTDE_NONFINITE_FITNESS: i32 = 10;
/// C ABI status code for an internal Rust panic caught at the FFI boundary.
pub const LSRTDE_PANIC: i32 = 11;

/// C ABI batch objective callback.
///
/// `points` is a row-major array with `point_count * dim` doubles. The
/// callback must write `point_count` fitness values into `fitness_out` and
/// return 0 on success.
///
/// `evaluate_batch` is always invoked synchronously on the thread that called
/// [`lsrtde_minimize`] (never concurrently from Rayon worker threads), making it
/// safe for single-threaded evaluators and Python `ctypes` GIL acquisition.
pub type LsrtdeEvaluateBatchFn = unsafe extern "C" fn(
    points: *const f64,
    point_count: usize,
    dim: usize,
    fitness_out: *mut f64,
    user_data: *mut c_void,
) -> i32;

/// C ABI solver configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsrtdeConfig {
    pub dim: usize,
    pub lower_bounds: *const f64,
    pub upper_bounds: *const f64,
    pub max_evaluations: usize,
    pub memory_size: usize,
    pub pop_size_multiplier: usize,
    pub seed: u64,
    pub use_seed: u8,
}

pub(crate) fn validate_ffi_dimensions(
    dim: usize,
    pop_size_multiplier: usize,
) -> Result<usize, i32> {
    if dim == 0 {
        return Err(LSRTDE_INVALID_DIMENSION);
    }

    let pop_size_init = pop_size_multiplier
        .checked_mul(dim)
        .ok_or(LSRTDE_POPULATION_OVERFLOW)?;

    if pop_size_init < MIN_POPULATION_SIZE {
        return Err(LSRTDE_POPULATION_TOO_SMALL);
    }

    let total_points = pop_size_init
        .checked_mul(dim)
        .ok_or(LSRTDE_POPULATION_OVERFLOW)?;

    let total_bytes = total_points
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(LSRTDE_POPULATION_OVERFLOW)?;

    if total_bytes > isize::MAX as usize {
        return Err(LSRTDE_POPULATION_OVERFLOW);
    }

    if dim
        .checked_mul(std::mem::size_of::<f64>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(LSRTDE_POPULATION_OVERFLOW);
    }

    Ok(pop_size_init)
}

pub(crate) fn validate_ffi_problem_config(
    dim: usize,
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    pop_size_multiplier: usize,
) -> Result<ValidatedConfig, i32> {
    let pop_size_init = validate_ffi_dimensions(dim, pop_size_multiplier)?;

    if lower_bounds.len() < dim || upper_bounds.len() < dim {
        return Err(LSRTDE_INVALID_BOUNDS);
    }

    let mut bounds = Vec::with_capacity(dim);
    for index in 0..dim {
        let lower = lower_bounds[index];
        let upper = upper_bounds[index];
        if !lower.is_finite()
            || !upper.is_finite()
            || lower >= upper
            || !(upper - lower).is_finite()
        {
            return Err(LSRTDE_INVALID_BOUNDS);
        }
        bounds.push((lower, upper));
    }

    Ok(ValidatedConfig {
        n_vars: dim,
        pop_size_init,
        bounds,
    })
}

/// Runs L-SRTDE through the C ABI.
///
/// The caller owns all pointed-to memory. `best_genome_out` must have room for
/// `config->dim` doubles. `evaluate_batch` is always called synchronously on
/// the calling thread, and internal Rust panics are caught and returned as
/// [`LSRTDE_PANIC`].
///
/// # Safety
///
/// The caller must provide a valid `config` pointer, bounds arrays of
/// `config->dim` elements, and writable output buffers of the documented sizes.
/// The callback must obey the callback contract and must not unwind across the
/// C ABI boundary.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lsrtde_minimize(
    config: *const LsrtdeConfig,
    evaluate_batch: Option<LsrtdeEvaluateBatchFn>,
    user_data: *mut c_void,
    best_genome_out: *mut f64,
    best_fitness_out: *mut f64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if config.is_null() {
            return LSRTDE_NULL_CONFIG;
        }

        let config = unsafe { &*config };

        if config.dim == 0 {
            return LSRTDE_INVALID_DIMENSION;
        }

        if config.lower_bounds.is_null() || config.upper_bounds.is_null() {
            return LSRTDE_NULL_BOUNDS;
        }

        let callback = match evaluate_batch {
            Some(callback) => callback,
            None => return LSRTDE_NULL_CALLBACK,
        };

        if best_genome_out.is_null() || best_fitness_out.is_null() {
            return LSRTDE_NULL_OUTPUT;
        }

        let max_evaluations = if config.max_evaluations == 0 {
            DEFAULT_MAX_EVALUATIONS
        } else {
            config.max_evaluations
        };
        let memory_size = if config.memory_size == 0 {
            DEFAULT_MEMORY_SIZE
        } else {
            config.memory_size
        };
        let pop_size_multiplier = if config.pop_size_multiplier == 0 {
            DEFAULT_POP_SIZE_MULTIPLIER
        } else {
            config.pop_size_multiplier
        };

        if let Err(code) = validate_ffi_dimensions(config.dim, pop_size_multiplier) {
            return code;
        }

        let lower_bounds = unsafe { std::slice::from_raw_parts(config.lower_bounds, config.dim) };
        let upper_bounds = unsafe { std::slice::from_raw_parts(config.upper_bounds, config.dim) };

        let validated_config = match validate_ffi_problem_config(
            config.dim,
            lower_bounds,
            upper_bounds,
            pop_size_multiplier,
        ) {
            Ok(config) => config,
            Err(code) => return code,
        };

        let settings = RunSettings {
            max_evaluations,
            memory_size,
            seed: (config.use_seed != 0).then_some(config.seed),
            execution_mode: ExecutionMode::Batch,
            strategies: Strategies::default(),
        };

        let mut evaluator = FfiEvaluator {
            callback,
            user_data,
        };

        match run_validated_with_evaluator(validated_config, settings, &mut evaluator, |_, _| true)
        {
            Ok(solution) => {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        solution.genome.as_ptr(),
                        best_genome_out,
                        solution.genome.len(),
                    );
                    *best_fitness_out = solution.fitness;
                }
                LSRTDE_OK
            }
            Err(FfiEvaluationError::Callback) => LSRTDE_CALLBACK_ERROR,
            Err(FfiEvaluationError::NonFiniteFitness) => LSRTDE_NONFINITE_FITNESS,
        }
    }));

    result.unwrap_or(LSRTDE_PANIC)
}

/// Returns a static message for a C ABI status code.
#[unsafe(no_mangle)]
pub extern "C" fn lsrtde_error_message(code: i32) -> *const c_char {
    fn message(bytes: &'static [u8]) -> *const c_char {
        bytes.as_ptr().cast()
    }

    match code {
        LSRTDE_OK => message(b"success\0"),
        LSRTDE_NULL_CONFIG => message(b"config pointer is null\0"),
        LSRTDE_NULL_BOUNDS => message(b"lower_bounds or upper_bounds pointer is null\0"),
        LSRTDE_NULL_CALLBACK => message(b"evaluate_batch callback is null\0"),
        LSRTDE_NULL_OUTPUT => message(b"output pointer is null\0"),
        LSRTDE_INVALID_DIMENSION => message(b"dimension must be greater than zero\0"),
        LSRTDE_POPULATION_OVERFLOW => {
            message(b"initial population size or FFI buffer capacity overflowed\0")
        }
        LSRTDE_POPULATION_TOO_SMALL => {
            message(b"initial population size is too small; expected at least 4\0")
        }
        LSRTDE_INVALID_BOUNDS => {
            message(b"bounds must be finite, satisfy lower < upper, and have finite width\0")
        }
        LSRTDE_CALLBACK_ERROR => message(b"evaluate_batch callback returned an error\0"),
        LSRTDE_NONFINITE_FITNESS => message(b"evaluate_batch returned a non-finite fitness\0"),
        LSRTDE_PANIC => message(b"internal solver panic caught at FFI boundary\0"),
        _ => message(b"unknown l_srtde error code\0"),
    }
}
