# l_srtde

[English](README.md) | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/language-Rust-orange.svg)](https://www.rust-lang.org/)

A Rust implementation of **Linear population size reduction Success RaTe-based adaptive Differential Evolution (L-SRTDE)** for continuous numerical optimization.

This implementation uses **generational batch evaluation** by default to get the best of both worlds: trial-vector generation and native `Problem::evaluate` calls run in parallel with `rayon`, while C ABI callers receive synchronous row-major batches (per generation during evolution, plus 1-point probes if late-stage `MTS-LS1` runs) so external evaluators and Python `ctypes` callbacks execute safely on the calling thread.

## Reference

This crate implements the algorithm proposed by V. Stanovov and E. Semenkin.
If you use the algorithm or this code in research, cite the original paper:

> V. Stanovov and E. Semenkin, "Success Rate-based Adaptive Differential
> Evolution L-SRTDE for CEC 2024 Competition," 2024 IEEE Congress on
> Evolutionary Computation (CEC), Yokohama, Japan, 2024, pp. 1-8,
> doi: [10.1109/CEC60901.2024.10611907](https://doi.org/10.1109/CEC60901.2024.10611907).

## Features

- Dual-population architecture combining an elite top pool (`top_pop`) and a circular newest/front pool (`new_pop`)
- Success-rate (`SR`) adaptation of scaling factor `F` and elite pool size `p`
- Rank-based exponential donor sampling on `new_pop` combined with uniform elite sampling from `top_pop`
- Historical memory `M_CR` adaptation via weighted Lehmer mean using actual crossover fractions (`actual_cr`) and shared generation-scale fitness deltas
- Linear population size reduction (LPSR) down to `4` individuals (default initial size `20 * dimension`)
- Switchable execution modes (`Batch`, `SteadyState`, `MiniBatch(k)`) and modular strategy toggles (late-stage `MTS-LS1` enabled by default; `Eigen` crossover and `Midpoint`/`Adaptive` boundary handling opt-in)
- Generational batch evaluation with `rayon` parallelism in Rust and a synchronous C ABI with panic boundary protection

## Installation

```toml
[dependencies]
l_srtde = "0.3.0"
```

## Quick Start

```rust
use l_srtde::{Lsrtde, Problem};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let problem = SphereProblem { dim: 100 };

    let solver = Lsrtde::new(&problem)
        .with_max_evaluations(500_000)
        .with_seed(42);

    let solution = solver.run()?;

    println!("Best Fitness: {:.6e}", solution.fitness);
    println!("Best Genome: {:.2?}", solution.genome);
    Ok(())
}
```

## Advanced Configuration

```rust
use l_srtde::{BoundaryHandling, CrossoverSpace, ExecutionMode, LocalSearch, Lsrtde, Strategies};

let solver = Lsrtde::new(&problem)
    .with_max_evaluations(1_000_000)
    .with_pop_size_multiplier(20)
    .with_memory_size(5)
    .with_execution_mode(ExecutionMode::SteadyState)
    .with_crossover_space(CrossoverSpace::Standard)
    .with_boundary_handling(BoundaryHandling::Random)
    .with_local_search(LocalSearch::Mts)
    .with_seed(12345);
```

Switchable modes and strategy components are backed by rotated & shifted ablation runs across `D = 10, 30, 50` (run via `cargo bench --bench ablation -- step1` / `step3` / `step4-combo`):

- **`ExecutionMode`**: `Batch` (default) parallelizes per-generation trials via `rayon` and preserves C ABI batching; `SteadyState` updates `new_pop` after each trial (improving ill-conditioned and narrow-valley convergence by `4/4/0` wins at `D = 50`, `p = 0.036`); `MiniBatch(k)` bridges chunked parallelism with near-steady-state accuracy.
- **`LocalSearch`**: `Mts` (default; one-shot `MTS-LS1` at `85%` budget for up to `5%` remaining evaluations) achieved `3` significant wins and `0` losses across `D = 10, 30, 50` (`SteadyState` & `Batch`), notably sharpening coupled Rosenbrock valleys. Use `Strategies::canonical()` or `.with_local_search(LocalSearch::Off)` for unmodified CEC 2024 behavior and strictly batched callbacks.
- **`BoundaryHandling`**: `Random` (default) matches CEC 2024 and avoids corner stagnation on multimodal traps such as rotated Schwefel; `Midpoint` is available for boundary-adjacent unimodal problems (`~490x` error reduction on `F7_BoundEllipsoid` at `D = 50` and `6/2/0` faster mid-run checkpoints). `Adaptive` interpolates by progress.
- **`CrossoverSpace`**: `Standard` (default) preserves rotational invariance at high `CR` on curved ridges without `O(D^3)` eigendecomposition overhead; `Eigen` (opt-in, covariance projection while `top_pop.len() > dim`) accelerates linear ill-conditioned ellipsoids (`p = 0.003` at `D = 50`).
- **`PopulationReduction` / `StagnationPerturbation`**: `Linear` (LPSR) and `Off` remain the defaults; non-linear reduction (`NLPSR`) and Cauchy stagnation perturbation are kept opt-in after underperforming in `D = 50` / multimodal ablations.

You can also use a callback to monitor progress or stop the search early:

```rust
let mut generation = 0;
let solution = solver.run_with_callback(move |solution, evaluations| {
    generation += 1;

    if generation % 10 == 0 {
        println!("Eval: {}, Current Best: {}", evaluations, solution.fitness);
    }

    true
})?;
```

## C ABI / Dynamic Library

The crate can also be built as a dynamic library for C, C++, Python `ctypes`,
and other languages that can load a C ABI library.

Build the release library:

```bash
cargo build --release
```

The dynamic library is written to `target/release`:

- Windows: `l_srtde.dll`
- Linux: `libl_srtde.so`
- macOS: `libl_srtde.dylib`

Use `include/l_srtde.h` from C:

```c
#include "l_srtde.h"

static int32_t sphere_batch(
    const double *points,
    size_t point_count,
    size_t dim,
    double *fitness_out,
    void *user_data
) {
    (void)user_data;
    for (size_t i = 0; i < point_count; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < dim; ++j) {
            double x = points[i * dim + j];
            sum += x * x;
        }
        fitness_out[i] = sum;
    }
    return LSRTDE_OK;
}
```

The callback receives a row-major batch of `point_count * dim` doubles and must
write `point_count` finite fitness values. Return `0` on success and a non-zero
value to stop the optimization with `LSRTDE_CALLBACK_ERROR`. The input and
output pointers are valid only for the duration of the callback and must not be
retained after it returns.

**Threading / GIL guarantee:** `evaluate_batch` is **always** invoked
synchronously on the thread that called `lsrtde_minimize` (it is never called
concurrently from `rayon` worker threads). This makes it safe for Python
`ctypes` callbacks (GIL-safe) and single-threaded evaluators.

Example link commands:

```bash
# Linux/macOS
cc main.c -Iinclude -Ltarget/release -ll_srtde -o main

# Windows MSVC
cl main.c /I include target\release\l_srtde.dll.lib

# Windows MinGW gcc
gcc main.c -Iinclude target\release\l_srtde.dll -o target\release\main.exe
```

### Python `ctypes` Example

Always declare `LsrtdeConfig` and explicit `argtypes`/`restype` on 64-bit
platforms to avoid pointer truncation:

```python
import ctypes
from pathlib import Path


class LsrtdeConfig(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_size_t),
        ("lower_bounds", ctypes.POINTER(ctypes.c_double)),
        ("upper_bounds", ctypes.POINTER(ctypes.c_double)),
        ("max_evaluations", ctypes.c_size_t),
        ("memory_size", ctypes.c_size_t),
        ("pop_size_multiplier", ctypes.c_size_t),
        ("seed", ctypes.c_uint64),
        ("use_seed", ctypes.c_uint8),
    ]


CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)


@CALLBACK
def sphere_batch(points, point_count, dim, fitness_out, user_data):
    for i in range(point_count):
        total = 0.0
        for j in range(dim):
            x = points[i * dim + j]
            total += x * x
        fitness_out[i] = total
    return 0


lib = ctypes.CDLL(str(Path("target/release/l_srtde.dll").resolve()))

lib.lsrtde_minimize.argtypes = [
    ctypes.POINTER(LsrtdeConfig),
    CALLBACK,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.lsrtde_minimize.restype = ctypes.c_int32

lib.lsrtde_error_message.argtypes = [ctypes.c_int32]
lib.lsrtde_error_message.restype = ctypes.c_char_p

dim = 10
DoubleArray = ctypes.c_double * dim

lower = DoubleArray(*([-100.0] * dim))
upper = DoubleArray(*([100.0] * dim))
best_x = DoubleArray()
best_fitness = ctypes.c_double()

config = LsrtdeConfig(
    dim=dim,
    lower_bounds=lower,
    upper_bounds=upper,
    max_evaluations=100_000,
    memory_size=5,
    pop_size_multiplier=20,
    seed=42,
    use_seed=1,
)

status = lib.lsrtde_minimize(
    ctypes.byref(config),
    sphere_batch,
    None,
    best_x,
    ctypes.byref(best_fitness),
)

if status != 0:
    message = lib.lsrtde_error_message(status).decode()
    raise RuntimeError(f"l_srtde failed ({status}): {message}")

print("best fitness:", best_fitness.value)
print("best x:", list(best_x))
```

When a C ABI config field is set to zero, `max_evaluations`, `memory_size`, and
`pop_size_multiplier` use the Rust defaults (`100_000`, `5`, and `20`). Set
`use_seed` to `0` for a random seed or non-zero to use `seed`.

### C ABI Status Codes

| Code | Constant | Description |
| --- | --- | --- |
| `0` | `LSRTDE_OK` | Optimization completed successfully. |
| `1` | `LSRTDE_NULL_CONFIG` | `config` pointer is null. |
| `2` | `LSRTDE_NULL_BOUNDS` | `lower_bounds` or `upper_bounds` pointer is null. |
| `3` | `LSRTDE_NULL_CALLBACK` | `evaluate_batch` callback is null. |
| `4` | `LSRTDE_NULL_OUTPUT` | `best_genome_out` or `best_fitness_out` pointer is null. |
| `5` | `LSRTDE_INVALID_DIMENSION` | `dim` is zero. |
| `6` | `LSRTDE_POPULATION_OVERFLOW` | `dim * pop_size_multiplier` or batch buffer capacity overflowed. |
| `7` | `LSRTDE_POPULATION_TOO_SMALL` | Initial population size (`dim * pop_size_multiplier`) is less than `4`. |
| `8` | `LSRTDE_INVALID_BOUNDS` | Bounds are non-finite, satisfy `lower >= upper`, or have non-finite width. |
| `9` | `LSRTDE_CALLBACK_ERROR` | `evaluate_batch` returned a non-zero error code. |
| `10` | `LSRTDE_NONFINITE_FITNESS` | `evaluate_batch` wrote a `NaN` or infinite fitness value. |
| `11` | `LSRTDE_PANIC` | Internal Rust panic caught at the FFI boundary. |

## Validation And Budget Semantics

`run()` and `run_with_callback()` return `Result<_, LsrtdeError>`. The solver
rejects invalid configurations before any parallel evaluation starts.

The current validation rules are:

- `dimension() > 0`
- `memory_size > 0`
- `dimension * pop_size_multiplier` must not overflow (and in the C ABI, batch buffer sizing `pop_size_init * dim * sizeof(double)` must fit in memory limits)
- initial population size must be at least `4`
- every `(lower, upper)` bound pair must be finite, satisfy `lower < upper`, and
  have a finite width (`upper - lower`)
- objective evaluations must return finite fitness values; Rust returns
  `LsrtdeError::NonFiniteFitness` and the C ABI returns
  `LSRTDE_NONFINITE_FITNESS`

`with_max_evaluations()` budget semantics depend on `ExecutionMode`:

- In `ExecutionMode::Batch` (default), it is a soft budget: the initial population is evaluated in full, and each generation evaluates a full batch of `N` trial vectors (in parallel with `rayon` for Rust, or synchronously via the C ABI), so total evaluations may exceed the configured budget by up to one current-generation population size. (Any triggered late-stage `MTS-LS1` local search consumes only up to 5% of remaining budget and never exceeds `max_evaluations` once reached.)
- In `ExecutionMode::SteadyState` and `ExecutionMode::MiniBatch(k)`, evaluation stops strictly at `max_evaluations` once the initial population is evaluated.

## License

This project is licensed under the MIT license. See [LICENSE](LICENSE).
