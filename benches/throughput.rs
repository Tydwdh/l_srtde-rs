use std::hint::black_box;
use std::time::Instant;

use l_srtde::{CrossoverSpace, ExecutionMode, LocalSearch, Lsrtde, Problem};

struct Sphere {
    dim: usize,
}

impl Problem for Sphere {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn get_bounds(&self, _index: usize) -> (f64, f64) {
        (-5.0, 5.0)
    }

    fn evaluate(&self, genome: &[f64]) -> f64 {
        genome.iter().map(|x| x * x).sum()
    }
}

fn bench_case(
    label: &str,
    runs: usize,
    dim: usize,
    pop_mult: usize,
    budget: usize,
    mode: ExecutionMode,
    eigen: bool,
) {
    let problem = Sphere { dim };
    let mut samples = Vec::with_capacity(runs);

    for run in 0..runs {
        let mut solver = Lsrtde::new(&problem)
            .with_pop_size_multiplier(pop_mult)
            .with_max_evaluations(budget)
            .with_execution_mode(mode)
            .with_local_search(LocalSearch::Off)
            .with_seed(run as u64);
        if eigen {
            solver = solver.with_crossover_space(CrossoverSpace::Eigen);
        }
        let start = Instant::now();
        let solution = solver.run().expect("benchmark problem is valid");
        black_box(solution);
        samples.push(start.elapsed().as_secs_f64() * 1_000.0);
    }

    samples.sort_by(f64::total_cmp);
    println!(
        "{label:<24} dim={dim:>3} pop={:>4} budget={budget:>6} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
        dim * pop_mult,
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1]
    );
}

fn main() {
    for dim in [16, 64, 256] {
        let population = dim * 3;
        let budget = population * 8;
        bench_case(
            "Batch(legacy)",
            20,
            dim,
            3,
            budget,
            ExecutionMode::Batch,
            false,
        );
    }

    bench_case(
        "Batch(D=30,100k)",
        10,
        30,
        20,
        100_000,
        ExecutionMode::Batch,
        false,
    );
    bench_case(
        "MiniBatch(8,D=30,100k)",
        10,
        30,
        20,
        100_000,
        ExecutionMode::MiniBatch(8),
        false,
    );
    bench_case(
        "SteadyState(D=30,100k)",
        10,
        30,
        20,
        100_000,
        ExecutionMode::SteadyState,
        false,
    );
    bench_case(
        "SteadyState+Eigen(D=30)",
        5,
        30,
        20,
        100_000,
        ExecutionMode::SteadyState,
        true,
    );
}
