use std::env;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use l_srtde::{
    BoundaryHandling, CrossoverSpace, ExecutionMode, LocalSearch, Lsrtde, PopulationReduction,
    Problem, StagnationPerturbation, Strategies,
};
use rand::prelude::*;
use rand_distr::StandardNormal;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FuncKind {
    RotatedEllipsoid,
    RotatedBentCigar,
    RotatedRosenbrock,
    RotatedRastrigin,
    RotatedGriewank,
    RotatedSchwefel,
    BoundaryRotatedEllipsoid,
    PlateauRotatedEllipsoid,
}

impl FuncKind {
    const ALL: [Self; 8] = [
        Self::RotatedEllipsoid,
        Self::RotatedBentCigar,
        Self::RotatedRosenbrock,
        Self::RotatedRastrigin,
        Self::RotatedGriewank,
        Self::RotatedSchwefel,
        Self::BoundaryRotatedEllipsoid,
        Self::PlateauRotatedEllipsoid,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::RotatedEllipsoid => "F1_RotEllipsoid",
            Self::RotatedBentCigar => "F2_RotBentCigar",
            Self::RotatedRosenbrock => "F3_RotRosenbrock",
            Self::RotatedRastrigin => "F4_RotRastrigin",
            Self::RotatedGriewank => "F5_RotGriewank",
            Self::RotatedSchwefel => "F6_RotSchwefel",
            Self::BoundaryRotatedEllipsoid => "F7_BoundEllipsoid",
            Self::PlateauRotatedEllipsoid => "F8_PlateauEllip",
        }
    }

    fn bounds(self) -> (f64, f64) {
        match self {
            Self::RotatedRosenbrock => (-30.0, 30.0),
            Self::RotatedRastrigin => (-5.12, 5.12),
            _ => (-100.0, 100.0),
        }
    }

    fn seed_id(self) -> u64 {
        match self {
            Self::RotatedEllipsoid => 101,
            Self::RotatedBentCigar => 202,
            Self::RotatedRosenbrock => 303,
            Self::RotatedRastrigin => 404,
            Self::RotatedGriewank => 505,
            Self::RotatedSchwefel => 606,
            Self::BoundaryRotatedEllipsoid => 707,
            Self::PlateauRotatedEllipsoid => 808,
        }
    }
}

struct BenchmarkSpec {
    kind: FuncKind,
    dim: usize,
    bounds: (f64, f64),
    shift: Vec<f64>,
    /// Row-major orthogonal rotation matrix `M` (`dim x dim`).
    rot: Vec<f64>,
    f_opt: f64,
}

impl BenchmarkSpec {
    fn new(kind: FuncKind, dim: usize) -> Self {
        let mut rng = StdRng::seed_from_u64(
            kind.seed_id() ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let bounds = kind.bounds();

        let shift: Vec<f64> = match kind {
            FuncKind::BoundaryRotatedEllipsoid => (0..dim)
                .map(|i| if i % 2 == 0 { 98.0 } else { -98.0 })
                .collect(),
            _ => {
                let half_range = 0.4 * bounds.1;
                (0..dim)
                    .map(|_| rng.random_range(-half_range..half_range))
                    .collect()
            }
        };

        let rot = random_orthogonal_matrix(dim, &mut rng);

        let mut spec = Self {
            kind,
            dim,
            bounds,
            shift,
            rot,
            f_opt: 0.0,
        };
        spec.f_opt = spec.eval_raw(&spec.shift);
        spec
    }

    fn verify_sanity(&self) {
        for i in 0..self.dim {
            for j in i..self.dim {
                let mut dot = 0.0;
                for k in 0..self.dim {
                    dot += self.rot[k * self.dim + i] * self.rot[k * self.dim + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "rotation matrix not orthogonal for {}: ({i},{j}) dot={dot}",
                    self.kind.name()
                );
            }
        }
        let err_at_opt = (self.eval_raw(&self.shift) - self.f_opt).abs();
        assert!(
            err_at_opt < 1e-10,
            "non-zero optimal error for {}: {err_at_opt}",
            self.kind.name()
        );
        if self.kind == FuncKind::RotatedRastrigin {
            assert!((self.f_opt - 1000.0).abs() < 1e-10);
        }
    }

    fn rotate_shifted(&self, x: &[f64], out: &mut [f64]) {
        for (row, z_i) in out.iter_mut().take(self.dim).enumerate() {
            let base = row * self.dim;
            let mut acc = 0.0;
            for col in 0..self.dim {
                acc += self.rot[base + col] * (x[col] - self.shift[col]);
            }
            *z_i = acc;
        }
    }

    fn eval_raw(&self, x: &[f64]) -> f64 {
        let mut stack_buf = [0.0_f64; 64];
        let mut heap_buf;
        let z: &mut [f64] = if self.dim <= 64 {
            &mut stack_buf[..self.dim]
        } else {
            heap_buf = vec![0.0; self.dim];
            &mut heap_buf
        };
        self.rotate_shifted(x, z);
        let d = self.dim as f64;
        match self.kind {
            FuncKind::RotatedEllipsoid => {
                let denom = (self.dim - 1).max(1) as f64;
                z.iter()
                    .enumerate()
                    .map(|(i, &zi)| 1e6_f64.powf(i as f64 / denom) * zi * zi)
                    .sum()
            }
            FuncKind::RotatedBentCigar => {
                let tail: f64 = z[1..].iter().map(|&zi| zi * zi).sum();
                z[0] * z[0] + 1e6 * tail
            }
            FuncKind::RotatedRosenbrock => {
                let mut sum = 0.0;
                for i in 0..self.dim - 1 {
                    let zi = z[i] + 1.0;
                    let z_next = z[i + 1] + 1.0;
                    let t1 = zi * zi - z_next;
                    let t2 = zi - 1.0;
                    sum += 100.0 * t1 * t1 + t2 * t2;
                }
                sum
            }
            FuncKind::RotatedRastrigin => {
                let core: f64 = z
                    .iter()
                    .map(|&zi| zi * zi - 10.0 * (2.0 * PI * zi).cos() + 10.0)
                    .sum();
                1000.0 + core
            }
            FuncKind::RotatedGriewank => {
                let mut sum = 0.0;
                let mut prod = 1.0;
                for (i, &zi) in z.iter().enumerate() {
                    let scaled = 6.0 * zi;
                    sum += scaled * scaled / 4000.0;
                    prod *= (scaled / ((i + 1) as f64).sqrt()).cos();
                }
                1.0 + sum - prod
            }
            FuncKind::RotatedSchwefel => {
                let mut sum = 0.0;
                for &zi in z.iter() {
                    let s = 5.0 * zi + 420.968_746_227_503_6;
                    if s > 500.0 {
                        let m = 500.0 - (s % 500.0);
                        sum += m * m.abs().sqrt().sin() - (s - 500.0).powi(2) / (10_000.0 * d);
                    } else if s < -500.0 {
                        let m = (s.abs() % 500.0) - 500.0;
                        sum += m * m.abs().sqrt().sin() - (s + 500.0).powi(2) / (10_000.0 * d);
                    } else {
                        sum += s * s.abs().sqrt().sin();
                    }
                }
                418.982_887_272_433_9 * d - sum
            }
            FuncKind::BoundaryRotatedEllipsoid => {
                let denom = (self.dim - 1).max(1) as f64;
                z.iter()
                    .enumerate()
                    .map(|(i, &zi)| 1e4_f64.powf(i as f64 / denom) * zi * zi)
                    .sum()
            }
            FuncKind::PlateauRotatedEllipsoid => {
                let denom = (self.dim - 1).max(1) as f64;
                let r2: f64 = z
                    .iter()
                    .enumerate()
                    .map(|(i, &zi)| 100.0_f64.powf(i as f64 / denom) * zi * zi)
                    .sum();
                if r2 > 1.0 {
                    (r2 * 2.0).floor() / 2.0
                } else {
                    r2
                }
            }
        }
    }
}

fn random_orthogonal_matrix(dim: usize, rng: &mut StdRng) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = (0..dim)
        .map(|_| {
            (0..dim)
                .map(|_| rng.sample::<f64, _>(StandardNormal))
                .collect()
        })
        .collect();

    // Modified Gram-Schmidt orthonormalization.
    for i in 0..dim {
        for j in 0..i {
            let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(a, b)| a * b).sum();
            for k in 0..dim {
                cols[i][k] -= dot * cols[j][k];
            }
        }
        let norm: f64 = cols[i].iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for x in &mut cols[i] {
                *x /= norm;
            }
        }
    }

    let mut mat = vec![0.0; dim * dim];
    for col in 0..dim {
        for row in 0..dim {
            mat[row * dim + col] = cols[col][row];
        }
    }
    mat
}

struct TrackedProblem<'a> {
    spec: &'a BenchmarkSpec,
    max_fe: usize,
    checkpoints: [usize; 4],
    eval_count: AtomicUsize,
    ckpt_best: [AtomicU64; 4],
}

impl<'a> TrackedProblem<'a> {
    fn new(spec: &'a BenchmarkSpec, max_fe: usize) -> Self {
        Self {
            spec,
            max_fe,
            checkpoints: [max_fe / 10, max_fe * 3 / 10, max_fe / 2, max_fe],
            eval_count: AtomicUsize::new(0),
            ckpt_best: [
                AtomicU64::new(f64::INFINITY.to_bits()),
                AtomicU64::new(f64::INFINITY.to_bits()),
                AtomicU64::new(f64::INFINITY.to_bits()),
                AtomicU64::new(f64::INFINITY.to_bits()),
            ],
        }
    }

    fn errors(&self) -> [f64; 4] {
        // CEC convention: errors below 1e-8 are treated as 0 so numerically
        // meaningless differences (e.g. 1e-26 vs 3e-26) do not count as wins.
        let threshold = |e: f64| if e < 1e-8 { 0.0 } else { e };
        [
            threshold(f64::from_bits(self.ckpt_best[0].load(Ordering::Relaxed))),
            threshold(f64::from_bits(self.ckpt_best[1].load(Ordering::Relaxed))),
            threshold(f64::from_bits(self.ckpt_best[2].load(Ordering::Relaxed))),
            threshold(f64::from_bits(self.ckpt_best[3].load(Ordering::Relaxed))),
        ]
    }
}

#[inline]
fn atomic_min_f64(slot: &AtomicU64, value: f64) {
    let mut current_bits = slot.load(Ordering::Relaxed);
    loop {
        let current = f64::from_bits(current_bits);
        if value >= current {
            break;
        }
        match slot.compare_exchange_weak(
            current_bits,
            value.to_bits(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(observed) => current_bits = observed,
        }
    }
}

impl Problem for TrackedProblem<'_> {
    fn dimension(&self) -> usize {
        self.spec.dim
    }

    fn get_bounds(&self, _index: usize) -> (f64, f64) {
        self.spec.bounds
    }

    fn evaluate(&self, genome: &[f64]) -> f64 {
        let raw = self.spec.eval_raw(genome);
        let err = (raw - self.spec.f_opt).max(0.0);
        let n = self.eval_count.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= self.max_fe {
            for (k, &limit) in self.checkpoints.iter().enumerate() {
                if n <= limit {
                    atomic_min_f64(&self.ckpt_best[k], err);
                }
            }
        }
        raw
    }
}

#[derive(Clone)]
struct Variant {
    name: String,
    mode: ExecutionMode,
    strategies: Strategies,
}

impl Variant {
    fn new(name: &str, mode: ExecutionMode, strategies: Strategies) -> Self {
        Self {
            name: name.to_string(),
            mode,
            strategies,
        }
    }

    fn is_serial(&self) -> bool {
        matches!(self.mode, ExecutionMode::SteadyState)
    }

    fn run(&self, problem: &TrackedProblem<'_>, max_fe: usize, seed: u64) -> [f64; 4] {
        Lsrtde::new(problem)
            .with_max_evaluations(max_fe)
            .with_seed(seed)
            .with_execution_mode(self.mode)
            .with_strategies(self.strategies)
            .run()
            .expect("benchmark run must succeed");
        problem.errors()
    }
}

struct SummaryStats {
    median: f64,
    mean: f64,
    std_dev: f64,
    ckpt_medians: [f64; 4],
}

fn median_of(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn summarize(runs: &[[f64; 4]]) -> SummaryStats {
    let n = runs.len() as f64;
    let mut ckpt_medians = [0.0; 4];
    for (k, med_out) in ckpt_medians.iter_mut().enumerate() {
        *med_out = median_of(runs.iter().map(|r| r[k]).collect());
    }
    let finals: Vec<f64> = runs.iter().map(|r| r[3]).collect();
    let mean = finals.iter().sum::<f64>() / n;
    let var = if runs.len() > 1 {
        finals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    SummaryStats {
        median: ckpt_medians[3],
        mean,
        std_dev: var.sqrt(),
        ckpt_medians,
    }
}

fn erfc_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 approximation (max error ~1.5e-7).
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

fn two_sided_p(z: f64) -> f64 {
    erfc_approx(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

/// Assigns average ranks (1-based) with exact-equality tie groups.
/// Returns ranks and the tie correction term `sum(t^3 - t)`.
fn average_ranks(values: &[f64]) -> (Vec<f64>, f64) {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut ranks = vec![0.0; values.len()];
    let mut tie_term = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && values[order[j]] == values[order[i]] {
            j += 1;
        }
        let t = (j - i) as f64;
        let avg = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg;
        }
        tie_term += t * t * t - t;
        i = j;
    }
    (ranks, tie_term)
}

/// Wilcoxon rank-sum (Mann-Whitney U) test for independent samples.
/// Verdict: '+' candidate significantly lower error, '-' baseline better.
fn wilcoxon_rank_sum(baseline: &[f64], candidate: &[f64]) -> (f64, char) {
    let n1 = baseline.len() as f64;
    let n2 = candidate.len() as f64;
    let combined: Vec<f64> = baseline.iter().chain(candidate.iter()).copied().collect();
    let (ranks, tie_term) = average_ranks(&combined);
    let n = n1 + n2;
    let var = n1 * n2 / 12.0 * ((n + 1.0) - tie_term / (n * (n - 1.0)));
    if var <= 0.0 {
        return (1.0, '=');
    }
    let r_cand: f64 = ranks[baseline.len()..].iter().sum();
    let u_cand = r_cand - n2 * (n2 + 1.0) / 2.0;
    let mean_u = n1 * n2 / 2.0;
    let z = ((u_cand - mean_u).abs() - 0.5).max(0.0) / var.sqrt();
    let p = two_sided_p(z);
    let verdict = if p < 0.05 {
        if u_cand < mean_u { '+' } else { '-' }
    } else {
        '='
    };
    (p, verdict)
}

/// Wilcoxon signed-rank test over paired values (here: per-function medians).
fn wilcoxon_signed_rank(baseline: &[f64], candidate: &[f64]) -> (f64, char) {
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(candidate)
        .map(|(b, c)| c - b)
        .filter(|d| *d != 0.0)
        .collect();
    let n = diffs.len() as f64;
    if diffs.len() < 5 {
        return (1.0, '=');
    }
    let abs: Vec<f64> = diffs.iter().map(|d| d.abs()).collect();
    let (ranks, tie_term) = average_ranks(&abs);
    let w_plus: f64 = ranks
        .iter()
        .zip(&diffs)
        .filter(|(_, d)| **d < 0.0)
        .map(|(r, _)| r)
        .sum();
    let w_minus: f64 = ranks
        .iter()
        .zip(&diffs)
        .filter(|(_, d)| **d > 0.0)
        .map(|(r, _)| r)
        .sum();
    let mean_w = n * (n + 1.0) / 4.0;
    let var_w = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_term / 48.0;
    if var_w <= 0.0 {
        return (1.0, '=');
    }
    let z = ((w_plus.min(w_minus) - mean_w).abs() - 0.5).max(0.0) / var_w.sqrt();
    let p = two_sided_p(z);
    let verdict = if p < 0.05 {
        if w_plus > w_minus { '+' } else { '-' }
    } else {
        '='
    };
    (p, verdict)
}

fn run_variant_on_spec(
    variant: &Variant,
    spec: &BenchmarkSpec,
    max_fe: usize,
    seeds: usize,
) -> Vec<[f64; 4]> {
    let one = |seed_idx: usize| {
        let tracked = TrackedProblem::new(spec, max_fe);
        variant.run(&tracked, max_fe, 10_000 + seed_idx as u64)
    };
    if variant.is_serial() {
        (0..seeds).into_par_iter().map(one).collect()
    } else {
        (0..seeds).map(one).collect()
    }
}

struct CandidateTally {
    wins: usize,
    ties: usize,
    losses: usize,
    mid: [usize; 3],
    base_medians: Vec<f64>,
    cand_medians: Vec<f64>,
    rank_base: f64,
    rank_cand: f64,
}

fn rank_pair(a: f64, b: f64) -> (f64, f64) {
    if a == b {
        (1.5, 1.5)
    } else if a < b {
        (1.0, 2.0)
    } else {
        (2.0, 1.0)
    }
}

fn run_matrix(base: &Variant, candidates: &[Variant], dims: &[usize], seeds: usize) {
    println!(
        "\n=== Ablation matrix: baseline `{}` vs {} candidate(s) (seeds={seeds}, MaxFE=10000*D, errors < 1e-8 -> 0) ===",
        base.name,
        candidates.len()
    );
    let mut tallies: Vec<CandidateTally> = candidates
        .iter()
        .map(|_| CandidateTally {
            wins: 0,
            ties: 0,
            losses: 0,
            mid: [0; 3],
            base_medians: Vec::new(),
            cand_medians: Vec::new(),
            rank_base: 0.0,
            rank_cand: 0.0,
        })
        .collect();

    for &dim in dims {
        let max_fe = 10_000 * dim;
        let t_dim = Instant::now();
        println!("\n--- D = {dim} (MaxFE = {max_fe}) ---");
        println!(
            "{:<18} | {:<22} | {:>27} | {:>27} | {:<11} | ckpt medians 10/30/50/100% (cand)",
            "Function", "Candidate", "base med (mean±std)", "cand med (mean±std)", "rank-sum"
        );

        for kind in FuncKind::ALL {
            let spec = BenchmarkSpec::new(kind, dim);
            spec.verify_sanity();
            let base_runs = run_variant_on_spec(base, &spec, max_fe, seeds);
            let base_stats = summarize(&base_runs);
            let base_finals: Vec<f64> = base_runs.iter().map(|r| r[3]).collect();

            for (cand, tally) in candidates.iter().zip(tallies.iter_mut()) {
                let cand_runs = run_variant_on_spec(cand, &spec, max_fe, seeds);
                let cand_stats = summarize(&cand_runs);
                let cand_finals: Vec<f64> = cand_runs.iter().map(|r| r[3]).collect();
                let (p, verdict) = wilcoxon_rank_sum(&base_finals, &cand_finals);
                match verdict {
                    '+' => tally.wins += 1,
                    '-' => tally.losses += 1,
                    _ => tally.ties += 1,
                }
                let base_mid: Vec<f64> = base_runs.iter().map(|r| r[2]).collect();
                let cand_mid: Vec<f64> = cand_runs.iter().map(|r| r[2]).collect();
                match wilcoxon_rank_sum(&base_mid, &cand_mid).1 {
                    '+' => tally.mid[0] += 1,
                    '-' => tally.mid[2] += 1,
                    _ => tally.mid[1] += 1,
                }
                tally.base_medians.push(base_stats.median);
                tally.cand_medians.push(cand_stats.median);
                let (rb, rc) = rank_pair(base_stats.mean, cand_stats.mean);
                tally.rank_base += rb;
                tally.rank_cand += rc;

                println!(
                    "{:<18} | {:<22} | {:9.3e} ({:8.2e}±{:7.1e}) | {:9.3e} ({:8.2e}±{:7.1e}) | p={:.3} [{}] | {:.2e}/{:.2e}/{:.2e}/{:.2e}",
                    kind.name(),
                    cand.name,
                    base_stats.median,
                    base_stats.mean,
                    base_stats.std_dev,
                    cand_stats.median,
                    cand_stats.mean,
                    cand_stats.std_dev,
                    p,
                    verdict,
                    cand_stats.ckpt_medians[0],
                    cand_stats.ckpt_medians[1],
                    cand_stats.ckpt_medians[2],
                    cand_stats.ckpt_medians[3],
                );
            }
        }
        println!("D={dim} elapsed: {:.1}s", t_dim.elapsed().as_secs_f64());
    }

    println!("\n=== Summary vs `{}` ===", base.name);
    println!(
        "{:<22} | W/T/L final (rank-sum) | W/T/L @50% budget | avg rank by mean (base, cand) | signed-rank over function medians",
        "Candidate"
    );
    for (cand, tally) in candidates.iter().zip(&tallies) {
        let count = tally.base_medians.len() as f64;
        let (p, verdict) = wilcoxon_signed_rank(&tally.base_medians, &tally.cand_medians);
        println!(
            "{:<22} | {:>2}/{:>2}/{:>2}               | {:>2}/{:>2}/{:>2}          | ({:.3}, {:.3})                | p={:.3} [{}]",
            cand.name,
            tally.wins,
            tally.ties,
            tally.losses,
            tally.mid[0],
            tally.mid[1],
            tally.mid[2],
            tally.rank_base / count,
            tally.rank_cand / count,
            p,
            verdict
        );
    }
}

fn parse_args() -> (String, Vec<usize>, usize, Vec<String>) {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut mode = String::from("step1");
    let mut dims = vec![10, 30];
    let mut seeds = 25usize;
    let mut only = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dims" if i + 1 < args.len() => {
                dims = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                i += 2;
            }
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].parse::<usize>().unwrap_or(25);
                i += 2;
            }
            "--only" if i + 1 < args.len() => {
                only = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--bench" => i += 1,
            other if !other.starts_with("--") => {
                mode = other.to_string();
                i += 1;
            }
            _ => i += 1,
        }
    }
    (mode, dims, seeds, only)
}

fn with(f: impl FnOnce(&mut Strategies)) -> Strategies {
    let mut s = Strategies::canonical();
    f(&mut s);
    s
}

fn filter_variants(cands: Vec<Variant>, only: &[String]) -> Vec<Variant> {
    if only.is_empty() {
        return cands;
    }
    cands
        .into_iter()
        .filter(|v| {
            let name = v.name.to_ascii_lowercase();
            only.iter().any(|needle| name.contains(needle))
        })
        .collect()
}

fn single_factor_variants(mode: ExecutionMode) -> Vec<Variant> {
    vec![
        Variant::new(
            "+Eigen",
            mode,
            with(|s| s.crossover = CrossoverSpace::Eigen),
        ),
        Variant::new(
            "+Midpoint",
            mode,
            with(|s| s.boundary = BoundaryHandling::Midpoint),
        ),
        Variant::new(
            "+AdaptiveBound",
            mode,
            with(|s| s.boundary = BoundaryHandling::Adaptive),
        ),
        Variant::new(
            "+HeavyTail",
            mode,
            with(|s| s.perturbation = StagnationPerturbation::HeavyTail),
        ),
        Variant::new(
            "+NLPSR",
            mode,
            with(|s| s.reduction = PopulationReduction::NonLinear),
        ),
        Variant::new(
            "+MTS-LS1",
            mode,
            with(|s| s.local_search = LocalSearch::Mts),
        ),
    ]
}

fn combo_variants(mode: ExecutionMode) -> Vec<Variant> {
    vec![
        Variant::new(
            "+Midpoint+MTS",
            mode,
            with(|s| {
                s.boundary = BoundaryHandling::Midpoint;
                s.local_search = LocalSearch::Mts;
            }),
        ),
        Variant::new(
            "+AdaptiveBound+MTS",
            mode,
            with(|s| {
                s.boundary = BoundaryHandling::Adaptive;
                s.local_search = LocalSearch::Mts;
            }),
        ),
        Variant::new(
            "+Eigen+MTS",
            mode,
            with(|s| {
                s.crossover = CrossoverSpace::Eigen;
                s.local_search = LocalSearch::Mts;
            }),
        ),
        Variant::new(
            "+Eigen+Midpoint+MTS",
            mode,
            with(|s| {
                s.crossover = CrossoverSpace::Eigen;
                s.boundary = BoundaryHandling::Midpoint;
                s.local_search = LocalSearch::Mts;
            }),
        ),
        Variant::new(
            "+Eigen+AdaptiveBound+MTS",
            mode,
            with(|s| {
                s.crossover = CrossoverSpace::Eigen;
                s.boundary = BoundaryHandling::Adaptive;
                s.local_search = LocalSearch::Mts;
            }),
        ),
    ]
}

fn main() {
    let (mode, dims, seeds, only) = parse_args();
    let std = Strategies::canonical();
    let steady = Variant::new("SteadyState(base)", ExecutionMode::SteadyState, std);
    let batch = Variant::new("Batch(base)", ExecutionMode::Batch, std);

    match mode.as_str() {
        "step1" => {
            let cands = filter_variants(
                vec![
                    Variant::new("MiniBatch(8)", ExecutionMode::MiniBatch(8), std),
                    steady,
                ],
                &only,
            );
            run_matrix(&batch, &cands, &dims, seeds);
        }
        "step3" => {
            let cands = filter_variants(single_factor_variants(ExecutionMode::SteadyState), &only);
            run_matrix(&steady, &cands, &dims, seeds);
        }
        "step3-refined" => {
            let cands = filter_variants(
                vec![
                    Variant::new(
                        "+Eigen",
                        ExecutionMode::SteadyState,
                        with(|s| s.crossover = CrossoverSpace::Eigen),
                    ),
                    Variant::new(
                        "+Midpoint",
                        ExecutionMode::SteadyState,
                        with(|s| s.boundary = BoundaryHandling::Midpoint),
                    ),
                    Variant::new(
                        "+AdaptiveBound",
                        ExecutionMode::SteadyState,
                        with(|s| s.boundary = BoundaryHandling::Adaptive),
                    ),
                    Variant::new(
                        "+HeavyTail",
                        ExecutionMode::SteadyState,
                        with(|s| s.perturbation = StagnationPerturbation::HeavyTail),
                    ),
                    Variant::new(
                        "+MTS-LS1",
                        ExecutionMode::SteadyState,
                        with(|s| s.local_search = LocalSearch::Mts),
                    ),
                ],
                &only,
            );
            run_matrix(&steady, &cands, &dims, seeds);
        }
        "step3-batch" => {
            let cands = filter_variants(single_factor_variants(ExecutionMode::Batch), &only);
            run_matrix(&batch, &cands, &dims, seeds);
        }
        "step4-combo" => {
            let cands = filter_variants(combo_variants(ExecutionMode::SteadyState), &only);
            run_matrix(&steady, &cands, &dims, seeds);
        }
        "step4-batch" => {
            let cands = filter_variants(combo_variants(ExecutionMode::Batch), &only);
            run_matrix(&batch, &cands, &dims, seeds);
        }
        other => {
            eprintln!(
                "Unknown mode `{other}`. Supported: step1, step3, step3-refined, step3-batch, step4-combo, step4-batch"
            );
            std::process::exit(1);
        }
    }
}
