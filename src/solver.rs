use std::ffi::c_void;

use rayon::prelude::*;

use crate::config::{
    BoundaryHandling, CrossoverSpace, ExecutionMode, LocalSearch, LsrtdeError, MIN_POPULATION_SIZE,
    PopulationReduction, Problem, RunSettings, Solution, StagnationPerturbation, ValidatedConfig,
};
use crate::ffi;

const SIGMA_F: f64 = 0.02;
const SIGMA_CR: f64 = 0.05;
/// Per-trial probability of eigen-coordinate crossover (within the commonly
/// used 0.3-0.4 range; not tuned per function).
const EIGEN_PROBABILITY: f64 = 0.4;
/// Generations without global-best improvement before a perturbation fires.
const STAGNATION_GENERATIONS: usize = 30;
/// Fraction of the budget after which the one-shot local search is triggered.
const LOCAL_SEARCH_TRIGGER: f64 = 0.85;
/// Fraction of the total budget available to the local search.
const LOCAL_SEARCH_BUDGET_FRACTION: f64 = 0.05;

/// Fast non-cryptographic PRNG (`Xoshiro256++` seeded via `SplitMix64`) with a
/// cached Marsaglia polar normal variate.
struct FastRng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl FastRng {
    #[inline]
    fn splitmix64(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn seed_from_u64(mut seed: u64) -> Self {
        let s0 = Self::splitmix64(&mut seed);
        let s1 = Self::splitmix64(&mut seed);
        let s2 = Self::splitmix64(&mut seed);
        let s3 = Self::splitmix64(&mut seed);
        Self {
            s: [s0, s1, s2, s3],
            spare_normal: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Unbiased Lemire fast-range integer in `0..bound` (`bound > 0`).
    #[inline]
    fn gen_index(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }

    #[inline]
    fn gen_bool(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    #[inline]
    fn gen_uniform(&mut self, lower: f64, width: f64, upper: f64) -> f64 {
        let x = lower + self.next_f64() * width;
        if x < upper { x } else { lower }
    }

    #[inline]
    fn gen_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let r2 = u * u + v * v;
            if r2 > 0.0 && r2 < 1.0 {
                let factor = (-2.0 * r2.ln() / r2).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    #[inline]
    fn gen_cauchy(&mut self) -> f64 {
        let u = loop {
            let u = self.next_f64();
            if u > 0.0 {
                break u;
            }
        };
        (std::f64::consts::PI * (u - 0.5)).tan()
    }

    /// Exact $O(1)$ inverse-CDF sampler for exponential rank weights
    /// `w_i = exp(-3 * i / n_inds)`, `i in 0..n_inds`, with zero allocations.
    #[inline]
    fn sample_rank_exp(&mut self, n_inds: usize, exp_neg3_complement: f64) -> usize {
        let u = self.next_f64();
        let inside = (1.0 - u * exp_neg3_complement).max(f64::MIN_POSITIVE);
        let idx = ((-(n_inds as f64) / 3.0 * inside.ln()).max(0.0)).floor() as usize;
        idx.min(n_inds - 1)
    }
}

/// Contiguous Structure-of-Arrays population buffer avoiding per-individual
/// heap allocations and pointer chasing.
#[derive(Clone, Debug)]
struct FlatPop {
    genomes: Vec<f64>,
    fitness: Vec<f64>,
    n_vars: usize,
}

impl FlatPop {
    fn with_capacity(cap_inds: usize, n_vars: usize) -> Self {
        Self {
            genomes: Vec::with_capacity(cap_inds * n_vars),
            fitness: Vec::with_capacity(cap_inds),
            n_vars,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.fitness.len()
    }

    #[inline]
    fn clear(&mut self) {
        self.genomes.clear();
        self.fitness.clear();
    }

    #[inline]
    fn resize_uninit(&mut self, count: usize) {
        self.genomes.resize(count * self.n_vars, 0.0);
        self.fitness.resize(count, f64::INFINITY);
    }

    #[inline]
    fn row(&self, idx: usize) -> &[f64] {
        let start = idx * self.n_vars;
        &self.genomes[start..start + self.n_vars]
    }

    #[inline]
    fn row_mut(&mut self, idx: usize) -> &mut [f64] {
        let start = idx * self.n_vars;
        &mut self.genomes[start..start + self.n_vars]
    }

    #[inline]
    fn push(&mut self, genome: &[f64], fit: f64) {
        self.genomes.extend_from_slice(genome);
        self.fitness.push(fit);
    }

    #[inline]
    fn replace(&mut self, idx: usize, genome: &[f64], fit: f64) {
        self.row_mut(idx).copy_from_slice(genome);
        self.fitness[idx] = fit;
    }

    #[inline]
    fn swap_rows(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.fitness.swap(a, b);
        let n = self.n_vars;
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let (left, right) = self.genomes.split_at_mut(hi * n);
        left[lo * n..(lo + 1) * n].swap_with_slice(&mut right[..n]);
    }
}

pub(crate) trait CandidateEvaluator {
    type Error;

    fn evaluate_flat(
        &mut self,
        points: &[f64],
        fitness_out: &mut [f64],
        n_vars: usize,
    ) -> Result<(), Self::Error>;

    /// Allows native Rust problems to fuse trial generation and evaluation into
    /// a single Rayon pass cleanly when running multi-item chunks.
    fn as_native_problem(&self) -> Option<&dyn Problem> {
        None
    }

    fn map_nonfinite_error(&self) -> Self::Error;
}

pub(crate) struct NativeEvaluator<'a, P: Problem> {
    pub problem: &'a P,
}

impl<P: Problem> CandidateEvaluator for NativeEvaluator<'_, P> {
    type Error = LsrtdeError;

    fn evaluate_flat(
        &mut self,
        points: &[f64],
        fitness_out: &mut [f64],
        n_vars: usize,
    ) -> Result<(), Self::Error> {
        if fitness_out.len() <= 1 {
            for (genome, out) in points.chunks_exact(n_vars).zip(fitness_out.iter_mut()) {
                let fitness = self.problem.evaluate(genome);
                if !fitness.is_finite() {
                    return Err(LsrtdeError::NonFiniteFitness);
                }
                *out = fitness;
            }
            return Ok(());
        }

        points
            .par_chunks_exact(n_vars)
            .zip(fitness_out.par_iter_mut())
            .try_for_each(|(genome, out)| {
                let fitness = self.problem.evaluate(genome);
                if !fitness.is_finite() {
                    return Err(LsrtdeError::NonFiniteFitness);
                }
                *out = fitness;
                Ok(())
            })
    }

    fn as_native_problem(&self) -> Option<&dyn Problem> {
        Some(self.problem)
    }

    fn map_nonfinite_error(&self) -> Self::Error {
        LsrtdeError::NonFiniteFitness
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FfiEvaluationError {
    Callback,
    NonFiniteFitness,
}

pub(crate) struct FfiEvaluator {
    pub callback: ffi::LsrtdeEvaluateBatchFn,
    pub user_data: *mut c_void,
}

impl CandidateEvaluator for FfiEvaluator {
    type Error = FfiEvaluationError;

    fn evaluate_flat(
        &mut self,
        points: &[f64],
        fitness_out: &mut [f64],
        n_vars: usize,
    ) -> Result<(), Self::Error> {
        if fitness_out.is_empty() {
            return Ok(());
        }

        let status = unsafe {
            (self.callback)(
                points.as_ptr(),
                fitness_out.len(),
                n_vars,
                fitness_out.as_mut_ptr(),
                self.user_data,
            )
        };

        if status != ffi::LSRTDE_OK {
            return Err(FfiEvaluationError::Callback);
        }

        for &fitness in fitness_out.iter() {
            if !fitness.is_finite() {
                return Err(FfiEvaluationError::NonFiniteFitness);
            }
        }

        Ok(())
    }

    fn map_nonfinite_error(&self) -> Self::Error {
        FfiEvaluationError::NonFiniteFitness
    }
}

fn compute_improvement_weights_into(improvements: &[(f64, f64)], out: &mut Vec<f64>) -> bool {
    out.clear();
    if improvements.is_empty() {
        return false;
    }

    let mut max_raw_delta = 0.0_f64;
    let mut overflowed = false;

    for &(parent, trial) in improvements {
        let delta = (parent - trial).abs();
        if delta.is_finite() {
            if delta > max_raw_delta {
                max_raw_delta = delta;
            }
            out.push(delta);
        } else {
            overflowed = true;
            break;
        }
    }

    if !overflowed {
        if max_raw_delta == 0.0 {
            out.clear();
            return false;
        }
        let inv_max = 1.0 / max_raw_delta;
        for w in out.iter_mut() {
            *w *= inv_max;
        }
    } else {
        out.clear();
        let gen_scale = improvements
            .iter()
            .map(|&(parent, trial)| parent.abs().max(trial.abs()))
            .fold(0.0_f64, f64::max);
        if gen_scale == 0.0 {
            return false;
        }
        let inv_scale = 1.0 / gen_scale;
        let mut max_diff = 0.0_f64;
        for &(parent, trial) in improvements {
            let diff = (parent * inv_scale - trial * inv_scale).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            out.push(diff);
        }
        if max_diff == 0.0 {
            out.clear();
            return false;
        }
        let inv_max = 1.0 / max_diff;
        for w in out.iter_mut() {
            *w *= inv_max;
        }
    }

    let sum_scaled: f64 = out.iter().sum();
    if !sum_scaled.is_finite() || sum_scaled <= 0.0 {
        out.clear();
        return false;
    }

    let inv_sum = 1.0 / sum_scaled;
    for w in out.iter_mut() {
        *w *= inv_sum;
    }
    true
}

#[cfg(test)]
pub(crate) fn compute_improvement_weights(improvements: &[(f64, f64)]) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(improvements.len());
    if compute_improvement_weights_into(improvements, &mut out) {
        Some(out)
    } else {
        None
    }
}

pub(crate) fn update_memory_cr_with_scratch(
    memory_cr: &mut [f64],
    memory_iter: &mut usize,
    success_cr_list: &[f64],
    improvement_pairs: &[(f64, f64)],
    weights_scratch: &mut Vec<f64>,
) {
    if compute_improvement_weights_into(improvement_pairs, weights_scratch) {
        let mut sum_w = 0.0_f64;
        let mut sum_w_cr_sq = 0.0_f64;
        let mut sum_w_cr = 0.0_f64;

        for (&w, &cr) in weights_scratch.iter().zip(success_cr_list) {
            sum_w += w;
            sum_w_cr_sq += w * cr * cr;
            sum_w_cr += w * cr;
        }

        if sum_w > 0.0 && sum_w_cr > 1e-8 {
            let new_cr = (sum_w_cr_sq / sum_w_cr).clamp(0.0, 1.0);
            memory_cr[*memory_iter] = 0.5 * (new_cr + memory_cr[*memory_iter]);
            *memory_iter = (*memory_iter + 1) % memory_cr.len();
        }
    }
}

#[cfg(test)]
pub(crate) fn update_memory_cr(
    memory_cr: &mut [f64],
    memory_iter: &mut usize,
    success_cr_list: &[f64],
    improvement_pairs: &[(f64, f64)],
) {
    let mut scratch = Vec::with_capacity(improvement_pairs.len());
    update_memory_cr_with_scratch(
        memory_cr,
        memory_iter,
        success_cr_list,
        improvement_pairs,
        &mut scratch,
    );
}

fn sort_indices_by_fitness(fitness: &[f64], order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..fitness.len());
    order.sort_by(|&a, &b| fitness[a].total_cmp(&fitness[b]));
}

/// Atomically updates `pop[slot]` and moves `slot` within `order` (already
/// sorted ascending by `pop.fitness`) to preserve sorted order in `O(N)`.
#[inline]
fn replace_and_update_sorted(
    pop: &mut FlatPop,
    order: &mut [usize],
    slot: usize,
    genome: &[f64],
    new_fit: f64,
) {
    let old_fit = pop.fitness[slot];
    // Before mutating `pop.fitness[slot]`, `order` is strictly partitioned by `old_fit`.
    let start_pos = order.partition_point(|&idx| pop.fitness[idx].total_cmp(&old_fit).is_lt());
    let old_pos = start_pos
        + order[start_pos..]
            .iter()
            .position(|&idx| idx == slot)
            .expect("slot present in order");

    pop.replace(slot, genome, new_fit);

    match new_fit.total_cmp(&old_fit) {
        std::cmp::Ordering::Equal => {}
        std::cmp::Ordering::Less => {
            let target_pos = order[..old_pos]
                .partition_point(|&idx| pop.fitness[idx].total_cmp(&new_fit).is_le());
            if target_pos < old_pos {
                order.copy_within(target_pos..old_pos, target_pos + 1);
                order[target_pos] = slot;
            }
        }
        std::cmp::Ordering::Greater => {
            let rel = order[old_pos + 1..]
                .partition_point(|&idx| pop.fitness[idx].total_cmp(&new_fit).is_lt());
            let target_pos = old_pos + rel;
            if target_pos > old_pos {
                order.copy_within(old_pos + 1..=target_pos, old_pos);
                order[target_pos] = slot;
            }
        }
    }
}

/// Orthonormal eigenvector basis storing both `B^T` (rows = eigenvectors for
/// SIMD-contiguous `project`) and `B` (rows = coordinate weights for
/// SIMD-contiguous `reconstruct`).
struct EigenBasis {
    n: usize,
    bt: Vec<f64>,
    b: Vec<f64>,
}

impl EigenBasis {
    fn new(n: usize) -> Self {
        Self {
            n,
            bt: vec![0.0; n * n],
            b: vec![0.0; n * n],
        }
    }

    /// Computes `out_a = B^T a` and `out_b = B^T b` in a single pass over `B^T`
    /// so each eigenvector row is loaded from cache once.
    #[inline]
    fn project_pair(&self, a: &[f64], b: &[f64], out_a: &mut [f64], out_b: &mut [f64]) {
        let n = self.n;
        for ((k, oa), ob) in out_a.iter_mut().enumerate().take(n).zip(out_b.iter_mut()) {
            let row = &self.bt[k * n..(k + 1) * n];
            let mut sa = 0.0;
            let mut sb = 0.0;
            for ((&bki, &ai), &bi) in row.iter().zip(a).zip(b) {
                sa += bki * ai;
                sb += bki * bi;
            }
            *oa = sa;
            *ob = sb;
        }
    }

    /// `out = B y`
    #[inline]
    fn reconstruct(&self, y: &[f64], out: &mut [f64]) {
        let n = self.n;
        for (i, o) in out.iter_mut().enumerate().take(n) {
            let row = &self.b[i * n..(i + 1) * n];
            *o = row.iter().zip(y).map(|(bik, yk)| bik * yk).sum();
        }
    }
}

struct EigenScratch {
    mean: Vec<f64>,
    centered: Vec<f64>,
    cov: Vec<f64>,
    basis: EigenBasis,
}

impl EigenScratch {
    fn new(n: usize) -> Self {
        Self {
            mean: vec![0.0; n],
            centered: vec![0.0; n],
            cov: vec![0.0; n * n],
            basis: EigenBasis::new(n),
        }
    }
}

/// Symmetric upper-triangular threshold cyclic Jacobi eigen-decomposition of
/// `a` (`n x n`). Writes transposed eigenvectors `B^T` (rows are unit
/// eigenvectors) into `bt`, allowing contiguous SIMD row rotations.
fn jacobi_eigenvectors_bt(a: &mut [f64], bt: &mut [f64], n: usize) {
    bt.fill(0.0);
    for i in 0..n {
        bt[i * n + i] = 1.0;
    }

    let inv_n2 = 1.0 / ((n * n) as f64);

    for sweep in 0..64 {
        let mut off = 0.0;
        let mut diag = 0.0;
        for p in 0..n {
            let app = a[p * n + p];
            diag += app * app;
            let row_p = &a[p * n..(p + 1) * n];
            for &apq in &row_p[(p + 1)..n] {
                off += apq * apq;
            }
        }
        if off <= 1e-22 * diag || off == 0.0 {
            break;
        }

        // Standard Rutishauser threshold on early sweeps avoids wasting rotations
        // on negligible off-diagonal entries before quadratic convergence kicks in.
        let thresh_sq = if sweep < 3 {
            0.04 * off * inv_n2
        } else {
            f64::MIN_POSITIVE * f64::MIN_POSITIVE
        };

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq * apq <= thresh_sq {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;

                for k in 0..p {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in (p + 1)..q {
                    let apk = a[p * n + k];
                    let akq = a[k * n + q];
                    a[p * n + k] = c * apk - s * akq;
                    a[k * n + q] = s * apk + c * akq;
                }
                if q + 1 < n {
                    let (head, tail) = a.split_at_mut(q * n);
                    let row_p = &mut head[p * n + (q + 1)..(p + 1) * n];
                    let row_q = &mut tail[(q + 1)..n];
                    for (apk, aqk) in row_p.iter_mut().zip(row_q.iter_mut()) {
                        let vp = *apk;
                        let vq = *aqk;
                        *apk = c * vp - s * vq;
                        *aqk = s * vp + c * vq;
                    }
                }

                // Contiguous row rotations on `B^T` (column rotations of `V`).
                let (head_b, tail_b) = bt.split_at_mut(q * n);
                let row_bp = &mut head_b[p * n..(p + 1) * n];
                let row_bq = &mut tail_b[..n];
                for (bp, bq) in row_bp.iter_mut().zip(row_bq.iter_mut()) {
                    let vp = *bp;
                    let vq = *bq;
                    *bp = c * vp - s * vq;
                    *bq = s * vp + c * vq;
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn jacobi_eigenvectors(a: &mut [f64], n: usize) -> Vec<f64> {
    let mut bt = vec![0.0; n * n];
    jacobi_eigenvectors_bt(a, &mut bt, n);
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            v[i * n + k] = bt[k * n + i];
        }
    }
    v
}

fn update_eigen_basis(
    pop: &FlatPop,
    n_inds: usize,
    n_vars: usize,
    scratch: &mut EigenScratch,
) -> bool {
    // Require strictly more samples than dimensions so the sample covariance matrix
    // has full rank; otherwise null-space eigenvectors inject arbitrary rotations.
    if n_vars < 2 || n_inds <= n_vars {
        return false;
    }

    let m = n_inds as f64;
    scratch.mean.fill(0.0);
    for idx in 0..n_inds {
        let row = pop.row(idx);
        for (mj, &xj) in scratch.mean.iter_mut().zip(row) {
            *mj += xj;
        }
    }
    let inv_m = 1.0 / m;
    for mj in &mut scratch.mean {
        *mj *= inv_m;
    }

    scratch.cov.fill(0.0);
    for idx in 0..n_inds {
        let row = pop.row(idx);
        for (cj, (&rj, &mj)) in scratch
            .centered
            .iter_mut()
            .zip(row.iter().zip(&scratch.mean))
        {
            *cj = rj - mj;
        }
        for (i, &ci) in scratch.centered.iter().enumerate() {
            let cov_tail = &mut scratch.cov[i * n_vars + i..(i + 1) * n_vars];
            for (acc, &cj) in cov_tail.iter_mut().zip(&scratch.centered[i..]) {
                *acc += ci * cj;
            }
        }
    }

    let inv_m_minus_1 = 1.0 / (m - 1.0);
    for i in 0..n_vars {
        let cov_row = &mut scratch.cov[i * n_vars..(i + 1) * n_vars];
        for entry in &mut cov_row[i..n_vars] {
            let val = *entry * inv_m_minus_1;
            if !val.is_finite() {
                return false;
            }
            *entry = val;
        }
    }

    jacobi_eigenvectors_bt(&mut scratch.cov, &mut scratch.basis.bt, n_vars);
    if scratch.basis.bt.iter().any(|x| !x.is_finite()) {
        return false;
    }

    for i in 0..n_vars {
        for k in 0..n_vars {
            scratch.basis.b[i * n_vars + k] = scratch.basis.bt[k * n_vars + i];
        }
    }
    true
}

#[inline]
fn repair_coordinate(
    val: f64,
    (lower, upper): (f64, f64),
    width: f64,
    reference: f64,
    boundary: BoundaryHandling,
    progress: f64,
    rng: &mut FastRng,
) -> f64 {
    if (lower..=upper).contains(&val) {
        return val;
    }

    let use_random = match boundary {
        BoundaryHandling::Random => true,
        BoundaryHandling::Midpoint => false,
        BoundaryHandling::Adaptive => rng.next_f64() >= progress,
    };

    if !use_random {
        let midpoint = if val < lower {
            (lower + reference) * 0.5
        } else if val > upper {
            (upper + reference) * 0.5
        } else {
            f64::NAN
        };
        if midpoint.is_finite() && (lower..=upper).contains(&midpoint) {
            return midpoint;
        }
    }

    rng.gen_uniform(lower, width, upper)
}

#[derive(Default)]
struct TrialScratch {
    mutant: Vec<f64>,
    target_e: Vec<f64>,
    mutant_e: Vec<f64>,
}

impl TrialScratch {
    #[inline]
    fn ensure_len(&mut self, n_vars: usize) {
        if self.mutant.len() < n_vars {
            self.mutant.resize(n_vars, 0.0);
            self.target_e.resize(n_vars, 0.0);
            self.mutant_e.resize(n_vars, 0.0);
        }
    }
}

struct TrialContext<'a> {
    p_size: usize,
    n_inds: usize,
    n_vars: usize,
    mean_f: f64,
    progress: f64,
    exp_neg3_complement: f64,
    boundary: BoundaryHandling,
    memory_cr: &'a [f64],
    top_pop: &'a FlatPop,
    new_pop: &'a FlatPop,
    new_order: &'a [usize],
    bounds: &'a [(f64, f64)],
    widths: &'a [f64],
    eigen: Option<&'a EigenBasis>,
}

fn generate_trial_into(
    target_idx: usize,
    ctx: &TrialContext<'_>,
    rng: &mut FastRng,
    out_genome: &mut [f64],
    scratch: &mut TrialScratch,
) -> f64 {
    let mem_idx = rng.gen_index(ctx.memory_cr.len());

    // `top_pop[0..n_inds]` is maintained sorted in ascending fitness order.
    let prand_idx = loop {
        let candidate = rng.gen_index(ctx.p_size);
        if candidate != target_idx {
            break candidate;
        }
    };

    let rand1_idx = loop {
        let rank = rng.sample_rank_exp(ctx.n_inds, ctx.exp_neg3_complement);
        let candidate = ctx.new_order[rank];
        if candidate != target_idx && candidate != prand_idx {
            break candidate;
        }
    };

    let rand2_idx = loop {
        let candidate = rng.gen_index(ctx.n_inds);
        if candidate != target_idx && candidate != prand_idx && candidate != rand1_idx {
            break candidate;
        }
    };

    let f_val = loop {
        let z = rng.gen_normal();
        let candidate = ctx.mean_f + SIGMA_F * z;
        if (0.0..=1.0).contains(&candidate) {
            break candidate;
        }
    };

    let z_cr = rng.gen_normal();
    let cr_val = (ctx.memory_cr[mem_idx] + SIGMA_CR * z_cr).clamp(0.0, 1.0);

    let n = ctx.n_vars;
    let x_target = ctx.new_pop.row(target_idx);
    let x_pbest = ctx.top_pop.row(prand_idx);
    let x_r1 = ctx.new_pop.row(rand1_idx);
    let x_r2 = ctx.top_pop.row(rand2_idx);

    let use_eigen = match ctx.eigen {
        Some(_) => rng.gen_bool(EIGEN_PROBABILITY),
        None => false,
    };

    let j_rand = rng.gen_index(n);
    let mut mutated_dims = 0usize;

    if let (true, Some(basis)) = (use_eigen, ctx.eigen) {
        scratch.ensure_len(n);
        for j in 0..n {
            scratch.mutant[j] =
                x_target[j] + f_val * (x_pbest[j] - x_target[j]) + f_val * (x_r1[j] - x_r2[j]);
        }
        basis.project_pair(
            x_target,
            &scratch.mutant,
            &mut scratch.target_e,
            &mut scratch.mutant_e,
        );
        for k in 0..n {
            if cr_val >= 1.0 || (cr_val > 0.0 && rng.gen_bool(cr_val)) || k == j_rand {
                mutated_dims += 1;
                scratch.target_e[k] = scratch.mutant_e[k];
            }
        }
        basis.reconstruct(&scratch.target_e, out_genome);
        for j in 0..n {
            out_genome[j] = repair_coordinate(
                out_genome[j],
                ctx.bounds[j],
                ctx.widths[j],
                x_target[j],
                ctx.boundary,
                ctx.progress,
                rng,
            );
        }
    } else if cr_val >= 1.0 {
        mutated_dims = n;
        for j in 0..n {
            let v = x_target[j] + f_val * (x_pbest[j] - x_target[j]) + f_val * (x_r1[j] - x_r2[j]);
            out_genome[j] = repair_coordinate(
                v,
                ctx.bounds[j],
                ctx.widths[j],
                x_target[j],
                ctx.boundary,
                ctx.progress,
                rng,
            );
        }
    } else if cr_val <= 0.0 {
        out_genome.copy_from_slice(x_target);
        mutated_dims = 1;
        let v = x_target[j_rand]
            + f_val * (x_pbest[j_rand] - x_target[j_rand])
            + f_val * (x_r1[j_rand] - x_r2[j_rand]);
        out_genome[j_rand] = repair_coordinate(
            v,
            ctx.bounds[j_rand],
            ctx.widths[j_rand],
            x_target[j_rand],
            ctx.boundary,
            ctx.progress,
            rng,
        );
    } else {
        out_genome.copy_from_slice(x_target);
        for j in 0..n {
            if rng.gen_bool(cr_val) || j == j_rand {
                mutated_dims += 1;
                let v =
                    x_target[j] + f_val * (x_pbest[j] - x_target[j]) + f_val * (x_r1[j] - x_r2[j]);
                out_genome[j] = repair_coordinate(
                    v,
                    ctx.bounds[j],
                    ctx.widths[j],
                    x_target[j],
                    ctx.boundary,
                    ctx.progress,
                    rng,
                );
            }
        }
    }

    mutated_dims as f64 / n as f64
}

struct ShrinkScratch {
    top_pop_scratch: FlatPop,
    new_pop_scratch: FlatPop,
    top_order: Vec<usize>,
    keep: Vec<bool>,
    slot_map: Vec<usize>,
}

impl ShrinkScratch {
    fn new(max_top: usize, max_new: usize, n_vars: usize) -> Self {
        Self {
            top_pop_scratch: FlatPop::with_capacity(max_top, n_vars),
            new_pop_scratch: FlatPop::with_capacity(max_new, n_vars),
            top_order: Vec::with_capacity(max_top),
            keep: Vec::with_capacity(max_new),
            slot_map: Vec::with_capacity(max_new),
        }
    }
}

fn shrink_populations(
    top_pop: &mut FlatPop,
    new_pop: &mut FlatPop,
    new_order: &mut Vec<usize>,
    front_cursor: &mut usize,
    n_inds: usize,
    n_next: usize,
    scratch: &mut ShrinkScratch,
) {
    if n_next < n_inds {
        scratch.keep.clear();
        scratch.keep.resize(n_inds, false);
        for &idx in &new_order[..n_next] {
            scratch.keep[idx] = true;
        }

        scratch.slot_map.clear();
        scratch.slot_map.resize(n_inds, 0);
        scratch.new_pop_scratch.clear();
        let mut compact_idx = 0usize;
        for old_idx in 0..n_inds {
            if scratch.keep[old_idx] {
                scratch.slot_map[old_idx] = compact_idx;
                scratch
                    .new_pop_scratch
                    .push(new_pop.row(old_idx), new_pop.fitness[old_idx]);
                compact_idx += 1;
            }
        }
        std::mem::swap(new_pop, &mut scratch.new_pop_scratch);
        *front_cursor %= n_next;

        // Remap `new_order` in place, keeping sorted fitness order in O(n_inds).
        let mut write = 0usize;
        for read in 0..n_inds {
            let old_idx = new_order[read];
            if scratch.keep[old_idx] {
                new_order[write] = scratch.slot_map[old_idx];
                write += 1;
            }
        }
        new_order.truncate(n_next);
    }

    if top_pop.len() == n_inds && n_next == n_inds {
        return;
    }

    sort_indices_by_fitness(&top_pop.fitness, &mut scratch.top_order);
    scratch.top_pop_scratch.clear();
    for &idx in &scratch.top_order[..n_next] {
        scratch
            .top_pop_scratch
            .push(top_pop.row(idx), top_pop.fitness[idx]);
    }
    std::mem::swap(top_pop, &mut scratch.top_pop_scratch);
}

#[inline]
fn target_population_size(
    reduction: PopulationReduction,
    pop_size_init: usize,
    n_inds_min: usize,
    progress: f64,
) -> f64 {
    let r = progress.clamp(0.0, 1.0);
    let fraction = match reduction {
        PopulationReduction::Linear => r,
        PopulationReduction::NonLinear => r.powf(1.0 - r),
    };
    pop_size_init as f64 + (n_inds_min as f64 - pop_size_init as f64) * fraction
}

fn population_std_into(
    pop: &FlatPop,
    count: usize,
    n_vars: usize,
    mean: &mut [f64],
    std_out: &mut [f64],
) {
    let m = count as f64;
    mean.fill(0.0);
    for idx in 0..count {
        let row = pop.row(idx);
        for (mj, &xj) in mean.iter_mut().zip(row) {
            *mj += xj;
        }
    }
    let inv_m = 1.0 / m;
    for mj in mean.iter_mut() {
        *mj *= inv_m;
    }
    std_out.fill(0.0);
    for idx in 0..count {
        let row = pop.row(idx);
        for j in 0..n_vars {
            let d = row[j] - mean[j];
            std_out[j] += d * d;
        }
    }
    for v in std_out.iter_mut() {
        *v = (*v * inv_m).sqrt();
    }
}

/// One-shot MTS-LS1 coordinate search. Writes refined solution into `best_genome`
/// and returns `(best_fitness, evaluations_used)`.
fn mts_ls1<E: CandidateEvaluator>(
    evaluator: &mut E,
    best_genome: &mut [f64],
    best_fitness: &mut f64,
    cand_genome: &mut [f64],
    initial_steps: &mut [f64],
    bounds: &[(f64, f64)],
    budget: usize,
) -> Result<usize, E::Error> {
    let n = best_genome.len();
    let mut used = 0usize;
    let mut cand_fit = [f64::INFINITY];

    'outer: while used < budget {
        let mut improved = false;
        for j in 0..n {
            let (lower, upper) = bounds[j];
            let origin = best_genome[j];

            if used >= budget {
                break 'outer;
            }
            cand_genome.copy_from_slice(best_genome);
            cand_genome[j] = (origin - initial_steps[j]).clamp(lower, upper);
            evaluator.evaluate_flat(cand_genome, &mut cand_fit, n)?;
            used += 1;
            if cand_fit[0] < *best_fitness {
                best_genome[j] = cand_genome[j];
                *best_fitness = cand_fit[0];
                improved = true;
                continue;
            }

            if used >= budget {
                break 'outer;
            }
            cand_genome[j] = (origin + 0.5 * initial_steps[j]).clamp(lower, upper);
            evaluator.evaluate_flat(cand_genome, &mut cand_fit, n)?;
            used += 1;
            if cand_fit[0] < *best_fitness {
                best_genome[j] = cand_genome[j];
                *best_fitness = cand_fit[0];
                improved = true;
            }
        }

        if !improved {
            for s in initial_steps.iter_mut() {
                *s *= 0.5;
            }
            let exhausted = initial_steps
                .iter()
                .zip(bounds)
                .all(|(s, &(lower, upper))| *s < 1e-15 * (upper - lower));
            if exhausted {
                break;
            }
        }
    }

    Ok(used)
}

pub(crate) fn run_validated_with_evaluator<E, F>(
    config: ValidatedConfig,
    settings: RunSettings,
    evaluator: &mut E,
    callback: F,
) -> Result<Solution, E::Error>
where
    E: CandidateEvaluator,
    E::Error: Send,
    F: FnMut(&Solution, usize) -> bool,
{
    run_validated_with_observer(config, settings, evaluator, callback, |_, _, _, _| {})
}

pub(crate) fn run_validated_with_observer<E, F, O>(
    config: ValidatedConfig,
    settings: RunSettings,
    evaluator: &mut E,
    mut callback: F,
    mut observer: O,
) -> Result<Solution, E::Error>
where
    E: CandidateEvaluator,
    E::Error: Send,
    F: FnMut(&Solution, usize) -> bool,
    O: FnMut(usize, usize, f64, &[f64]),
{
    let n_vars = config.n_vars;
    let max_feval = settings.max_evaluations;
    let bounds = config.bounds;
    let widths: Vec<f64> = bounds.iter().map(|&(lo, hi)| hi - lo).collect();
    let strategies = settings.strategies;

    let master_seed = settings.seed.unwrap_or_else(rand::random);
    let mut master_rng = FastRng::seed_from_u64(master_seed);

    let pop_size_init = config.pop_size_init;
    let n_inds_min = MIN_POPULATION_SIZE.min(pop_size_init);
    let mut n_inds = pop_size_init;

    // Batch keeps soft-budget semantics; chunked modes stop at the exact budget.
    let exact_budget = !matches!(settings.execution_mode, ExecutionMode::Batch);
    let exp_neg3_complement = 1.0 - (-3.0_f64).exp();

    let max_top_cap = 2 * pop_size_init + (pop_size_init / 4) + 4;
    let mut shrink_scratch = ShrinkScratch::new(max_top_cap, pop_size_init, n_vars);

    // Initialize and evaluate the starting population cleanly in contiguous memory.
    let mut init_pop = FlatPop::with_capacity(pop_size_init, n_vars);
    for _ in 0..pop_size_init {
        for j in 0..n_vars {
            let (lo, hi) = bounds[j];
            init_pop
                .genomes
                .push(master_rng.gen_uniform(lo, widths[j], hi));
        }
        init_pop.fitness.push(f64::INFINITY);
    }
    evaluator.evaluate_flat(&init_pop.genomes, &mut init_pop.fitness, n_vars)?;
    let mut nf_eval = pop_size_init;

    let mut top_pop = FlatPop::with_capacity(max_top_cap, n_vars);
    sort_indices_by_fitness(&init_pop.fitness, &mut shrink_scratch.top_order);
    for &idx in &shrink_scratch.top_order {
        top_pop.push(init_pop.row(idx), init_pop.fitness[idx]);
    }
    let mut new_pop = FlatPop::with_capacity(pop_size_init, n_vars);
    new_pop.genomes.extend_from_slice(&top_pop.genomes);
    new_pop.fitness.extend_from_slice(&top_pop.fitness);

    let mut new_order: Vec<usize> = (0..n_inds).collect();
    let mut front_cursor = 0usize;

    let mut memory_cr = vec![1.0_f64; settings.memory_size];
    let mut memory_iter = 0usize;
    let mut success_rate = 0.5_f64;

    let mut global_best_genome = top_pop.row(0).to_vec();
    let mut global_best_fitness = top_pop.fitness[0];
    let mut stagnation_gens = 0usize;
    let mut local_search_done = false;

    // Reusable per-generation and per-trial scratch buffers (zero loop allocations).
    let mut seeds_buf = Vec::<u64>::with_capacity(pop_size_init);
    let mut trial_pop = FlatPop::with_capacity(pop_size_init, n_vars);
    let mut actual_crs_buf = Vec::<f64>::with_capacity(pop_size_init);
    let mut parent_fitness_buf = Vec::<f64>::with_capacity(pop_size_init);
    let mut success_cr_list = Vec::<f64>::with_capacity(pop_size_init);
    let mut improvement_pairs = Vec::<(f64, f64)>::with_capacity(pop_size_init);
    let mut weights_scratch = Vec::<f64>::with_capacity(pop_size_init);
    let mut single_scratch = TrialScratch::default();
    let mut eigen_scratch = if strategies.crossover == CrossoverSpace::Eigen {
        Some(EigenScratch::new(n_vars))
    } else {
        None
    };

    let mut std_mean_buf = Vec::new();
    let mut std_sigma_buf = Vec::new();
    let mut worst_buf = Vec::new();
    let mut mts_steps_buf = Vec::new();
    let mut mts_cand_buf = Vec::new();
    let mut current_sol = Solution {
        genome: vec![0.0; n_vars],
        fitness: global_best_fitness,
    };

    while nf_eval < max_feval {
        debug_assert_eq!(top_pop.len(), n_inds);
        debug_assert_eq!(new_pop.len(), n_inds);
        debug_assert_eq!(new_order.len(), n_inds);
        debug_assert!(top_pop.fitness.windows(2).all(|w| w[0] <= w[1]));
        debug_assert!(
            new_order
                .windows(2)
                .all(|w| new_pop.fitness[w[0]] <= new_pop.fitness[w[1]])
        );
        current_sol.genome.copy_from_slice(&global_best_genome);
        current_sol.fitness = global_best_fitness;
        if !callback(&current_sol, nf_eval) {
            break;
        }

        let best_at_gen_start = global_best_fitness;
        let progress = (nf_eval as f64 / max_feval as f64).min(1.0);

        let p_size = ((n_inds as f64 * 0.7_f64 * (-success_rate * 7.0_f64).exp()).floor() as usize)
            .clamp(2, n_inds);

        let mean_f = 0.4_f64 + 0.25_f64 * (5.0_f64 * success_rate).tanh();

        let has_eigen = match eigen_scratch.as_mut() {
            Some(es) => update_eigen_basis(&top_pop, n_inds, n_vars, es),
            None => false,
        };
        let eigen_ref = if has_eigen {
            eigen_scratch.as_ref().map(|es| &es.basis)
        } else {
            None
        };

        let chunk_size = match settings.execution_mode {
            ExecutionMode::Batch => n_inds,
            ExecutionMode::SteadyState => 1,
            ExecutionMode::MiniBatch(c) => c.clamp(1, n_inds),
        };

        let mut strict_success_count = 0usize;
        success_cr_list.clear();
        improvement_pairs.clear();
        let mut evals_this_gen = 0usize;

        let mut start = 0usize;
        while start < n_inds {
            if exact_budget && nf_eval >= max_feval {
                break;
            }
            let mut end = (start + chunk_size).min(n_inds);
            if exact_budget {
                end = end.min(start + (max_feval - nf_eval));
            }
            let chunk_len = end - start;

            if chunk_len == 1 {
                // Zero-allocation serial steady-state path: reuse `&mut master_rng`
                // and a single pre-allocated trial buffer directly.
                trial_pop.resize_uninit(1);
                let target_idx = start;
                let ctx = TrialContext {
                    p_size,
                    n_inds,
                    n_vars,
                    mean_f,
                    progress,
                    exp_neg3_complement,
                    boundary: strategies.boundary,
                    memory_cr: &memory_cr,
                    top_pop: &top_pop,
                    new_pop: &new_pop,
                    new_order: &new_order,
                    bounds: &bounds,
                    widths: &widths,
                    eigen: eigen_ref,
                };
                let actual_cr = generate_trial_into(
                    target_idx,
                    &ctx,
                    &mut master_rng,
                    trial_pop.row_mut(0),
                    &mut single_scratch,
                );
                evaluator.evaluate_flat(&trial_pop.genomes, &mut trial_pop.fitness, n_vars)?;
                nf_eval += 1;
                evals_this_gen += 1;

                let trial_fitness = trial_pop.fitness[0];
                let parent_fitness = new_pop.fitness[target_idx];
                if trial_fitness <= parent_fitness {
                    let trial_row = trial_pop.row(0);
                    if trial_fitness < parent_fitness {
                        strict_success_count += 1;
                        success_cr_list.push(actual_cr);
                        improvement_pairs.push((parent_fitness, trial_fitness));
                        if trial_fitness < global_best_fitness {
                            global_best_fitness = trial_fitness;
                            global_best_genome.copy_from_slice(trial_row);
                        }
                    }

                    replace_and_update_sorted(
                        &mut new_pop,
                        &mut new_order,
                        front_cursor,
                        trial_row,
                        trial_fitness,
                    );
                    top_pop.push(trial_row, trial_fitness);
                    front_cursor = (front_cursor + 1) % n_inds;
                }

                start = end;
                continue;
            }

            // Multi-item chunk (`Batch` or `MiniBatch`)
            seeds_buf.clear();
            for _ in 0..chunk_len {
                seeds_buf.push(master_rng.next_u64());
            }
            trial_pop.resize_uninit(chunk_len);
            actual_crs_buf.resize(chunk_len, 0.0);
            parent_fitness_buf.clear();
            parent_fitness_buf.extend_from_slice(&new_pop.fitness[start..end]);

            {
                let ctx = TrialContext {
                    p_size,
                    n_inds,
                    n_vars,
                    mean_f,
                    progress,
                    exp_neg3_complement,
                    boundary: strategies.boundary,
                    memory_cr: &memory_cr,
                    top_pop: &top_pop,
                    new_pop: &new_pop,
                    new_order: &new_order,
                    bounds: &bounds,
                    widths: &widths,
                    eigen: eigen_ref,
                };

                if let Some(problem) = evaluator.as_native_problem() {
                    let nonfinite_err = evaluator.map_nonfinite_error();
                    let min_len = (chunk_len / rayon::current_num_threads().max(1)).max(1);
                    trial_pop
                        .genomes
                        .par_chunks_exact_mut(n_vars)
                        .zip(trial_pop.fitness.par_iter_mut())
                        .zip(actual_crs_buf.par_iter_mut())
                        .zip(seeds_buf.par_iter().copied())
                        .enumerate()
                        .with_min_len(min_len)
                        .try_for_each_init(
                            TrialScratch::default,
                            |scratch, (offset, (((genome_slot, fit_slot), cr_slot), seed))| {
                                let mut local_rng = FastRng::seed_from_u64(seed);
                                *cr_slot = generate_trial_into(
                                    start + offset,
                                    &ctx,
                                    &mut local_rng,
                                    genome_slot,
                                    scratch,
                                );
                                let fit = problem.evaluate(genome_slot);
                                if !fit.is_finite() {
                                    return Err(());
                                }
                                *fit_slot = fit;
                                Ok(())
                            },
                        )
                        .map_err(|()| nonfinite_err)?;
                } else {
                    trial_pop
                        .genomes
                        .par_chunks_exact_mut(n_vars)
                        .zip(actual_crs_buf.par_iter_mut())
                        .zip(seeds_buf.par_iter().copied())
                        .enumerate()
                        .for_each_init(
                            TrialScratch::default,
                            |scratch, (offset, ((genome_slot, cr_slot), seed))| {
                                let mut local_rng = FastRng::seed_from_u64(seed);
                                *cr_slot = generate_trial_into(
                                    start + offset,
                                    &ctx,
                                    &mut local_rng,
                                    genome_slot,
                                    scratch,
                                );
                            },
                        );
                    evaluator.evaluate_flat(&trial_pop.genomes, &mut trial_pop.fitness, n_vars)?;
                }
            }

            nf_eval += chunk_len;
            evals_this_gen += chunk_len;

            let mut chunk_had_success = false;
            for offset in 0..chunk_len {
                let trial_fitness = trial_pop.fitness[offset];
                let parent_fitness = parent_fitness_buf[offset];
                if trial_fitness <= parent_fitness {
                    let trial_row = trial_pop.row(offset);
                    if trial_fitness < parent_fitness {
                        strict_success_count += 1;
                        success_cr_list.push(actual_crs_buf[offset]);
                        improvement_pairs.push((parent_fitness, trial_fitness));
                        if trial_fitness < global_best_fitness {
                            global_best_fitness = trial_fitness;
                            global_best_genome.copy_from_slice(trial_row);
                        }
                    }
                    new_pop.replace(front_cursor, trial_row, trial_fitness);
                    front_cursor = (front_cursor + 1) % n_inds;
                    top_pop.push(trial_row, trial_fitness);
                    chunk_had_success = true;
                }
            }

            start = end;
            if chunk_had_success {
                // Keep `new_order` sorted both for any next chunk and for `shrink_populations`.
                sort_indices_by_fitness(&new_pop.fitness, &mut new_order);
            }
        }

        // Count only strict improvements (`trial < parent`) in `success_rate` so
        // flat plateaus or frequent fitness ties do not artificially inflate SR
        // toward 1.0, over-shrink `p_size`, or push `mean_f` prematurely high.
        success_rate = if evals_this_gen > 0 {
            strict_success_count as f64 / evals_this_gen as f64
        } else {
            0.0
        };

        update_memory_cr_with_scratch(
            &mut memory_cr,
            &mut memory_iter,
            &success_cr_list,
            &improvement_pairs,
            &mut weights_scratch,
        );

        if global_best_fitness < best_at_gen_start {
            stagnation_gens = 0;
        } else {
            stagnation_gens += 1;
        }

        if strategies.perturbation == StagnationPerturbation::HeavyTail
            && stagnation_gens >= STAGNATION_GENERATIONS
            && success_rate <= 0.01
        {
            stagnation_gens = 0;
            let mut count = (n_inds / 5).max(1);
            if exact_budget {
                count = count.min(max_feval.saturating_sub(nf_eval));
            }
            if count > 0 {
                std_mean_buf.resize(n_vars, 0.0);
                std_sigma_buf.resize(n_vars, 0.0);
                population_std_into(
                    &top_pop,
                    n_inds.min(top_pop.len()),
                    n_vars,
                    &mut std_mean_buf,
                    &mut std_sigma_buf,
                );
                worst_buf.clear();
                worst_buf.extend(new_order.iter().rev().take(count).copied());
                let perturb_progress = (nf_eval as f64 / max_feval as f64).min(1.0);

                trial_pop.resize_uninit(count);
                for (k, &idx) in worst_buf.iter().enumerate() {
                    // Worst-ranked individuals receive the heaviest tails:
                    // the scale grows log-linearly from 0.1x to 1.0x sigma.
                    let severity = 1.0 - k as f64 / count as f64;
                    let scale = 0.1 * 10.0_f64.powf(severity);
                    let origin = new_pop.row(idx);
                    let out = trial_pop.row_mut(k);
                    for j in 0..n_vars {
                        let step = scale * std_sigma_buf[j] * master_rng.gen_cauchy();
                        out[j] = repair_coordinate(
                            origin[j] + step,
                            bounds[j],
                            widths[j],
                            origin[j],
                            strategies.boundary,
                            perturb_progress,
                            &mut master_rng,
                        );
                    }
                }

                evaluator.evaluate_flat(&trial_pop.genomes, &mut trial_pop.fitness, n_vars)?;
                nf_eval += count;

                for (k, &idx) in worst_buf.iter().enumerate() {
                    let cand_fit = trial_pop.fitness[k];
                    let old_fit = new_pop.fitness[idx];
                    if cand_fit <= old_fit {
                        let cand_row = trial_pop.row(k);
                        if cand_fit < global_best_fitness {
                            global_best_fitness = cand_fit;
                            global_best_genome.copy_from_slice(cand_row);
                        }
                        replace_and_update_sorted(
                            &mut new_pop,
                            &mut new_order,
                            idx,
                            cand_row,
                            cand_fit,
                        );
                        top_pop.push(cand_row, cand_fit);
                    }
                }
            }
        }

        let progress_after = (nf_eval as f64 / max_feval as f64).min(1.0);
        let next_size_f = target_population_size(
            strategies.reduction,
            pop_size_init,
            n_inds_min,
            progress_after,
        );
        let n_next = (next_size_f.floor() as usize).clamp(n_inds_min, n_inds);

        shrink_populations(
            &mut top_pop,
            &mut new_pop,
            &mut new_order,
            &mut front_cursor,
            n_inds,
            n_next,
            &mut shrink_scratch,
        );
        n_inds = n_next;

        if strategies.local_search == LocalSearch::Mts
            && !local_search_done
            && progress_after >= LOCAL_SEARCH_TRIGGER
        {
            local_search_done = true;
            let budget_cap = (LOCAL_SEARCH_BUDGET_FRACTION * max_feval as f64) as usize;
            let budget = budget_cap.min(max_feval.saturating_sub(nf_eval));
            if budget > 0 {
                mts_steps_buf.clear();
                for (j, &width) in widths.iter().enumerate().take(n_vars) {
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for idx in 0..top_pop.len() {
                        let x = top_pop.row(idx)[j];
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                    let spread = 0.5 * (hi - lo);
                    mts_steps_buf.push(spread.max(1e-8 * width));
                }
                mts_cand_buf.resize(n_vars, 0.0);

                let used = mts_ls1(
                    evaluator,
                    &mut global_best_genome,
                    &mut global_best_fitness,
                    &mut mts_cand_buf,
                    &mut mts_steps_buf,
                    &bounds,
                    budget,
                )?;
                nf_eval += used;

                if top_pop.len() > 0 && global_best_fitness < top_pop.fitness[top_pop.len() - 1] {
                    let last = top_pop.len() - 1;
                    top_pop.replace(last, &global_best_genome, global_best_fitness);
                    let mut pos = last;
                    while pos > 0 && top_pop.fitness[pos] < top_pop.fitness[pos - 1] {
                        top_pop.swap_rows(pos, pos - 1);
                        pos -= 1;
                    }
                }
                if let Some(&worst_new_idx) = new_order.last()
                    && global_best_fitness < new_pop.fitness[worst_new_idx]
                {
                    replace_and_update_sorted(
                        &mut new_pop,
                        &mut new_order,
                        worst_new_idx,
                        &global_best_genome,
                        global_best_fitness,
                    );
                }
            }
        }

        observer(top_pop.len(), new_pop.len(), success_rate, &memory_cr);
    }

    Ok(Solution {
        genome: global_best_genome,
        fitness: global_best_fitness,
    })
}
