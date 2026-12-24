# l_srtde

[English](README.md) | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/language-Rust-orange.svg)](https://www.rust-lang.org/)

`l_srtde` 是 **Linear population size reduction Success RaTe-based adaptive Differential Evolution (L-SRTDE)**（带线性种群缩减的基于成功率自适应差分进化算法）的 Rust 实现，面向连续数值全局优化问题。

本实现默认采用**并行批处理评估（generational batch）**：每一代的试探向量生成与原生 Rust `Problem::evaluate` 通过 `rayon` 多线程并行执行，而在 C ABI 接口下则将候选解以 row-major 连续内存同步传递给外部回调（演化阶段按代整批传入，若触发后期默认 `MTS-LS1` 坐标精修则会以单点探测消耗至多 5% 剩余预算），从而同时兼顾 Rayon 多线程吞吐与 C / Python 等外部评估器的线程安全性。

## 特性

- 双种群协同演化机制：维护精英池 `top_pop` 与环形前沿/新解池 `new_pop`
- 基于严格成功率的缩放因子 `F` 与精英池规模 `p` 自适应调节
- 对 `new_pop` 按适应度排名指数加权采样 $x_{r_1}$，结合 `top_pop` 精英 $x_{\text{pbest}}$ 与均匀随机向量 $x_{r_2}$ 执行变异
- 基于**实际交叉维度比例** `actual_cr` 和当代统一尺度改进量权重的 Lehmer 均值历史记忆 `M_CR` 自适应
- 线性种群规模缩减（LPSR，默认初始规模 $20 \cdot D$，下限 `4`）
- 可切换执行模式（`Batch`、`SteadyState`、`MiniBatch(k)`）与模块化策略开关（默认启用经消融验证无回退的后期 `MTS-LS1` 局部精修，提供原版论文配置 `Strategies::canonical()` 及 `Eigen` / `Midpoint` / `Adaptive` 等可选项）
- 原生 Rust API 与带 `catch_unwind` 边界保护的 C ABI 动态库接口

## 安装

Rust 项目中直接使用：

```toml
[dependencies]
l_srtde = "0.2.0"
```

## Rust 快速开始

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

## 参数配置与消融策略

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

以下可切换模块与默认配置均经过 $D \in \{10, 30, 50\}$ 旋转/偏移基准测试集单变量消融（可用 `cargo bench --bench ablation -- step1` / `step3` / `step4-combo` 复现）：

- **`ExecutionMode`**：默认为 `Batch`（兼顾 Rayon 并行与 C ABI 整代同步批量回调）；`SteadyState` 逐个体即时更新 `new_pop`，在 $D = 50$ 下相对 `Batch` 取得 `4/4/0` 显著胜出（Wilcoxon signed-rank `p = 0.036`）；`MiniBatch(k)` 在分块并行与近稳态精度之间折中。
- **`LocalSearch`**：默认为 `Mts`（85% 预算后至多使用 5% 剩余预算运行一轮 `MTS-LS1` 坐标精修），在全维度与双模式下取得 `3/37/0` 零回退净增益（显著提升耦合 Rosenbrock 窄谷精度）。如需完全还原 CEC 2024 原版或避免 C 回调中的单点精修调用，可使用 `Strategies::canonical()` 或 `.with_local_search(LocalSearch::Off)`。
- **`BoundaryHandling`**：默认为原版 `Random`，可避免 `Midpoint` 在旋转 Schwefel 边界局部陷阱上的偶发早熟；对于最优解贴近边界的单峰问题，可切换为 `Midpoint`（在 $D = 50$ `F7_BoundEllipsoid` 上误差缩小约 490 倍，且 50% 预算进度节点达 `6/2/0`）或按进度平滑过渡的 `Adaptive`。
- **`CrossoverSpace`**：默认为 `Standard`（高 `CR` 下保持旋转不变性且无 $O(D^3)$ 特征分解开销）；`Eigen`（在 `top_pop.len() > dim` 时以 0.4 概率在协方差特征空间交叉）在病态线性椭球上优势显著（$D = 50$ `F1` `p = 0.003`），但在弯曲 Rosenbrock 窄谷后期精度低于标准交叉。
- **`PopulationReduction` / `StagnationPerturbation`**：默认保留 `Linear`（LPSR）与 `Off`；`NonLinear` 在 $D = 50$ 终期退化明显（`0/4/4`, `p = 0.036 [-]`），`HeavyTail` 未带来显著增益，均仅作为可选项保留。

也可以通过 callback 监控优化进度，或者提前停止：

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

## C ABI / 动态库

这个 crate 可以构建成动态库，供 C、C++、Python `ctypes` 以及其他能加载 C ABI 动态库的语言调用。

构建 release 动态库：

```bash
cargo build --release
```

构建产物在 `target/release`：

- Windows: `l_srtde.dll`
- Linux: `libl_srtde.so`
- macOS: `libl_srtde.dylib`

C 语言使用 `include/l_srtde.h`：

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

callback 收到的是 row-major 连续数组，长度为 `point_count * dim`。第 `i` 个候选解的第 `j` 个变量访问方式是：

```c
points[i * dim + j]
```

callback 需要写出 `point_count` 个有限 fitness；输入输出指针只在 callback 调用期间有效，不应保存到调用返回之后，且回调不得跨 C ABI 边界 unwind：

```c
fitness_out[i] = value;
```

返回 `0` 表示成功；返回非 `0` 会中止优化，并让 `lsrtde_minimize` 返回 `LSRTDE_CALLBACK_ERROR`。

**线程与 GIL 安全保证**：`evaluate_batch` 回调**始终**在调用 `lsrtde_minimize` 的同一线程中同步触发（不会在 `rayon` 工作线程中并发调用）。因此对需要持有 Python GIL 的 `ctypes` 回调以及单线程评估器完全安全。

编译链接示例：

```bash
# Linux/macOS
cc main.c -Iinclude -Ltarget/release -ll_srtde -o main

# Windows MSVC
cl main.c /I include target\release\l_srtde.dll.lib

# Windows MinGW gcc
gcc main.c -Iinclude target\release\l_srtde.dll -o target\release\main.exe
```

Windows 上运行时，确保 `l_srtde.dll` 在可执行文件同目录，或在 `PATH` 中。

## Python `ctypes` 示例

当前版本不是 Python 包，所以 Python 里不是 `import l_srtde`，而是用 `ctypes` 加载 Rust 编译出来的动态库。在 64 位平台上请务必显式定义 `LsrtdeConfig` 结构体及 `argtypes`/`restype`，避免指针或整数被截断：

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

C ABI 配置中的 `max_evaluations`、`memory_size` 和 `pop_size_multiplier`
如果设为 `0`，会使用 Rust 默认值（`100_000`、`5`、`20`）；`use_seed=0` 使用随机种子，非零值使用 `seed` 字段。

### C ABI 状态码说明

| 状态码 | 常量 | 说明 |
| --- | --- | --- |
| `0` | `LSRTDE_OK` | 优化成功完成。 |
| `1` | `LSRTDE_NULL_CONFIG` | `config` 指针为空。 |
| `2` | `LSRTDE_NULL_BOUNDS` | `lower_bounds` 或 `upper_bounds` 指针为空。 |
| `3` | `LSRTDE_NULL_CALLBACK` | `evaluate_batch` 回调指针为空。 |
| `4` | `LSRTDE_NULL_OUTPUT` | `best_genome_out` 或 `best_fitness_out` 输出指针为空。 |
| `5` | `LSRTDE_INVALID_DIMENSION` | `dim` 为 0。 |
| `6` | `LSRTDE_POPULATION_OVERFLOW` | `dim * pop_size_multiplier` 或 FFI 批量评估缓冲容量发生溢出。 |
| `7` | `LSRTDE_POPULATION_TOO_SMALL` | 初始种群规模（`dim * pop_size_multiplier`）小于 `4`。 |
| `8` | `LSRTDE_INVALID_BOUNDS` | 边界包含非有限值、不满足 `lower < upper` 或宽度 `upper - lower` 非有限。 |
| `9` | `LSRTDE_CALLBACK_ERROR` | `evaluate_batch` 回调返回了非 `0` 错误码。 |
| `10` | `LSRTDE_NONFINITE_FITNESS` | `evaluate_batch` 返回了 `NaN` 或无穷大适应度。 |
| `11` | `LSRTDE_PANIC` | 求解器内部发生 Rust panic 并被 FFI 边界安全捕获。 |

## 校验规则和评估预算

`run()` 和 `run_with_callback()` 返回 `Result<_, LsrtdeError>`。求解器会在并行评估开始前拒绝非法配置。

当前校验规则：

- `dimension() > 0`
- `memory_size > 0`
- `dimension * pop_size_multiplier` 不能发生整数溢出（C ABI 中还要求 `pop_size_init * dim * sizeof(double)` 不超过内存容量上限）
- 初始种群规模至少为 `4`
- 每一维的 `(lower, upper)` 必须是有限数，满足 `lower < upper`，且宽度 `upper - lower` 也必须有限
- 目标函数必须返回有限 fitness；Rust API 返回 `LsrtdeError::NonFiniteFitness`，C ABI 返回 `LSRTDE_NONFINITE_FITNESS`

`with_max_evaluations()` 的预算语义取决于 `ExecutionMode`：

- 在 `ExecutionMode::Batch`（默认）下为软预算：初始种群会完整评估，之后每一代会以批处理方式生成并评估整批 `N` 个试探向量（Rust 原生接口使用 `rayon` 并行评估，C ABI 通过同步回调评估），实际调用次数可能超出预算，超出的数量最多不超过当前代种群规模（后期 `MTS-LS1` 仅消耗剩余预算的至多 5%，不会额外突破上限）。
- 在 `ExecutionMode::SteadyState` 和 `ExecutionMode::MiniBatch(k)` 下会在初始种群评估后严格按 `max_evaluations` 上限停止。

## 参考文献

本 crate 实现的是 V. Stanovov 和 E. Semenkin 提出的 L-SRTDE 算法。如果你在研究中使用这个算法或代码，请引用原论文：

> V. Stanovov and E. Semenkin, "Success Rate-based Adaptive Differential Evolution L-SRTDE for CEC 2024 Competition," 2024 IEEE Congress on Evolutionary Computation (CEC), Yokohama, Japan, 2024, pp. 1-8, doi: [10.1109/CEC60901.2024.10611907](https://doi.org/10.1109/CEC60901.2024.10611907).

## 许可证

本项目使用 MIT license。详见 [LICENSE](LICENSE)。
