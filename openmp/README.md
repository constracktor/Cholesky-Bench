# OpenMP

## Variants

| Mode | Description |
|------|-------------|
| `for_naive` | Naive parallel for loop with dynamic schedule for trailing-update |
| `for_collapse` | Collapsed parallel for loop (optional dynamic schedule for trailing-update with LLVM) |
| `task_naive` | OpenMP tasking without dependencies (OpenMP 3.0) |
| `task_depend` | OpenMP tasking with `depend` clauses (OpenMP 4.0) |
| `task_prio` | OpenMP tasking with `priority` clauses (OpenMP 4.5) (requires `OMP_MAX_TASK_PRIORITY` to be set at runtime) |
| `task_domain` | One nested team per NUMA domain (the OpenMP places, needs `OMP_PLACES=numa_domains` and `OMP_PROC_BIND=spread,close`; otherwise a single, slower team); each team runs depend-tasks for its rows, cross-domain panel tiles awaited via `omp atomic` flags |

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| LLVM/Clang 23.1.2 | optional (`./compile.sh llvm`) |

## Build

```bash
./compile.sh [gcc|llvm]   # gcc (default) or llvm
```

| Option | Default | Description |
|--------|---------|-------------|
| `ENABLE_DYNAMIC_SCHEDULE` | `OFF` | Use `schedule(dynamic,1)` on the trailing-update worksharing loops in `for_collapse`. Requires the LLVM toolchain; `compile.sh gcc` rejects it (libgomp does not support a dynamic schedule on this non-rectangular collapsed loop). |

```bash
# GCC build with validation enabled
ENABLE_VALIDATION=ON ./compile.sh gcc

# LLVM build with dynamic scheduling
ENABLE_DYNAMIC_SCHEDULE=ON ./compile.sh llvm
```

## Run

```bash
OMP_NUM_THREADS=128 OMP_PROC_BIND=spread,close OMP_PLACES=numa_domains OMP_MAX_TASK_PRIORITY=16 \
  ./build/cholesky_openmp \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `OMP_NUM_THREADS`. `OMP_PLACES=numa_domains` is an OpenMP 5.1 value (GCC >= 12); with older runtimes `task_domain` runs as a single team.

| Argument | Default | Description |
|----------|---------|-------------|
| `--modes a,b` | all | Comma-separated list of modes to run, e.g. `--modes task_naive,task_domain` |

```bash
sbatch run.sh          # gcc runtime (default)
sbatch run.sh llvm     # llvm runtime
```
