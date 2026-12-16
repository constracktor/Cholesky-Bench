# StarPU

## Variants

| Mode | Description |
|------|-------------|
| `stf` | Fully asynchronous tiled factorization using [StarPU](https://starpu.gitlabpages.inria.fr/) in sequential-task-flow style: tasks are submitted in program order and dependencies are inferred from the tile access modes (R/RW). |
| `stf_sync` | Barrier-synchronized variant of `stf`: the same tasks, but `starpu_task_wait_for_all()` follows each of the POTRF, TRSM and SYRK/GEMM phases of every step |

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| StarPU 1.4.12 (CPU only, no MPI) | ✓ |

## Build

```bash
./compile.sh   # always gcc
```

No runtime-specific build options; the common ones are in the [top-level README](../README.md#cmake-options).

## Run

```bash
STARPU_SCHED=lws ./build/cholesky_starpu \
  --threads 128 \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `--threads`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--threads N` | runtime decides | Number of CPU workers (`STARPU_NCPU` overrides it; the `threads` column always reports the actual worker count) |
| `--placement owner\|none` | `owner` | Tile and task placement, see [Placement](#placement). With `none` the result file name gets a `noplace_` tag. Applies to both modes. |

The scheduler is taken from the `STARPU_SCHED` environment variable (default `lws`).

```bash
sbatch run.sh          # both placements, one after the other (default)
sbatch run.sh owner    # owner placement only
sbatch run.sh none     # no placement only
```

## Placement

With `owner` (the default), tile rows are distributed cyclically over the NUMA domains of the CPU workers (columns over the workers of a domain), each tile is generated (first touch) by a StarPU task on its owner worker, and every task is restricted to the workers of the domain owning the tile it writes. With `none`, the scheduler chooses the worker that generates each tile and tasks are unrestricted.