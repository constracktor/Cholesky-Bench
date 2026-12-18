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
| StarPU 1.4.12 (CPU only, with StarPU-MPI) | ✓ |
| MPI (Open MPI 5.0.10) | ✓ |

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

The thread count (per rank) is set with `--threads`.

Distributed over several processes (StarPU-MPI; one rank per node or per NUMA domain, each bound to its own cores):

```bash
STARPU_SCHED=lws mpirun -n 2 --bind-to socket ./build/cholesky_starpu \
  --loop 1 --size_start 4096 --size_stop 4096 --tiles_start 16 --tiles_stop 16
# inside a SLURM allocation, if Open MPI was built with SLURM/PMIx support:
# srun -n 2 --cpu-bind=sockets ./build/cholesky_starpu ...
```

Only rank 0 prints and writes the result file; the `threads` column reports the workers of rank 0. With more than one rank only `stf` runs; `stf_sync` is single-rank.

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

Tile rows are distributed cyclically over the MPI ranks (tile row `i` on rank `i % ranks`). Each rank generates only its own tiles, every task runs on the rank owning the tile it writes and StarPU-MPI transfers the tiles it reads.

Within a rank, with `owner` (the default), the tile rows of the rank are distributed cyclically over the NUMA domains of the CPU workers (columns over the workers of a domain), each tile is generated (first touch) by a StarPU task on its owner worker, and every task is restricted to the workers of the domain owning the tile it writes. With `none`, the scheduler chooses the worker that generates each tile and tasks are unrestricted.