# StarPU

## Variants

| Mode | Description |
|------|-------------|
| `stf` | Fully asynchronous tiled factorization using [StarPU](https://starpu.gitlabpages.inria.fr/) in sequential-task-flow style: tasks are submitted in program order and dependencies are inferred from the tile access modes (R/RW). The scheduler is selected at runtime via `STARPU_SCHED` (default `lws`). |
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

## Notes

The binary prints `[starpu] scheduler=<name> workers=<n> placement=<mode>` once at startup.

For `n_tiles >= 512` the number of submitted tasks (~n³/6) becomes huge; bound memory by throttling submission with `STARPU_LIMIT_MAX_SUBMITTED_TASKS` and `STARPU_LIMIT_MIN_SUBMITTED_TASKS` (see `run.sh`). With 8 or more threads the main thread reserves a core for task submission; set `STARPU_MAIN_THREAD_BIND=0` to disable this.

### Placement

With `owner` (the default), tile rows are distributed cyclically over the NUMA domains of the CPU workers (columns over the workers of a domain), each tile is generated (first touch) by a thread bound to its owner worker, and every task is restricted to the workers of the domain owning the tile it writes. With `none`, tiles are generated on unbound threads and tasks are unrestricted. Restricting tasks pays off for moderate task counts; with very many, very small tasks (e.g. 256 tiles of size 128) it can be much slower than `none`.
