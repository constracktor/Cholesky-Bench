# Standard C++

A pure standard-library port of the HPX implementation, built for an apples-to-apples comparison: tasking runs on a custom work-stealing thread pool and fork-join loops run on the same pool. There is no runtime dependency beyond a C++20 toolchain. The pool-based modes line up one-to-one with the HPX variants.

The pool has a **fixed number of worker threads**, mirroring HPX's `--hpx:threads=N` model: one thread per CPU in the process's affinity mask (e.g. as set by `srun`/`taskset`), overridable with the environment variable `CHOLESKY_THREADS=N`. Workers are pinned to CPUs and the whole task graph is multiplexed onto them; no thread is created per task. `std_backend::dataflow_on_tile` is continuation based: a task counts its unsatisfied inputs and is queued by whichever thread satisfies the last one, so workers never block on futures. Each worker owns a deque. By default tasks and tiles are placed on the worker that owns the tile they write (see `--placement`; rows are spread over NUMA domains, columns over the workers of a domain). A worker pops its own newest task and, when idle, steals the oldest task of another worker, trying workers of its own NUMA domain first; idle workers spin briefly and then sleep. The fork-join modes use the same pool with dynamic chunk claiming, so tasking and fork-join share one thread budget.

## Variants

| Mode | Description |
|------|-------------|
| `async_future` | Fully asynchronous tasking (pool + continuation dataflow on `std_backend::future<vector>`) |
| `sync_future` | Manually synchronized tasking (pool + continuation dataflow on `std_backend::future<vector>`) |
| `loop_one` | Naive fork-join: `parallel_for` over rows, sequential trailing-update sweep |
| `loop_two` | Nested fork-join: `parallel_for` over rows, inner `parallel_for` over columns of the trailing-update |
| `loop_flat` | Flat fork-join: one `parallel_for` over the collapsed triangular (m, n) space of the trailing-update |
| `async_void` | Fully asynchronous tasking (pool + continuation dataflow on `std_backend::future<void>`) |
| `async_future_naive` | Plain `std::async` tasking, no custom runtime: one OS thread per task, waiting on the `std::shared_future` of the tasks it depends on |
| `sync_future_naive` | Plain `std::async` tasking with a barrier after each POTRF, TRSM and SYRK/GEMM phase |

> The two `*_naive` modes are the plain-standard-library reference: they show what `std::async` alone gives without the thread pool above. With libstdc++ every task is an OS thread, so they only run up to 128 tiles by default (`nan` above, or when the system refuses to create more threads) and fall behind the pool-based modes as the task count grows: at 128 tiles, problem size 32768 and 128 threads, `async_future_naive` takes about 2x and `sync_future_naive` about 4x as long as `async_future` and `sync_future`.

> Note on scheduling: like HPX, the std pool never blocks a worker on an unready dependency (continuations are used instead), and it steals work between workers. Thread *count* and memory footprint are therefore directly comparable to HPX; remaining differences come from the runtimes themselves (e.g. HPX's lightweight thread suspension and its scheduler policies).

## Dependencies

No dependencies beyond the [common ones](../README.md#dependencies).

## Build

```bash
./compile.sh   # always gcc
```

## Run

```bash
srun --cpu-bind=cores ./build/cholesky_std \
  --loop=1 --size_start=1024 --size_stop=65536 \
  --tiles_start=64 --tiles_stop=64
```

The worker count follows the CPU affinity mask; set `CHOLESKY_THREADS=N` to override it.

`--placement owner|none` (default `owner`): with `owner`, tasks and tiles are placed on the worker that owns the tile; with `none`, a ready task is queued on the worker that released it (round-robin when released from the main thread) and tiles are generated without placement. Applies to `async_future`, `sync_future` and `async_void`; the loop and `*_naive` modes are never placed. With `none` the result file name gets a `noplace_` tag.

```bash
sbatch run.sh          # owner placement (default)
sbatch run.sh none     # no placement
```
