# Standard C++

A baseline that shows what plain C++20 gives you without any runtime of its own: tasks are `std::async` calls ordered by `std::shared_future`s, loops are `std::for_each(std::execution::par, ...)`. There is no thread pool, scheduler or placement, so it is not an asynchronous many-task runtime. Compare the task modes with the other runtimes only up to 128 tiles per dimension (see [Limits](#limits)); the loop modes run at every tile count.

In the task modes the futures only order the tasks (`std::shared_future<void>`); the tiles are updated in place. The task graph is the standard right-looking tiled one.

## Variants

| Mode | Description |
|------|-------------|
| `async_future` | Fully asynchronous tasking: one `std::async(std::launch::async, ...)` task per tile operation, each waiting on the `std::shared_future`s of the tasks it depends on |
| `sync_future` | Synchronous tasking: `std::async` tasks with a barrier after each POTRF, TRSM and SYRK/GEMM phase |
| `loop_one` | Fork-join: `std::for_each(std::execution::par)` over rows, sequential trailing-update sweep per row |
| `loop_two` | Nested fork-join: `std::for_each(std::execution::par)` over rows, nested parallel `std::for_each` over the columns of the trailing update |
| `loop_flat` | Flat fork-join: one `std::for_each(std::execution::par)` over all (m, n) tiles of the trailing update |

The tile matrix is also generated with `std::for_each(std::execution::par)`.

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| TBB (oneTBB) 2021.12.0 | required: backend of `std::execution::par` in libstdc++ |

## Build

```bash
./compile.sh
```

No runtime-specific build options; the common ones are in the [top-level README](../README.md#cmake-options).

## Run

```bash
./build/cholesky_cpp_standard \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count cannot be set: the task modes start one thread per task and the loop modes use all TBB workers, which follow the CPU affinity mask (`srun --cpus-per-task`). No runtime-specific arguments.

```bash
sbatch run.sh
```

## Limits

- **One OS thread per task.** libstdc++ starts a new thread for every `std::async(std::launch::async, ...)` call; there is no pool. The task modes therefore only run up to **128 tiles** per dimension (about 360,000 tasks); above that, or when the system refuses to create another thread or allocate more memory (`std::system_error`, `std::bad_alloc`), their column is `nan`. Because all tasks are launched up front and wait for their inputs, OS limits such as `vm.max_map_count` or `ulimit -u` can produce `nan` before 128 tiles.
- **BLAS slots.** At most `std::thread::hardware_concurrency()` tasks run a BLAS call at the same time; the others wait for a free slot (`std::counting_semaphore`). OpenBLAS keeps only 2 x its build-time `NUM_THREADS` call buffers and corrupts memory when more threads call it at once.
- **TBB is required.** libstdc++ implements `std::execution::par` on top of TBB and silently runs it *sequentially* when the TBB headers are not found (`_GLIBCXX_USE_TBB_PAR_BACKEND` is `__has_include(<tbb/tbb.h>)`). CMake therefore stops with an error if it cannot find TBB. The loop modes use the TBB worker threads, which follow the CPU affinity mask.
- **Thread count column.** `threads` in the result file is `std::thread::hardware_concurrency()`, i.e. all hardware threads of the machine; it ignores CPU affinity masks (`taskset`, `srun --cpus-per-task`).
