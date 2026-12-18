# HPX

## Variants

| Mode | Description |
|------|-------------|
| `async_future` | Fully asynchronous tasking with dataflow using `hpx::shared_future<vector>`; runs on one or more localities |
| `sync_future` | Manually synchronized tasking with dataflow using `hpx::shared_future<vector>` |
| `loop_one` | Naive fork-join with dynamic schedule for trailing-update |
| `loop_two` | Nested fork-join (parallel loop over rows, inner parallel loop over columns) with dynamic schedule for trailing-update |
| `loop_flat` | Flat fork-join over the collapsed triangular (m, n) space with dynamic schedule for trailing-update |
| `async_void` | Fully asynchronous tasking with dataflow using `hpx::shared_future<void>` |

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| HPX 2.0.0 + jemalloc | ✓ (not yet in upstream Spack; `.github/spack/add-hpx-2.0.0.sh` adds the version to the local recipe) |

## Build

```bash
./compile.sh   # always gcc
```

No runtime-specific build options; the common ones are in the [top-level README](../README.md#cmake-options).

## Run

```bash
./build/cholesky_hpx \
  --hpx:threads=128 --hpx:bind=compact \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `--hpx:threads`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--placement owner\|none` | `owner` | `owner`: tasks and tiles are scheduled on the worker that owns the tile (use with `--hpx:bind=compact`). `none`: plain `hpx::launch::async`, no placement. Applies to `async_future`, `sync_future` and `async_void`; the loop variants are never placed. With `none` the result file name gets a `noplace_` tag. |

```bash
sbatch run.sh          # both placements, one after the other (default)
sbatch run.sh owner    # owner placement only
sbatch run.sh none     # no placement only
```

### Multiple localities

`async_future` also runs on several HPX localities (processes); all other modes are single-locality only and are skipped when more than one locality runs. HPX needs networking (the Spack default `networking=tcp`). Tile row `i` belongs to locality `i % localities`: each locality generates its own tiles, runs the tasks that write them and sends every finished tile to the localities that read it. The time is taken between two barriers over all localities; locality 0 prints and writes the result file, and `threads` is the total over all localities.

```bash
# SLURM: one locality per task
srun -n 2 -c 64 ./build/cholesky_hpx --hpx:threads=64 --size_start 65536 --size_stop 65536 --tiles_start 64 --tiles_stop 64
# HPX launcher, all localities on this node
hpxrun.py -l 2 -t 64 ./build/cholesky_hpx -- --size_start 65536 --size_stop 65536 --tiles_start 64 --tiles_stop 64
```

`hpxrun.py` starts one process per locality with `--hpx:localities=2 --hpx:node=<rank>`; the same options can be passed by hand.
