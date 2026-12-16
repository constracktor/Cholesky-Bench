# TTG

## Variants

| Mode | Description |
|------|-------------|
| `flow` | Fully asynchronous tiled factorization expressed as a [TTG](https://github.com/TESSEorg/ttg) task graph (load → POTRF → TRSM → SYRK/GEMM → result), a shared-memory CPU version of the upstream [`examples/potrf`](https://github.com/TESSEorg/ttg/tree/master/examples/potrf) (device and distributed paths stripped) |
| `flow_sync` | Barrier-synchronized variant: edge-less TTG tasks operate directly on the shared tile storage, and a `ttg::fence()` follows each of the POTRF, TRSM and SYRK/GEMM phases of every step |

By default both modes interleave the tile pages round-robin over all NUMA nodes during matrix generation (via hwloc; silently ignored if unsupported) so memory bandwidth is not limited to one node. The tiles are generated in parallel by TTG tasks on all workers. With `--placement none` no memory policy is set, so every page stays on the NUMA node of the worker that first touches it. TTG does not restrict tasks to a NUMA domain in either case.

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| TTG 1.0.0 (PaRSEC backend) | ✓ (fetched and built by CMake unless an installed TTG provides `ttg-parsec`) |
| Open MPI 5.0.10, Boost 1.90.0 (`+serialization`) | ✓ (loaded by `compile.sh`) |
| hwloc | ✓ (provided by Open MPI) |

## Build

```bash
./compile.sh   # always gcc
```

No runtime-specific build options; the common ones are in the [top-level README](../README.md#cmake-options).

## Run

```bash
./build/cholesky_ttg \
  --threads 128 \
  --loop 1 --size_start 1024 --size_stop 65536 \
  --tiles_start 64 --tiles_stop 64
```

The thread count is set with `--threads`. The binary prints `[ttg] workers=<n> placement=<mode>` once at startup.

```bash
sbatch run.sh              # both placements, one after the other (default)
sbatch run.sh interleave   # interleaved tile pages only
sbatch run.sh none         # first touch only
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--threads N` | all physical cores | Number of PaRSEC worker threads (capped by PaRSEC at the physical core count; `TTG_NUM_THREADS` and `PARSEC_MCA_runtime_num_cores` override it). The `threads` output column reports the count PaRSEC actually started. Other arguments are passed on to TTG/PaRSEC. |
| `--placement interleave\|none` | `interleave` | Memory policy of the tile pages, see [Variants](#variants). With `none` the result file name gets a `noplace_` tag. Applies to both modes. |
