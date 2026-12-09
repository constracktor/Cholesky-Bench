# TTG

## Variants

| Mode | Description |
|------|-------------|
| `flow` | Fully asynchronous tiled factorization expressed as a [TTG](https://github.com/TESSEorg/ttg) task graph (load → POTRF → TRSM → SYRK/GEMM → result), a shared-memory CPU version of the upstream [`examples/potrf`](https://github.com/TESSEorg/ttg/tree/master/examples/potrf) (device and distributed paths stripped) |
| `flow_sync` | Barrier-synchronized variant: edge-less TTG tasks operate directly on the shared tile storage, and a `ttg::fence()` follows each of the POTRF, TRSM and SYRK/GEMM phases of every step |

Both modes interleave the tile pages round-robin over all NUMA nodes during matrix generation (via hwloc; silently ignored if unsupported) so memory bandwidth is not limited to one node.

## Dependencies

Common dependencies are listed in the [top-level README](../README.md#dependencies).

| Dependency | |
|---|---|
| TTG (PaRSEC backend) | ✓ |
| Open MPI 5.0.5, Boost 1.86.0 (`+serialization`) | ✓ (loaded by `compile.sh`) |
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

The thread count is set with `--threads`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--threads N` | all physical cores | Number of PaRSEC worker threads. Other arguments are passed on to TTG/PaRSEC. |

```bash
sbatch run.sh
```
