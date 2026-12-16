# Plotting

Draws plots from the result files of the benchmarks.

## Usage

```bash
./run.sh                      # all plots from the available result files
./run.sh --data ~/results     # additional directories to search
./run.sh --mode mean          # mean and standard deviation instead of median and min/max
./run.sh --metric runtime     # runtime in s instead of GFLOP/s
./run.sh --ymax 5000          # upper limit of the GFLOP/s axis of the tile plots
PLOT_FORMAT=png ./run.sh      # png instead of pdf
```

`run.sh` creates `plot_env/` (numpy, matplotlib) on the first call. Figures are written to `figures/`.

## Input

Result files `runtimes_<runtime>_cholesky_<kind>_<loop>.txt` are searched in the runtime directories, the repository root, `plotting/data/` and every `--data` directory. The newest file with data is used. Runs without placement (`..._noplace_...`, HPX and StarPU) are drawn next to the placed runs with white markers. `runtimes_reference_cholesky_size_<loop>.txt` gives the black LAPACKE (`-.`) and PLASMA (`:`) lines.

| File | Sweep | Script |
|---|---|---|
| `..._cholesky_tile_<loop>.txt` | tiles per dimension, fixed problem size | `plot_tile_size.py` |
| `..._cholesky_size_<loop>.txt` | problem size, fixed tile count | `plot_problem_size.py` |

## Output

Performance is (N³/3 + N²/2 + N/6) / runtime in GFLOP/s per repetition, with min/max error bars. The size plots use a log axis.

- `tile_<runtime>_<N>.pdf`, `size_<runtime>_<tiles>.pdf`: all modes of one runtime.
- `tile_best_<N>.pdf`, `size_best_<tiles>.pdf`: the best mode of each runtime.

Colors, labels and the mode names shared between runtimes (`MODE_ALIASES`) are set in `plot_general.py`.
