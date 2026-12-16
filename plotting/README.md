# Plotting

Draws runtime plots from the result files of the benchmarks.

## Usage

```bash
./run.sh                      # all runtimes whose result files are available
./run.sh --data ~/results     # additional directories to search
./run.sh --mode mean          # mean and standard deviation instead of median and min/max
./run.sh --ymax 5000          # upper limit of the GFLOP/s axis (default: next multiple of 500 above the highest value of all runtimes)
./run.sh --metric runtime     # runtime in s instead of GFLOP/s
PLOT_FORMAT=png ./run.sh      # png instead of pdf
```

The script creates `plot_env/` on the first call and installs the packages from `requirements.txt` (numpy, matplotlib). Figures are written to `figures/`.

## Input

Result files `runtimes_<runtime>_cholesky_<kind>_<loop>.txt` are searched in the repository's runtime directories (`openmp/`, `hpx/`, ...), in the repository root, in `plotting/data/` and in every `--data` directory. Runtimes without a file are skipped, and the newest file with data is used if there are several (a file with only a header is ignored). Rows with different thread counts are merged into one point; the script prints a warning.

Runs without tile placement (`runtimes_<runtime>_cholesky_<kind>_noplace_<loop>.txt` of HPX and StarPU) are drawn next to the placed runs: in the per-runtime figures the modes that depend on the placement are repeated with white markers and the label suffix `(no placement)`, in the best-mode figure each such runtime has a second, dashed line (the best of the modes that depend on the placement).

The `reference` file (`runtimes_reference_cholesky_size_<loop>.txt`, or `runtimes_reference_cholesky_<loop>.txt` for a run at a single problem size; a size sweep is preferred, `nb<value>_` files for another PLASMA tile size are not read) is drawn as black reference lines, `-.` for LAPACKE and `:` for PLASMA: a horizontal line at the fixed problem size in the tile sweep, a curve over the problem sizes in the size sweep. A mode missing from the file is left out.

| File | Sweep | Script |
|---|---|---|
| `..._cholesky_tile_<loop>.txt` | tiles per dimension, fixed problem size | `plot_tile_size.py` |
| `..._cholesky_size_<loop>.txt` | problem size, fixed tile count | `plot_problem_size.py` |

Columns are read by their header name; every column after `n_tiles` is a mode. Rows with equal problem size and tile count are the repetitions; a file that was appended to repeats its header for every run, and only the runs with the same header as the first line are read. `nan` entries (such as the task modes of `cpp_standard` above its tile limit) are left out.

## Output

The default metric is performance in GFLOP/s, computed per repetition as (N³/3 + N²/2 + N/6) / runtime, so the error bars are the min/max of the rates. With `--metric runtime` the plots show seconds on a log axis and the files get a `_runtime` infix (`tile_runtime_best_<N>.pdf`). The problem-size plots use a log axis for GFLOP/s too, because the rate spans orders of magnitude (`--ymax` applies to the tile plots only). With `--mode mean` the bars are ±std; on a log axis a lower bar that reaches zero is cut at the bottom of the axis, so use the median for skewed data.

- `tile_<runtime>_<N>.pdf`, `size_<runtime>_<tiles>.pdf`: runtime of all modes of one runtime. The tile sweep has the tile size on the top axis.
- `tile_best_<N>.pdf`, `size_best_<tiles>.pdf`: the best mode of each runtime at each point. Needs at least two runtimes.

The runtimes, their labels, colors and markers are listed in `plot_general.py`, and so are the modes: a mode has the same color and line style in every runtime and a common legend label (`Task Async`, `Task Sync`, `FJ Naive`, ...). Modes that are the same in different runtimes share one entry, such as `stf`, `flow` and `task_depend` (Task Async) or `loop_one` and `for_naive` (FJ Naive); see `MODE_ALIASES`. Modes that are not listed get a color by position.
