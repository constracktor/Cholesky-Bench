# Shared helpers: reading result files and the plot style.
# Based on https://github.com/constracktor/plotting_framework (async_potrf)
import glob
import os
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Runtime directories of the repository and how they are drawn.
# name: (label, color index, marker)
RUNTIMES = {
    "openmp": ("OpenMP", 4, "o"),
    "hpx": ("HPX", 2, "^"),
    "cpp_standard": ("C++ std", 11, "s"),
    "starpu": ("StarPU", 7, "v"),
    "ttg": ("TTG", 13, "D"),
}

# Non-tiled reference modes, drawn as black lines: column name: (label, line style)
REFERENCES = {
    "lapacke": ("LAPACKE", "-."),
    "plasma": ("PLASMA", ":"),
}

# CVD accessible colors, https://lospec.com/palette-list/krzywinski-colorblind-16
colors = [
    "#000000",
    "#004949",
    "#009292",
    "#24ff24",
    "#006edb",
    "#6db6ff",
    "#b6dbff",
    "#490092",
    "#b66dff",
    "#ff6db6",
    "#ffb6db",
    "#920000",
    "#924900",
    "#db6d00",
    "#ffff6d",
    "#999999",
]
# line styles to tell the modes of one runtime apart
line_styles = ["-", "--", ":", "-."]

# Modes drawn the same in every runtime: legend label (FJ: fork-join), color index, line style. Modes that do the
# same in different runtimes share one entry.
MODE_ALIASES = {
    "stf": "async_future",
    "flow": "async_future",
    "task_depend": "async_future",
    "stf_sync": "sync_future",
    "flow_sync": "sync_future",
    "task_naive": "sync_future",
    "loop_one": "for_naive",
    "loop_flat": "for_collapse",
}
MODES = {
    "async_future": ("Task Async", 2, "-"),
    "async_void": ("Task Async (Void)", 8, "--"),
    "task_prio": ("Task Async (Prio)", 3, "-"),
    "task_domain": ("Task Async (Domain)", 5, "--"),
    "sync_future": ("Task Sync", 11, "--"),
    "for_naive": ("FJ Naive", 7, "--"),
    "loop_two": ("FJ Naive (Two)", 12, "-."),
    "for_collapse": ("FJ Collapse", 4, "-"),
}

# Modes that depend on the tile placement; the others (the loops) do not place anything.
PLACED_MODES = {"async_future", "async_void", "sync_future"}


def mode_style(name, i):
    """(label, color, line style) of a mode column; unknown modes get a color by position i."""
    key = MODE_ALIASES.get(name, name)
    if key in MODES:
        label, color, style = MODES[key]
        return label, colors[color], style
    return key, colors[1 + (3 * i + 5) % 15], line_styles[i % len(line_styles)]


NON_MODE_COLUMNS = ("threads", "problem_size", "tile_size", "n_tiles")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGURE_DIR = os.path.join(os.path.dirname(__file__), "figures")


def set_style():
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"
    matplotlib.rcParams.update({"font.size": 16})
    matplotlib.rcParams.update({"errorbar.capsize": 6})
    matplotlib.rcParams.update({"lines.markersize": 8})
    matplotlib.rcParams.update({"lines.linewidth": 2})


def has_rows(path):
    """False if the file has no row under its first header: empty, or a run that wrote its header and then failed
    (the same rule as in plot_object, which reads only the runs with the first header)."""
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    current = None
    for line in lines:
        if line.startswith(NON_MODE_COLUMNS[0]):
            current = line
        elif current == lines[0]:
            return True
    return False


def find_reference_file(data_dirs):
    """Newest reference size-sweep file (runtimes_reference_cholesky_size_<loop>.txt); without one, the newest
    single-size run (runtimes_reference_cholesky_<loop>.txt); or None."""
    candidates = []
    for directory in data_dirs:
        for sub in ("", "reference"):
            candidates += glob.glob(os.path.join(directory, sub, "runtimes_reference_cholesky_*.txt"))
    regex = re.compile(r"cholesky_(size_)?\d+\.txt$")
    candidates = [c for c in candidates if regex.search(c) and has_rows(c)]
    # a size sweep beats a single size, then the newest
    return max(candidates, key=lambda c: ("_size_" in os.path.basename(c), os.path.getmtime(c))) if candidates else None


def find_result_files(kind, data_dirs, placement=""):
    """Return {runtime: path} for the newest result file of the given kind.

    kind is "tile" (tile sweep, fixed size), "size" (size sweep, fixed tiles) or
    "tile_size" (both swept). Files are named runtimes_<runtime>_cholesky_<kind>_<loop>.txt
    and are searched in <dir>/ and <dir>/<runtime>/ for every directory in data_dirs.
    Runtimes without a file are left out. With placement="noplace" the files of the runs without tile
    placement (runtimes_<runtime>_cholesky_<kind>_noplace_<loop>.txt) are returned instead.
    """
    infix = "noplace_" if placement else ""
    found = {}
    for runtime in RUNTIMES:
        candidates = []
        for directory in data_dirs:
            for sub in ("", runtime):
                pattern = "runtimes_%s_cholesky_%s_%s*.txt" % (runtime, kind, infix)
                candidates += glob.glob(os.path.join(directory, sub, pattern))
        # "tile" must not match "tile_size": the suffix after kind is the loop count only
        regex = re.compile(r"cholesky_%s_%s(\d+)\.txt$" % (kind, infix))
        candidates = [c for c in candidates if regex.search(c) and has_rows(c)]
        if candidates:
            found[runtime] = max(candidates, key=os.path.getmtime)
    return found


def cholesky_flops(n):
    """Floating point operations of a Cholesky factorization of size n."""
    return n**3 / 3.0 + n**2 / 2.0 + n / 6.0


class plot_object:
    """Results of one file: rows with equal (problem_size, n_tiles) are repetitions.

    Columns are addressed by their header name. Entries that are nan (for example the
    task modes of cpp_standard above its tile limit) are ignored by the statistics.
    """

    def __init__(self, filepath, mode="median", metric="flops"):
        self.filepath = filepath
        self.mode = mode
        self.metric = metric
        # A file that was appended to repeats the header line for every run, and runs may have different columns.
        # Only the runs with the same header as the first line are read.
        with open(filepath) as f:
            lines = [line.strip() for line in f if line.strip()]
        self.header = lines[0].split(";")
        rows = []
        current = None
        for line in lines:
            if line.startswith(NON_MODE_COLUMNS[0]):
                current = line
            elif current == lines[0]:
                rows.append(line)
        raw = np.atleast_2d(np.genfromtxt(rows, delimiter=";", dtype=float))
        self.modes = [h for h in self.header if h not in NON_MODE_COLUMNS]
        # group repetitions
        keys = sorted({(r[1], r[3]) for r in raw})
        self.keys = np.array(keys)  # (problem_size, n_tiles)
        self.groups = [
            raw[(raw[:, 1] == size) & (raw[:, 3] == tiles)] for size, tiles in keys
        ]
        self.threads = int(raw[0, 0])
        if len(set(raw[:, 0])) > 1:
            print("warning: %s mixes thread counts %s" % (filepath, sorted({int(t) for t in raw[:, 0]})))

    def column(self, name):
        return self.header.index(name)

    def samples(self, group, name):
        """Repetitions of one column: runtime in s, or GFLOP/s for the metric "flops"."""
        col = group[:, self.column(name)]
        if self.metric == "flops":
            return cholesky_flops(group[0, 1]) / col / 1e9
        return col

    def values(self, name):
        """Center values per group (median or mean)."""
        fn = np.nanmedian if self.mode == "median" else np.nanmean
        out = []
        for g in self.groups:
            col = self.samples(g, name)
            out.append(fn(col) if np.any(~np.isnan(col)) else np.nan)
        return np.array(out)

    def errors(self, name):
        """[lower, upper] error bars: min/max for the median, std for the mean."""
        center = self.values(name)
        lower, upper = [], []
        for g, m in zip(self.groups, center):
            col = self.samples(g, name)
            if np.all(np.isnan(col)):
                lower.append(0.0)
                upper.append(0.0)
            elif self.mode == "median":
                lower.append(m - np.nanmin(col))
                upper.append(np.nanmax(col) - m)
            else:
                lower.append(np.nanstd(col))
                upper.append(np.nanstd(col))
        return [np.array(lower), np.array(upper)]

    def sweep(self, axis):
        """x values of the sweep: "tiles" -> n_tiles, "size" -> problem_size."""
        return self.keys[:, 1] if axis == "tiles" else self.keys[:, 0]


def save(fig, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    # PLOT_FORMAT=png for a quick look, pdf for the paper
    name = os.path.splitext(name)[0] + "." + os.environ.get("PLOT_FORMAT", "pdf")
    path = os.path.join(FIGURE_DIR, name)
    if os.path.exists(path):
        os.remove(path)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path))
