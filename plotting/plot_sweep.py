# Runtime over a sweep: one figure per runtime (all modes) and one comparing the best mode of each runtime.
import numpy as np

from plot_general import (
    REFERENCES,
    RUNTIMES,
    colors,
    find_reference_file,
    PLACED_MODES,
    MODE_ALIASES,
    find_result_files,
    mode_style,
    plt,
    plot_object,
    save,
    set_style,
)

FIXED = {"tiles": "N =", "size": "tiles ="}
LABELS = {"tiles": "Tiles per dimension in $2^x$", "size": "Problem size in $2^x$"}


def legend_below(fig, ax, ncol):
    """Legend under the plot; the plot shrinks to make room however many rows it has."""
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=12)
    fig.canvas.draw()
    height = legend.get_window_extent().height / fig.bbox.height
    fig.tight_layout(rect=(0, height, 1, 1))


def fixed_values(data, axis):
    """Values of the other axis: one figure each (problem sizes for a tile sweep, tile counts for a size sweep)."""
    other = data.keys[:, 0] if axis == "tiles" else data.keys[:, 1]
    return sorted(set(other))


def select(data, axis, fixed):
    """Row indices of the sweep with the other axis equal to fixed."""
    other = data.keys[:, 0] if axis == "tiles" else data.keys[:, 1]
    return np.where(other == fixed)[0]


def draw(ax, data, name, idx, axis, **kw):
    x = np.log2(data.sweep(axis)[idx])
    err = data.errors(name)
    ax.errorbar(
        x,
        data.values(name)[idx],
        yerr=[err[0][idx], err[1][idx]],
        **kw,
    )
    return x


def draw_reference(ax, ref, axis, fixed, xs):
    """LAPACKE/PLASMA as black lines: a horizontal line at the fixed problem size (tile sweep) or a curve over
    the problem sizes (size sweep)."""
    if ref is None:
        return
    sizes = ref.keys[:, 0]
    for name, (label, style) in REFERENCES.items():
        if name not in ref.modes:
            continue
        values = ref.values(name)
        if axis == "tiles":
            idx = np.where(sizes == fixed)[0]
            if len(idx) == 0 or np.isnan(values[idx[0]]):
                continue
            ax.axhline(values[idx[0]], color="black", linestyle=style, linewidth=1.5, label=label, zorder=1)
        else:
            x = np.log2(sizes)
            keep = ~np.isnan(values) & (x >= min(xs)) & (x <= max(xs))
            if keep.sum() >= 2:  # a single point would be invisible
                ax.plot(x[keep], values[keep], color="black", linestyle=style, linewidth=1.5, label=label, zorder=1)


def finish(ax, axis, fixed, x, metric, ymax):
    ax.grid()
    if metric == "flops":
        ax.set_ylabel("Performance in GFLOP/s")
        if axis == "size":
            ax.set_yscale("log")  # GFLOP/s spans orders of magnitude over the sizes
        elif ymax is not None:
            ax.set_ylim(0, ymax)
    else:
        ax.set_yscale("log")
        ax.set_ylabel("Runtime in s")
    ax.set_xlabel(LABELS[axis])
    ax.set_xticks(sorted(set(x)))
    if axis == "tiles":
        # secondary axis: tile size = problem size / tiles
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(sorted(set(x)))
        size_exp = np.log2(fixed)
        ax2.set_xticklabels(["$2^{%d}$" % round(size_exp - v) for v in sorted(set(x))])
        ax2.set_xlabel("Tile size in $2^x$")


def plot_sweep(kind, axis, data_dirs, mode, metric="flops", ymax=None):
    set_style()
    prefix = kind if metric == "flops" else kind + "_runtime"
    files = find_result_files(kind, data_dirs)
    noplace_files = find_result_files(kind, data_dirs, "noplace")
    if not files and not noplace_files:
        print("no %s result files found in %s" % (kind, ", ".join(data_dirs)))
        return
    data_sets = {r: plot_object(p, mode=mode, metric=metric) for r, p in files.items()}
    noplace_sets = {r: plot_object(p, mode=mode, metric=metric) for r, p in noplace_files.items()}
    ref_path = find_reference_file(data_dirs)
    ref = plot_object(ref_path, mode=mode, metric=metric) if ref_path else None
    fixed_all = sorted({v for d in [*data_sets.values(), *noplace_sets.values()] for v in fixed_values(d, axis)})
    for fixed in fixed_all:
        tag = "%d" % fixed
        best = {}
        figures = []  # (figure, axes, file name), saved together with a common y limit
        for runtime in RUNTIMES:
            data = data_sets.get(runtime)
            nodata = noplace_sets.get(runtime)
            idx = select(data, axis, fixed) if data is not None else []
            noidx = select(nodata, axis, fixed) if nodata is not None else []
            if len(idx) == 0 and len(noidx) == 0:
                continue
            label, color, marker = RUNTIMES[runtime]
            # all modes of this runtime
            fig, ax = plt.subplots(figsize=(8, 6))
            x = []
            if len(idx) > 0:
                for i, name in enumerate(data.modes):
                    mode_label, mode_color, mode_line = mode_style(name, i)
                    x += list(draw(
                        ax,
                        data,
                        name,
                        idx,
                        axis,
                        fmt=marker + mode_line,
                        c=mode_color,
                        label=mode_label,
                    ))
            if len(noidx) > 0:
                for i, name in enumerate(nodata.modes):
                    if MODE_ALIASES.get(name, name) not in PLACED_MODES:
                        continue
                    mode_label, mode_color, mode_line = mode_style(name, i)
                    x += list(draw(
                        ax,
                        nodata,
                        name,
                        noidx,
                        axis,
                        fmt=marker + mode_line,
                        c=mode_color,
                        mfc="white",
                        label=mode_label + " (no placement)",
                    ))
            if not x:
                plt.close(fig)
                continue
            draw_reference(ax, ref, axis, fixed, x)
            finish(ax, axis, fixed, x, metric, ymax)
            ax.set_title("%s, %s %s, %d threads" % (label, FIXED[axis], tag, (data if data is not None else nodata).threads), fontsize=14)
            legend_below(fig, ax, 2)
            figures.append((fig, ax, "%s_%s_%s.pdf" % (prefix, runtime, tag)))
            # best mode per sweep point for the comparison
            winner = best_modes(data, idx, metric) if len(idx) else None
            if winner is not None:
                best[(runtime, False)] = (data, idx, winner)
        for runtime, nodata in noplace_sets.items():
            noidx = select(nodata, axis, fixed)
            winner = best_modes(nodata, noidx, metric, placed_only=True) if len(noidx) else None
            if winner is not None:
                best[(runtime, True)] = (nodata, noidx, winner)
        if len({runtime for runtime, _ in best}) >= 2:
            figures.append(best_figure(best, ref, axis, fixed, tag, metric, ymax, prefix))
        save_common(figures, axis, metric, ymax)


def best_modes(data, idx, metric, placed_only=False):
    """Index of the best mode at each sweep point, None if there are no values. placed_only: only the modes that
    depend on the placement (for the runs without placement, as in the per-runtime figures)."""
    table = np.array([data.values(m)[idx] for m in data.modes])
    if placed_only:
        table[[MODE_ALIASES.get(m, m) not in PLACED_MODES for m in data.modes]] = np.nan
    if np.all(np.isnan(table)):
        return None
    if metric == "flops":
        return np.argmax(np.where(np.isnan(table), -np.inf, table), axis=0)
    return np.argmin(np.where(np.isnan(table), np.inf, table), axis=0)


def best_figure(best, ref, axis, fixed, tag, metric, ymax, prefix):
    fig, ax = plt.subplots(figsize=(8, 6))
    xs = []
    for (runtime, noplace), (data, idx, winner) in best.items():
        label, color, marker = RUNTIMES[runtime]
        x = np.log2(data.sweep(axis)[idx])
        y = np.array([data.values(data.modes[w])[idx][k] for k, w in enumerate(winner)])
        e = np.array(
            [
                [data.errors(data.modes[w])[s][idx][k] for k, w in enumerate(winner)]
                for s in (0, 1)
            ]
        )
        ax.errorbar(
            x,
            y,
            yerr=e,
            fmt=marker + ("--" if noplace else "-"),
            c=colors[color],
            mfc="white" if noplace else None,
            label=label + (" (no placement)" if noplace else ""),
        )
        xs += list(x)
    draw_reference(ax, ref, axis, fixed, xs)
    finish(ax, axis, fixed, xs, metric, ymax)
    ax.set_title("Best mode per runtime, %s %s" % (FIXED[axis], tag), fontsize=14)
    legend_below(fig, ax, 3)
    return fig, ax, "%s_best_%s.pdf" % (prefix, tag)


def save_common(figures, axis, metric, ymax):
    """All figures of one sweep point share the y limit: the next 500 above the highest value of any of them."""
    if metric == "flops" and ymax is None and figures and axis == "tiles":
        ymax = (np.floor(max(ax.dataLim.y1 for _, ax, _ in figures) / 500) + 1) * 500
        for _, ax, _ in figures:
            ax.set_ylim(0, ymax)
    for fig, _, name in figures:
        save(fig, name)
