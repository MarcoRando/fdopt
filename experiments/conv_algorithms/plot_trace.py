import argparse
import glob
import math
import os

import numpy as np
from matplotlib.lines import Line2D

from plot_common import COLOR, LABEL, common_selection, l_label, plt, read_rows

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titlesize": 14, "axes.labelsize": 10,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "grid.alpha": 0.5})

NAN = float("nan")
YLABEL = r"$\frac{F(x_k)-F^*}{F(x_0)-F^*}$"
XLABEL = r"$\#\ \mathrm{evals} / (d + 1)$"
METRICS = {   # key -> (column prefix, y label, file stem)
    "prog": ("prog", YLABEL, "conv_curves"),                                  # normalised function value
    "step_curve": ("step", r"$\gamma$", "step_curves"),       # accepted line-search step
    "fails_curve": ("fails", "cumulative # of failures", "fails_curves"),     # cumulative number of failures
}
XTICKS = [0, 5, 10, 15, 20]                             # fixed x ticks of the curves, in evaluations / (d + 1)
PCT = ["p05", "p25", "p75", "p95", "min", "max"]

fn_to_title = {
    'LeastSquares': "Least Squares",
    'Qing': "Qing",
    'Rosenbrock': 'Rosenbrock',
    'RegularizedLogistic': 'Logistic Regression',
    'Trid': 'Trid',
    'Griewank': 'Griewank'
}


# ---------------------------------------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------------------------------------
def read_path(path):
    paths = sorted(glob.glob(os.path.join(path, "trace_*.csv"))) if os.path.isdir(path) else [path]
    if not paths:
        raise SystemExit(f"no trace_*.csv files in {path}")
    rows = []
    for p in paths:
        rows += read_rows(p)
    return rows, paths


def rows_of(sub, fn, fam, l, a):
    rs = [r for r in sub if r["function"] == fn and r["family"] == fam and r["l"] == l]
    if not rs:
        return []
    nmax = max(r["n_reps"] for r in rs)
    return sorted((r for r in rs if r["n_reps"] >= a.min_frac * nmax), key=lambda r: r["k"])


def curve(rs, d, prefix, a, log=True):
    # x is exact when the traces were written on the common evaluation grid (run_conv_exp.py default): every
    # method is compared at the same evaluation budget, whatever its number of evaluations per iteration.
    x = np.array([r["evals_median"] for r in rs], dtype=float) / (d + 1)
    y = [np.array([r[f"{prefix}_{s}"] for r in rs], dtype=float) for s in ("median", a.band[0], a.band[1])]
    ok = np.isfinite(x) & np.isfinite(y[0])
    if not ok.any():
        return None
    x, y = x[ok], [v[ok] for v in y]
    start = a.start.get(prefix)                       # value at 0 evaluations (held until the first grid point)
    if start is not None:
        x, y = np.concatenate([[0.0], x]), [np.concatenate([[start], v]) for v in y]
    if log:
        floor = a.floors.get(prefix, a.floor)
        y = [np.maximum(v, floor) for v in y]
    return (x, *y)


def step_at(rs, target):
    """row of the trace closest to `target` evaluations (None if the runs stop before)."""
    if not rs:
        return None
    ev = np.array([r["evals_median"] for r in rs], dtype=float)
    if not np.isfinite(ev).any() or target > 1.02 * np.nanmax(ev):
        return None
    return rs[int(np.nanargmin(np.abs(ev - target)))]


def value_final(rs, key, scale=1.0):
    """value of `key` in the last row of the trace (end of the runs)."""
    v = rs[-1].get(key, NAN) if rs else NAN
    return v * scale if isinstance(v, float) else NAN


def have(sub, cols):
    return [c for c in cols if c not in sub[0]]


def pick_l(ls, d):
    l = d if d in ls else max(ls)
    if l != d:
        print(f"[warning] l = d = {d} not in the data, using l = {l}")
    return l


# ---------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------
def grid_figure(functions, ls, d, dtype, a, draw, ylabel, handles, stem0, xlabel=XLABEL):
    nr, nc = len(functions), len(ls)
    left, w, right = 1.5, 2.35, 0.2                     # left margin = tick labels + the fraction used as y label
    gap = a.gap                                         # horizontal space between subplots (inches)
    ph, xt, top = 2.0, a.vgap, 0.1                      # plot height, vertical room below each row, top margin
    ta = lambda i: 0.45 + (0.35 if i == 0 else 0.0)     # room above the plots: function name (+ l titles in row 0)
    W = left + nc * w + (nc - 1) * gap + right
    leg_h = 0.1 + 0.34 * math.ceil(len(handles) / 4)    # legend rows (4 columns)
    H = top + sum(ta(i) + ph + xt for i in range(nr)) + leg_h
    fig = plt.figure(figsize=tuple(a.figsize))
    y = top
    for i, fn in enumerate(functions):
        fig.text((left + (nc * w + (nc - 1) * gap) / 2) / W, 1 - (y + 0.05) / H, fn_to_title.get(fn, fn),
                 ha="center", va="top", fontsize=16, fontweight="bold")
        y_plot = y + ta(i)
        first = None
        for j, l in enumerate(ls):
            ax = fig.add_axes([(left + j * (w + gap)) / W, 1 - (y_plot + ph) / H, w / W, ph / H],
                              sharey=first if (a.sharey and j > 0) else None)
            first = ax if j == 0 else first
            if not draw(ax, fn, l):
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color="gray")
            if i == 0:
                ax.set_title(l_label(l, d))
            if i == nr - 1 and xlabel:
                ax.set_xlabel(xlabel, fontsize=14)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=20 if ylabel.startswith(r"$\frac") else 13, labelpad=8)
            elif a.sharey:
                ax.tick_params(labelleft=False)
        y = y_plot + ph + xt
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0, 1.0, 1.0), ncol=4,
               frameon=False, handlelength=2.5, fontsize=16, mode='expand', borderaxespad=0.3)
    os.makedirs(a.outdir, exist_ok=True)
    tag = "-".join(functions) if a.functions else "all"
    stem = f"{a.prefix}{stem0}_{tag}_d{d}_{dtype}"
    fig.savefig(os.path.join(a.outdir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {stem}")


def make_curves(sub, metric, functions, fams, ls, d, dtype, a):
    """Median (line) and band (shaded) over the repetitions versus evaluations / (d + 1)."""
    prefix, ylabel, stem0 = METRICS[metric]
    log = metric not in a.linear
    ds = "default" if a.no_steps else "steps-post"

    def draw(ax, fn, l):
        any_curve = False
        for fam in fams:
            c = curve(rows_of(sub, fn, fam, l, a), d, prefix, a, log)
            if c is None:
                continue
            any_curve = True
            x, med, lo, hi = c
            ax.plot(x, med, color=COLOR[fam], lw=3, drawstyle=ds, rasterized=True)
            ax.fill_between(x, lo, hi, color=COLOR[fam], alpha=a.alpha, lw=0,
                            step=None if a.no_steps else "post", rasterized=True)
        ax.set_xlim(0, XTICKS[-1])
        ax.set_xticks(XTICKS)
        ax.set_yscale("log" if log else "linear")
        if not log:
            ax.set_ylim(bottom=0)
        elif prefix in a.floors:                          # counts: zero is drawn at the floor of the log axis
            ax.set_ylim(bottom=a.floors[prefix])
        return any_curve

    handles = [Line2D([0], [0], color=COLOR[f], lw=3, label=LABEL[f]) for f in fams]
    grid_figure(functions, ls, d, dtype, a, draw, ylabel, handles, stem0)


# ---------------------------------------------------------------------------------------------------------
# tables: ONE table, one block per function (title row, header with the columns, one row per method)
# ---------------------------------------------------------------------------------------------------------
def fmt_num(v, bold=False):
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    m, e = f"{v:.1e}".split("e")
    e = int(e)
    if -2 <= e <= 2:
        s = f"{v:.3g}"
        return rf"\textbf{{{s}}}" if bold else s
    s = rf"{m}\cdot 10^{{{e}}}"
    return rf"$\mathbf{{{s}}}$" if bold else f"${s}$"


def fmt_count(v):
    if v is None or not np.isfinite(v):
        return "--"
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def fmt_range(r, prefix, band):
    """'median [low, high]' of a trace row r (the statistics over the repetitions)."""
    if r is None:
        return "--"
    vals = [r.get(f"{prefix}_{s}", NAN) for s in ("median", band[0], band[1])]
    if any(not isinstance(v, float) or not np.isfinite(v) for v in vals):
        return "--"
    med, lo, hi = vals
    return f"{fmt_count(med)} [{fmt_count(lo)}, {fmt_count(hi)}]"


def tex(s):
    return str(s).replace("_", r"\_")


def title_of(fn):
    return tex(fn_to_title.get(fn, fn))


def pct_tex(s):
    return f"$p_{{{s[1:]}}}$" if s.startswith("p") else s


def sci(v):
    """number as a math fragment: plain for moderate values, m \\cdot 10^{e} otherwise."""
    if v == 0:
        return "0"
    m, e = f"{v:.1e}".split("e")
    e = int(e)
    return f"{v:.3g}" if -2 <= e <= 2 else rf"{m}\cdot 10^{{{e}}}"


def pm_cells(means, stds, mode="sci", best=None):
    """means[i][j], stds[i][j] -> '$mean \\pm std$'; best='min' puts the smallest mean of every column in bold."""
    f = sci if mode == "sci" else (lambda v: f"{v:.2f}")
    nc = len(means[0])
    out = [[None] * nc for _ in means]
    for j in range(nc):
        col = [r[j] for r in means if np.isfinite(r[j])]
        b = min(col) if (col and best == "min") else None
        for i in range(len(means)):
            m, sd = means[i][j], stds[i][j]
            if not (np.isfinite(m) and np.isfinite(sd)):
                out[i][j] = "--"
                continue
            c = f"{f(m)} \\pm {f(sd)}"
            out[i][j] = rf"$\mathbf{{{c}}}$" if (b is not None and m == b) else f"${c}$"
    return out


def latex_table(blocks, subheads, caption, label):
    """blocks: [(function title, method names, cells[i][j] already formatted)]; one block per function:

                    Function 1
        Method   l = 2   l = ...
        ...
    """
    nc = len(subheads)
    head = "Method & " + " & ".join(subheads) + " \\\\"
    lines = ["\\begin{table}[ht]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l%s}" % ("c" * nc), "\\toprule"]
    for b, (title, names, cells) in enumerate(blocks):
        if b:
            lines.append("\\midrule")
        lines += [f"\\multicolumn{{{nc + 1}}}{{c}}{{\\textbf{{{title}}}}} \\\\",
                  head, f"\\cmidrule(lr){{1-{nc + 1}}}"]
        lines += [f"{tex(n)} & " + " & ".join(r) + " \\\\" for n, r in zip(names, cells)]
    lines += ["\\bottomrule", "\\end{tabular}", "\\caption{%s}" % caption, "\\label{%s}" % label, "\\end{table}", ""]
    return lines


def save_tex(a, name, lines):
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, f"{a.prefix}{name}"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[ok] {a.prefix}{name} -> {a.outdir}")


def write_final_table(sub, prefix, desc, mode, best, name, label, functions, fams, ls, d, dtype, a):
    """Mean +- std over the repetitions of a metric at the end of the runs; one block per function,
    rows = methods, columns = l."""
    tl = [l for l in a.table_ls if l in ls] if a.table_ls else ls
    blocks = []
    for fn in functions:
        get = lambda key: [[value_final(rows_of(sub, fn, fam, l, a), key) for l in tl] for fam in fams]
        blocks.append((title_of(fn), [LABEL[f] for f in fams],
                       pm_cells(get(f"{prefix}_mean"), get(f"{prefix}_std"), mode, best)))
    cap = (f"Mean $\\pm$ standard deviation over the repetitions of the {desc} at the end of the runs "
           f"($d={d}$, {dtype}) for different numbers of directions $\\ell$."
           + (" The smallest mean of each column is in bold." if best else "") + " `--' = no data.")
    lines = [f"% final {prefix} (mean +- std); needs \\usepackage{{booktabs}}", ""]
    lines += latex_table(blocks, [l_label(l, d) for l in tl], cap, label)
    save_tex(a, f"{name}_d{d}_{dtype}.tex", lines)


def write_fails_table(sub, functions, fams, ls, d, dtype, a):
    """Cumulative number of line-search failures for l = d: median [band] over the repetitions after
    a.ticks x (d+1) function evaluations; one block per function, rows = methods, columns = budgets."""
    l = pick_l(ls, d)
    blocks = []
    for fn in functions:
        cells = []
        for fam in fams:
            rs = rows_of(sub, fn, fam, l, a)
            cells.append([fmt_range(step_at(rs, t * (d + 1)), "fails", a.band) for t in a.ticks])
        blocks.append((title_of(fn), [LABEL[f] for f in fams], cells))
    cap = (f"Cumulative number of line-search failures ($d={d}$, {dtype}, {l_label(l, d)}): median "
           f"[{pct_tex(a.band[0])}, {pct_tex(a.band[1])}] over the repetitions after "
           f"$\\#\\,\\mathrm{{evals}}/(d+1)$ function evaluations. `--' = the runs stop before.")
    lines = ["% cumulative failures at fixed evaluation budgets (l = d); needs \\usepackage{booktabs}", ""]
    lines += latex_table(blocks, [str(t) for t in a.ticks], cap, "tab:conv-fails")
    save_tex(a, f"fails_table_d{d}_{dtype}.tex", lines)


# ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/convergence_ls.csv", help="summary CSV written by run_conv_exp.py")
    ap.add_argument("--trace-dir", default=None,
                    help="directory with the trace_*.csv files (run_conv_exp.py --trace-dir); used instead of --csv")
    ap.add_argument("--outdir", default=None, help="default: <csv or trace dir>/figures")
    ap.add_argument("--functions", nargs="+", default=None, help="targets to plot (rows); default: all in the data")
    ap.add_argument("--families", nargs="+", default=None, help="families to show; default: all in the data")
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS),
                    help="prog: normalised F curves; step_curve: accepted step size curves; "
                         "fails_curve: cumulative number of line-search failures")
    ap.add_argument("--linear", nargs="*", default=["fails_curve"], choices=list(METRICS),
                    help="curve metrics on a linear y axis (the others are log)")
    ap.add_argument("--d", type=int, default=None, help="dimension (default: the smallest in the data)")
    ap.add_argument("--dtype", default=None, help="float32 / float64 (default: the first in the data)")
    ap.add_argument("--ls", type=int, nargs="*", default=None, help="values of l to show (default: all)")
    ap.add_argument("--band", nargs=2, default=["p25", "p75"], choices=PCT,
                    help="shaded band of the curves and range shown in the failures table")
    ap.add_argument("--alpha", type=float, default=0.2, help="opacity of the band")
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="drop the final steps reached by fewer than this fraction of the runs "
                         "(the 'last row' used for the final table is the last one that remains)")
    ap.add_argument("--no-steps", action="store_true", help="join the points with straight lines (default: steps)")
    ap.add_argument("--sharey", action="store_true", help="share the y axis along each row")
    ap.add_argument("--step0", type=float, default=1.0,
                    help="first step size, drawn at 0 evaluations in the step curves (negative value to omit)")
    ap.add_argument("--gap", type=float, default=1.0, help="horizontal space between subplots, in inches")
    ap.add_argument("--vgap", type=float, default=0.6, help="vertical space below each row of subplots, in inches")
    ap.add_argument("--figsize", type=float, nargs=2, default=[15, 11], help="figure size in inches")
    ap.add_argument("--floor", type=float, default=1e-16, help="values are clipped below this (log axis)")
    ap.add_argument("--fails-floor", type=float, default=0.5,
                    help="failure counts are clipped below this on the log axis (zero failures are drawn here)")
    ap.add_argument("--prefix", default="", help="prefix for the output file names")
    ap.add_argument("--no-tables", action="store_true", help="do not write the LaTeX tables")
    ap.add_argument("--table-ls", type=int, nargs="*", default=None,
                    help="values of l in the final table (default: all values of l in the data)")
    ap.add_argument("--ticks", type=int, nargs="*", default=[5, 10, 15, 20],
                    help="evaluations / (d + 1) at which the failures table is read")
    a = ap.parse_args()
    a.floors = {"fails": a.fails_floor}                       # lower limit of the log axis of the failure counts
    a.start = {"fails": 0.0}                                  # cumulative failures start at 0
    if a.step0 >= 0:
        a.start["step"] = a.step0                             # first step size
    a.outdir = a.outdir or os.path.join(os.path.abspath(a.trace_dir or os.path.dirname(os.path.abspath(a.csv))),
                                        "figures")

    rows, paths = read_path(a.trace_dir or a.csv)
    if not rows:
        raise SystemExit(f"no rows in {paths}")
    functions, d, dtype, fams, ls, sub = common_selection(rows, a.functions, a.d, a.dtype, a.families, a.ls)

    # ---- figures
    for metric in a.metrics:
        prefix = METRICS[metric][0]
        miss = have(sub, ["evals_median", f"{prefix}_median", f"{prefix}_{a.band[0]}", f"{prefix}_{a.band[1]}"])
        if miss:
            print(f"[skip] metric '{metric}': columns {miss} not found (available: {sorted(sub[0])})")
        else:
            make_curves(sub, metric, functions, fams, ls, d, dtype, a)

    # ---- tables
    if not a.no_tables:
        miss = have(sub, ["prog_mean", "prog_std"])
        if miss:
            print(f"[skip] final prog table: columns {miss} not found")
        else:
            write_final_table(sub, "prog", r"normalised function value $\frac{F(x_k)-F^*}{F(x_0)-F^*}$", "sci", "min",
                              "final_prog_table", "tab:conv-final-prog", functions, fams, ls, d, dtype, a)
        miss = have(sub, ["fails_median", f"fails_{a.band[0]}", f"fails_{a.band[1]}"])
        if miss:
            print(f"[skip] failures table: columns {miss} not found")
        else:
            write_fails_table(sub, functions, fams, ls, d, dtype, a)


if __name__ == "__main__":
    main()