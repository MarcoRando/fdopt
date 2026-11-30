import argparse
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plot_common import COLOR, LABEL, MARKER, ORDER  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titlesize": 14, "axes.labelsize": 10,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "grid.alpha": 0.5})

WANTED = ["spherical", "gaussian", "rademacher", "coordinate", "householder",
          "butterfly", "permuted_householder", "qr"]
direction_type = [f for f in ORDER if f in WANTED]          # keep the global ordering

l_labels = ["2", "d/3", "d/2", "4d/5", "d"]

ap = argparse.ArgumentParser()
ap.add_argument("base_path", help="directory with the CSV files (one per problem)")
ap.add_argument("out_path", nargs="?", default="./cutest_benchmark_frac_solved.pdf", help="output figure")
ap.add_argument("--table-out", default=None, help="output LaTeX table (default: <out_path without extension>_table.tex)")
ap.add_argument("--no-table", action="store_true", help="do not write the LaTeX table")
ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.5, 1, 2, 5, 10],
                help="thresholds tau shown in the table for l < d")
ap.add_argument("--taus-d", type=float, nargs="+", default=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1],
                help="thresholds tau shown in the table for l = d")
args = ap.parse_args()
base_path, out_path = args.base_path, args.out_path
table_path = args.table_out or os.path.splitext(out_path)[0] + "_table.tex"

results = {t: [[] for _ in l_labels] for t in direction_type}

for filename in sorted(os.listdir(base_path)):
    if not filename.endswith(".csv"):
        continue
    data = pd.read_csv(os.path.join(base_path, filename))
    d = data["dimension"].values[0]
    num_directions = [2, d // 3, d // 2, round(d * (4 / 5)), d]
    for t in direction_type:
        for i, l in enumerate(num_directions):
            data_l = data[data["l"] == l]
            results[t][i].append(np.mean(data_l[data_l["directions"] == t]["err"].values))


def frac_solved(values, taus):
    """fraction of the problems with (averaged) error < tau, for every tau (same definition as in the plot)."""
    r = np.sort(np.asarray(values, dtype=float))
    return np.searchsorted(r, taus, side="left") / r.shape[0]


# ---------------------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(l_labels), figsize=(16, 4))

for i, ax in enumerate(axes):
    taus = np.logspace(-1, 1, 5000) if i < len(l_labels) - 1 else np.logspace(-7, 1, 5000)
    ax.set_title(rf"$\ell = {l_labels[i]}$")
    for t in direction_type:
        y = frac_solved(results[t][i], taus)
        ax.plot(taus, y, "-", lw=3, c=COLOR[t], rasterized=True)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(axis='both', labelsize=13)
    ax.set_xlabel(r"$\tau$", fontsize=16)
    if i == 0:
        ax.set_ylabel(r"$\rho_{grad}(\tau)$", fontsize=16, labelpad=8)

handles = [Line2D([0], [0], color=COLOR[t], lw=3, label=LABEL[t]) for t in direction_type]
ncol = 4# min(len(handles), 5)
#fig.tight_layout()
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0, 1.0, 1.0), ncol=ncol,
           frameon=False, handlelength=2.5, fontsize=14, mode='expand', borderaxespad=0.2)
#fig.subplots_adjust(bottom=0.32)
fig.tight_layout(rect=(0.0, 0.15, 1.0,1.0))
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print(f"[ok] {out_path}")


# ---------------------------------------------------------------------------------------------------------
# table: ONE table, one block per l (title row, header with the thresholds tau, one row per method);
# every cell is the fraction of solved problems rho_grad(tau) = #{problems with error < tau} / #problems
# ---------------------------------------------------------------------------------------------------------
def tex(s):
    return str(s).replace("_", r"\_")


def fmt_tau(t):
    """threshold as a math fragment: plain for 1e-2 <= tau < 100, m \\cdot 10^{e} otherwise."""
    if 1e-2 <= t < 100:
        return f"{t:g}"
    e = int(np.floor(np.log10(t)))
    m = t / 10 ** e
    return f"10^{{{e}}}" if abs(m - 1) < 1e-9 else f"{m:g}\\cdot 10^{{{e}}}"


def write_table(path):
    n_prob = len(results[direction_type[0]][0])
    lines = ["% fraction of solved problems rho_grad(tau); needs \\usepackage{booktabs}", "",
             "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}"]
    nc = max(len(args.taus), len(args.taus_d))
    lines += ["\\begin{tabular}{l%s}" % ("c" * nc), "\\toprule"]
    for i, lab in enumerate(l_labels):
        taus = np.array(args.taus_d if i == len(l_labels) - 1 else args.taus, dtype=float)
        if i:
            lines.append("\\midrule")
        lines += [f"\\multicolumn{{{nc + 1}}}{{c}}{{\\textbf{{$\\ell = {lab}$}}}} \\\\",
                  "Method & " + " & ".join(f"$\\tau = {fmt_tau(t)}$" for t in taus)
                  + " & " * (nc - len(taus)) + " \\\\",
                  f"\\cmidrule(lr){{1-{nc + 1}}}"]
        for t in direction_type:
            cells = [f"{v:.2f}" for v in frac_solved(results[t][i], taus)]
            lines.append(f"{tex(LABEL[t])} & " + " & ".join(cells) + " & " * (nc - len(taus)) + " \\\\")
    cap = (f"Fraction of solved problems $\\rho_{{\\mathrm{{grad}}}}(\\tau)$, i.e., the fraction of the $n={n_prob}$ "
           f"CUTEst problems for which the gradient approximation error, averaged over the available runs, is "
           f"smaller than $\\tau$, for different numbers of directions $\\ell$.")
    lines += ["\\bottomrule", "\\end{tabular}", "\\caption{%s}" % cap, "\\label{tab:cutest-frac-solved}",
              "\\end{table}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[ok] {path}")


if not args.no_table:
    write_table(table_path)