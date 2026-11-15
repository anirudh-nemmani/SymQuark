import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter

SCALE = 3
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.linewidth": 1.3 * SCALE / 2,
    "axes.labelsize": 9.5 * SCALE,
    "axes.labelpad": 2.0 * SCALE,
    "xtick.major.pad": 2.0 * SCALE,
    "ytick.major.pad": 2.0 * SCALE,
    "xtick.labelsize": 8 * SCALE,
    "ytick.labelsize": 8 * SCALE,
    "legend.fontsize": 7.5 * SCALE,
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "lines.linewidth": 0.8 * SCALE,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.5 * SCALE,
    "ytick.major.size": 3.5 * SCALE,
    "xtick.minor.size": 2 * SCALE,
    "ytick.minor.size": 2 * SCALE,
    "xtick.major.width": 0.6 * SCALE,
    "ytick.major.width": 0.6 * SCALE,
    "xtick.minor.width": 0.4 * SCALE,
    "ytick.minor.width": 0.4 * SCALE,
    "lines.dash_capstyle": "round",
    "lines.dashed_pattern": [3.0, 2.5],
    "lines.dotted_pattern": [0.01, 2.0],
})

## one colour per value of a, the same in every figure (a = 1/3 uses the 0.33 colour); no blue or
## orange, which are kept for the ET-CE and LVK posteriors
A_COLOR = {0.20: "#2ca02c", 0.25: "#e6ab02", 0.30: "#1b9e77", 0.33: "#d62728", 0.40: "#8c564b",
           0.45: "#7f7f7f", 0.60: "#9467bd", 0.80: "#bcbd22", 1.00: "#000000"}
SLY4_COLOR = "#7570b3"            ## SLy4, as in the Lambda-compactness figure (dash-dot there and here)


def a_label(a):
    """'a = 1/3' for a = 1/3, else 'a = 0.33' etc."""
    return r"$a = 1/3$" if abs(a - 1 / 3) < 1e-3 else rf"$a = {a:g}$"


def read_res_file(filename):
    """Returns (data_array, a, rho_0, n_0); data_array is cut at maximum mass.
    Columns: [PC, ROC, NC, R(KM), M/MSOL, A(E58), MPROP/MSOL, I(E45), y(R), k2, Lambda]"""
    rho_0 = n_0 = a = None
    data_started = False
    data_lines = []
    with open(filename, "r") as file:
        for line in file:
            if "rho_0=" in line:
                match = re.search(
                    r"rho_0=\s*([\d.D+\-]+)\s+n_0=\s*([\d.D+\-]+)\s+a=\s*([\d.D+\-]+)", line)
                if match:
                    rho_0 = float(match.group(1).replace("D", "E"))
                    n_0 = float(match.group(2).replace("D", "E"))
                    a = float(match.group(3))
            elif data_started:
                if line.strip() and line.lstrip()[0].isdigit():
                    data_lines.append([float(x.replace("D", "E")) for x in line.split()])
            elif line.strip().startswith("PC"):
                data_started = True
    if a is None or rho_0 is None:
        raise ValueError(f"{filename}: no 'rho_0=' / 'a=' in the header")
    data_array = np.array(data_lines)
    max_idx = np.argmax(data_array[:, 4])
    return data_array[: max_idx + 1], a, rho_0, n_0


def read_tab_file(filename):
    """A hadronic TOV table (plain numbers, M/MSOL in column 4, Lambda in column 10), cut at maximum mass."""
    data = np.loadtxt(filename)
    return data[: np.argmax(data[:, 4]) + 1]


SLY_FILE = "../data/misc/slyk2.tab"
QS_FILE = "../data/dataset-A/a-0.3300.res"
M_MARK = (0.4, 0.5, 1.8, 1.9)     ## injected component masses (M_sun) of the low- and high-mass binaries
## markers at those masses, sizes in printed points x SCALE: big enough to stand out on the 0.8 pt curves
MARK = {"marker": "o", "ms": 4.0 * SCALE, "mec": "white", "mew": 0.6 * SCALE}
XLIM, YLIM = (0.3, 2.2), (1.0, 1.0e6)
PLOT_FILE = "../plots/lambda-mass-sly4-qs.pdf"

qs, a, rhos, _ = read_res_file(QS_FILE)
sly = read_tab_file(SLY_FILE)
CURVES = [  ## (M, Lambda, label, colour, line style)
    (sly[:, 4], sly[:, 10], "SLy4", SLY4_COLOR, "-."),
    (qs[:, 4], qs[:, 10], "QS EOS", A_COLOR[round(a, 2)], "-"),
     # rf"{a_label(a)[:-1]},\ \rho_s = {rhos / 1e14:g}\times10^{{14}}\,\mathrm{{g/cm^3}}$", A_COLOR[round(a, 2)], "-"),
]

fig, ax = plt.subplots(figsize=(3.375 * SCALE, 2.7 * SCALE), layout="constrained")

handles = []
for m, lam, label, color, ls in CURVES:
    ax.plot(m, lam, ls, color=color)
    if min(M_MARK) < m[0] or max(M_MARK) > m[-1]:
        print(f"Warning: {label}: the marked masses go beyond M = {m[0]:.3g}-{m[-1]:.3g}; markers are clamped.")
    lam_mark = 10 ** np.interp(M_MARK, m, np.log10(lam))
    ## the stars at the injected masses, in the curve's colour with a white edge
    ax.plot(M_MARK, lam_mark, ls="none", color=color, zorder=5, **MARK)
    handles.append(Line2D([], [], ls=ls, color=color, label=label, **MARK))
    print("   markers:", ", ".join(f"Lambda({mm}) = {lm:.4g}" for mm, lm in zip(M_MARK, lam_mark, strict=True)))
    print(f"{label}: Mmax = {m[-1]:.4f} Msun, Lambda(Mmax) = {lam[-1]:.3g}")

ax.set_yscale("log")
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.xaxis.set_major_locator(MultipleLocator(0.5))
ax.xaxis.set_minor_locator(MultipleLocator(0.1))
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10)), numticks=20))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"$M\ ({\rm M}_\odot)$")
ax.set_ylabel(r"$\Lambda$")
ax.legend(handles=handles, loc="upper right")

fig.savefig(PLOT_FILE)
