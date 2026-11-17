import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

c_CGS = 299792458e2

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


def a_label(a):
    """'a = 1/3' for a = 1/3, else 'a = 0.33' etc."""
    return r"$a = 1/3$" if abs(a - 1 / 3) < 1e-3 else rf"$a = {a:g}$"

def read_res_file(filename):
    """Returns (data_array, a, rhos, n_0); data_array is cut at maximum mass.
    Columns: [PC, ROC, NC, R(KM), M/MSOL, A(E58), MPROP/MSOL, I(E45), y(R), k2, Lambda]"""
    rhos = n_0 = a = None
    data_started = False
    data_lines = []
    with open(filename, "r") as file:
        for line in file:
            if "rho_0=" in line:
                match = re.search(
                    r"rho_0=\s*([\d.D+\-]+)\s+n_0=\s*([\d.D+\-]+)\s+a=\s*([\d.D+\-]+)", line)
                if match:
                    rhos = float(match.group(1).replace("D", "E"))
                    n_0 = float(match.group(2).replace("D", "E"))
                    a = float(match.group(3))
            elif data_started:
                if line.strip() and line.lstrip()[0].isdigit():
                    data_lines.append([float(x.replace("D", "E")) for x in line.split()])
            elif line.strip().startswith("PC"):
                data_started = True
    data_array = np.array(data_lines)
    max_idx = np.argmax(data_array[:, 4])
    return data_array[: max_idx + 1], a, rhos, n_0

def log_lambda_inc(xc):
    """log10 Lambda of the incompressible star in the Newtonian limit."""
    return -5 * np.log10(xc) - 6 * np.log10(2)

def delta_fit(xc, a):
    """
        SR fit (complexity 33) of delta = log10 Lambda - log10 Lambda_inc
            = (LAM0 + LAM1 u) xc + xc^2 g(xc, u),   u = 1/a,
            g = 2 xc - u - k0 - k1^2 (k2 - u)^2 + [(u (1 - xc) - k3) ((k4 - xc u)^4 - k5)]^2.
        LAM0 and LAM1 are fixed analytically. The constants are kept to
        6 significant figures, which gives a rounding error about 100 times
        smaller than the fit error.
    """
    LAM0 = 60 / (7 * np.log(10))    ## O(x_c), GR incompressible star
    LAM1 = -9 / (7 * np.log(10))    ## O(x_c / a), first-order compressibility
    u = 1 / a
    g = (2 * xc - u - 1.12556 - (0.674620 * (2.63726 - u))**2
         + ((u * (1 - xc) - 1.68673) * ((0.123353 - xc * u)**4 - 0.450855))**2)
    return (LAM0 + LAM1 * u) * xc + xc**2 * g

dataset_folder = "../data/dataset-A/"
A_PLOT = [0.6, 0.45, 0.33, 0.30, 0.25]
XC_MIN = 0.001
XBAR_RANGE = (-2.5, -0.3)
PLOT_FILE = "../plots/lambda-fit.pdf"

fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, figsize=(3.375 * SCALE, 2.9 * SCALE),
                                 gridspec_kw={"height_ratios": [3, 1.2]}, layout="constrained")
layout = fig.get_layout_engine()
if isinstance(layout, ConstrainedLayoutEngine):        ## checks the type, so Pyright knows set() takes these
    layout.set(hspace=0.02, h_pad=0.02)
axins = ax.inset_axes([0.53, 0.50, 0.44, 0.46])
DOT_LW = 1.2 * SCALE

for a in A_PLOT:
    color = A_COLOR[round(a, 2)]
    data, _, _, _ = read_res_file(os.path.join(dataset_folder, f"a-{a:.4f}.res"))
    xc = data[:, 0] / (data[:, 1] * c_CGS**2)
    keep = xc > XC_MIN
    xc, log_lam = xc[keep], np.log10(data[keep, 10])
    xbar = np.log10(xc)
    log_fit = log_lambda_inc(xc) + delta_fit(xc, a)

    for axis in (ax, axins):
        axis.plot(xbar, log_lam, color=color, alpha=0.8)
        axis.plot(xbar, log_fit, "--", color=color)
    ax_res.plot(xbar, 100 * (10**(log_fit - log_lam) - 1), "--", color=color)

x = np.linspace(*XBAR_RANGE, 200)
for axis in (ax, axins):
    axis.plot(x, log_lambda_inc(10**x), ":", lw=DOT_LW, color="k", alpha=0.8)

axins.set_xlim(-0.8, -0.3)
axins.set_ylim(0.6, 2.2)
axins.set_xticks([-0.7, -0.5])
axins.tick_params(labelsize=5.0 * SCALE)    ## as the other insets

ax_res.axhline(0, color="0.5", lw=0.5 * SCALE, zorder=0)
ax_res.set_xlim(*XBAR_RANGE)
ax.set_ylim(0, 11)
ax_res.set_xlabel(r"$\bar{x} = \log_{10} x_c$")
ax.set_ylabel(r"$\log_{10}\Lambda$")
ax_res.set_ylabel(r"$\Delta\Lambda/\Lambda\ (\%)$")
fig.align_ylabels([ax, ax_res])

a_handles = [Line2D([], [], color=A_COLOR[round(a, 2)], label=a_label(a)) for a in A_PLOT]
style_handles = [Line2D([], [], ls="--", color="k", label="SR fit"),
                 Line2D([], [], ls=":", lw=DOT_LW, color="k", label="Newtonian")]
ax.add_artist(ax.legend(handles=a_handles, loc="lower left"))
ax.legend(handles=style_handles, loc="lower left", bbox_to_anchor=(0.27, 0.0))

fig.savefig(PLOT_FILE)
