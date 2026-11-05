import os
import re

import matplotlib.pyplot as plt
import numpy as np

c_CGS = 299792458e2

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.edgecolor": "0.15",
    "axes.linewidth": 1.3,
    "legend.frameon": False,
    "legend.fontsize": 16,
    "axes.labelsize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 8,
    "ytick.major.size": 8,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 5,
    "ytick.minor.size": 5,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,
    "lines.dash_capstyle": "round",
    "lines.dashed_pattern": [4.0, 4.0],
    "lines.dotted_pattern": [0.01, 2.2],
})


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
        SR fit (complexity 25) of delta = log10 Lambda - log10 Lambda_inc
            = lam1 xc + lam2 xc / a + xc^2 h^3 / a,
            h = c0 - a + xc - xc^3 - c1 xc / a^2.
        Constants are kept to 5 significant figures, which gives a rounding
        error about 100 times smaller than the fit error.
    """
    lam1, lam2 = 3.8591, -0.59200
    h = -0.81136 - a + xc - xc**3 - 0.076573 * xc / a**2
    return lam1 * xc + lam2 * xc / a + xc**2 * h**3 / a


dataset_folder = "../data/dataset-A/"
A_PLOT = [0.6, 0.45, 0.33, 0.30, 0.25]
XC_MIN = 0.001
XBAR_RANGE = (-2.5, -0.3)
PLOT_FILE = "../plots/lambda_fit.pdf"

fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, figsize=(10, 8),
                                 gridspec_kw={"height_ratios": [3, 1]})
axins = ax.inset_axes([0.56, 0.52, 0.42, 0.45])
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for a, color in zip(A_PLOT, colors):
    data, _, _, _ = read_res_file(os.path.join(dataset_folder, f"a_{a:.4f}.res"))
    xc = data[:, 0] / (data[:, 1] * c_CGS**2)
    keep = xc > XC_MIN
    xc, log_lam = xc[keep], np.log10(data[keep, 10])
    xbar = np.log10(xc)
    log_inc = log_lambda_inc(xc)
    log_fit = log_inc + delta_fit(xc, a)

    ax.plot(xbar, log_lam, color=color, alpha=0.8, label=rf"$a={a}$")
    for axis in (ax, axins):
        axis.plot(xbar, log_fit, "--", color=color)
    axins.plot(xbar, log_lam, color=color, alpha=0.8)
    ax_res.plot(xbar, 100 * (10**(log_fit - log_lam) - 1), "--", color=color, alpha=0.8)
    # ax_res.plot(xbar, 100 * (10**(log_inc - log_lam) - 1), ":", lw=2.4, color=color, alpha=0.8)

ax.plot([], [], "--", color="k", label="SR fit")
x = np.linspace(*XBAR_RANGE, 200)
for axis in (ax, axins):
    axis.plot(x, log_lambda_inc(10**x), ":", lw=2.4, color="k", alpha=0.8,
              label="Newtonian" if axis is ax else None)

axins.set_xlim(-0.8, -0.3)
axins.set_ylim(0.6, 2.2)
axins.set_xticks([-0.8, -0.6, -0.4])
axins.tick_params(labelsize=14)

ax_res.set_xlim(*XBAR_RANGE)
ax.set_ylim(0, 11)
ax_res.set_xlabel(r"$\bar{x} = \log_{10} x_c$")
ax.set_ylabel(r"$\log_{10}\Lambda$")
ax_res.set_ylabel(r"Residual in $\Lambda$ $\left[\%\right]$")
ax.legend(loc="lower left")

fig.savefig(PLOT_FILE, bbox_inches="tight")
plt.show()
