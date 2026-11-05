import os
import re

import matplotlib.pyplot as plt
import numpy as np

c_CGS = 299792458e2
G_CGS = 6.67430e-8
MSUN_CGS = 1.988416e33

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

def mass_inc(xc, rhos):
    """Mass of the incompressible star (M_sun) for xc and surface density (g/cm^3)."""
    beta = np.sqrt(3 * c_CGS**6 / (32 * np.pi * G_CGS**3 * MSUN_CGS**2 * rhos))
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5

def delta_mass_fit(xc, a, rhos):
    """M_inc - M (M_sun) from a rough power law, no SR."""
    eta = 2.5 * (2 * a / (a + 1))**(-0.75)
    return 1.4e-3 * (rhos * 1e-15)**(-1 / 2) * (13 * xc)**eta

def delta_fit(xc, a):
    """
        SR fit (complexity 19) of delta = 1 - M/M_inc = (xc/a) * (nu + xc * g(xc, a)).
        The precision of digits were truncated to 5 digits because
        it produce 100 times smaller error than the fit error.
    """
    nu = -0.14807
    g = (0.74045 * xc**3 / (((xc + a)**3 + a) * a**2) + 0.45055) / np.sqrt(xc)
    return (xc / a) * (nu + xc * g)

dataset_folder = "../data/dataset-A/"
A_PLOT = [0.6, 0.45, 0.33, 0.30, 0.25]
XC_MIN = 0.002
XC_RANGE = (0.02, 0.45)
PLOT_FILE = "../plots/mass_fit.pdf"

fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, figsize=(10, 8),
                                 gridspec_kw={"height_ratios": [3, 1]})
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for a, color in zip(A_PLOT, colors):
    data, _, rhos, _ = read_res_file(os.path.join(dataset_folder, f"a_{a:.4f}.res"))
    xc = data[:, 0] / (data[:, 1] * c_CGS**2)
    keep = xc > XC_MIN
    xc, M = xc[keep], data[keep, 4]
    M_inc = mass_inc(xc, rhos)
    M_fit = M_inc * (1 - delta_fit(xc, a))
    M_fit2 = M_inc - delta_mass_fit(xc, a, rhos)

    ax.plot(xc, M, color=color, alpha=0.8, label=rf"$a={a}$")
    ax.plot(xc, M_fit2, ":", lw=2.4, color=color)
    ax.plot(xc, M_fit, "--", color=color)

    ax_res.plot(xc, 100 * (M_fit2 / M - 1), ":", lw=2.4, color=color, alpha=0.4)
    ax_res.plot(xc, 100 * (M_fit / M - 1), "--", color=color, alpha=0.8)

ax.plot([], [], ":", lw=2.4, color="k", label="Approx. fit")
ax.plot([], [], "--", color="k", label="SR fit")

x = np.linspace(*XC_RANGE, 200)
ax.plot(x, mass_inc(x, rhos), "-.", color="k", alpha=0.8, label="Incompressible")

ax_res.set_xlim(*XC_RANGE)
ax.set_ylim(0.1, 3)
ax_res.set_xlabel(r"$x_c$")
ax.set_ylabel(r"$M\ \left[{\rm M}_\odot\right]$")
ax_res.set_ylabel(r"Residual $\left[\%\right]$")
ax.legend(loc="lower right")

fig.savefig(PLOT_FILE, bbox_inches="tight")
plt.show()
