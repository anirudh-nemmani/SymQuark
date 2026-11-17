import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

c_CGS = 299792458e2        ## speed of light (cm/s), exact
GC2_CGS = 7.4261602691e-29  ## G/c^2 (cm/g): G = 6.67430e-8 (CODATA 2022)
MSUN_CGS = 1.9884098707e33  ## M_sun (g) = (GM)_sun / G, IAU 2015 nominal (GM)_sun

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
    if a is None or rhos is None:
        raise ValueError(f"{filename}: no 'rho_0=' / 'a=' in the header")
    data_array = np.array(data_lines)
    max_idx = np.argmax(data_array[:, 4])
    return data_array[: max_idx + 1], a, rhos, n_0

def mass_inc(xc, rhos):
    """Mass of the incompressible star (M_sun) for xc and surface density (g/cm^3)."""
    beta = np.sqrt(3 / (32 * np.pi * GC2_CGS**3 * rhos)) / MSUN_CGS
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5

def delta_mass_fit(xc, a, rhos):
    """M_inc - M (M_sun) from a rough power law, no SR."""
    eta = 2.5 * (2 * a / (a + 1))**(-0.75)
    return 1.4e-3 * (rhos * 1e-15)**(-1 / 2) * (13 * xc)**eta

def delta_fit(xc, a):
    """
        SR fit (complexity 28) of delta = 1 - M/M_inc = xc u (nu + xc g(xc, u)),
        with u = 1/a, nu = -0.1 fixed, and
            g = k0 - k1 xc + k2 u - k3 u^2 + k4 xc^3 u^5 (xc + k5),
        so delta -> 0 as a -> infinity. Constants are kept to 5 significant
        figures, which gives a rounding error about 100 times smaller than
        the fit error.
    """
    u = 1 / a
    g = (0.76798 - 0.82805 * xc + 0.13200 * u - 0.0083967 * u**2
         + 0.21975 * xc**3 * u**5 * (xc + 0.018877))
    return xc * u * (-0.1 + xc * g)

dataset_folder = "../data/dataset-A/"
A_PLOT = [0.6, 0.45, 0.33, 0.30, 0.25]
XC_MIN = 0.002
XC_RANGE = (0.02, 0.45)
PLOT_FILE = "../plots/mass-fit.pdf"

fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, figsize=(3.375 * SCALE, 2.9 * SCALE),
                                 gridspec_kw={"height_ratios": [3, 1.2]}, layout="constrained")
layout = fig.get_layout_engine()
if isinstance(layout, ConstrainedLayoutEngine):        ## checks the type, so Pyright knows set() takes these
    layout.set(hspace=0.02, h_pad=0.02)
DOT_LW = 1.2 * SCALE

rhos_files = set()                                     ## rho_s of every sequence, for the incompressible curve
for a in A_PLOT:
    color = A_COLOR[round(a, 2)]
    data, _, rhos, _ = read_res_file(os.path.join(dataset_folder, f"a-{a:.4f}.res"))
    rhos_files.add(rhos)
    xc = data[:, 0] / (data[:, 1] * c_CGS**2)
    keep = xc > XC_MIN
    xc, M = xc[keep], data[keep, 4]
    M_inc = mass_inc(xc, rhos)
    M_fit = M_inc * (1 - delta_fit(xc, a))
    M_fit2 = M_inc - delta_mass_fit(xc, a, rhos)

    ax.plot(xc, M, color=color, alpha=0.8)
    ax.plot(xc, M_fit2, ":", lw=DOT_LW, color=color)
    ax.plot(xc, M_fit, "--", color=color)

    ax_res.plot(xc, 100 * (M_fit2 / M - 1), ":", lw=DOT_LW, color=color, alpha=0.5)
    ax_res.plot(xc, 100 * (M_fit / M - 1), "--", color=color)

if len(rhos_files) != 1:
    raise ValueError(f"the sequences have different rho_s {sorted(rhos_files)}: the incompressible curve needs one")
rhos_inc = rhos_files.pop()
x = np.linspace(*XC_RANGE, 200)
ax.plot(x, mass_inc(x, rhos_inc), "-.", color="k", alpha=0.8)

ax_res.axhline(0, color="0.5", lw=0.5 * SCALE, zorder=0)
ax_res.set_xlim(*XC_RANGE)
ax.set_ylim(0.1, 3)
ax_res.set_xlabel(r"$x_c$")
ax.set_ylabel(r"$M\ ({\rm M}_\odot)$")
ax_res.set_ylabel(r"$\Delta M/M\ (\%)$")

a_handles = [Line2D([], [], color=A_COLOR[round(a, 2)], label=a_label(a)) for a in A_PLOT]
style_handles = [Line2D([], [], ls="-.", color="k", label="Incompressible"),
                 Line2D([], [], ls="--", color="k", label="SR fit"),
                 Line2D([], [], ls=":", lw=DOT_LW, color="k", label="Approx. fit")]
ax.add_artist(ax.legend(handles=a_handles, loc="upper left"))
ax.legend(handles=style_handles, loc="lower right")
fig.align_ylabels([ax, ax_res])

fig.savefig(PLOT_FILE)
