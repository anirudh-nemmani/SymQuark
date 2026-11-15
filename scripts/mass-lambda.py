import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
from bilby.core.result import read_in_result
from bilby.gw.conversion import luminosity_distance_to_redshift
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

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
    if a is None:
        raise ValueError(f"{filename}: no 'a=' in the header")
    data_array = np.array(data_lines)
    max_idx = np.argmax(data_array[:, 4])
    return data_array[: max_idx + 1], a, rho_0, n_0

## 1, 2, 3 sigma in 2-D (98.9, 86.5, 39.3%), the same regions as in the corner and EOS posterior plots
LEVELS_2D = tuple(1.0 - np.exp(-0.5 * np.array([3.0, 2.0, 1.0])**2))

def kde_with_levels(x, y, probs=LEVELS_2D, n=200, pad=0.2):
    """2D KDE of (x, y) on a padded grid, and the density levels that enclose the
    given probabilities (3, 2, 1 sigma in 2-D), in increasing order."""
    kde = stats.gaussian_kde(np.vstack([x, y]))
    gx = np.linspace(x.min() - pad * np.ptp(x), x.max() + pad * np.ptp(x), n)
    gy = np.linspace(y.min() - pad * np.ptp(y), y.max() + pad * np.ptp(y), n)
    X, Y = np.meshgrid(gx, gy)
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    z = np.sort(Z.ravel())[::-1]
    cdf = np.cumsum(z) / z.sum()
    levels = [z[np.searchsorted(cdf, p)] for p in probs]
    return X, Y, Z, levels

## one colour per value of a, the same in every figure (a = 1/3 uses the 0.33 colour); no blue or
## orange, which are kept for the ET-CE and LVK posteriors
A_COLOR = {0.20: "#2ca02c", 0.25: "#e6ab02", 0.30: "#1b9e77", 0.33: "#d62728", 0.40: "#8c564b",
           0.45: "#7f7f7f", 0.60: "#9467bd", 0.80: "#bcbd22", 1.00: "#000000"}


def a_label(a):
    """'a = 1/3' for a = 1/3, else 'a = 0.33' etc."""
    return r"$a = 1/3$" if abs(a - 1 / 3) < 1e-3 else rf"$a = {a:g}$"

A_TAGS = ["0p2", "0p33", "0p4", "0p6", "0p8", "1p0"]     ## file names; a itself is read from each file
RHOS = [("4e14", "-", r"$\rho_s = 4\times10^{14}$"), ("9e14", "--", r"$\rho_s = 9\times10^{14}$")]
GW170817_FILE = "../data/gw-results/GW170817-GWTC-1.hdf5"
PE_DIR = "../data/gw-results/quark/"

PE_RUNS = [
    ("ET-CE, low mass", PE_DIR + "low-mass-analysis-ETCE-result.hdf5", "#56B4E9"), #56B4E9
    ("ET-CE, high mass", PE_DIR + "high-mass-analysis-ETCE-result.hdf5", "#0072B2"),
    ("LVK, low mass", PE_DIR + "low-mass-analysis-A1H1K1L1V1-result.hdf5", "#CC79A7"),
    ("LVK, high mass", PE_DIR + "high-mass-analysis-A1H1K1L1V1-result.hdf5", "#D55E00"),
]

## injected stars (source-frame M in M_sun, Lambda): low-mass and high-mass binaries
INJECTION = [(0.501723, 45544.1), (0.402338, 106555.0),
             (1.90037, 65.5479), (1.80006, 104.152)]

GW_COLORS = ("0.25", "0.6")             ## GW170817 m_1, m_2: greys, so they cannot be mistaken for an a curve
BAND_ALPHAS = [0.35, 0.55, 0.75]        ## 3, 2, 1 sigma
LINE_ALPHAS = [0.4, 0.7, 1.0]
PLOT_FILE = "../plots/mass-lambda.pdf"

fig, ax = plt.subplots(figsize=(3.375 * SCALE, 3.0 * SCALE), layout="constrained")

a_values = []
for rho_tag, ls, _ in RHOS:
    m_max, a_values = [], []
    for a_tag in A_TAGS:
        data, a, _, _ = read_res_file(f"../data/misc/rho-{rho_tag}-a-{a_tag}.res")
        ax.plot(data[:, 4], data[:, 10], ls, color=A_COLOR[round(a, 2)])
        m_max.append(data[-1, 4])
        a_values.append(a)
    ## approximate Lambda at the maximum mass, Lambda_min ~ 2.1 (2a/(a+1))^(-3.5)
    lam_min = [2.1 * (2 * a / (a + 1))**-3.5 for a in a_values]
    ax.plot(m_max, lam_min, ":", color="k", alpha=0.5, lw=1.2 * SCALE)

with h5py.File(GW170817_FILE, "r") as f:
    dset = f["IMRPhenomPv2NRT_lowSpin_posterior"]
    if not isinstance(dset, h5py.Dataset):
        raise TypeError(f"{GW170817_FILE}: the posterior is not a dataset")
    gw_post = dset[()]                             ## structured array, one field per parameter
z = luminosity_distance_to_redshift(gw_post["luminosity_distance_Mpc"])
gw = [(gw_post["m1_detector_frame_Msun"] / (1 + z), gw_post["lambda1"]),
      (gw_post["m2_detector_frame_Msun"] / (1 + z), gw_post["lambda2"])]
for (mass, lam), color in zip(gw, GW_COLORS, strict=True):
    X, Y, Z, levels = kde_with_levels(mass, lam)
    for level, alpha in zip(levels, LINE_ALPHAS, strict=True):
        ax.contour(X, Y, Z, levels=[level], colors=color, linewidths=0.5 * SCALE, alpha=alpha)

for _label, path, color in reversed(PE_RUNS):        ## LVK first, ET-CE drawn on top
    post = read_in_result(path).posterior
    for star in (1, 2):
        mass, lam = post[f"mass_{star}_source"].to_numpy(), post[f"lambda_{star}"].to_numpy()
        X, Y, Z, levels = kde_with_levels(mass[lam > 0], np.log10(lam[lam > 0]))
        edges = levels + [Z.max()]
        for i, alpha in enumerate(BAND_ALPHAS):
            if edges[i + 1] > edges[i]:
                ax.contourf(X, 10**Y, Z, levels=[edges[i], edges[i + 1]], colors=[color], alpha=alpha)

## injected values, drawn on top of the posteriors
m_inj, lam_inj = zip(*INJECTION, strict=True)
ax.plot(m_inj, lam_inj, "o", color="k", ms=1.8 * SCALE, mec="white", mew=0.3 * SCALE, zorder=5)

ax.set_yscale("log")
ax.set_xlim(0.3, 3.5)
ax.set_ylim(1, 1e6)
ax.set_xlabel(r"$M\ ({\rm M}_\odot)$")
ax.set_ylabel(r"$\Lambda$")

a_handles = [Line2D([], [], color=A_COLOR[round(a, 2)], label=a_label(a)) for a in a_values]
rho_handles = [Line2D([], [], ls=ls, color="0.45", label=lab) for _, ls, lab in RHOS]   ## grey: a = 1 is black
data_handles = ([Line2D([], [], color=c, lw=0.5 * SCALE, label=rf"GW170817, $m_{i}$")
                 for i, c in zip((1, 2), GW_COLORS, strict=True)]
                + [Patch(facecolor=c, edgecolor="none", alpha=0.6, label=lab) for lab, _, c in PE_RUNS])

ax.add_artist(ax.legend(handles=data_handles, loc="upper right"))

ax.legend(handles=a_handles[0::3] + a_handles[1::3] + a_handles[2::3] + rho_handles,
          ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.2)

fig.savefig(PLOT_FILE)
