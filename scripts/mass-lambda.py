import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
from bilby.core.result import read_in_result
from bilby.gw.conversion import luminosity_distance_to_redshift
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import (
    AutoMinorLocator,
    FormatStrFormatter,
    LogLocator,
    MultipleLocator,
    NullFormatter,
)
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
    """'a = 1/3' for a = 1/3, else 'a = 0.2', ..., 'a = 1.0' (always at least one decimal)."""
    if abs(a - 1 / 3) < 1e-3:
        return r"$a = 1/3$"
    value = f"{a:g}"
    if "." not in value:          ## whole numbers: 1 -> 1.0
        value += ".0"
    return rf"$a = {value}$"

A_TAGS = ["0p2", "0p33", "0p4", "0p6", "0p8", "1p0"]     ## file names; a itself is read from each file
RHOS = [("4e14", "-", r"$\rho_s = 4\cdot10^{14}\,{\rm g/cm^3}$"),
        ("9e14", "--", r"$\rho_s = 9\cdot10^{14}\,{\rm g/cm^3}$")]
GW170817_FILE = "../data/gw-results/GW170817-GWTC-1.hdf5"
PE_DIR = "../data/gw-results/quark/"

## outlines solid for both networks: dashed is kept for the independent analysis in the EOS posterior figure
## low-mass ET-CE is cyan, not light blue: a light blue was mistaken for the faded high-mass ET-CE blue
PE_RUNS = [
    ("ET-CE, low mass", PE_DIR + "low-mass-analysis-ETCE-result.hdf5", "#17BECF"),
    ("ET-CE, high mass", PE_DIR + "high-mass-analysis-ETCE-result.hdf5", "#0072B2"),
    ("LVK, low mass", PE_DIR + "low-mass-analysis-A1H1K1L1V1-result.hdf5", "#CC79A7"),
    ("LVK, high mass", PE_DIR + "high-mass-analysis-A1H1K1L1V1-result.hdf5", "#D55E00"),
]

## injected stars (source-frame M in M_sun, Lambda): low-mass and high-mass binaries
INJECTION = [(0.501723, 45544.1), (0.402338, 106555.0),
             (1.90037, 65.5479), (1.80006, 104.152)]

GW_COLORS = ("0.25", "0.6")             ## GW170817 m_1, m_2: greys, so they cannot be mistaken for an a curve
## posteriors (GW170817 too) as a smooth density shading inside the 3 sigma region (98.9%), outlined at
## 1 and 3 sigma
DENSITY_ALPHA = 0.6                     ## opacity at the peak of the density
GW_DENSITY_ALPHA = 0.4                  ## GW170817: lighter, so its dark grey 1 sigma line stays visible
DENSITY_GAMMA = 1.0                     ## < 1 brings out the tails of the shading
OUTLINE_DARKEN = 0.7                    ## outlines in a darker shade of the colour: visible over their own shading
LEGEND_SIZE = 6.5 * SCALE               ## all legends: the top one holds the six a and the two rho_s entries
PLOT_FILE = "../plots/mass-lambda.pdf"

## zoom on the low-mass ET-CE posterior, too narrow in M to see in the full plot: one panel per star
INSET_RUN = "ET-CE, low mass"
INSET_BOX = [0.25, 0.64, 0.29, 0.32]    ## both panels together: x, y, width, height (fraction of the axes)
INSET_GAP = 0.025                       ## gap between the two panels
INSET_HALF_WIDTH = 0.004                ## M window around each star's median (M_sun)
INSET_XSTEP = 0.004                     ## major ticks of M
INSET_YLIM = (1e2, 1e6)
INSET_YTICKS = (1e3, 1e4, 1e5)          ## labelled Lambda (none at the edges, where they would crowd)
INSET_TICK_SIZE, INSET_LW = 5.0 * SCALE, 0.6
INSET_MS = 1.0
HALO = [patheffects.withStroke(linewidth=1.5 * SCALE, foreground="white")]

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
def darker(color):
    r, g, b = (OUTLINE_DARKEN * c for c in to_rgb(color))
    return (r, g, b)


def draw_posterior(ax, X, L, Z, levels, color, lw=0.4 * SCALE, alpha=DENSITY_ALPHA):
    """Density shading (transparent to the colour at the peak) inside the 3 sigma region, outlined at 1 and
    3 sigma in a darker shade (levels run 3, 2, 1 sigma); L is the Lambda grid."""
    cmap = LinearSegmentedColormap.from_list("", [to_rgba(color, 0.0), to_rgba(color, alpha)])
    shade = np.where(Z >= levels[0], Z, 0.0)          ## nothing outside 3 sigma
    ax.pcolormesh(X, L, shade, cmap=cmap, norm=PowerNorm(DENSITY_GAMMA, vmin=0, vmax=Z.max()),
                  shading="gouraud", rasterized=True, zorder=1.5)          ## shading and outlines below the
    ax.contour(X, L, Z, levels=[levels[0], levels[2]], colors=[darker(color)], linewidths=lw,
               zorder=1.6)                                                   ## curves


for (mass, lam), color in zip(gw, GW_COLORS, strict=True):    ## KDE in log10 Lambda, as the PE posteriors
    X, Y, Z, levels = kde_with_levels(mass[lam > 0], np.log10(lam[lam > 0]))
    draw_posterior(ax, X, 10**Y, Z, levels, color, alpha=GW_DENSITY_ALPHA)

zoomed = {}                                          ## star -> KDE of the inset run, its colour and median M
for label, path, color in reversed(PE_RUNS):         ## LVK first, ET-CE drawn on top
    post = read_in_result(path).posterior
    for star in (1, 2):
        mass, lam = post[f"mass_{star}_source"].to_numpy(), post[f"lambda_{star}"].to_numpy()
        X, Y, Z, levels = kde_with_levels(mass[lam > 0], np.log10(lam[lam > 0]))
        draw_posterior(ax, X, 10**Y, Z, levels, color)
        if label == INSET_RUN:
            zoomed[star] = (X, Y, Z, levels, color, float(np.median(mass)))

## injected values, drawn on top of the posteriors
m_inj, lam_inj = zip(*INJECTION, strict=True)
ax.plot(m_inj, lam_inj, "o", color="k", ms=4 * SCALE, mec="white", mew=0.6 * SCALE, zorder=5)   ## as in the
                                                                                     ## SLy4 vs QS figure

def copy_line(line, axins):
    """The same curve or markers in the inset, with thinner lines."""
    axins.add_line(Line2D(line.get_xdata(), line.get_ydata(), color=line.get_color(), ls=line.get_linestyle(),
                          lw=INSET_LW * line.get_linewidth(), alpha=line.get_alpha(), marker=line.get_marker(),
                          ms=INSET_MS * line.get_markersize(), mec=line.get_markeredgecolor(),
                          mew=INSET_MS * line.get_markeredgewidth(), zorder=line.get_zorder()))

x0, y0, width, height = INSET_BOX
panel_width = (width - INSET_GAP) / 2
lines = list(ax.lines)                               ## curves and injected stars drawn so far
insets = []
for k, star in enumerate((2, 1)):                    ## lighter star on the left
    X, Y, Z, levels, color, m_med = zoomed[star]
    axins = ax.inset_axes((x0 + k * (panel_width + INSET_GAP), y0, panel_width, height))
    axins.set_zorder(9)
    axins.add_patch(Rectangle((0, 0), 1, 1, transform=axins.transAxes, facecolor="white", edgecolor="none",
                              zorder=-10))
    draw_posterior(axins, X, 10**Y, Z, levels, color, lw=0.35 * SCALE)
    for line in lines:
        copy_line(line, axins)
    axins.set_yscale("log")
    axins.set_xlim(m_med - INSET_HALF_WIDTH, m_med + INSET_HALF_WIDTH)
    axins.set_ylim(*INSET_YLIM)
    axins.xaxis.set_major_locator(MultipleLocator(INSET_XSTEP))
    axins.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axins.xaxis.set_minor_locator(AutoMinorLocator(4))
    axins.set_yticks(INSET_YTICKS)
    axins.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10)), numticks=10))
    axins.yaxis.set_minor_formatter(NullFormatter())
    axins.tick_params(which="both", labelsize=INSET_TICK_SIZE, pad=1.0 * SCALE)
    if k == 1:
        axins.tick_params(labelleft=False)
    axins.text(0.08, 0.92, rf"$m_{star}$", transform=axins.transAxes, ha="left", va="top",
               fontsize=6 * SCALE, zorder=10)
    insets.append(axins)

ax.set_yscale("log")
ax.set_xlim(0.3, 3.5)
ax.set_ylim(1, 1e6)
ax.set_xlabel(r"$M\ ({\rm M}_\odot)$")
ax.set_ylabel(r"$\Lambda$")

a_handles = [Line2D([], [], color=A_COLOR[round(a, 2)], label=a_label(a)) for a in a_values]
rho_handles = [Line2D([], [], ls=ls, color="0.45", label=lab) for _, ls, lab in RHOS]   ## grey: a = 1 is black
data_handles = ([Patch(facecolor=to_rgba(c, GW_DENSITY_ALPHA), edgecolor=darker(c), lw=0.4 * SCALE,
                       label=rf"GW170817, $m_{i}$") for i, c in zip((1, 2), GW_COLORS, strict=True)]
                + [Patch(facecolor=to_rgba(c, 0.35), edgecolor=darker(c), lw=0.4 * SCALE, label=lab)
                   for lab, _, c in PE_RUNS])

ax.add_artist(ax.legend(handles=data_handles, loc="upper right", fontsize=LEGEND_SIZE))

## above the plot, in two rows: the values of a, then rho_s
ax.legend(handles=a_handles[0::3] + a_handles[1::3] + a_handles[2::3] + rho_handles, fontsize=LEGEND_SIZE,
          ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.0)

fig.canvas.draw()                                    ## inset tick labels exist now: white halo over the curves
for axins in insets:
    for tick in axins.get_xticklabels() + axins.get_yticklabels():
        tick.set_path_effects(HALO)

fig.savefig(PLOT_FILE)
