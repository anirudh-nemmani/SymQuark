import bilby
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter, zoom
from scipy.stats import gaussian_kde

#### settings ####
PE_DIR = "../data/gw-results/quark/"
PE_FILES = {
    "ET-CE": {"low": PE_DIR + "low-mass-analysis-ETCE-result.hdf5",
              "high": PE_DIR + "high-mass-analysis-ETCE-result.hdf5"},
    "LVK": {"low": PE_DIR + "low-mass-analysis-A1H1K1L1V1-result.hdf5",
            "high": PE_DIR + "high-mass-analysis-A1H1K1L1V1-result.hdf5"},
}
OUT_PLOT = "../plots/pe-quark-{}-mass.pdf"   # {} = low / high

MC_UNIT = 1e-6            # chirp-mass offset in units of 1e-6 Msun

PARAMS = {
    "delta_chirp_mass_source": (r"$\Delta\mathcal{M}_c\ (10^{-6}\,{\rm M}_\odot)$", r"\Delta\mathcal{M}_c"),
    "mass_ratio": (r"$q$", r"q"),
    "lambda_tilde": (r"$\tilde\Lambda$", r"\tilde\Lambda"),
    "delta_lambda_tilde": (r"$\delta\tilde\Lambda$", r"\delta\tilde\Lambda"),
}

UNIT_POWER = {"low": {"lambda_tilde": 3, "delta_lambda_tilde": 3}, "high": {}}

SCALE = 3
FIG_WIDTH = 3.375

#### plot style ####
NETWORKS = ["LVK", "ET-CE"]  # drawing order: ET-CE on top
## same colours as the posteriors in the mass-Lambda figure
## low-mass ET-CE is cyan, not light blue: a light blue was mistaken for the faded high-mass ET-CE blue
COLORS = {("ET-CE", "low"): "#17BECF", ("ET-CE", "high"): "#0072B2",
          ("LVK", "low"): "#CC79A7", ("LVK", "high"): "#D55E00"}
## 2-D posteriors: smooth density shading inside the 3 sigma region, with solid outlines at 1 and 3 sigma, as in
## the mass-Lambda figure (dashed is kept for the independent analysis in the EOS posterior figure)
DENSITY_ALPHA = 0.6               # opacity at the peak of the density
OUTLINE_DARKEN = 0.7              # every line (2-D outlines, 1-D curves) in a darker shade of the colour, as in the
                                  # mass-Lambda figure; the shading and fills keep the colour itself
OUTLINE_LW = 0.4                  # outline width (printed points)
LEGEND_ALPHA = 0.35               # legend patches, as in the mass-Lambda figure
FILL_1D, LW_1D = 0.35, 1.0        # 1-D marginals: fill alpha, line width (printed points)
ZORDER = {"LVK": 2, "ET-CE": 3}

USE_TEX = True
BINS, SMOOTH = 40, 1.0
C_TRUTH = "0.35"
LABEL_SIZE, TICK_SIZE, TEXT_SIZE, LEGEND_SIZE = 9.5 * SCALE, 6.5 * SCALE, 6.5 * SCALE, 7.5 * SCALE   # printed points x SCALE
TEXT_LINE = 1.75 * TEXT_SIZE      # spacing of the median labels above each 1-D panel, in points
TEXT_ORDER = ["ET-CE", "LVK"]     # top to bottom
SHOW_SYMBOL = False               # False: only "median^{+err}_{-err}" above each 1-D panel (the symbol is on the x-axis
                                  # below); keeps the labels narrower than the panels. State this in the caption.
LEVELS = 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0]) ** 2)   # 1, 2, 3 sigma in 2-D (39.3, 86.5, 98.9%)

## PRL style, as in the other figures: no grid, inward ticks on all four sides. The figure is drawn at
## 3x the PRL column width (3.375 in) and scaled down to \columnwidth in LaTeX, so every size below
## prints at 1/3 of its value.
plt.rcParams.update({
    "text.usetex": USE_TEX,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.linewidth": 1.3 * SCALE / 2,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelpad": 2.0 * SCALE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.frameon": False,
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
    "xtick.major.pad": 2.0 * SCALE,
    "ytick.major.pad": 2.0 * SCALE,
    "lines.dash_capstyle": "round",
    "lines.dashed_pattern": [3.0, 2.5],
})

def smooth_density(x, grid, bounds=(-np.inf, np.inf)):
    """Gaussian KDE on grid, reflected at the prior bounds."""
    kde = gaussian_kde(x)
    lo, hi = bounds
    out = kde(grid) + (kde(2 * lo - grid) if np.isfinite(lo) else 0) + (kde(2 * hi - grid) if np.isfinite(hi) else 0)
    out[(grid < lo) | (grid > hi)] = 0.0
    return out

def median_errors(x, symbol):
    """'symbol = median^{+err}_{-err}' (68% interval) as a LaTeX string, rounded to two significant
    digits of the error."""
    lo, med, hi = np.percentile(x, [16, 50, 84])
    up, dn = hi - med, med - lo
    d = 1 - int(np.floor(np.log10(min(up, dn))))            # decimals (negative: round to tens, hundreds, ...)
    med, up, dn = (f"{np.round(v, d) + 0.0:.{max(d, 0)}f}" for v in (med, up, dn))   # + 0.0 avoids "-0"
    value = rf"{med}^{{+{up}}}_{{-{dn}}}"
    return rf"${symbol} = {value}$" if SHOW_SYMBOL else rf"${value}$"

def darker(color):
    """The colour at OUTLINE_DARKEN of its brightness: outlines stay visible over their own shading."""
    r, g, b = (OUTLINE_DARKEN * c for c in to_rgb(color))
    return (r, g, b)


def shade(ax, xc, yc, H, level, color, zorder, up=5):
    """Density shading inside the region H >= level, from transparent to the colour at the peak. The smoothed
    histogram is first upsampled (bilinear), so its bins do not show as a grid."""
    Hs = np.asarray(zoom(H, up, order=1), dtype=float)    ## bilinear: stays >= 0
    xs, ys = np.linspace(xc[0], xc[-1], Hs.shape[0]), np.linspace(yc[0], yc[-1], Hs.shape[1])
    cmap = LinearSegmentedColormap.from_list("", [to_rgba(color, 0.0), to_rgba(color, DENSITY_ALPHA)])
    ax.pcolormesh(xs, ys, np.where(Hs >= level, Hs, 0.0).T, cmap=cmap, vmin=0, vmax=Hs.max(),
                  shading="gouraud", rasterized=True, zorder=zorder)


def contour2d(ax, x, y, color, zorder, bx=(-np.inf, np.inf), by=(-np.inf, np.inf)):
    """Density shading inside the 3 sigma region, outlined at 1 and 3 sigma, like the mass-Lambda figure. The histogram
    covers this posterior's own range (clipped at the prior bounds), so a narrow posterior is resolved
    even on wide axes and the smoothing reflects at the bounds instead of leaking past them."""
    rng = []
    for v, (lo, hi) in ((x, bx), (y, by)):
        r = np.percentile(v, [0.1, 99.9]) + np.array([-0.1, 0.1]) * np.ptp(v)
        rng.append([max(r[0], lo), min(r[1], hi)])
    H, xe, ye = np.histogram2d(x, y, bins=BINS, range=rng)
    H = gaussian_filter(H, SMOOTH)
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    V = np.sort([flat[max(np.searchsorted(cum, lev, side="right") - 1, 0)] for lev in LEVELS])
    for i in range(1, len(V)):                     # contour levels must increase strictly
        V[i] = max(V[i], V[i - 1] * (1 + 1e-6) + 1e-300)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    shade(ax, xc, yc, H, V[0], color, zorder)                # V runs 3, 2, 1 sigma
    ax.contour(xc, yc, H.T, levels=[V[0], V[2]], colors=[darker(color)], linewidths=OUTLINE_LW * SCALE,
               zorder=zorder)

def set_ticks(axis, lim, nbins=3, edge=0.07):
    """At most nbins 'nice' major ticks, dropping any within `edge` (fraction of the range) of either end,
    so tick labels of neighbouring panels cannot run into each other."""
    lo, hi = lim
    ticks = MaxNLocator(nbins).tick_values(lo, hi)
    pad = edge * (hi - lo)
    axis.set_ticks([t for t in ticks if lo + pad <= t <= hi - pad])

def injection_and_priors(result, path):
    """Injected values and priors of a bilby result; both are optional in bilby, so check they are there."""
    if result.injection_parameters is None:
        raise ValueError(f"{path} has no injection parameters")
    if result.priors is None:
        raise ValueError(f"{path} has no priors")
    return result.injection_parameters, result.priors

#### plots ####
keys = list(PARAMS)
labels, symbols = zip(*PARAMS.values(), strict=True)
ndim = len(keys)
truth = {"color": C_TRUTH, "ls": "--", "lw": 0.6 * SCALE, "zorder": 5}   ## as in the EOS posterior plot

for event in ("low", "high"):
    power = [UNIT_POWER[event].get(k, 0) for k in keys]
    scale = np.array([10.0 ** p for p in power])
    ev_labels = [l if p == 0 else rf"${l.strip('$')}\ (10^{{{p}}})$" for l, p in zip(labels, power, strict=True)]
    ev_symbols = [s if p == 0 else rf"{s}\ (10^{{{p}}})" for s, p in zip(symbols, power, strict=True)]
    data = {}
    injection, priors = {}, {}
    for net in NETWORKS:
        path = PE_FILES[net][event]
        result = bilby.core.result.read_in_result(path)
        injection, priors = injection_and_priors(result, path)   ## the same for both networks: same injection
        post = result.posterior
        post["delta_chirp_mass_source"] = (post["chirp_mass_source"] - injection["chirp_mass_source"]) / MC_UNIT
        data[net] = post[keys].to_numpy() / scale
    truths = np.array([0.0] + [injection[k] for k in keys[1:]]) / scale
    bounds = [(priors[k].minimum / sc, priors[k].maximum / sc) if k in priors else (-np.inf, np.inf)
              for k, sc in zip(keys, scale, strict=True)]
    both = np.vstack(list(data.values()))
    ranges = []                                    # (lo, hi) of each parameter: central 99.8% of both networks
    for i in range(ndim):
        lo, hi = np.percentile(both[:, i], [0.1, 99.9])
        ranges.append((float(lo), float(hi)))

    fig, axes = plt.subplots(ndim, ndim, figsize=(FIG_WIDTH * SCALE, FIG_WIDTH * SCALE))
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.15, top=0.92, wspace=0.08, hspace=0.08)
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            for net in NETWORKS:
                x, c, z = data[net], COLORS[(net, event)], ZORDER[net]
                if i == j:                                          # 1-D marginal, peak scaled to 1
                    grid = np.linspace(ranges[i][0], ranges[i][1], 2000)   # fine grid: resolves the narrow ET-CE peak
                    y = smooth_density(x[:, i], grid, bounds[i])
                    ax.fill_between(grid, y / y.max(), color=c, alpha=FILL_1D, lw=0, zorder=z)
                    ax.plot(grid, y / y.max(), color=darker(c), lw=LW_1D * SCALE, zorder=z)
                    row = len(TEXT_ORDER) - 1 - TEXT_ORDER.index(net)       # ET-CE on the top line
                    ax.annotate(median_errors(x[:, i], ev_symbols[i]), xy=(0.5, 1.0), xycoords="axes fraction",
                                xytext=(0, 2 * SCALE + TEXT_LINE * row), textcoords="offset points",
                                ha="center", va="bottom", color=c, fontsize=TEXT_SIZE)
                else:                                               # 2-D posterior
                    contour2d(ax, x[:, j], x[:, i], c, z, bounds[j], bounds[i])
            ax.axvline(truths[j], **truth)
            ax.set_xlim(ranges[j])
            if i == j:
                ax.set_ylim(0, 1.1)
                ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
            else:
                ax.axhline(truths[i], **truth)
                ax.set_ylim(ranges[i])
                set_ticks(ax.yaxis, ranges[i])
            set_ticks(ax.xaxis, ranges[j])
            if i == ndim - 1:
                ax.set_xlabel(ev_labels[j])
                ax.tick_params(axis="x", labelrotation=45)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if j == 0 and i > 0:
                ax.set_ylabel(ev_labels[i])
            elif i != j:
                ax.tick_params(axis="y", labelleft=False)
            for sp in ax.spines.values():
                sp.set_zorder(10)
    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[-1, :])

    handles = [Patch(facecolor=to_rgba(COLORS[(net, event)], LEGEND_ALPHA), edgecolor=darker(COLORS[(net, event)]),
                     lw=OUTLINE_LW * SCALE, label=net)
               for net in reversed(NETWORKS)]          # ET-CE listed first
    axes[0, ndim - 1].legend(handles=handles, loc="upper right", fontsize=LEGEND_SIZE, handlelength=1.6)
    fig.savefig(OUT_PLOT.format(event), bbox_inches="tight", pad_inches=0.05 * SCALE, transparent=True, dpi=300)
    plt.close(fig)
