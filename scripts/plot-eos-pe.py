import corner
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter, zoom
from scipy.stats import gaussian_kde

## settings
NETWORKS = ["LVK", "ET-CE"]
A_MIN, A_MAX = 0.10, 0.60
RHO_UNIT = 1e14

INJECTIONS = {
    "quark": {"in_file": "../results/eos-posterior-quark.hdf5", "out_plot": "../plots/eos-posterior-quark.pdf",
              "a": 0.33, "rhos": 4e14, "zoom": False, "low_own_range": True},
    "sly4": {"in_file": "../results/eos-posterior-sly4.hdf5", "out_plot": "../plots/eos-posterior-sly4.pdf",
             "a": None, "rhos": None, "zoom": True, "low_own_range": True},
}

##  style
SCALE = 3
FIG_WIDTH = 3.375
## same colours as the posteriors in the mass-Lambda figure
## low-mass ET-CE is cyan, not light blue: a light blue was mistaken for the faded high-mass ET-CE blue
COLORS = {("ET-CE", "low"): "#17BECF", ("ET-CE", "high"): "#0072B2",
          ("LVK", "low"): "#CC79A7", ("LVK", "high"): "#D55E00"}
## shaded posteriors: smooth density shading inside the 3 sigma region, outlined at 1 and 3 sigma, as in the
## mass-Lambda figure
DENSITY_ALPHA = 0.6               ## opacity at the peak of the density
OUTLINE_DARKEN = 0.7              ## every line (2-D outlines, dashed lines, 1-D curves) in a darker shade of the colour,
                                  ## as in the mass-Lambda figure; the shading and fills keep the colour itself
## the independent high-mass posterior: dashed lines at these sigma levels, from a histogram smoothed more than
## the shaded ones; they fade outwards, and their dashes get sparser outwards (dash, gap, in line widths)
INDEP_SIGMAS = (1, 3)
INDEP_ALPHAS = {1: 1.0, 2: 0.5, 3: 0.4}         ## mild: a strongly faded dark blue looks like the low-mass blue
INDEP_DASHES = {1: (0, (2.0, 1.5)), 2: (0, (4.0, 2.5)), 3: (0, (6.0, 4.5))}
INDEP_SMOOTH = 2.0                ## Gaussian smoothing of the histogram, in bins (shaded posteriors: SMOOTH)
LEGEND_ALPHA = 0.35               ## legend patches, as in the mass-Lambda figure and the PE corners
LW_1D = 1.0                       ## 1-D marginals: line width (points), as in the corner plots
ZORDER = {"LVK": 2, "ET-CE": 3}
## The high-mass event is shown twice, in the same colour: shaded, with the low-mass posterior of
## (a, rho_s) as its prior ("high"); and as dashed 1, 3 sigma lines, with flat priors ("high-independent").
## Stacking, top to bottom: high joint, high independent, low; ET-CE above LVK within each (ZORDER + CASE_1D "dz")
CASES = ["low", "high-independent", "high"]
CASE_COLOR = {"low": "low", "high": "high", "high-independent": "high"}    ## which colour of COLORS a case uses
DASH = (0, (4.0, 2.5))                             ## dash and gap of every independent-case line, in line widths
## per case: 2-D drawn shaded ("fill") or dashed; 1-D line width (x LW_1D), line alpha, line style, fill alpha
## under the 1-D curve (0.35 as in the corner plots; lighter for the broad low-mass curves, which would
## otherwise cover most of the a panel), and drawing order
CASE_1D = {"low": {"fill": True, "lw": 1.0, "alpha": 1.0, "ls": "-", "fill_1d": 0.12, "dz": 0},
           "high-independent": {"fill": False, "lw": 0.5, "alpha": 0.9, "ls": DASH, "fill_1d": 0.0, "dz": 2},
           "high": {"fill": True, "lw": 1.0, "alpha": 1.0, "ls": "-", "fill_1d": 0.35, "dz": 4}}
OUTLINE_LW = 0.5                                   ## line width of the dashed outlines (printed points)
DENSITY_LW = 0.4                                   ## 1, 3 sigma outlines of the shaded posteriors, as in the
                                                   ## mass-Lambda figure and the PE corners
## median and 68% interval of the high-mass posterior, in a small table in each 1-D panel: one row per network
## (in its colour), joint and independent side by side. If the quark-star model fits both events, the two
## agree within their intervals; if not (SLy4), the joint value sits far out in the independent posterior.
ZOOM_BOX = [0.45, 0.1, 0.5, 0.40]               ## zoom inset in the high-mass panel: x, y, width, height (axes fraction);
                                                  ## its right edge and its tick labels stay clear of the panel's ticks
LOW_PAD = 0.08                                    ## margin of the low-mass panel's own rho_s axis (fraction of range)
ZOOM_PAD = 0.15                                   ## margin around the joint posteriors in the inset (fraction of range)
ZOOM_TICK_SIZE = 5.0 * SCALE                      ## inset tick labels (printed points x SCALE)
TABLE_NETWORKS = ["ET-CE", "LVK"]                 ## rows, top to bottom
TABLE_CASES = [("high", "joint"), ("high-independent", "indep.")]   ## columns: case, header
HALO = [patheffects.withStroke(linewidth=1.5 * SCALE, foreground="white")]   ## keeps the tables readable over lines
TABLE_EDGE = (3.5 + 2.5) * SCALE                  ## table distance from the axes edges: major tick length + 2.5 pt
TABLE_GAP = 0.8                                   ## space between the columns, in units of the font size

## heights of the 1-D curves: "peak" scales every curve to the same peak height (shapes easy to compare);
## "area" gives every curve unit area, scaled by one factor per panel, so narrower posteriors are taller
NORM_1D = "peak"
MARK_FRAC = 0.03                  ## a posterior whose 68% intervals are narrower than this fraction of both
                                  ## axes is too small to see, and also gets a dot at its median
BINS, SMOOTH = 40, 1.0
INDEP_PAD, INDEP_BINS = 0.3, 50   ## independent posteriors: wider histogram range (fraction of the 99.8% range on each
                                  ## side, 0.1 for the shaded ones) and more bins, so the smoothed 3 sigma lines
                                  ## close inside it instead of being cut at its edge
LABEL_SIZE, TICK_SIZE, TEXT_SIZE, LEGEND_SIZE = 9.5 * SCALE, 6.5 * SCALE, 6.0 * SCALE, 7.5 * SCALE
TEXT_LINE = 1.8 * TEXT_SIZE       ## row spacing of the median tables, in points
C_TRUTH = "0.35"                  ## injection lines as in the corner plots
LEVELS = 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0])**2)   ## 1, 2, 3 sigma in 2-D

## PRL style, as in the other figures: no grid, inward ticks on all four sides
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.linewidth": 1.3 * SCALE / 2,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelpad": 2.0 * SCALE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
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


def common_range(runs, col):
    """Range covering the central 99.8% of every posterior (column col: 0 = a, 1 = rho_s)."""
    q = np.array([corner.quantile(run[col], [0.001, 0.999], weights=run[2]) for run in runs.values()])
    return q[:, 0].min(), q[:, 1].max()


def smooth_density(x, w, grid, bounds=(-np.inf, np.inf)):
    """Weighted Gaussian KDE on grid, reflected at the prior bounds."""
    kde = gaussian_kde(x, weights=w)
    lo, hi = bounds
    out = kde(grid) + (kde(2 * lo - grid) if np.isfinite(lo) else 0) + (kde(2 * hi - grid) if np.isfinite(hi) else 0)
    out[(grid < lo) | (grid > hi)] = 0.0
    return out


def median_errors(x, w):
    """median^{+err}_{-err} (68% interval) of weighted samples as a LaTeX string, rounded to two
    significant digits of the error, as in the corner plots."""
    lo, med, hi = corner.quantile(x, [0.16, 0.5, 0.84], weights=w)
    up, dn = hi - med, med - lo
    d = 1 - int(np.floor(np.log10(min(up, dn))))            ## decimals
    med, up, dn = (f"{np.round(v, d) + 0.0:.{max(d, 0)}f}" for v in (med, up, dn))   ## + 0.0 avoids "-0"
    return rf"${med}^{{+{up}}}_{{-{dn}}}$"


def median_table(ax, runs, col, corner):
    """Table of median^{+err}_{-err} for column col (0 = a, 1 = rho_s) in the upper "left" or "right" corner
    of ax: a grey header row with the case names, then one row per network in its colour. Each cell is its own
    text, right-aligned in its column, since matplotlib does not render LaTeX colour commands."""
    rows = [([head for _, head in TABLE_CASES], "0.45")]
    rows += [([median_errors(runs[(net, case)][col], runs[(net, case)][2]) for case, _ in TABLE_CASES],
              COLORS[(net, "high")]) for net in TABLE_NETWORKS]
    renderer = ax.figure.canvas.get_renderer()
    widths = []                                    ## column widths in points
    for c in range(len(TABLE_CASES)):
        w = 0.0
        for cells, _ in rows:
            t = ax.text(0, 0, cells[c], fontsize=TEXT_SIZE)
            w = max(w, t.get_window_extent(renderer).width * 72 / ax.figure.dpi)
            t.remove()
        widths.append(w)
    gap = TABLE_GAP * TEXT_SIZE
    ## right edge of each column, in points from the anchor
    ## right edge of each column, in points from the panel's top-left or top-right corner, kept TABLE_EDGE
    ## away from the edges so the text never touches the inward ticks
    if corner == "right":
        right = [-TABLE_EDGE - sum(widths[c + 1:]) - gap * (len(widths) - 1 - c) for c in range(len(widths))]
        anchor = (1.0, 1.0)
    else:
        right = [TABLE_EDGE + sum(widths[:c + 1]) + gap * c for c in range(len(widths))]
        anchor = (0.0, 1.0)
    for r, (cells, color) in enumerate(rows):
        for c, cell in enumerate(cells):
            ax.annotate(cell, xy=anchor, xycoords="axes fraction", xytext=(right[c], -TABLE_EDGE - TEXT_LINE * r),
                        textcoords="offset points", ha="right", va="top", color=color, fontsize=TEXT_SIZE, zorder=9,
                        path_effects=HALO)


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


def contour2d(ax, x, y, w, color, zorder, filled=True, y_bounds=(A_MIN, A_MAX)):
    """Density shading inside the 3 sigma region, outlined at 1 and 3 sigma, like the mass-Lambda figure; with
    filled=False, dashed
    lines at INDEP_SIGMAS instead, fading outwards, from a more smoothed histogram. The histogram
    covers this posterior's own range (clipped at the prior bounds of a), not the axis range, so its bins
    and smoothing, and hence its contours, do not change when other posteriors widen the axes."""
    rng = []
    for v, (lo, hi) in ((x, (-np.inf, np.inf)), (y, y_bounds)):
        q0, q1 = corner.quantile(v, [0.001, 0.999], weights=w)
        pad = (0.1 if filled else INDEP_PAD) * (q1 - q0)
        rng.append([max(q0 - pad, lo), min(q1 + pad, hi)])
    H, xe, ye = np.histogram2d(x, y, bins=BINS if filled else INDEP_BINS, range=rng, weights=w)
    H = gaussian_filter(H, SMOOTH if filled else INDEP_SMOOTH)
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    V = np.sort([flat[max(np.searchsorted(cum, lev, side="right") - 1, 0)] for lev in LEVELS])
    for i in range(1, len(V)):                     ## contour levels must increase strictly
        V[i] = max(V[i], V[i - 1] * (1 + 1e-6) + 1e-300)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    if filled:                                     ## V runs 3, 2, 1 sigma
        shade(ax, xc, yc, H, V[0], color, zorder)
        ax.contour(xc, yc, H.T, levels=[V[0], V[2]], colors=[darker(color)], linewidths=DENSITY_LW * SCALE,
                   zorder=zorder)
    else:                                          ## V runs 3, 2, 1 sigma
        sigmas = sorted(INDEP_SIGMAS, reverse=True)
        ax.contour(xc, yc, H.T, levels=[V[3 - k] for k in sigmas],
                   colors=[to_rgba(darker(color), INDEP_ALPHAS[k]) for k in sigmas],
                   linewidths=OUTLINE_LW * SCALE, linestyles=[INDEP_DASHES[k] for k in sigmas], zorder=zorder)

## data
def load(group):
    """(a, rho_s / 10^14, normalised weights) of one posterior group."""
    s, w = group["samples"][:], group["weights"][:]
    col = list(group.attrs["columns"])
    return s[:, col.index("a")], 10.0**s[:, col.index("log10_rho_s")] / RHO_UNIT, w / w.sum()



def make_figure(inj):
    """Corner-style figure of the low- and high-mass (a, rho_s) posteriors of one injection."""
    runs = {}
    with h5py.File(inj["in_file"], "r") as f:
        for net in NETWORKS:
            for case in CASES:
                runs[(net, case)] = load(f[f"{net}/{case}"])

    a_range, r_range = common_range(runs, 0), common_range(runs, 1)
    if inj["low_own_range"]:                       ## rho_s axis of the low-mass panel, from its own posteriors
        lo, hi = common_range({key: run for key, run in runs.items() if key[1] == "low"}, 1)
        r_low_range = (lo - LOW_PAD * (hi - lo), hi + LOW_PAD * (hi - lo))
    else:
        r_low_range = r_range
    a_inj = inj["a"]
    r_inj = inj["rhos"] / RHO_UNIT if inj["rhos"] is not None else None
    LABEL_A = r"$a$"
    LABEL_R = r"$\rho_s\ (10^{14}\,\mathrm{g/cm^3})$"

    ## figure
    FIG_SIZE = (FIG_WIDTH + 0.42) * SCALE      ## saved width (bbox "tight") is then the PRL column width
    fig, axes = plt.subplots(2, 2, figsize=(FIG_SIZE, FIG_SIZE))
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    ax_a, ax_up = axes[0]     ## a marginal (rotated),   high-mass 2-D (no axis labels: shared)
    ax_dn, ax_r = axes[1]     ## low-mass 2-D,           rho_s marginal

    ## 2-D posteriors, stacked as set by ZORDER and CASE_1D "dz": in the high-mass panel the joint posteriors
    ## (shaded) lie above the independent ones (dashed), ET-CE above LVK
    for case in CASES:
        ax = ax_dn if case == "low" else ax_up
        for net in NETWORKS:
            a, r, w = runs[(net, case)]
            contour2d(ax, r, a, w, COLORS[(net, CASE_COLOR[case])], ZORDER[net] + CASE_1D[case]["dz"],
                      filled=CASE_1D[case]["fill"])

    ## zoom on the joint high-mass posteriors, in the empty lower-right part of the panel
    if inj["zoom"]:
        axins = ax_up.inset_axes(ZOOM_BOX)
        ## opaque: above the main panel's lines and dots (zorder up to 8; spines 10), with a white background
        ## that savefig(transparent=True) leaves alone, unlike the axes' own background
        axins.set_zorder(9)
        axins.add_patch(Rectangle((0, 0), 1, 1, transform=axins.transAxes, facecolor="white", edgecolor="none",
                                  zorder=-10))
        lims = []
        for case in ("high-independent", "high"):  ## the same drawing as the main panel: dashed, then shaded
            for net in NETWORKS:
                a, r, w = runs[(net, case)]
                contour2d(axins, r, a, w, COLORS[(net, "high")], ZORDER[net] + CASE_1D[case]["dz"],
                          filled=CASE_1D[case]["fill"])
                if case == "high":                 ## the zoom is set by the joint posteriors
                    lims.append(np.concatenate([corner.quantile(r, [0.001, 0.999], weights=w),
                                                corner.quantile(a, [0.001, 0.999], weights=w)]))
        lims = np.array(lims)
        for (lo, hi), set_lim in (((lims[:, 0].min(), lims[:, 1].max()), axins.set_xlim),
                                  ((lims[:, 2].min(), lims[:, 3].max()), axins.set_ylim)):
            set_lim(lo - ZOOM_PAD * (hi - lo), hi + ZOOM_PAD * (hi - lo))
        axins.xaxis.set_major_locator(MaxNLocator(3))
        axins.yaxis.set_major_locator(MaxNLocator(3))
        axins.tick_params(which="both", labelsize=ZOOM_TICK_SIZE, pad=1.0 * SCALE)
        axins.tick_params(which="minor", length=0)
        ax_up.indicate_inset_zoom(axins, edgecolor="0.35", alpha=1.0, linewidth=0.5 * SCALE)
        fig.canvas.draw()                          ## creates the inset's tick labels, to give them a white halo
        for label in axins.get_xticklabels() + axins.get_yticklabels():
            label.set_path_effects(HALO)           ## readable where they sit over the main panel's lines

    ## dots on the posteriors that are too small to see at this scale
    for case in CASES:
        ax = ax_dn if case == "low" else ax_up
        for net in NETWORKS:
            a, r, w = runs[(net, case)]
            qa = corner.quantile(a, [0.16, 0.5, 0.84], weights=w)
            qr = corner.quantile(r, [0.16, 0.5, 0.84], weights=w)
            r_axis = r_low_range if case == "low" else r_range
            if qa[2] - qa[0] < MARK_FRAC * np.ptp(a_range) and qr[2] - qr[0] < MARK_FRAC * np.ptp(r_axis):
                ax.plot(qr[1], qa[1], "o", color=COLORS[(net, CASE_COLOR[case])], ms=1.8 * SCALE,
                        mec="white", mew=0.3 * SCALE, zorder=8)

    ## 1-D marginals, scaled as set by NORM_1D
    grid_a, grid_r = np.linspace(*a_range, 2000), np.linspace(*r_range, 2000)
    dens = {key: (smooth_density(a, w, grid_a, (A_MIN, A_MAX)), smooth_density(r, w, grid_r))
            for key, (a, r, w) in runs.items()}       ## unit-area densities on the grids
    top_a = max(d[0].max() for d in dens.values())    ## tallest curve in each panel, for NORM_1D = "area"
    top_r = max(d[1].max() for d in dens.values())
    for net in NETWORKS:
        for case in CASES:
            c, ev = COLORS[(net, CASE_COLOR[case])], CASE_1D[case]
            ya, yr = dens[(net, case)]
            if NORM_1D == "peak":
                ya, yr = ya / ya.max(), yr / yr.max()
            else:
                ya, yr = ya / top_a, yr / top_r
            z = ZORDER[net] + ev["dz"]                ## high-mass curves above the low-mass ones
            kw = {"color": darker(c), "alpha": ev["alpha"], "lw": LW_1D * ev["lw"] * SCALE, "ls": ev["ls"],
                  "zorder": z}
            if ev["fill_1d"] > 0:
                ax_a.fill_betweenx(grid_a, ya, color=c, alpha=ev["fill_1d"], lw=0, zorder=z)
                ax_r.fill_between(grid_r, yr, color=c, alpha=ev["fill_1d"], lw=0, zorder=z)
            ax_a.plot(ya, grid_a, **kw)
            ax_r.plot(grid_r, yr, **kw)

    ## median and 68% interval of the joint and independent high-mass posteriors, as small tables in the
    ## empty corners of the 1-D panels
    median_table(ax_a, runs, 0, "right")
    median_table(ax_r, runs, 1, "right")

    ax_a.set_xlim(0, 3.2)          ## curves peak at 1: the right 2/3 is free for the table
    ax_a.set_ylim(a_range)
    ax_r.set_xlim(r_range)
    ax_r.set_ylim(0, 2.0)          ## curves peak at 1: the top half is free for the table

    ## injected values
    truth = {"color": C_TRUTH, "ls": "--", "lw": 0.6 * SCALE, "zorder": 7.5}   ## above every posterior (zorder 2-7)
    if a_inj is not None:
        for ax in (ax_a, ax_up, ax_dn):
            ax.axhline(a_inj, **truth)
    if r_inj is not None:
        for ax in (ax_r, ax_up, ax_dn):
            ax.axvline(r_inj, **truth)
    ax_up.set_xlim(r_range)
    ax_dn.set_xlim(r_low_range)
    for ax in (ax_up, ax_dn):
        ax.set_ylim(a_range)

    ## axes
    ax_a.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax_a.set_ylabel(LABEL_A)
    ax_r.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
    ax_r.set_xlabel(LABEL_R)
    ax_dn.set_xlabel(LABEL_R)
    ax_dn.set_ylabel(LABEL_A)
    ## the high-mass 2-D panel shares rho_s with the panel below it and a with the panel to its left
    ax_up.tick_params(axis="both", which="both", labelbottom=False, labelleft=False)
    for ax in (ax_up, ax_dn, ax_r):
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for ax in (ax_a, ax_up, ax_dn):
        ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.align_ylabels([ax_a, ax_dn])
    fig.align_xlabels([ax_dn, ax_r])

    ## one row above the figure: which colour is which network, for each event. The event names are
    ## invisible entries, so the whole key fits on a single line.
    LEGEND_KW = {"fontsize": LEGEND_SIZE, "handlelength": 1.1, "handleheight": 0.7, "handletextpad": 0.4,
                 "columnspacing": 1.0, "borderpad": 0.0, "frameon": False}
    handles = []
    for event, title in (("low", "low mass:"), ("high", "high mass:")):
        handles.append(Patch(visible=False, label=title))
        handles += [Patch(facecolor=to_rgba(COLORS[(net, event)], LEGEND_ALPHA),
                          edgecolor=darker(COLORS[(net, event)]), lw=DENSITY_LW * SCALE, label=net)
                    for net in reversed(NETWORKS)]   ## ET-CE first
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 0.89), **LEGEND_KW)

    for ax in axes.flat:
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.savefig(inj["out_plot"], bbox_inches="tight", pad_inches=0.05 * SCALE, transparent=True, dpi=300)
    plt.close(fig)


for inj in INJECTIONS.values():
    make_figure(inj)
