import matplotlib.pyplot as plt
import numpy as np
from bilby.core.result import read_in_result
from bilby.gw.conversion import lambda_1_lambda_2_to_lambda_tilde
from matplotlib import patheffects
from matplotlib.colors import to_hex, to_rgb
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import (
    AutoMinorLocator,
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
)

PANELS = [
    {"title": "QS injection", "dir": "../data/gw-results/quark/", "a_inj": 0.33,
     ## zoom on ET-CE, whose prediction band is thinner than a line in the full panel
     "inset": {"box": [0.50, 0.12, 0.32, 0.26],   ## x, y, width, height (fraction of the panel)
               "xlim": (0.326, 0.348), "ylim": (81.0, 95.0), "net": "ET-CE",
               "xstep": 0.01,                     ## major ticks of a at multiples of this
               "label_at": 0.60}},                ## position of "predicted" along the inset's width
    {"title": "SLy4 injection", "dir": "../data/gw-results/sly4/", "a_inj": None, "inset": None},
]
PE_FILES = {"ET-CE": "{}-mass-analysis-ETCE-result.hdf5", "LVK": "{}-mass-analysis-A1H1K1L1V1-result.hdf5"}
NETWORKS = ["LVK", "ET-CE"]
PLOT_FILE = "../plots/consistency-check.pdf"

A_GRID = np.linspace(0.10, 0.60, 251)
LOG_RHOS_GRID = np.linspace(12.0, 17.0, 5001)
QUANTILES = (0.16, 0.50, 0.84)
N_EDGE = 201
YLIM = (15.0, 700.0)

GC2_CGS = 7.4261602691e-29
MSUN_CGS = 1.9884098707e33
LOG_RHOS_REF = 15.0


def mass(xc, a, log_rhos):
    """M (M_sun), SR fit of complexity 28."""
    u = 1 / a
    g = (0.76798 - 0.82805 * xc + 0.13200 * u - 0.0083967 * u**2
         + 0.21975 * xc**3 * u**5 * (xc + 0.018877))
    beta = np.sqrt(3 / (32 * np.pi * GC2_CGS**3 * 10**log_rhos)) / MSUN_CGS
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5 * (1 - xc * u * (-0.1 + xc * g))

def tidal(xc, a):
    """Lambda, SR fit of complexity 33 (independent of rho_s)."""
    u = 1 / a
    g = (2 * xc - u - 1.12556 - (0.674620 * (2.63726 - u))**2
         + ((u * (1 - xc) - 1.68673) * ((0.123353 - xc * u)**4 - 0.450855))**2)
    delta = (60 - 9 * u) / (7 * np.log(10)) * xc + xc**2 * g
    return 2.0**-6 * xc**-5 * 10**delta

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
})
COLORS = {"ET-CE": "#0072B2", "LVK": "#D55E00"}
LS = {"ET-CE": "-", "LVK": (0, (4.0, 2.5))}
LW = plt.rcParams["lines.linewidth"]              ## predicted medians
LW_MEAS = 0.6 * SCALE                             ## measured medians
LW_EDGE = 0.5 * SCALE                             ## LVK band edges
BAND_TINT, STRIP_TINT = 0.40, 0.20                ## ET-CE band and measured strips: opaque tints
LVK_BAND_ALPHA = 0.22
C_TRUTH = "0.35"
C_NOTE = "0.25"
C_GREY, GREY_ALPHA, C_GREY_EDGE = "0.5", 0.15, "0.45"
NOTE_SIZE = 7.5 * SCALE
INSET_TICK_SIZE, INSET_NOTE_SIZE, INSET_LW = 5.0 * SCALE, 6.0 * SCALE, 0.6
HALO = [patheffects.withStroke(linewidth=1.5 * SCALE, foreground="white")]

def tint(color, f):
    """Opaque mix of a fraction f of the colour with white."""
    r, g, b = (f * c + (1 - f) for c in to_rgb(color))
    return to_hex((r, g, b))

def read_event(path):
    """Component masses (from the median chirp mass and q) and the 16/50/84% quantiles of Lambda_tilde."""
    post = read_in_result(path).posterior
    mc = post["chirp_mass_source"] if "chirp_mass_source" in post else post["chirp_mass"] / (1 + post["redshift"])
    mc, q = float(np.median(mc)), float(np.median(post["mass_ratio"]))
    m1 = mc * (1 + q)**0.2 / q**0.6
    return m1, q * m1, np.quantile(post["lambda_tilde"], QUANTILES)

def stable_branch(a):
    """x_c and M along the stable branch at the reference rho_s."""
    xc = np.geomspace(1e-5, 0.999 * a, 6000)
    m = mass(xc, a, LOG_RHOS_REF)
    i = int(np.argmax(m))
    return xc[: i + 1], m[: i + 1]

def lambda_tilde(m1, m2, a, log_rhos, branch):
    """Model Lambda_tilde of a binary; NaN where a star is above the maximum mass."""
    xc_b, m_b = branch
    s = 10.0**(0.5 * (np.asarray(log_rhos) - LOG_RHOS_REF))
    x1 = np.interp(m1 * s, m_b, xc_b, left=np.nan, right=np.nan)
    x2 = np.interp(m2 * s, m_b, xc_b, left=np.nan, right=np.nan)
    return lambda_1_lambda_2_to_lambda_tilde(tidal(x1, a), tidal(x2, a), m1, m2)

def predict_on(a_grid, low, high):
    """Predicted Lambda_tilde_high for each a (one column per quantile of the low-mass Lambda_tilde)."""
    pred = np.full((a_grid.size, len(QUANTILES)), np.nan)
    for i, a in enumerate(a_grid):
        branch = stable_branch(a)
        log_lt = np.log10(lambda_tilde(low[0], low[1], a, LOG_RHOS_GRID, branch))
        ok = np.isfinite(log_lt)
        if ok.sum() < 2:
            continue
        ## rho_s that reproduces the low-mass Lambda_tilde (it falls with rho_s, hence the reversal)
        log_rhos = np.interp(np.log10(low[2]), log_lt[ok][::-1], LOG_RHOS_GRID[ok][::-1], left=np.nan, right=np.nan)
        pred[i] = lambda_tilde(high[0], high[1], a, log_rhos, branch)
    return pred

def predict(low, high):
    """Prediction on A_GRID, refined where it starts so the curve begins at the exact edge."""
    pred = predict_on(A_GRID, low, high)
    a_grid = [A_GRID]
    for col in pred.T:
        first = np.flatnonzero(np.isfinite(col))
        if first.size and first[0] > 0:
            a_grid.append(np.linspace(A_GRID[first[0] - 1], A_GRID[first[0]], N_EDGE))
    a_grid = np.unique(np.concatenate(a_grid))
    return a_grid, predict_on(a_grid, low, high)

def report(label, a_grid, pred, meas):
    """Print the comparison; return (a, prediction, ratio) where they come closest, or None if they overlap."""
    med = pred[:, 1]
    lo, hi = np.fmin(pred[:, 0], pred[:, 2]), np.fmax(pred[:, 0], pred[:, 2])
    valid = np.isfinite(med)
    print(f"{label}: measured {meas[1]:.4g} (+{meas[2] - meas[1]:.3g} -{meas[1] - meas[0]:.3g}); "
          f"prediction exists for a >= {a_grid[valid].min():.3f}")
    for k in np.flatnonzero(valid[:-1] & valid[1:] & (np.diff(np.sign(med - meas[1])) != 0)):
        a_c = a_grid[k] + (meas[1] - med[k]) * (a_grid[k + 1] - a_grid[k]) / (med[k + 1] - med[k])
        print(f"   median prediction = measurement at a = {a_c:.4f}")
    overlap = (lo <= meas[2]) & (hi >= meas[0])
    if overlap.any():
        print(f"   band overlaps the measured strip for a in [{a_grid[overlap].min():.3f}, {a_grid[overlap].max():.3f}]")
        return None
    ratio = med[valid] / meas[1]
    k = int(np.argmin(np.abs(np.log(ratio))))
    edges = lo[valid] / meas[2] if ratio[k] > 1 else meas[0] / hi[valid]
    print(f"   no overlap: closest at a = {a_grid[valid][k]:.3f}, prediction / measurement = {ratio[k]:.3g} "
          f"(medians); >= {np.min(edges):.3g} between the edges of band and strip")
    return a_grid[valid][k], med[valid][k], ratio[k]

def draw(ax, events, nets=NETWORKS, scale=1.0):
    """Measured strips and medians, predicted bands and medians (line widths times scale)."""
    for k, net in enumerate(nets):
        e, c = events[net], COLORS[net]
        lo, hi = np.minimum(e["pred"][:, 0], e["pred"][:, 2]), np.maximum(e["pred"][:, 0], e["pred"][:, 2])
        ax.axhspan(e["meas"][0], e["meas"][2], facecolor=tint(c, STRIP_TINT), lw=0, zorder=1 + 0.1 * k)
        ax.axhline(e["meas"][1], color=c, ls=LS[net], lw=scale * LW_MEAS, zorder=3.5 + 0.1 * k)
        if net == "ET-CE":
            ax.fill_between(e["a"], lo, hi, facecolor=tint(c, BAND_TINT), lw=0, zorder=3)
        else:                                     ## light fill under the strips, dashed edges on top
            ax.fill_between(e["a"], lo, hi, facecolor=c, alpha=LVK_BAND_ALPHA, lw=0, zorder=0.9)
            for col in (0, 2):
                ax.plot(e["a"], e["pred"][:, col], color=c, ls=LS[net], lw=scale * LW_EDGE, zorder=4)
        ax.plot(e["a"], e["pred"][:, 1], color=c, ls=LS[net], lw=scale * LW, zorder=5 + 0.1 * k)

def label_curves(ax, events):
    """'predicted' above the bands (below them if that would reach the title), 'measured' below the strips
    (above them if there is no room)."""
    x = A_GRID[-1] - 0.012
    top = max(np.interp(x, e["a"], e["pred"][:, 2]) for e in events.values())
    bottom = min(np.interp(x, e["a"], e["pred"][:, 0]) for e in events.values())
    decades = np.log10(YLIM[1] / YLIM[0])
    above = np.log10(top * 1.12 / YLIM[0]) + 0.12 * decades < 0.85 * decades
    ax.text(x, top * 1.12 if above else bottom / 1.12, "predicted", ha="right", va="bottom" if above else "top",
            color=C_NOTE, fontsize=NOTE_SIZE, zorder=10)
    strip_lo = min(e["meas"][0] for e in events.values())
    strip_hi = max(e["meas"][2] for e in events.values())
    below = strip_lo / YLIM[0] > 2.0
    ax.text(x, strip_lo / 1.08 if below else strip_hi * 1.08, "measured", ha="right", va="top" if below else "bottom",
            color=C_NOTE, fontsize=NOTE_SIZE, zorder=10)

def shade_no_star(ax, events, m1):
    """Grey region where the heavier high-mass star is above the maximum mass (no prediction)."""
    a_min = min(e["a"][np.isfinite(e["pred"]).any(axis=1)].min() for e in events.values())
    ax.axvspan(A_GRID[0], a_min, facecolor=C_GREY, alpha=GREY_ALPHA, lw=0, zorder=4.8)
    ax.axvline(a_min, color=C_GREY_EDGE, lw=0.6 * SCALE, zorder=4.85)
    for artist in (ax.xaxis, ax.yaxis, *ax.spines.values()):   ## ticks and frame above the grey
        artist.set_zorder(6)
    label = ax.text(0.5 * (A_GRID[0] + a_min), 0.80, rf"$M_{{\rm max}} < {m1:.1f}\,{{\rm M}}_\odot$",
                    transform=ax.get_xaxis_transform(), ha="center", va="center", color=C_NOTE,
                    fontsize=NOTE_SIZE, zorder=4.9)
    return label, a_min

def ratio_arrow(ax, closest, meas_median):
    """Arrow from the measured median to the prediction where they come closest, with the ratio."""
    a_c, pred, ratio = closest
    x = a_c + 0.025
    ax.plot([a_c, x], [pred, pred], color=C_NOTE, lw=0.5 * SCALE, solid_capstyle="butt", zorder=9)
    ax.annotate("", xy=(x, meas_median), xytext=(x, pred), zorder=9,
                arrowprops={"arrowstyle": "<|-|>", "color": C_NOTE, "lw": 0.6 * SCALE,
                            "mutation_scale": 4 * SCALE, "shrinkA": 0, "shrinkB": 0})
    ax.text(x + 0.008, np.sqrt(pred * meas_median), rf"$\times{ratio:.1f}$", ha="left", va="center",
            color=C_NOTE, fontsize=8 * SCALE, zorder=9)

def add_inset(ax, events, inset, a_inj):
    """Zoom on one network's band and strip; returns the 'predicted' label to turn along the band later."""
    axins = ax.inset_axes(inset["box"])
    axins.set_zorder(9)
    axins.add_patch(Rectangle((0, 0), 1, 1, transform=axins.transAxes, facecolor="white", edgecolor="none",
                              zorder=-10))
    net = inset["net"]
    e = events[net]
    draw(axins, events, nets=[net], scale=INSET_LW)
    if a_inj is not None:
        axins.axvline(a_inj, color=C_TRUTH, ls="--", lw=INSET_LW * 0.6 * SCALE, zorder=8)
    axins.set_xlim(*inset["xlim"])
    axins.set_ylim(*inset["ylim"])
    axins.xaxis.set_major_locator(MultipleLocator(inset["xstep"]))
    axins.yaxis.set_major_locator(MaxNLocator(3))
    for axis in (axins.xaxis, axins.yaxis):
        axis.set_minor_locator(AutoMinorLocator())
    axins.tick_params(which="both", labelsize=INSET_TICK_SIZE, pad=1.0 * SCALE)
    ax.indicate_inset_zoom(axins, edgecolor="0.35", alpha=1.0, linewidth=0.5 * SCALE)

    note = {"color": C_NOTE, "fontsize": INSET_NOTE_SIZE, "zorder": 10}
    width = inset["xlim"][1] - inset["xlim"][0]
    axins.text(inset["xlim"][1] - 0.06 * width, 0.5 * (e["meas"][0] + e["meas"][1]), "measured",
               ha="right", va="center", **note)
    ok = np.isfinite(e["pred"][:, 1])
    a_n, med = e["a"][ok], e["pred"][ok, 1]
    a_lab = inset["xlim"][0] + inset["label_at"] * width
    label = axins.annotate("predicted", (a_lab, np.interp(a_lab, a_n, med)), xytext=(0, 0),
                           textcoords="offset points", ha="center", va="bottom", rotation_mode="anchor", **note)
    return axins, label, a_n, med

def along_band(axins, label, a_n, med):
    """Turn the label to the band's slope on paper and lift it just above the band."""
    a0 = label.xy[0]
    da = 0.02 * np.ptp(axins.get_xlim())
    (x1, y1), (x2, y2) = axins.transData.transform([(a0 - da, np.interp(a0 - da, a_n, med)),
                                                    (a0 + da, np.interp(a0 + da, a_n, med))])
    angle = np.arctan2(y2 - y1, x2 - x1)
    lift = 2.2 * SCALE
    label.set_rotation(np.degrees(angle))
    label.xyann = (-lift * np.sin(angle), lift * np.cos(angle))

fig, axes = plt.subplots(len(PANELS), 1, sharex=True, sharey=True, figsize=(3.375 * SCALE, 4.0 * SCALE),
                         layout="constrained")
layout = fig.get_layout_engine()
if isinstance(layout, ConstrainedLayoutEngine):
    layout.set(hspace=0.02, h_pad=0.02)

grey_labels, insets = [], []
for ax, panel in zip(axes, PANELS, strict=True):
    events = {}
    for net in NETWORKS:
        low = read_event(panel["dir"] + PE_FILES[net].format("low"))
        high = read_event(panel["dir"] + PE_FILES[net].format("high"))
        a_grid, pred = predict(low, high)
        events[net] = {"a": a_grid, "pred": pred, "meas": high[2], "m1": high[0],
                       "closest": report(f"{panel['title']}, {net}", a_grid, pred, high[2])}

    draw(ax, events)
    label_curves(ax, events)
    grey_labels.append((ax, *shade_no_star(ax, events, events["ET-CE"]["m1"])))
    # if events["ET-CE"]["closest"] is not None:
    #     ratio_arrow(ax, events["ET-CE"]["closest"], events["ET-CE"]["meas"][1])
    if panel["a_inj"] is not None:
        ax.axvline(panel["a_inj"], color=C_TRUTH, ls="--", lw=0.6 * SCALE, zorder=8)
    if panel["inset"] is not None:
        insets.append(add_inset(ax, events, panel["inset"], panel["a_inj"]))

    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"${v:g}$"))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(1, 10))))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"$\tilde\Lambda_{\rm high}$")
    ax.text(0.96, 0.95, panel["title"], transform=ax.transAxes, ha="right", va="top", fontsize=8 * SCALE, zorder=10)
axes[-1].set_xlabel(r"$a$")
axes[-1].set_xlim(A_GRID[0], A_GRID[-1])

handles = [(Patch(facecolor=tint(COLORS["ET-CE"], BAND_TINT), edgecolor="none"),
            Line2D([], [], color=COLORS["ET-CE"], ls=LS["ET-CE"])),
           (Patch(facecolor=COLORS["LVK"], alpha=LVK_BAND_ALPHA, edgecolor="none"),
            Patch(facecolor="none", edgecolor=COLORS["LVK"], ls=LS["LVK"], lw=LW_EDGE),
            Line2D([], [], color=COLORS["LVK"], ls=LS["LVK"]))]
fig.legend(handles=handles, labels=["ET-CE", "LVK"], ncol=2, loc="outside upper center", columnspacing=2.0)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
fit = min(0.85 * (ax.transData.transform((a_min, 1))[0] - ax.transData.transform((A_GRID[0], 1))[0])
          / label.get_window_extent(renderer).width for ax, label, a_min in grey_labels)
for _, label, _ in grey_labels:                   ## same size in both panels, fits the narrower grey region
    label.set_fontsize(min(1.0, fit) * label.get_fontsize())
for axins, *band_label in insets:
    for tick in axins.get_xticklabels() + axins.get_yticklabels():
        tick.set_path_effects(HALO)
    fig.canvas.draw()
    along_band(axins, *band_label)

fig.savefig(PLOT_FILE)
