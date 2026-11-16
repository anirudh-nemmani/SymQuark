import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend import Legend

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
    "legend.title_fontsize": 7.5 * SCALE,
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

GM_SUN_C2_KM = 1.4766250        ## G M_sun / c^2 in km (IAU 2015 nominal (GM)_sun)

def compactness(data):
    """C = G M / (R c^2) from the M/MSOL (column 4) and R(KM) (column 3) columns."""
    return GM_SUN_C2_KM * data[:, 4] / data[:, 3]

def lugones_fit(c):
    """log10 Lambda(C) fit of Lugones and Grunfeld."""
    return 5.9886 - 38.861 * c + 123.93 * c**2 - 184.19 * c**3

def stacked_legends(ax, groups, corner=(0.98, 0.98), gap=0.01):
    """Titled legends stacked downwards from the upper-right corner, right-aligned."""
    legends = [Legend(ax, handles, [h.get_label() for h in handles], title=title,
                      alignment="left", loc="upper right", borderaxespad=0)
               for title, handles in groups]
    for leg in legends:
        ax.add_artist(leg)
    ax.figure.canvas.draw()
    to_axes = ax.transAxes.inverted()
    x, y = corner
    for leg in legends:
        leg.set_bbox_to_anchor((x, y), transform=ax.transAxes)
        y -= leg.get_window_extent().transformed(to_axes).height + gap

## (file, a or EOS name, colour): quark stars in their colour from A_COLOR; hadronic stars in colours
## that are neither an a colour nor a posterior colour
QUARK = [("../data/misc/starlin4e14a1.res", 1 / 3), ("../data/misc/starlin4e14a3.res", 1.0)]
QUARK_NOJUMP = [("../data/misc/starlin4e14a1_nojump.res", 1 / 3), ("../data/misc/starlin4e14a3_nojump.res", 1.0)]
HADRONIC = [("../data/misc/slyk2.tab", "SLy4", "#7570b3"), ("../data/misc/bsk21_new.tab", "BSk21", "#a6761d"),
            ("../data/misc/NL3.tab", "NL3", "#66a61e")]
C_REF = "0.5"                    ## the two reference curves: grey, as a = 1 is black
PLOT_FILE = "../plots/lambda-compactness.pdf"

def a_label(a):
    """'a = 1/3' for a = 1/3, else 'a = 1' etc."""
    return r"$a = 1/3$" if abs(a - 1 / 3) < 1e-3 else rf"$a = {a:g}$"

fig, ax = plt.subplots(figsize=(3.375 * SCALE, 2.7 * SCALE), layout="constrained")

## quark stars (solid) and the same stars without the surface density jump in y(R) (dashed)
qs = [ax.plot(compactness(d := np.loadtxt(f)), d[:, -1], color=A_COLOR[round(a, 2)], label=a_label(a))[0]
      for f, a in QUARK]
nojump = [ax.plot(compactness(d := np.loadtxt(f)), d[:, -1], "--", color=A_COLOR[round(a, 2)],
                  label=a_label(a)[:-1] + r"$ (no jump)")[0]
          for f, a in QUARK_NOJUMP]
## hadronic stars (dash-dot), Lambda in column 10
had = [ax.plot(compactness(d := np.loadtxt(f)), d[:, 10], "-.", color=c, label=lab)[0] for f, lab, c in HADRONIC]

c = np.linspace(0.02, 0.35, 1000)
lg, = ax.plot(c, 10**lugones_fit(c), "--", color=C_REF, lw=1.2 * SCALE, label="LG fit")
inc, = ax.plot(c, 1 / (2 * c**5), ":", color=C_REF, lw=1.2 * SCALE, label=r"$\Lambda = 1/(2C^5)$")

ax.set_yscale("log")
ax.set_xlim(0.02, 0.35)
ax.set_ylim(1, 1e8)
ax.set_xlabel(r"$C = GM/(Rc^2)$")
ax.set_ylabel(r"$\Lambda$")

stacked_legends(ax, [("Quark stars", qs), ("Nucleonic stars", had)])
ax.legend(handles=[lg, inc] + nojump, loc="lower left")

fig.savefig(PLOT_FILE)
