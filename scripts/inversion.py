import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

c_CGS = 299792458e2
G_CGS = 6.67430e-8
MSUN_CGS = 1.988416e33

SCALE = 3
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.linewidth": 1.3 * SCALE / 2,
    "axes.labelsize": 9.5 * SCALE,
    "xtick.labelsize": 8 * SCALE,
    "ytick.labelsize": 8 * SCALE,
    "legend.fontsize": 7.5 * SCALE,
    "legend.frameon": False,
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

def mass_inc(xc, rhos):
    """Mass of the incompressible star (M_sun) for xc and surface density (g/cm^3)."""
    beta = np.sqrt(3 * c_CGS**6 / (32 * np.pi * G_CGS**3 * MSUN_CGS**2 * rhos))
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5

def delta_mass(xc, a):
    """SR fit (complexity 28) of delta = 1 - M/M_inc."""
    u = 1 / a
    g = (0.76798 - 0.82805 * xc + 0.13200 * u - 0.0083967 * u**2
         + 0.21975 * xc**3 * u**5 * (xc + 0.018877))
    return xc * u * (-0.1 + xc * g)

def log_lambda_inc(xc):
    """log10 Lambda of the incompressible star in the Newtonian limit."""
    return -5 * np.log10(xc) - 6 * np.log10(2)

def delta_fit(xc, a):
    """SR fit (complexity 33) of delta = log10 Lambda - log10 Lambda_inc"""
    LAM0 = 60 / (7 * np.log(10))    ## O(x_c), GR incompressible star
    LAM1 = -9 / (7 * np.log(10))    ## O(x_c / a), first-order compressibility
    u = 1 / a
    g = (2 * xc - u - 1.12556 - (0.674620 * (2.63726 - u))**2
         + ((u * (1 - xc) - 1.68673) * ((0.123353 - xc * u)**4 - 0.450855))**2)
    return (LAM0 + LAM1 * u) * xc + xc**2 * g

def delta_lambda(xc, a):
    """SR fit (complexity 23) of delta = log10 Lambda - log10 Lambda_inc."""
    g = xc - a - 1.2414 + (xc - a + 0.041654) * (a - 0.34703) / a**3 - 0.26442 / a**2
    return 60 / (7 * np.log(10)) * xc - 9 / (7 * np.log(10)) * xc / a + xc**2 * g

def panel(ax, x, y, z, levels, fmt, cbar_label, boundary, cmap=None):
    """Colour map of z(x, y) with labelled contours, the maximum-mass line and
    the unstable region (masked cells) in grey. Returns the colour bar."""
    pcm = ax.pcolormesh(x, y, z, shading="auto", cmap=cmap or CMAP, rasterized=True)
    cbar = ax.figure.colorbar(pcm, ax=ax, location="top", aspect=30, pad=0.02)
    cbar.set_label(cbar_label, labelpad=4 * SCALE)
    cbar.ax.tick_params(length=2 * SCALE)
    cbar.ax.locator_params(axis="x", nbins=5)
    cs = ax.contour(x, y, z, levels=levels, colors=LINE_COLOR, linestyles="-", linewidths=0.45 * SCALE)

    label_xy = []
    for path in cs.get_paths():
        v = path.vertices
        if len(v):
            label_xy.append(v[np.argmin(np.abs(v[:, 1] - 0.5 * (v[:, 1].min() + v[:, 1].max())))])
    for text in ax.clabel(cs, fmt=fmt, fontsize=5.5 * SCALE, manual=label_xy, colors=LINE_COLOR):
        if 90 < text.get_rotation() % 360 < 300:
            text.set_rotation(text.get_rotation() - 180)
    ax.plot(boundary, y, color="k")
    ax.set_facecolor("0.88")
    ax.text(0.90, 0.25, r"$x_c > x_{c,\rm max}$", transform=ax.transAxes, rotation=90,
            ha="center", va="center", color="0.3", fontsize=7.5 * SCALE)
    return cbar

RHOS = 4e14
A_RANGE = (0.1, 0.6)
XC_RANGE = (10**-2.5, 0.7)
PLOT_DIR = "../plots/"

CMAP = LinearSegmentedColormap.from_list("pubu_light",
                                         plt.get_cmap("PuBu")(np.linspace(0.6, 0.05, 256)))
LINE_COLOR = "0.2"

a = np.linspace(*A_RANGE, 400)
xc = np.geomspace(*XC_RANGE, 3000)
XC, A = np.meshgrid(xc, a)
M = mass_inc(XC, RHOS) * (1 - delta_mass(XC, A))
log_lam = log_lambda_inc(XC) + delta_lambda(XC, A)

## stable branch: x_c up to the maximum mass, for each a
i_max = np.argmax(M, axis=1)
if np.any(i_max == xc.size - 1):
    print("Warning: no maximum mass inside XC_RANGE for some a; raise XC_RANGE[1].")
rows = np.arange(a.size)
xc_max, M_max, log_lam_max = xc[i_max], M[rows, i_max], log_lam[rows, i_max]
unstable = XC > xc_max[:, None]

## inverse: x_c(M, a) and xbar(log10 Lambda, a), interpolated along each stable branch
M_grid = np.linspace(0.1, 2.8, 400)
L_grid = np.linspace(0, 10.5, 400)
xc_of_M = np.array([np.interp(M_grid, M[j, :i + 1], xc[:i + 1], left=np.nan, right=np.nan)
                    for j, i in enumerate(i_max)])
xbar_of_L = np.array([np.interp(L_grid, log_lam[j, i::-1], np.log10(xc[i::-1]),
                                left=np.nan, right=np.nan)
                      for j, i in enumerate(i_max)])

fig, (ax_l, ax_r) = plt.subplots(1, 2, sharey=True, figsize=(3.375 * SCALE, 2.2 * SCALE),
                                 layout="constrained")
panel(ax_l, L_grid, a, np.ma.masked_invalid(xbar_of_L), [-2.0, -1.5, -1.0, -0.5], "%.1f",
      r"$\bar{x} = \log_{10} x_c$", log_lam_max)
ax_l.invert_xaxis()
ax_l.set_xlabel(r"$\log_{10}\Lambda$")
ax_l.set_ylabel(r"$a$")

cbar = panel(ax_r, np.log10(xc), a, np.ma.masked_where(unstable, log_lam), [2, 4, 6, 8], "%.0f",
             r"$\log_{10}\Lambda$", np.log10(xc_max), cmap=CMAP.reversed())
cbar.ax.invert_xaxis()
ax_r.set_xlim(-2.5, 0)
ax_r.set_xlabel(r"$\bar{x} = \log_{10} x_c$")
fig.savefig(PLOT_DIR + "lambda_contour.pdf")

fig, (ax_l, ax_r) = plt.subplots(1, 2, sharey=True, figsize=(3.375 * SCALE, 2.2 * SCALE),
                                 layout="constrained")
panel(ax_l, M_grid, a, np.ma.masked_invalid(xc_of_M), [0.05, 0.1, 0.2, 0.3], "%.2f",
      r"$x_c$", M_max)
ax_l.set_xlabel(r"$M\ ({\rm M}_\odot)$")
ax_l.set_ylabel(r"$a$")

panel(ax_r, xc, a, np.ma.masked_where(unstable, M), [1.0, 1.5, 2.0, 2.5], "%.1f",
      r"$M\ ({\rm M}_\odot)$", xc_max)
ax_r.set_xlim(0.01, 1.05 * xc_max.max())
ax_r.set_xlabel(r"$x_c$")
fig.savefig(PLOT_DIR + "mass_contour.pdf")
