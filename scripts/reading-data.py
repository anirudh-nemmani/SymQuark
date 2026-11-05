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
    "legend.frameon": False,
    "legend.fontsize": 14,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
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
    data_array = np.array(data_lines)
    max_idx = np.argmax(data_array[:, 4])
    return data_array[: max_idx + 1], a, rho_0, n_0


dataset_folder = '../data/dataset-A/'
a_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

curves = {}
for a in a_values:
    fname = os.path.join(dataset_folder, f"a_{a:.4f}.res")
    if not os.path.isfile(fname):
        print(f"Missing: {fname}")
        continue
    data, a_file, rho_0, n_0 = read_res_file(fname)
    if a_file is not None and not np.isclose(a_file, a):
        print(f"Warning: {os.path.basename(fname)} header says a = {a_file}")
    curves[a] = (data[:, 4], data[:, 10])
    print(f"a = {a}: M_max = {data[-1, 4]:.3f} Msun")


fig, ax = plt.subplots(figsize=(8, 6))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(a_values)))

for color, a in zip(colors, a_values):
    if a not in curves:
        continue
    M, Lam = curves[a]
    ax.plot(M, Lam, color=color, lw=2, label=rf"$a = {a}$")
    # mark the maximum-mass configuration
    ax.plot(M[-1], Lam[-1], "o", color=color, ms=5)

ax.set_yscale("log")
ax.set_xlabel(r"$M~\left[M_\odot\right]$")
ax.set_ylabel(r"$\Lambda$")
ax.legend(loc="upper right")

fig.tight_layout()
plt.show()
