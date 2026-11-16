import os
import re
from glob import glob

import numpy as np

c_CGS = 299792458e2         ## speed of light (cm/s), exact
GC2_CGS = 7.4261602691e-29  ## G/c^2 (cm/g): must match the constants of the TOV code that made the data
MSUN_CGS = 1.9884098707e33  ## M_sun (g)

DATASET_A = "../data/dataset-A/"
FILES_A = "a-*.res"
DATASET_B = "../data/dataset-B/"
FILES_B = "*.res"
XC_MIN = 0.001
TEST_SIZE = 0.15
TRAIN_PER_SEQ = 150         ## training points per sequence (None = all)
SEED = 9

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

def mass_inc(xc, rhos):
    """Mass of the incompressible star (M_sun) for xc and surface density (g/cm^3)."""
    beta = np.sqrt(3 / (32 * np.pi * GC2_CGS**3 * rhos)) / MSUN_CGS
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5

def mass_fit(xc, a, rhos):
    """SR mass fit (complexity 28), as printed in the paper."""
    u = 1 / a
    g = (0.76798 - 0.82805 * xc + 0.13200 * u - 0.0083967 * u**2
         + 0.21975 * xc**3 * u**5 * (xc + 0.018877))
    return mass_inc(xc, rhos) * (1 - xc * u * (-0.1 + xc * g))

def lambda_fit(xc, a):
    """SR tidal-deformability fit (complexity 33), as printed in the paper."""
    LAM0 = 60 / (7 * np.log(10))
    LAM1 = -9 / (7 * np.log(10))
    u = 1 / a
    g = (2 * xc - u - 1.12556 - (0.674620 * (2.63726 - u))**2
         + ((u * (1 - xc) - 1.68673) * ((0.123353 - xc * u)**4 - 0.450855))**2)
    return 10**(-5 * np.log10(xc) - 6 * np.log10(2) + (LAM0 + LAM1 * u) * xc + xc**2 * g)

def load(folder, pattern):
    """All stable configurations: x_c, a, rho_s, M, Lambda."""
    xc, a, rhos, M, L = [], [], [], [], []
    for f in sorted(glob(os.path.join(folder, pattern))):
        data, a_f, rho_f, _ = read_res_file(f)
        x = data[:, 0] / (data[:, 1] * c_CGS**2)
        keep = x > XC_MIN
        xc.append(x[keep])
        a.append(np.full(keep.sum(), a_f))
        rhos.append(np.full(keep.sum(), rho_f))
        M.append(data[keep, 4])
        L.append(data[keep, 10])
    return map(np.concatenate, (xc, a, rhos, M, L))

def report(name, mask, xc, a, rhos, M, L):
    if not mask.any():
        print(f"{name:<12} {0:6d}   no points")
        return
    err_M = np.abs(mass_fit(xc[mask], a[mask], rhos[mask]) / M[mask] - 1)
    err_L = np.abs(lambda_fit(xc[mask], a[mask]) / L[mask] - 1)
    print(f"{name:<12} {mask.sum():6d}   M: rms {np.sqrt(np.mean(err_M**2)):.2e}  max {err_M.max():.2e}"
          f"   Lambda: rms {np.sqrt(np.mean(err_L**2)):.2e}  max {err_L.max():.2e}")


## dataset A, split into train and test exactly as in the fitting scripts
xc, a, rhos, M, L = load(DATASET_A, FILES_A)
a_all = np.unique(a)
rng = np.random.default_rng(SEED)
test_a = np.sort(rng.choice(a_all, size=max(1, round(TEST_SIZE * a_all.size)), replace=False))
is_test = np.isin(a, test_a)

is_train = np.zeros(a.size, dtype=bool)
for a_val in np.setdiff1d(a_all, test_a):
    rows = np.flatnonzero(a == a_val)
    if TRAIN_PER_SEQ and rows.size > TRAIN_PER_SEQ:
        rows = rows[np.linspace(0, rows.size - 1, TRAIN_PER_SEQ).round().astype(int)]
    is_train[rows] = True

print(f"Held-out a values: {test_a.tolist()}")
print(f"{'':<12} {'points':>6}   relative errors |fit/TOV - 1|")
report("A train", is_train, xc, a, rhos, M, L)
report("A between", ~is_test & ~is_train, xc, a, rhos, M, L)
report("A test", is_test, xc, a, rhos, M, L)

## dataset B, all sequences (rho_s is read from each file)
xc, a, rhos, M, L = load(DATASET_B, FILES_B)
report("B", np.ones(xc.size, dtype=bool), xc, a, rhos, M, L)
