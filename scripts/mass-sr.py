import os
import re
from glob import glob

import numpy as np

N_THREADS = os.cpu_count()   ## Julia threads for PySR
os.environ["PYTHON_JULIACALL_THREADS"] = str(N_THREADS)

from pysr import PySRRegressor, TemplateExpressionSpec

c_CGS = 299792458e2        ## speed of light (cm/s), exact
GC2_CGS = 7.4261602691e-29  ## G/c^2 (cm/g): G = 6.67430e-8 (CODATA 2022)
MSUN_CGS = 1.9884098707e33  ## M_sun (g) = (GM)_sun / G, IAU 2015 nominal (GM)_sun

dataset_folder = '../data/dataset-A/'
XC_MIN = 0.001
XC_MAX = np.inf
TEST_SIZE = 0.15        ## fraction of sequences (a values) held for test
TRAIN_PER_SEQ = 150     ## training points kept per sequence (None = all); test is not affected
SEED = 9
OUTPUT_DIR = "../results/"
RUN_ID = "mass-sr"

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

xc, a, delta = [], [], []
for f in sorted(glob(os.path.join(dataset_folder, "a-*.res"))):
    data, a_f, rho_0, _ = read_res_file(f)
    x = data[:, 0] / (data[:, 1] * c_CGS**2)
    keep = (x > XC_MIN) & (x < XC_MAX)
    xc.append(x[keep])
    a.append(np.full(keep.sum(), a_f))
    delta.append(1 - data[keep, 4] / mass_inc(x[keep], rho_0))
xc, a, delta = map(np.concatenate, (xc, a, delta))

X = np.column_stack([xc, 1/a])    ## the features array, the 1/a term is to make it to zero at incompressible case
a_all = np.unique(a)
print(f"Loaded {a_all.size} sequences, {delta.size} points")

## Getting the test data ready
rng = np.random.default_rng(SEED)
test_a = np.sort(rng.choice(a_all, size=max(1, round(TEST_SIZE * a_all.size)), replace=False))
test_idx = np.flatnonzero(np.isin(a, test_a))

## Getting the training data ready
train_idx = []
for a_val in np.setdiff1d(a_all, test_a):
    rows = np.flatnonzero(a == a_val)
    if TRAIN_PER_SEQ and rows.size > TRAIN_PER_SEQ:
        rows = rows[np.linspace(0, rows.size - 1, TRAIN_PER_SEQ).round().astype(int)]
    train_idx.append(rows)
train_idx = np.concatenate(train_idx)

X_train, y_train = X[train_idx], delta[train_idx]
X_test, y_test = X[test_idx], delta[test_idx]
w_train = 1 / (1 - y_train)**2   ## makes the L2 loss the squared relative error in M

print(f"Train: {y_train.size}, Test: {y_test.size}")
print(f"Held-out a values: {test_a.tolist()}")

## Model template and training
template = TemplateExpressionSpec(
    combine="(x1 * x2) * (-0.1 + x1 * g(x1, x2))",
    expressions=["g"],
    variable_names=["x1", "x2"],
)

TARGET_REL_ERR = 1e-4   ## rms |M_fit/M - 1| you expect to reach; sets parsimony

model = PySRRegressor(
    ## Search space
    expression_spec=template,
    binary_operators=["+", "-", "*"],
    unary_operators=["square", "cube"],
    maxsize=50,
    maxdepth=10,
    ## Search size
    niterations=200,
    populations=3 * N_THREADS,
    ## Objective: weighted L2 on delta = relative error in M
    elementwise_loss="L2DistLoss()",
    ## Complexities
    parsimony=TARGET_REL_ERR**2 / 10,
    adaptive_parsimony_scaling=20.0,
    ## Performance
    parallelism="multithreading",
    batching=False,
    precision=64,
    turbo=False,
    ## Monitoring / results
    verbosity=1,
    print_precision=8,
    output_directory=OUTPUT_DIR,
    run_id=RUN_ID,
)

model.fit(X_train, y_train, weights=w_train)
print(model.get_best()["equation"])

def rel_error(delta_pred, delta_true):
    """|M_fit/M - 1| from predicted and true delta."""
    return np.abs((delta_pred - delta_true) / (1 - delta_true))


print(f"\n{'C':>3} {'train max':>10} {'train rms':>10} {'test max':>9} {'test rms':>9}  worst a")
for i, row in model.equations_.iterrows():
    err_tr = rel_error(model.predict(X_train, index=i), y_train)
    err_te = rel_error(model.predict(X_test, index=i), y_test)
    worst_a = 1 / X_train[np.argmax(err_tr), 1]
    print(f"{row.complexity:3d} {100 * err_tr.max():9.3f}% {100 * np.sqrt(np.mean(err_tr**2)):9.3f}% "
          f"{100 * err_te.max():8.3f}% {100 * np.sqrt(np.mean(err_te**2)):8.3f}%  {worst_a:.3f}")
