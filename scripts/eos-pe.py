import dynesty
import h5py
import numpy as np
from bilby.core.result import read_in_result
from bilby.gw.conversion import (
    lambda_1_lambda_2_to_delta_lambda_tilde,
    lambda_1_lambda_2_to_lambda_tilde,
)
from scipy.stats import gaussian_kde

PE_DIR = "../data/gw-results/sly4/"
PE_FILES = {
    "ET-CE": {"low": PE_DIR + "low-mass-analysis-ETCE-result.hdf5",
              "high": PE_DIR + "high-mass-analysis-ETCE-result.hdf5"},
    "LVK": {"low": PE_DIR + "low-mass-analysis-A1H1K1L1V1-result.hdf5",
            "high": PE_DIR + "high-mass-analysis-A1H1K1L1V1-result.hdf5"},
}
OUT_FILE = "../results/eos-posterior-sly4.hdf5"
COLUMNS = ["log10_xc1", "log10_xc2", "a", "log10_rho_s"]
NETWORKS = ["ET-CE", "LVK"]

NLIVE = 2000              ## dynesty live points of the initial run
N_EFF = 15000             ## add posterior-focused batches until the effective sample size reaches this
N_KDE = 5000              ## low-mass samples used to build the (a, rho_s) prior of the high-mass event
SEED = 42

## priors
A_RANGE = (0.10, 0.60)                            ## flat; the range the SR fits were trained on
LOG_RHOS_RANGE = (11.0, 17.0)                     ## flat in log10 rho_s
LOG_XC_RANGE = {"low": (-3.0, -1.0), "high": (-3.0, -0.3)}
XC_FLAT = {"low": True, "high": False}            ## low mass: flat in x_c; high mass: flat in log10 x_c
XC_FRAC_MAX = 0.999                               ## EOS: x_c = a (1 - rho_s / rho_c) < a
KDE_KEYS = ["chirp_mass", "mass_ratio", "lambda_tilde", "delta_lambda_tilde"]   ## sampled in the PE runs

## constants
GC2_CGS = 7.4261602691e-29        ## G/c^2 (cm/g)
MSUN_CGS = 1.9884098707e33        ## M_sun (g)
C_CGS = 2.99792458e10
LOG_RHOS_REF = 15.0               ## masses are computed at this rho_s and then rescaled

## injection: a, rho_s and (p_c [dyn/cm^2], rho_c [g/cm^3]) of the stars
A_INJ, RHOS_INJ = 0.33, 4e14
STARS_INJ = {"low": [(0.228371e35, 0.476999e15), (0.185627e35, 0.462587e15)],
             "high": [(0.215596e36, 0.112692e16), (0.167356e36, 0.964269e15)]}


## SR fits
def mass(xc, a, log_rhos):
    """M (M_sun) = M_inc (1 - delta_M), SR fit of complexity 28."""
    u = 1 / a
    g = (0.76798 - 0.82805 * xc + 0.13200 * u - 0.0083967 * u**2
         + 0.21975 * xc**3 * u**5 * (xc + 0.018877))
    beta = np.sqrt(3 / (32 * np.pi * GC2_CGS**3 * 10**log_rhos)) / MSUN_CGS
    return beta * (1 - ((1 + xc) / (1 + 3 * xc))**2)**1.5 * (1 - xc * u * (-0.1 + xc * g))

def tidal(xc, a):
    """Lambda, SR fit of complexity 33."""
    u = 1 / a
    g = (2 * xc - u - 1.12556 - (0.674620 * (2.63726 - u))**2
         + ((u * (1 - xc) - 1.68673) * ((0.123353 - xc * u)**4 - 0.450855))**2)
    delta = (60 - 9 * u) / (7 * np.log(10)) * xc + xc**2 * g
    return 2.0**-6 * xc**-5 * 10**delta

def chirp_mass(m1, m2):
    return (m1 * m2)**0.6 / (m1 + m2)**0.2

def stars(log_xc, a):
    """Masses at rho_s = 10^LOG_RHOS_REF and Lambda of both stars, or None if a star
    is past the maximum mass (dM/dx_c <= 0) or the fits leave their physical range."""
    xc = 10.0**np.asarray(log_xc)
    m = mass(xc, a, LOG_RHOS_REF)
    if np.any(m <= 0) or np.any(mass(xc * (1 + 1e-4), a, LOG_RHOS_REF) <= m):
        return None
    lam = tidal(xc, a)
    return (m, lam) if np.all(np.isfinite(lam)) else None

##  one event
def run_event(path, event, log_prior_eos):
    """Posterior samples of (log10 xc1, log10 xc2, a, log10 rho_s) and their weights.

    The PE run gives p(g | d) for the binary parameters g = (Mc_det, q, Lambda_tilde,
    delta_Lambda_tilde); the likelihood of the EOS parameters is p(g | d) / pi_PE(g),
    evaluated at the g they predict.

    The chirp mass is measured so precisely that a flat prior in log10 rho_s would leave
    only a sliver of the prior volume with non-zero likelihood. So the sampled variables
    are (log10 xc1, log10 xc2, a, Mc_det), with Mc_det flat over the range of the PE
    posterior, and rho_s follows from M ~ rho_s^(-1/2). The factor |d log10 rho_s / d Mc_det|
    = 2 / (ln 10 Mc_det) keeps the prior flat in log10 rho_s.
    """
    result = read_in_result(path)
    post, pe_prior = result.posterior, result.priors
    kde = gaussian_kde(post[KDE_KEYS].to_numpy().T)
    z = post["redshift"].median()                  ## the redshift is fixed in the PE runs
    mc = post["chirp_mass"]
    bw = len(post) ** (-1 / (len(KDE_KEYS) + 4))   ## the KDE's bandwidth factor (Scott's rule, = kde.factor)
    pad = 5 * bw * float(mc.std())                 ## covers the full width of the KDE in Mc
    mc_lo, mc_hi = mc.min() - pad, mc.max() + pad
    lo, hi_max = LOG_XC_RANGE[event]
    print(f"{path.split('/')[-1]}: {len(post)} samples, z = {z:.4f}")

    def prior_transform(cube):
        """Unit cube -> (log10 xc1, log10 xc2, a, Mc_det)."""
        a = A_RANGE[0] + (A_RANGE[1] - A_RANGE[0]) * cube[2]
        hi = min(hi_max, np.log10(XC_FRAC_MAX * a))
        if XC_FLAT[event]:
            u = np.log10(10**lo + (10**hi - 10**lo) * cube[:2])
        else:
            u = lo + (hi - lo) * cube[:2]
        u1, u2 = np.sort(u)[::-1]                  ## star 1 is the heavier one (larger x_c)
        return np.array([u1, u2, a, mc_lo + (mc_hi - mc_lo) * cube[3]])

    def to_physical(theta):
        """(log10 xc1, log10 xc2, a, Mc_det) -> masses, Lambdas and log10 rho_s; None if unphysical."""
        u1, u2, a, mc_det = theta
        st = stars([u1, u2], a)
        if st is None:
            return None
        (m1, m2), (lam1, lam2) = st
        f = mc_det / (1 + z) / chirp_mass(m1, m2)    ## = (rho_ref / rho_s)^(1/2)
        return f * m1, f * m2, lam1, lam2, LOG_RHOS_REF - 2 * np.log10(f)

    def log_rhos_of(theta):
        """log10 rho_s of a posterior sample; these all have a finite likelihood, so they are physical."""
        phys = to_physical(theta)
        if phys is None:
            raise RuntimeError(f"posterior sample {theta} is unphysical")
        return phys[4]

    def log_likelihood(theta):
        phys = to_physical(theta)
        if phys is None:
            return -np.inf
        m1, m2, lam1, lam2, log_rhos = phys
        ln_prior_eos = log_prior_eos(theta[2], log_rhos)
        if not np.isfinite(ln_prior_eos):
            return -np.inf
        g = {"chirp_mass": theta[3], "mass_ratio": m2 / m1,
             "lambda_tilde": lambda_1_lambda_2_to_lambda_tilde(lam1, lam2, m1, m2),
             "delta_lambda_tilde": lambda_1_lambda_2_to_delta_lambda_tilde(lam1, lam2, m1, m2)}
        ln_prior_pe = pe_prior.ln_prob(g)
        if not np.isfinite(ln_prior_pe):
            return -np.inf
        ln_jacobian = -np.log(theta[3])            ## flat in log10 rho_s -> density in Mc_det
        return kde.logpdf([g[k] for k in KDE_KEYS])[0] - ln_prior_pe + ln_prior_eos + ln_jacobian

    sampler = dynesty.DynamicNestedSampler(log_likelihood, prior_transform, ndim=4,
                                           bound="multi", sample="rslice",
                                           rstate=np.random.default_rng(SEED))
    sampler.run_nested(nlive_init=NLIVE, dlogz_init=0.1, wt_kwargs={"pfrac": 1.0},
                       stop_kwargs={"pfrac": 1.0, "target_n_effective": N_EFF}, print_progress=False)
    res = sampler.results                          ## read by key: dynesty sets its attributes at run time
    w = np.exp(res["logwt"] - res["logz"][-1])
    keep = w > 1e-12 * w.max()
    w = w[keep] / w[keep].sum()
    samples = np.array([[*t[:3], log_rhos_of(t)] for t in res["samples"][keep]])
    print(f"   ESS = {1 / (w @ w):.0f}")
    return samples, w

def weighted_quantile(x, q, w):
    order = np.argsort(x)
    cdf = np.cumsum(w[order]) - 0.5 * w[order]
    return np.interp(q, cdf / cdf[-1], x[order])

def summary(label, event, samples, w):
    truth = [np.log10(p / (r * C_CGS**2)) for p, r in STARS_INJ[event]] + [A_INJ, np.log10(RHOS_INJ)]
    print(f"{label}:")
    for name, x, x0 in zip(COLUMNS, samples.T, truth, strict=True):
        lo, med, hi = weighted_quantile(x, [0.16, 0.5, 0.84], w)
        print(f"   {name:12s} {med:9.4f} +{hi - med:.4f} -{med - lo:.4f}   (injected {x0:.4f})")

def flat_eos(a, log_rhos):
    """Flat in a (set by the prior transform) and in log10 rho_s."""
    return 0.0 if LOG_RHOS_RANGE[0] < log_rhos < LOG_RHOS_RANGE[1] else -np.inf

def kde_eos(samples, w, rng):
    """Prior from a posterior: KDE of (a, log10 rho_s) from N_KDE resampled points,
    which keeps each likelihood call fast."""
    kde = gaussian_kde(samples[rng.choice(len(w), N_KDE, p=w), 2:].T)

    def log_prior(a, log_rhos):
        return kde.logpdf([a, log_rhos])[0]

    return log_prior

## saving
def save(net, case, samples, w):
    """Write one posterior to OUT_FILE as <net>/<case>, replacing an earlier one.
    The file is reopened for every case, so finished runs are kept if a later one fails."""
    with h5py.File(OUT_FILE, "a") as f:
        name = f"{net}/{case}"
        if name in f:
            del f[name]
        group = f.create_group(name)
        group.create_dataset("samples", data=samples, compression="gzip")
        group.create_dataset("weights", data=w, compression="gzip")
        group.attrs["columns"] = COLUMNS
        group.attrs["pe_file"] = PE_FILES[net]["low" if case == "low" else "high"]
        group.attrs["ess"] = 1 / (w @ w)

## main run
with h5py.File(OUT_FILE, "a") as f:            ## run settings, stored once at the top level
    f.attrs.update({"columns": COLUMNS, "a_inj": A_INJ, "rhos_inj": RHOS_INJ, "nlive": NLIVE,
                    "n_eff": N_EFF, "n_kde": N_KDE, "seed": SEED, "a_range": A_RANGE,
                    "log_rhos_range": LOG_RHOS_RANGE, "gc2_cgs": GC2_CGS, "msun_cgs": MSUN_CGS})

for net in NETWORKS:
    print(f"\n#################### {net}")
    rng = np.random.default_rng(SEED)

    ## low-mass event: flat priors on a and log10 rho_s
    samples_lo, w_lo = run_event(PE_FILES[net]["low"], "low", flat_eos)
    summary(f"{net}, low mass", "low", samples_lo, w_lo)
    save(net, "low", samples_lo, w_lo)

    ## high-mass event, twice: with the low-mass posterior of (a, log10 rho_s) as prior,
    ## and with the flat priors (independent of the low-mass event)
    for case, prior in [("high", kde_eos(samples_lo, w_lo, rng)), ("high-independent", flat_eos)]:
        samples_hi, w_hi = run_event(PE_FILES[net]["high"], "high", prior)
        summary(f"{net}, {case}", "high", samples_hi, w_hi)
        for p in (0.05, 0.10):
            print(f"   a > {weighted_quantile(samples_hi[:, 2], p, w_hi):.4f} at {100 * (1 - p):.0f}% credibility")
        save(net, case, samples_hi, w_hi)
