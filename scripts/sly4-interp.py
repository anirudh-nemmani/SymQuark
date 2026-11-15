import numpy as np
from scipy.interpolate import interp1d

sly4 = np.loadtxt("../data/misc/slyk2.tab")

mass = sly4[:, 4]
tidal = sly4[:, 10]

tidal_interp = interp1d(mass, tidal, kind="linear", bounds_error=False, fill_value="extrapolate")

## Printing tidal deformability for the quark injections we did
## for SLy4, this is to check the EOS recovery of SLy4 under
## quark EOS assumption.

print(f"Tidal for the mass {0.402338}, is {float(tidal_interp(0.402338)):.6g}")
print(f"Tidal for the mass {0.501723}, is {float(tidal_interp(0.501723)):.6g}")
print(f"Tidal for the mass {1.80006}, is {float(tidal_interp(1.80006)):.6g}")
print(f"Tidal for the mass {1.90037}, is {float(tidal_interp(1.90037)):.6g}")
