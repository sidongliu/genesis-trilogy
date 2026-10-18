"""Own target-curvature and independent constant-profile UV calculations.

Research diagnostics. Not a full-CAR continuum or gravitational completion.
"""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
assert not (ROOT / 'FREEZE.sha256').exists(), 'Frozen artifact writer'
ph, z, th = sp.symbols('phi Z theta', real=True)
la, m, inertia = sp.symbols('lambda m I', positive=True)
ff = sp.Function('f')(z)
coords = (ph, z, th)
G = sp.Matrix([[1, la*th*ff, 0],
               [la*th*ff, m*m+la*la*th*th*ff*ff, 0],
               [0, 0, inertia]])
Gi = sp.simplify(G.inv())
n = len(coords)
christ = [[[sp.simplify(sum(Gi[k, r] * (
    sp.diff(G[r, j], coords[i]) + sp.diff(G[r, i], coords[j])
    - sp.diff(G[i, j], coords[r])) for r in range(n))/2)
    for j in range(n)] for i in range(n)] for k in range(n)]
ric = sp.zeros(n)
for i in range(n):
    for j in range(n):
        ric[i, j] = sp.simplify(sum(
            sp.diff(christ[k][i][j], coords[k])
            - sp.diff(christ[k][i][k], coords[j])
            + sum(christ[k][k][r]*christ[r][i][j]
                  - christ[k][j][r]*christ[r][i][k] for r in range(n))
            for k in range(n)))
assert ric == ric.T
ric0 = sp.simplify(ric.subs(th, 0))
assert sp.simplify(ric0[1, 1] + la*la*ff*ff/(2*inertia)) == 0
scalar = sp.simplify(sp.trace(Gi*ric))
assert sp.simplify(scalar + la*la*ff*ff/(2*inertia*m*m)) == 0
potential = sp.Function('V')(z, th)
target_laplacian = sp.simplify(sum(
    Gi[i, j] * (sp.diff(potential, coords[i], coords[j])
                - sum(christ[k][i][j]*sp.diff(potential, coords[k])
                      for k in range(n)))
    for i in range(n) for j in range(n)))
assert sp.simplify(target_laplacian
    - sp.diff(potential, z, z)/(m*m)
    - sp.diff(potential, th, th)/inertia) == 0

# Frozen-Z fluctuation coframe has an orthogonal frame change.
# Connection trace is zero; the a2 coefficient is unchanged by this frame.
a, da, mass = sp.symbols('a a_prime mass', real=True)
B = sp.Matrix([[0, -a], [a, 0]])
Cp = sp.Matrix([[0, -da], [0, a*a+mass*mass]])
Bp = sp.Matrix([[0, -da], [da, 0]])
end = sp.simplify(Cp-Bp/2+B*B/4)
assert sp.simplify(sp.trace(end)-mass*mass-a*a/2) == 0

# For a spatially uniform profile, the two frequencies sum exactly to
# sqrt((|k|+sqrt(k^2+m^2))^2+a^2). This uses a separate Fourier calculation.
wave = sp.symbols('k', positive=True)
Kfourier = sp.Matrix([[wave*wave, -sp.I*a*wave],
                     [sp.I*a*wave, wave*wave+a*a+mass*mass]])
assert sp.simplify(Kfourier.det()-wave*wave*(wave*wave+mass*mass)) == 0
assert sp.simplify(Kfourier.trace()-(2*wave*wave+a*a+mass*mass)) == 0
aa = .3
mm = 1.
def frequency_difference(k):
    base = k+np.sqrt(k*k+mm*mm)
    # Rationalized to avoid cancellation in the ultraviolet.
    return aa*aa/(np.sqrt(base*base+aa*aa)+base)
data = []
for lower in [4., 16., 64., 256.]:
    val = quad(frequency_difference, lower, 2*lower,
               epsabs=1e-14, epsrel=1e-12)[0]/(2*np.pi*np.log(2))
    data.append({'cutoff_shell': [lower, 2*lower],
                 'vacuum_log_slope_per_length': val,
                 'predicted': aa*aa/(8*np.pi)})

out = {
    'target_metric_determinant': str(sp.factor(G.det())),
    'target_Ricci_at_theta_zero': str(ric0),
    'target_scalar_curvature': str(scalar),
    'target_R_ZZ_at_theta_zero': str(ric0[1, 1]),
    'coupling_independent_target_potential_laplacian': str(target_laplacian),
    'Gaussian_trace_endomorphism_shift': 'a(x)^2/2',
    'constant_profile_fourier_determinant': str(sp.factor(Kfourier.det())),
    'independent_uniform_profile_UV_check': data,
    'scope': 'Own symbolic target curvature and independent Fourier UV diagnostic; no all-order renormalization, full charged sectors or finite universal cost.'
}
(ROOT / 'GEOMETRY_CHECK.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
