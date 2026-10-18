"""Check M: spectral mass versus read-out mass (QR-ME candidate). Units c = hbar = 1, signature (-,+,+,+).

M1  For any probability distribution of future-directed four-momenta with masses >= m0:
    m_eff := sqrt(-g(<P>,<P>)) >= <m> >= m0; equality m_eff = <m> iff the support is collinear.
M2  Single shell m0: m_eff^2 = m0^2 + sum_i Var(p_i) - Var(E)   (exact ledger)
M3  Single shell: Var(E) <= sum_i Var(p_i)  (E is 1-Lipschitz in p)
M4  Lattice (1D walk of IMP-CHAIN/QR-A): Lorentzian read-out of the rest energy from mean (omega, k):
    mu_read^2 = <omega>^2 - c_eff^2 <k>^2, c_eff^2 = theta cot theta. Sign map over packet centre k0 and width sigma:
    spread pushes mu_read up, lattice dispersion (b4 < 0) pushes it down.
"""
import numpy as np

rng = np.random.default_rng(11)
out = {}

# M1 / M2 / M3
viol1 = 0
viol_eq = 0
ledger = 0.0
lip = 0
for trial in range(5000):
    n = rng.integers(2, 30)
    m0 = 1.0
    single = trial % 2 == 0
    masses = np.full(n, m0) if single else m0 + rng.exponential(1.0, n)
    p = rng.normal(size=(n, 3)) * rng.exponential(2.0)
    E = np.sqrt(masses ** 2 + (p ** 2).sum(1))
    w = rng.dirichlet(np.ones(n))
    Eb, pb = w @ E, w @ p
    meff = np.sqrt(Eb ** 2 - pb @ pb)
    mbar = w @ masses
    if not (meff >= mbar - 1e-12 and mbar >= m0 - 1e-12):
        viol1 += 1
    if single:
        varE = w @ (E - Eb) ** 2
        varp = (w[:, None] * (p - pb) ** 2).sum()
        ledger = max(ledger, abs(meff ** 2 - (m0 ** 2 + varp - varE)))
        if varE > varp + 1e-12:
            lip += 1
# collinear equality: same velocity, different masses
eqdev = 0.0
for trial in range(500):
    n = rng.integers(2, 10)
    v = rng.normal(size=3)
    v *= rng.uniform(0, 0.99) / np.linalg.norm(v)
    gam = 1 / np.sqrt(1 - v @ v)
    masses = 1 + rng.exponential(1.0, n)
    E = gam * masses
    p = gam * masses[:, None] * v
    w = rng.dirichlet(np.ones(n))
    Eb, pb = w @ E, w @ p
    eqdev = max(eqdev, abs(np.sqrt(Eb ** 2 - pb @ pb) - w @ masses))
out["M1_violations_of_meff>=<m>>=m0"] = viol1
out["M1_collinear_equality_dev"] = eqdev
out["M2_ledger_max_dev"] = ledger
out["M3_violations_varE<=varp"] = lip
# example from the batch0 note: +-p0 at the same energy
m0, p0 = 1.0, 2.0
E0 = np.sqrt(m0 ** 2 + p0 ** 2)
out["M1_example_pm_p0_meff_vs_E0"] = (float(np.sqrt(E0 ** 2 - 0.0)), float(E0))


# M4 lattice read-out map
def omega1(k, th):
    return np.arccos(np.clip(np.cos(th) * np.cos(k), -1, 1))


th = 0.2
ce2 = th / np.tan(th)
kg = np.linspace(-np.pi, np.pi, 200001)
table = {}
for k0 in [0.0, 0.2, 0.5, 1.0]:
    row = {}
    for sig in [0.01, 0.05, 0.1, 0.2]:
        wts = np.exp(-(kg - k0) ** 2 / (2 * sig ** 2))
        wts /= wts.sum()
        wb = wts @ omega1(kg, th)
        kb = wts @ kg
        mu = np.sqrt(wb ** 2 - ce2 * kb ** 2)
        row[sig] = round(float(mu / th - 1), 6)
    table[k0] = row
out["M4_theta0.2_(mu_read/theta - 1)_rows_k0_cols_sigma"] = table
# leading-order prediction: spread term + lattice term
# mu_read^2 ~ th^2 + c^2 sig^2 (from <omega> curvature) ... check small k0, small sig against
# mu^2 - th^2 = (2 th <omega - th> ) - c^2 <k>^2 ~ c^2 (k0^2 + sig^2) - c^2 k0^2 = c^2 sig^2 at leading order
pred = {}
for sig in [0.01, 0.05]:
    pred[sig] = round(float(np.sqrt(th ** 2 + ce2 * sig ** 2) / th - 1), 6)
out["M4_leading_spread_prediction_k0=0"] = pred
for k_, v in out.items():
    print(f"{k_}: {v}")
