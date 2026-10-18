"""Check B: local unitary propagation models used in QR-A / QR-ME / QR-C candidates.

1D split-step walk in the IMP-CHAIN convention
    U_theta(k) = diag(e^{-ik}, e^{ik}) R(theta),  R = [[cos, -sin], [sin, cos]],
units a = tau = hbar = 1, neighbourhood N = {+1, -1}.
B1  cos omega = cos(theta) cos(k)
B2  c_eff^2 := (1/2) d^2(omega^2)/dk^2 |_{k=0} = theta cot(theta); series of omega^2 (sympy)
B3  max group velocity = cos(theta), attained at k = pi/2
B4  cos(theta) < sqrt(theta cot theta) < 1 on (0, pi/2)
B5  rest energy theta, inertial mass m* = 1/omega''(0) = tan(theta), theta = m* c_eff^2
B6  real-space: support after n steps within [-n, n]; edge amplitude cos^n(theta); packet centre moves at omega'(k0)
B7  sharp-momentum Lorentzian read-out of rest energy mu_read(k) = sqrt(omega^2 - c_eff^2 k^2) vs theta

3D BCC Weyl QCA of D'Ariano--Perinotti (A^+ solution):
    U(kappa) = exp(-i kx' sx) exp(-i ky' sy) exp(-i kz' sz),  kappa = k/sqrt3 (lattice coordinates n in Z^3,
    physical positions n/sqrt3; nearest-neighbour vectors (+-1,+-1,+-1)/sqrt3 have length 1)
C1  Fourier support of U is exactly the 8 vectors (+-1,+-1,+-1) (in n coordinates)
C2  cos omega = cx cy cz - sx sy sz
C3  low-energy symbol: omega/|k| -> 1/sqrt3 isotropically; leading anisotropy scaling
C4  group velocities (physical units) lie in the cube |v_i| <= 1/sqrt3 = conv(N); support function attained?
C5  gap-closing points (Weyl points incl. doublers) in the Brillouin zone and their chirality
C6  real-space evolution: support cube |n_i| <= t; probability outside the inscribed round cone r = t/sqrt3
"""
import numpy as np
import sympy as sp
from scipy.linalg import expm, logm

out = {}
rng = np.random.default_rng(7)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def U1(k, th):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=complex)
    return np.diag([np.exp(-1j * k), np.exp(1j * k)]) @ R


def omega1(k, th):
    return np.arccos(np.clip(np.cos(th) * np.cos(k), -1, 1))


# B1
dev = 0.0
for _ in range(200):
    k, th = rng.uniform(-np.pi, np.pi), rng.uniform(0, np.pi / 2)
    ev = np.linalg.eigvals(U1(k, th))
    w = omega1(k, th)
    dev = max(dev, min(abs(ev[0] - np.exp(-1j * w)) + abs(ev[1] - np.exp(1j * w)),
                       abs(ev[1] - np.exp(-1j * w)) + abs(ev[0] - np.exp(1j * w))))
out["B1_dispersion_dev"] = dev

# B2 symbolic series
k, th = sp.symbols('k theta', positive=True)
w = sp.acos(sp.cos(th) * sp.cos(k))
ser = sp.series(w ** 2, k, 0, 7).removeO()
c2 = sp.simplify(ser.coeff(k, 2))
b4 = sp.simplify(ser.coeff(k, 4))
out["B2_omega2_k2_coeff"] = str(c2)
out["B2_omega2_k2_coeff_minus_theta_cot"] = str(sp.simplify(c2 - th * sp.cot(th)))
out["B2_omega2_k4_coeff"] = str(b4)
b4f = sp.lambdify(th, b4, 'numpy')
thg = np.linspace(0.01, 1.55, 300)
out["B2_k4_coeff_sign_on_grid"] = f"min {b4f(thg).min():.4e}, max {b4f(thg).max():.4e}"
out["B2_k4_coeff_small_theta_series"] = str(sp.series(b4, th, 0, 4))

# B3 max group velocity
vmax_dev = 0.0
for t in np.linspace(0.05, 1.5, 30):
    kk = np.linspace(-np.pi, np.pi, 200001)
    ww = omega1(kk, t)
    v = np.gradient(ww, kk)
    i = np.argmax(v)
    vmax_dev = max(vmax_dev, abs(v[i] - np.cos(t)))
    assert abs(abs(kk[i]) - np.pi / 2) < 1e-3
out["B3_vmax_minus_cos_theta_maxdev"] = vmax_dev

# B4
ceff = np.sqrt(thg / np.tan(thg))
out["B4_ordering_holds_on_grid"] = bool(np.all(np.cos(thg) < ceff) and np.all(ceff < 1))
out["B4_examples"] = {f"{t:.2f}": (round(float(np.cos(t)), 6), round(float(np.sqrt(t / np.tan(t))), 6)) for t in [0.1, 0.3, 0.6, 1.0]}

# B5 inertial mass and rest energy
ok5 = True
for t in [0.1, 0.3, 0.6, 1.0, 1.4]:
    h = 1e-4
    w0 = omega1(0, t)
    wpp = (omega1(h, t) - 2 * w0 + omega1(-h, t)) / h ** 2
    mstar = 1 / wpp
    ok5 &= abs(w0 - t) < 1e-12 and abs(mstar - np.tan(t)) / np.tan(t) < 1e-5 and abs(mstar * (t / np.tan(t)) - t) < 1e-5
out["B5_rest_energy_inertial_mass_identity"] = bool(ok5)
out["B5_mismatch_factors_theta0.3"] = {"theta/(m* vmax^2) = 2theta/sin2theta": float(2 * 0.3 / np.sin(0.6)),
                                         "theta/(m* * 1^2) = theta/tan theta": float(0.3 / np.tan(0.3))}


# B6 real-space evolution on a ring
def evolve_1d(psi, th, n):
    c, s = np.cos(th), np.sin(th)
    for _ in range(n):
        up, dn = psi
        a = c * up - s * dn
        b = s * up + c * dn
        psi = np.array([np.roll(a, 1), np.roll(b, -1)])
    return psi


L = 1201
x = np.arange(L) - L // 2
th0 = 0.3
psi = np.zeros((2, L), dtype=complex)
psi[0, L // 2] = 1
n = 400
psi_n = evolve_1d(psi, th0, n)
prob = (abs(psi_n) ** 2).sum(0)
support = x[prob > 1e-300]
out["B6_support_extent"] = (int(support.min()), int(support.max()), n)
out["B6_edge_amplitude_vs_cos^n"] = (float(abs(psi_n[0, L // 2 + n])), float(np.cos(th0) ** n))
# wave packet in the positive-frequency band at k0
k0, sig = 0.8, 0.03
kg = 2 * np.pi * np.fft.fftfreq(L)
psi_k = np.zeros((2, L), dtype=complex)
for j, kk in enumerate(kg):
    Uk = U1(kk, th0)
    ev, V = np.linalg.eig(Uk)
    idx = np.argmin(abs(ev - np.exp(-1j * omega1(kk, th0))))
    vec = V[:, idx] / np.linalg.norm(V[:, idx])
    psi_k[:, j] = np.exp(-(np.angle(np.exp(1j * (kk - k0)))) ** 2 / (4 * sig ** 2)) * vec
# real space: psi(x) = sum_k e^{i k x} psi_k  (convention U(k) = sum_h A_h e^{-ikh}, x-shift by +h)
psi0 = np.array([np.fft.ifft(psi_k[c]) for c in range(2)])
psi0 = np.roll(psi0, L // 2, axis=1)
psi0 /= np.linalg.norm(psi0)
xm0 = (abs(psi0) ** 2).sum(0) @ x
steps = 300
psi_t = evolve_1d(psi0, th0, steps)
xm1 = (abs(psi_t) ** 2).sum(0) @ x
vg = np.cos(th0) * np.sin(k0) / np.sin(omega1(k0, th0))
out["B6_packet_velocity_vs_group_velocity"] = (float((xm1 - xm0) / steps), float(vg))

# B7 sharp-momentum read-out of rest energy
for t in [0.1, 0.3]:
    ce2 = t / np.tan(t)
    ks = np.array([0.05, 0.1, 0.3, 0.6, 1.0])
    mu = np.sqrt(omega1(ks, t) ** 2 - ce2 * ks ** 2)
    out[f"B7_mu_read_over_theta_theta{t}"] = dict(zip([float(v) for v in ks], [round(float(v), 8) for v in mu / t]))

# ---------------- 3D BCC Weyl QCA ----------------


def Uw(kap):
    kx, ky, kz = kap
    ex = np.cos(kx) * I2 - 1j * np.sin(kx) * sx
    ey = np.cos(ky) * I2 - 1j * np.sin(ky) * sy
    ez = np.cos(kz) * I2 - 1j * np.sin(kz) * sz
    return ex @ ey @ ez


# C1 Fourier support
M = 8
grid = 2 * np.pi * np.arange(M) / M
coef = {}
for hx in range(-2, 3):
    for hy in range(-2, 3):
        for hz in range(-2, 3):
            A = np.zeros((2, 2), dtype=complex)
            for a in grid:
                for b in grid:
                    for c in grid:
                        A += Uw((a, b, c)) * np.exp(1j * (a * hx + b * hy + c * hz))
            A /= M ** 3
            if np.abs(A).max() > 1e-12:
                coef[(hx, hy, hz)] = A
out["C1_support_vectors"] = sorted(coef.keys())
out["C1_support_is_cube_vertices"] = bool(set(coef.keys()) == {(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)})
S_sum = sum(coef.values())
out["C1_sum_A_h_is_identity"] = bool(np.allclose(S_sum, I2))

# C2 dispersion
dev = 0.0
for _ in range(500):
    kap = rng.uniform(-np.pi, np.pi, 3)
    tr = np.trace(Uw(kap)).real / 2
    cx, cy, cz = np.cos(kap)
    sxx, syy, szz = np.sin(kap)
    dev = max(dev, abs(tr - (cx * cy * cz - sxx * syy * szz)))
out["C2_dispersion_dev"] = dev


def omega_w(kphys):
    kap = np.asarray(kphys) / np.sqrt(3)
    cx, cy, cz = np.cos(kap)
    sxx, syy, szz = np.sin(kap)
    return np.arccos(np.clip(cx * cy * cz - sxx * syy * szz, -1, 1))


# C3 isotropy at low energy
ratios = []
anis = []
for _ in range(400):
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    for r in [1e-3, 1e-2]:
        ratios.append(omega_w(r * u) / r)
    a1 = omega_w(1e-2 * u) - 1e-2 / np.sqrt(3)
    a2 = omega_w(2e-2 * u) - 2e-2 / np.sqrt(3)
    if abs(a1) > 1e-14:
        anis.append(np.log2(abs(a2 / a1)))
out["C3_omega_over_k_range"] = (float(min(ratios)), float(max(ratios)), float(1 / np.sqrt(3)))
out["C3_anisotropy_scaling_exponent_median"] = float(np.median(anis))
# low-energy symbol H_I = i log U ~ (sigma.k)/sqrt3
kk = 1e-4 * rng.normal(size=3)
HI = 1j * logm(Uw(kk / np.sqrt(3)))
out["C3_symbol_dev"] = float(np.abs(HI - (kk[0] * sx + kk[1] * sy + kk[2] * sz) / np.sqrt(3)).max() / np.linalg.norm(kk))


# C4 group velocities inside the cube
def gradw(kphys, h=1e-6):
    g = np.zeros(3)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[i] = (omega_w(kphys + e) - omega_w(kphys - e)) / (2 * h)
    return g


vmax_comp = 0.0
best_diag = 0.0
best_axis = 0.0
ud = np.ones(3) / np.sqrt(3)
for _ in range(20000):
    kp = rng.uniform(-np.sqrt(3) * np.pi, np.sqrt(3) * np.pi, 3)
    w = omega_w(kp)
    if w < 1e-3 or w > np.pi - 1e-3:
        continue
    v = gradw(kp)
    vmax_comp = max(vmax_comp, np.abs(v).max())
    best_diag = max(best_diag, v @ ud)
    best_axis = max(best_axis, v[0])
out["C4_max_component_of_group_velocity"] = (float(vmax_comp), float(1 / np.sqrt(3)))
out["C4_sup_v.u_diag_vs_support_fn_1"] = float(best_diag)
out["C4_sup_v.u_axis_vs_support_fn_1/sqrt3"] = float(best_axis)

# C5 gap closing points: |a_k| = 0 <=> U = +-1 ; search in lattice-momentum torus kappa in [-pi,pi)^3
from scipy.optimize import minimize


def gapfun(kap):
    U = Uw(kap)
    # distance of U from +-identity
    return min(np.linalg.norm(U - I2), np.linalg.norm(U + I2)) ** 2


pts = []
for _ in range(3000):
    k0 = rng.uniform(-np.pi, np.pi, 3)
    res = minimize(gapfun, k0, method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-16, 'maxiter': 4000})
    if res.fun < 1e-12:
        p = (res.x + np.pi) % (2 * np.pi) - np.pi
        if not any(np.linalg.norm(((p - q) + np.pi) % (2 * np.pi) - np.pi) < 1e-5 for q in pts):
            pts.append(p)


def chirality(p):
    U0 = Uw(p)
    sgn = 1 if np.allclose(U0, I2, atol=1e-6) else -1
    J = np.zeros((3, 3))
    h = 1e-6
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        Up = sgn * Uw(p + e)
        Um = sgn * Uw(p - e)
        dU = (Up - Um) / (2 * h)  # = -i sum_j J_ji sigma_j
        for j, s in enumerate([sx, sy, sz]):
            J[j, i] = (1j * np.trace(dU @ s) / 2).real
    return sgn, int(np.sign(np.linalg.det(J)))


out["C5_gap_closing_points_kappa"] = [(tuple(np.round(p, 6)), chirality(p)) for p in pts]

# C6 real-space evolution in n coordinates on an L^3 torus via momentum space
L = 48
T = 16
kap1 = 2 * np.pi * np.fft.fftfreq(L)
KX, KY, KZ = np.meshgrid(kap1, kap1, kap1, indexing='ij')
c = [np.cos(K) for K in (KX, KY, KZ)]
s = [np.sin(K) for K in (KX, KY, KZ)]
# U = (cx - i sx sigx)(cy - i sy sigy)(cz - i sz sigz) assembled elementwise
def mats(a, b, sig):
    return a[..., None, None] * I2 - 1j * b[..., None, None] * sig
Ugrid = mats(c[0], s[0], sx) @ mats(c[1], s[1], sy) @ mats(c[2], s[2], sz)
Un = np.linalg.matrix_power(Ugrid, T)
# delta at origin, spin up: amplitude psi(n) = (1/L^3) sum_k e^{i k.n} U(k)^T [1,0]
psik = Un[..., :, 0]
psix = np.stack([np.fft.ifftn(psik[..., j]) for j in range(2)], -1)
P = (abs(psix) ** 2).sum(-1)
nn = np.fft.fftfreq(L) * L
NX, NY, NZ = np.meshgrid(nn, nn, nn, indexing='ij')
outside_cube = P[(abs(NX) > T) | (abs(NY) > T) | (abs(NZ) > T)].sum()
r_phys = np.sqrt(NX ** 2 + NY ** 2 + NZ ** 2) / np.sqrt(3)
outside_round = P[r_phys > T / np.sqrt(3) + 1e-9].sum()
out["C6_total_prob"] = float(P.sum())
out["C6_prob_outside_support_cube"] = float(outside_cube)
out["C6_prob_outside_inscribed_round_cone_delta_state"] = float(outside_round)

for kk_, v in out.items():
    print(f"{kk_}: {v}")

# ---- refinements ----
from scipy.optimize import minimize as _min
def neg_vdotu(kp, u):
    w = omega_w(kp)
    if w < 1e-4 or w > np.pi - 1e-4:
        return 0.0
    return -(gradw(kp) @ u)
best = {}
for name, u in [("diag", np.ones(3) / np.sqrt(3)), ("axis", np.array([1.0, 0, 0])), ("face_diag", np.array([1.0, 1.0, 0]) / np.sqrt(2))]:
    b = 0.0
    for _ in range(300):
        k0 = rng.uniform(-np.sqrt(3) * np.pi, np.sqrt(3) * np.pi, 3)
        r = _min(neg_vdotu, k0, args=(u,), method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-12, 'maxiter': 3000})
        b = max(b, -r.fun)
    best[name] = float(b)
out2 = {}
out2["C4b_sup_v.u_optimised"] = best
out2["C4b_cube_support_function"] = {"diag": 1.0, "axis": float(1 / np.sqrt(3)), "face_diag": float(2 / np.sqrt(6))}
def neg_speed(kp):
    w = omega_w(kp)
    if w < 1e-4 or w > np.pi - 1e-4:
        return 0.0
    return -np.linalg.norm(gradw(kp))
bs = 0.0
for _ in range(300):
    k0 = rng.uniform(-np.sqrt(3) * np.pi, np.sqrt(3) * np.pi, 3)
    r = _min(neg_speed, k0, method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-12, 'maxiter': 3000})
    bs = max(bs, -r.fun)
out2["C4b_max_group_speed_vs_c"] = (float(bs), float(1 / np.sqrt(3)), float(bs * np.sqrt(3)))

# anisotropy coefficient: omega = |kappa| + kx ky kz/|kappa| + O(kappa^3)
devs = []
for _ in range(200):
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    r = 1e-3
    kap = r * u
    pred = r + kap[0] * kap[1] * kap[2] / r
    devs.append(abs(omega_w(kap * np.sqrt(3)) - pred) / r ** 3)
out2["C3b_omega_minus_(|kap|+kxkykz/|kap|)_over_r^3_max"] = float(max(devs))

# smooth low-momentum packet with a fixed spinor (both bands), larger torus
L2, T2 = 96, 24
kap2 = 2 * np.pi * np.fft.fftfreq(L2)
KX2, KY2, KZ2 = np.meshgrid(kap2, kap2, kap2, indexing='ij')
c2_ = [np.cos(K) for K in (KX2, KY2, KZ2)]
s2_ = [np.sin(K) for K in (KX2, KY2, KZ2)]
Ug2 = mats(c2_[0], s2_[0], sx) @ mats(c2_[1], s2_[1], sy) @ mats(c2_[2], s2_[2], sz)
Un2 = np.linalg.matrix_power(Ug2, T2)
nn2 = np.fft.fftfreq(L2) * L2
NX2, NY2, NZ2 = np.meshgrid(nn2, nn2, nn2, indexing='ij')
rr2 = np.sqrt(NX2 ** 2 + NY2 ** 2 + NZ2 ** 2) / np.sqrt(3)
def outside_frac(psik0):
    psix0 = np.stack([np.fft.ifftn(psik0[..., j]) for j in range(2)], -1)
    P0 = (abs(psix0) ** 2).sum(-1); P0 /= P0.sum()
    order = np.argsort(rr2.ravel()); cum = np.cumsum(P0.ravel()[order])
    R0 = rr2.ravel()[order][np.searchsorted(cum, 0.99)]
    psikT = np.einsum('...ij,...j->...i', Un2, psik0)
    psixT = np.stack([np.fft.ifftn(psikT[..., j]) for j in range(2)], -1)
    PT = (abs(psixT) ** 2).sum(-1); PT /= PT.sum()
    return float(R0), float(PT[rr2 > T2 / np.sqrt(3) + R0].sum())
spin = np.array([1.0, 0.0])
delta = np.ones(KX2.shape)[..., None] * spin
out2["C6b_delta_state_R0_and_outside_round_cone"] = outside_frac(delta)
for sig in [0.15, 0.25, 0.4]:
    env = np.exp(-(KX2 ** 2 + KY2 ** 2 + KZ2 ** 2) / (4 * sig ** 2))
    out2[f"C6b_gauss_sigma{sig}_R0_and_outside_round_cone"] = outside_frac(env[..., None] * spin)
for kk_, v in out2.items():
    print(f"{kk_}: {v}")
