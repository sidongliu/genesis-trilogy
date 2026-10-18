"""Checks for the C-III candidate (agent D).  Deterministic; writes c3_checks_output.json.

  1  uniform Bloch ball: entropies, R_inf = 1/4 nat, exact finite-N risk for sigma_z records
  2  single-copy limit: R_1copy = h(3/5) - 1/3 for every POVM on one copy; random-POVM check;
     informationally complete records on fresh copies (Monte Carlo Bayes risk)
  3  Gaussian drift floor: stationary Kalman variance, R = 1/2 ln(1+P/v), simulation; drift-law exponent
  4  two-point fibre: Bayes MSE, Holevo information, misspecified-prior self-assessment error
  5  arbitrary-recovery lower bound example (binary effect + van Trees)
  6  horizon arithmetic: L/W(L)
"""
import json, math, os
import numpy as np
import mpmath as mp
from scipy import integrate, special

OUT = {}
rng = np.random.default_rng(20261006)
ln = math.log

def h(p):
    p = min(max(p, 1e-300), 1 - 1e-16)
    return -p * ln(p) - (1 - p) * ln(1 - p)

def S_bloch(r):
    return h((1 + r) / 2)

# ---------------------------------------------------------------- 1
def check1():
    # uniform ball: density of |r| is 3 r^2 on [0,1]
    ES = integrate.quad(lambda r: 3 * r ** 2 * S_bloch(r), 0, 1, epsabs=1e-13)[0]
    # z marginal density 3/4 (1 - z^2)
    ESz = integrate.quad(lambda z: 0.75 * (1 - z ** 2) * S_bloch(abs(z)), -1, 1, epsabs=1e-13)[0]
    Rinf = ESz - ES
    def RN(N):
        tot = 0.0
        for k in range(N + 1):
            w = 6 * (k + 1) * (N - k + 1) / ((N + 1) * (N + 2) * (N + 3))
            tot += w * h((k + 2) / (N + 4))
        return tot - ES
    rows = {N: RN(N) for N in [0, 1, 10, 100, 1000, 4000, 10000]}
    OUT["1"] = dict(E_S_ball=ES, E_S_zaxis=ESz, R_inf=Rinf, prior_risk=ln(2) - ES,
                    R_N=rows, N_times_excess={N: N * (rows[N] - 0.25) for N in [1000, 10000]})

# ---------------------------------------------------------------- 2
def check2():
    ES = 1 / 3
    chi = ln(2) - ES
    exact = h(0.6) - ES
    # random POVMs on one copy: effects alpha_y (I + n_y.sigma) with sum alpha_y = 1, sum alpha_y n_y = 0
    worst_gap = 1e9
    for trial in range(2000):
        K = rng.integers(2, 7)
        n = rng.normal(size=(K, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        n *= rng.uniform(0.2, 1.0, size=(K, 1))
        # find alpha >= 0 with sum alpha n = 0, sum alpha = 1: add a balancing element
        a = rng.dirichlet(np.ones(K))
        v = -(a[:, None] * n).sum(0)
        nv = np.linalg.norm(v)
        if nv > 0:
            n = np.vstack([n, v / nv]); a = np.append(a, nv)
        a = a / a.sum()
        # posterior-mean Bloch vector for outcome y is n_y/5, probability alpha_y
        risk = chi - sum(a[i] * (ln(2) - S_bloch(np.linalg.norm(n[i]) / 5)) for i in range(len(a)))
        worst_gap = min(worst_gap, risk - exact)
    # Monte Carlo check of the posterior-mean formula for one random POVM element
    N = 400000
    r = rng.normal(size=(N, 3)); r /= np.linalg.norm(r, axis=1, keepdims=True)
    r *= rng.random(N)[:, None] ** (1 / 3)
    ny = np.array([0.3, -0.5, 0.6])
    w = 1 + r @ ny
    post_mean = (r * w[:, None]).mean(0) / w.mean()
    # fresh copies, informationally complete records (n reads of each of x, y, z)
    M = 200000
    R0 = rng.normal(size=(M, 3)); R0 /= np.linalg.norm(R0, axis=1, keepdims=True)
    R0 *= rng.random(M)[:, None] ** (1 / 3)
    ic = {}
    for nper in [1, 10, 100]:
        risks = []
        for rep in range(1500):
            rt = R0[rng.integers(M)]
            counts = rng.binomial(nper, (1 + rt) / 2)
            # posterior weights on the prior sample
            lw = (counts * np.log((1 + R0) / 2 + 1e-300) + (nper - counts) * np.log((1 - R0) / 2 + 1e-300)).sum(1)
            lw -= lw.max(); wts = np.exp(lw); wts /= wts.sum()
            rbar = wts @ R0
            risks.append(S_bloch(np.linalg.norm(rbar)) - S_bloch(np.linalg.norm(rt)))
        ic[3 * nper] = dict(risk=float(np.mean(risks)), se=float(np.std(risks) / math.sqrt(len(risks))))
    OUT["2"] = dict(chi_prior=chi, single_copy_exact=exact, gain_over_prior=chi - exact,
                    min_random_povm_minus_exact=worst_gap,
                    posterior_mean_mc=post_mean.tolist(), posterior_mean_formula=(ny / 5).tolist(),
                    fresh_copies_informationally_complete=ic)

# ---------------------------------------------------------------- 3
def kalman_P(q, r, N):
    lam = N / r
    return (-q + math.sqrt(q * q + 4 * q / lam)) / 2

def check3():
    rows = []
    v = 1.0
    for q, r, N in [(1e-4, 1.0, 1), (1e-4, 1.0, 10), (1e-2, 1.0, 4), (1e-3, 0.5, 2)]:
        P = kalman_P(q, r, N)
        floor = 0.5 * ln(1 + P / v)
        # simulate: theta random walk, N records per step, Kalman filter, loss of posterior-mean decoder
        T, burn, ntraj = 6000, 2000, 400
        th = np.zeros(ntraj); m = np.zeros(ntraj); Pk = 1.0
        loss_opt, loss_naive, cnt = 0.0, 0.0, 0
        for t in range(T):
            th = th + math.sqrt(q) * rng.normal(size=ntraj)
            Pm = Pk + q
            ybar = th + math.sqrt(r / N) * rng.normal(size=ntraj)
            K = Pm / (Pm + r / N)
            m = m + K * (ybar - m)
            Pk = (1 - K) * Pm
            if t >= burn:
                # D(N(th,v) || N(m, v+P)) and D(N(th,v)||N(m,v))
                s2 = v + Pk
                d_opt = 0.5 * (np.log(s2 / v) + v / s2 + (th - m) ** 2 / s2 - 1)
                d_naive = 0.5 * (th - m) ** 2 / v
                loss_opt += d_opt.mean(); loss_naive += d_naive.mean(); cnt += 1
        rows.append(dict(q=q, r=r, N=N, P=P, P_sim=Pk, floor=floor, loss_opt_sim=loss_opt / cnt,
                         loss_naive_sim=loss_naive / cnt, small_q_approx=math.sqrt(q * r / N) / (2 * v)))
    # drift law: minimize R(N) + w N over continuous N >= 0
    law = []
    for q in [1e-6, 1e-5, 1e-4]:
        r, v, w = 1.0, 1.0, 1e-3
        Ns = np.geomspace(1e-3, 1e5, 200001)
        C = np.array([0.5 * ln(1 + kalman_P(q, r, N) / v) + w * N for N in Ns])
        i = int(np.argmin(C))
        pred_N = (math.sqrt(q * r) / (4 * v * w)) ** (2 / 3)
        pred_C = 3 * w * pred_N
        law.append(dict(q=q, N_opt=float(Ns[i]), C_opt=float(C[i]), N_pred=pred_N, C_pred=pred_C))
    OUT["3"] = dict(floor_rows=rows, drift_law=law)

# ---------------------------------------------------------------- 4
def check4():
    rows = []
    for th in [0.1, 0.3]:
        for w in [0.5, 0.7, 0.9]:
            for qq in [0.5, 0.8]:
                bayes = 4 * th ** 2 * w * (1 - w)
                est = th * (2 * qq - 1)
                true_mse = w * (th - est) ** 2 + (1 - w) * (-th - est) ** 2
                self_assessed = qq * (th - est) ** 2 + (1 - qq) * (-th - est) ** 2
                rows.append(dict(theta=th, w=w, q=qq, bayes=bayes, true_mse=true_mse,
                                 excess_formula=4 * th ** 2 * (qq - w) ** 2, excess=true_mse - bayes,
                                 assessment_error=true_mse - self_assessed,
                                 assessment_formula=4 * th ** 2 * (w - qq) * (1 - 2 * qq)))
    # Holevo information of {w, rho_{+theta}; 1-w, rho_{-theta}} vs 2 g theta^2 w(1-w), qubit along x at base (0,0,0.5)
    def rho(bv):
        return 0.5 * np.array([[1 + bv[2], bv[0] - 1j * bv[1]], [bv[0] + 1j * bv[1], 1 - bv[2]]])
    def S(rh):
        ev = np.linalg.eigvalsh(rh); ev = ev[ev > 1e-15]
        return float(-(ev * np.log(ev)).sum())
    # BKM metric along x at (0,0,z): g = (1/(2 z)) ln((1+z)/(1-z)) for the transverse direction
    z = 0.5
    g = math.log((1 + z) / (1 - z)) / (2 * z)
    hol = []
    for th in [0.02, 0.05]:
        for w in [0.5, 0.8]:
            rp, rm = rho([th, 0, z]), rho([-th, 0, z])
            chi = S(w * rp + (1 - w) * rm) - w * S(rp) - (1 - w) * S(rm)
            hol.append(dict(theta=th, w=w, chi=chi, formula=2 * g * th ** 2 * w * (1 - w)))
    OUT["4"] = dict(two_point=rows, holevo=hol, bkm_g=g)

# ---------------------------------------------------------------- 5
def check5():
    # theta in [-1,1], prior 15/16 (1-theta^2)^2, Bernoulli self-state p(theta) = 0.5 + 0.2 theta,
    # N iid Bernoulli records; Bayes risk of the relative-entropy loss vs 2 m^2 / (N E F + J_pi)
    prior = lambda t: 15 / 16 * (1 - t * t) ** 2
    p = lambda t: 0.5 + 0.2 * t
    m = 0.2
    EF = integrate.quad(lambda t: prior(t) * m ** 2 / (p(t) * (1 - p(t))), -1, 1)[0]
    Jpi = integrate.quad(lambda t: prior(t) * (4 * t / (1 - t * t)) ** 2 if abs(t) < 1 else 0.0, -1, 1)[0]
    ES = integrate.quad(lambda t: prior(t) * h(p(t)), -1, 1)[0]
    rows = []
    for N in [0, 10, 100]:
        risk = 0.0
        for k in range(N + 1):
            wk = integrate.quad(lambda t: prior(t) * math.comb(N, k) * p(t) ** k * (1 - p(t)) ** (N - k), -1, 1)[0]
            pk = integrate.quad(lambda t: prior(t) * math.comb(N, k) * p(t) ** (k + 1) * (1 - p(t)) ** (N - k), -1, 1)[0] / wk
            risk += wk * h(pk)
        risk -= ES
        rows.append(dict(N=N, bayes_risk=risk, bound=2 * m ** 2 / (N * EF + Jpi)))
    OUT["5"] = dict(E_F=EF, J_pi=Jpi, rows=rows)

# ---------------------------------------------------------------- 6
def check6():
    OUT["6"] = {f"L=1e{e}": float(10 ** e / special.lambertw(10 ** e).real) for e in [2, 3, 4, 5, 6]}

if __name__ == "__main__":
    check1(); check2(); check3(); check4(); check5(); check6()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c3_checks_output.json")
    json.dump(OUT, open(path, "w"), indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float))
