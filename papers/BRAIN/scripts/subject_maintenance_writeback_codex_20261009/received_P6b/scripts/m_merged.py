"""P6b M: one embodied loop joining the scale-from-history reader (P6 B) and the damage/repair
network (P6 C).

World (P6 B, IMP-RG field, L=64): two exactly blind ports. Regime J in {M, m}: in M only the
coarse port c sees the contrast, in m only the fine port f. Each episode: source H0 or H_J
(prob 1/2 each); n=4000 reads, each a fresh preparation + 1 bit; per-read exceedance probs
p0c,p1c,p0f,p1f copied from P6 b_scale_history_output.json (setup). J flips w.p. eps per episode.

Reader (P6 B4 hybrid, thresholds th=[tm_c, tm_f, tp_c, tp_f]): believed regime b and counter
k in 1..C. n-q reads on the believed ('main') port, q on the other ('probe'). Declare alt iff a
read port fires. main fires -> k=min(C,k+1); else probe fires -> k-1; else (silence) k-1 w.p.
sigma; k=0 -> switch b, k=1.
  aware=True: the reader holds one status bit per port (a minimal self-model of access). While
  its main port is unusable it does not count silence (no decrement), i.e. it distinguishes
  'the world is quiet' from 'my access is down'.

Interface (P6 C): each port has an operating bit A (failed ports return no reads) and, if
calibration is on, a relation/calibration counter e in 0..E: +1 per working episode (passive joint
records), -1 per failed episode; reads are usable only when e = E (certified). Per episode, after
the task, failed ports may be repaired (charge c_rep per attempt, success 1, working next episode);
an unrepaired failed port recovers w.p. r; a working (or just repaired/recovered) port fails w.p. h.

Maintenance rules (all local to the port):
  S  supplied: repair every failed port.
  D  demand (predicted value): repair a failed port iff the reader requested reads from it this
     episode (the request arrives over the link the reader uses).
  V  realized value: counter v in 0..Vmax, +1 when the port fired this episode, else -1 w.p. lam;
     repair a failed port iff v >= 1.

Per-episode cost = decision error + c_rep * repair attempts.
"""
import math, itertools, json, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import binom

P0C, P1C = 0.12793513414073382, 0.1486894695441841
P0F, P1F = 0.1482568544160061, 0.12870555773432552
N_READS = 4000


def tail(n, p, t, up):
    if n == 0:
        return 0.0
    if up:
        if t <= 0:
            return 1.0
        if t > n:
            return 0.0
        return float(binom.sf(t - 1, n, p))
    if t < 0:
        return 0.0
    if t >= n:
        return 1.0
    return float(binom.cdf(t, n, p))


class Model:
    def __init__(self, eps, h, r, c_rep, rule, q, C, sigma, th, aware=False, E=0, Vmax=0, lam=0.0,
                 n=N_READS, cut=None, calib='passive'):
        self.calib = calib  # 'passive': +1 per working episode; 'active': +1 only when working AND read
        self.cut = cut  # port index whose request link to its maintainer is cut (rule D)
        self.eps, self.h, self.r, self.c_rep, self.rule = eps, h, r, c_rep, rule
        self.q, self.C, self.sigma, self.th, self.aware = q, C, sigma, th, aware
        self.E, self.Vmax, self.lam, self.n = E, Vmax, lam, n
        self.Vr = Vmax + 1 if rule == "V" else 1
        self.Er = E + 1 if E > 0 else 1
        self.dims = (2, 2, C, 2, 2, self.Vr, self.Vr, self.Er, self.Er)
        self.N = int(np.prod(self.dims))
        self._fire = {}

    def idx(self, st):
        i = 0
        for x, d in zip(st, self.dims):
            i = i * d + x
        return i

    def states(self):
        return itertools.product(*[range(d) for d in self.dims])

    def fire(self, port, nn, alt, J):
        key = (port, nn, alt, J)
        if key in self._fire:
            return self._fire[key]
        tm_c, tm_f, tp_c, tp_f = self.th
        main_n = self.n - self.q
        if port == 0:  # coarse
            t = tm_c if nn == main_n else tp_c
            p = P1C if (alt and J == 0) else P0C
            v = tail(nn, p, t, up=True)
        else:
            t = tm_f if nn == main_n else tp_f
            p = P1F if (alt and J == 1) else P0F
            v = tail(nn, p, t, up=False)
        self._fire[key] = v
        return v

    def step(self, st):
        """Returns (list of (next_state, prob), error prob, expected repair attempts)."""
        J, b, k0, Ac, Af, vc, vf, ec, ef = st
        k = k0 + 1  # counter 1..C
        A = (Ac, Af); v = (vc, vf); e = (ec, ef)
        main, probe = b, 1 - b  # b=0 believes M -> main coarse(0)
        usable = [A[i] == 1 and (self.E == 0 or e[i] == self.E) for i in (0, 1)]
        nreads = {main: self.n - self.q, probe: self.q}
        requested = [nreads[i] > 0 and i != self.cut for i in (0, 1)]
        err = 0.0; rep_exp = 0.0
        out = {}
        for alt in (0, 1):
            fm = self.fire(main, nreads[main], alt, J) if usable[main] else 0.0
            fp = self.fire(probe, nreads[probe], alt, J) if usable[probe] else 0.0
            anyf = 1 - (1 - fm) * (1 - fp)
            err += 0.5 * (anyf if alt == 0 else 1 - anyf)
            for Fm, Fp in ((1, 1), (1, 0), (0, 1), (0, 0)):
                pf = (fm if Fm else 1 - fm) * (fp if Fp else 1 - fp)
                if pf == 0:
                    continue
                # reader update
                silence_counts = not (self.aware and not usable[main])
                rd = []
                if Fm:
                    rd.append(((b, min(self.C, k + 1)), 1.0))
                elif Fp:
                    rd.append(((b, k - 1), 1.0))
                else:
                    sg = self.sigma if silence_counts else 0.0
                    if sg > 0:
                        rd.append(((b, k - 1), sg))
                    if sg < 1:
                        rd.append(((b, k), 1 - sg))
                fired = {main: Fm, probe: Fp}
                # port-wise next (A, v, e) distributions
                port_next = []
                for i in (0, 1):
                    # value counter
                    if self.rule == "V":
                        if fired[i]:
                            vd = [(min(self.Vmax, v[i] + 1), 1.0)]
                        else:
                            vd = [(max(0, v[i] - 1), self.lam), (v[i], 1 - self.lam)] if self.lam > 0 else [(v[i], 1.0)]
                    else:
                        vd = [(0, 1.0)]
                    # calibration
                    if self.E > 0:
                        if self.calib == "active":
                            en = min(self.E, e[i] + 1) if (A[i] and nreads[i] > 0) else max(0, e[i] - 1)
                        else:
                            en = min(self.E, e[i] + 1) if A[i] else max(0, e[i] - 1)
                    else:
                        en = 0
                    dist = {}
                    for vn, pv in vd:
                        if A[i]:
                            up_p = 1.0; att = 0
                        else:
                            if self.rule == "S":
                                att = 1
                            elif self.rule == "D":
                                att = 1 if requested[i] else 0
                            else:  # V: decision on counter before this episode's update
                                att = 1 if v[i] >= 1 else 0
                            up_p = 1.0 if att else self.r
                        pw = up_p * (1 - self.h)
                        for an, pa in ((1, pw), (0, 1 - pw)):
                            if pa > 0:
                                dist[(an, vn, en, att)] = dist.get((an, vn, en, att), 0.0) + pv * pa
                    port_next.append(dist)
                for (bb, kk), pr in rd:
                    if kk == 0:
                        bb, kk = 1 - bb, 1
                    for (a0, v0, e0, t0), p0 in port_next[0].items():
                        for (a1, v1, e1, t1), p1 in port_next[1].items():
                            p = 0.5 * pf * pr * p0 * p1
                            rep_exp += p * (t0 + t1)
                            for Jn, pj in ((J, 1 - self.eps), (1 - J, self.eps)):
                                if pj == 0:
                                    continue
                                ns = (Jn, bb, kk - 1, a0, a1, v0, v1, e0, e1)
                                out[ns] = out.get(ns, 0.0) + p * pj
        return list(out.items()), err, rep_exp

    def build(self):
        rows, cols, vals = [], [], []
        err = np.zeros(self.N); rep = np.zeros(self.N)
        for st in self.states():
            i = self.idx(st)
            nxt, e_, r_ = self.step(st)
            err[i] = e_; rep[i] = r_
            for ns, p in nxt:
                rows.append(i); cols.append(self.idx(ns)); vals.append(p)
        P = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))
        self.P, self.err, self.rep = P, err, rep
        return P

    def stationary(self):
        P = self.P
        N = self.N
        A = (P.T - sp.eye(N)).tolil()
        A[N - 1, :] = np.ones(N)
        rhs = np.zeros(N); rhs[N - 1] = 1
        pi = spla.spsolve(A.tocsc(), rhs)
        pi = np.maximum(pi, 0); pi /= pi.sum()
        return pi

    def summary(self, pi):
        loss = float(pi @ self.err); reps = float(pi @ self.rep)
        wrong = 0.0; availC = 0.0; availF = 0.0
        for st in self.states():
            i = self.idx(st)
            if pi[i] == 0:
                continue
            if st[0] != st[1]:
                wrong += pi[i]
            availC += pi[i] * st[3]; availF += pi[i] * st[4]
        return dict(error=loss, repairs=reps, total=loss + self.c_rep * reps, wrong_belief=wrong,
                    avail_coarse=availC, avail_fine=availF)


def B_reader(eps):
    """B4 best readers (P6 b4_hybrid outputs) by world speed."""
    sil = {1e-4: (0, 16, 0.5), 1e-3: (0, 8, 0.5), 1e-2: (0, 4, 0.5), 0.03: (0, 8, 1.0), 0.1: (0, 4, 1.0)}
    th_sil = [553, 553, 0, 0]
    th_probe = [374, 372, 190, 169]
    return dict(silence=dict(q=0, C=sil[eps][1], sigma=sil[eps][2], th=th_sil),
                probe=dict(q=1300, C=1, sigma=0.0, th=th_probe))


if __name__ == "__main__":
    # smoke test: reproduce P6 B4 numbers with S rule, h=0 (always working)
    for eps in (1e-4, 1e-2, 0.03):
        rd = B_reader(eps)
        for name in ("silence", "probe"):
            R = rd[name]
            m = Model(eps, 0.0, 0.0, 0.0, "S", R["q"], R["C"], R["sigma"], R["th"])
            m.build(); pi = m.stationary()
            print(eps, name, m.summary(pi))
