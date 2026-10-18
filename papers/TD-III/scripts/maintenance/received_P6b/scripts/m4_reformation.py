"""P6b M4: re-formation after a regime change when relations need use.

Calibration 'active': a port's relation/calibration counter e rises by 1 only in an episode in
which the port works AND is read; otherwise it falls by 1 (floor 0). Reads are usable only at
e = E. (Relations need records; records need reading; reading needs the reader's request.)

Protocol: the loop runs 4000 episodes in regime M from the matched start (eps=0), so the unread
fine port has lost its calibration; then the regime turns to m and stays (eps=0). Exact:
  T_rec = expected hitting time of {b=m, fine usable};
  P_rec(t) = probability of being in that set at t = 200, 1000, 4000.
Readers: silence reader with patience (C, sigma) blind or aware (aware: silence is not counted
while the main port is unusable, i.e. failed or uncalibrated: a one-bit-per-port model of its own
access); probe reader q=100 (C=8, sigma=.5) that keeps reading the idle port.
Rules S, D. h=.01, r=0.
"""
import json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from m_merged import Model

h = 0.01
TH_SIL = [553, 553, 0, 0]
TH_P100 = [539, 539, 28, -1]


def analyse(rule, q, C, sigma, th, aware, E):
    m = Model(0.0, h, 0.0, 0.0, rule, q, C, sigma, th, aware=aware, E=E, calib="active")
    m.build()
    PT = m.P.T.tocsr()
    start = (0, 0, C - 1, 1, 1, 0, 0, E, E)
    x = np.zeros(m.N); x[m.idx(start)] = 1
    for _ in range(4000):
        x = PT @ x
    pre_err = float(x @ m.err)
    pre_fine_e = float(sum(x[m.idx(s)] * s[8] for s in m.states()))
    z = np.zeros(m.N)
    for s in m.states():
        p = x[m.idx(s)]
        if p > 0:
            z[m.idx((1,) + s[1:])] += p
    target = np.zeros(m.N, dtype=bool)
    for s in m.states():
        if s[1] == 1 and s[4] == 1 and s[8] == E:
            target[m.idx(s)] = True
    P = m.P.tocsr(); tr = np.where(~target)[0]
    A = sp.eye(len(tr)) - P[tr][:, tr]
    try:
        t = spla.spsolve(A.tocsc(), np.ones(len(tr)))
        tt = np.zeros(m.N); tt[tr] = t
        Trec = float(z @ tt)
        if not np.isfinite(Trec) or Trec > 1e12 or Trec < 0:
            Trec = float("inf")
    except Exception:
        Trec = float("inf")
    w = z.copy(); prec = {}; cum = 0.0
    for k in range(1, 4001):
        cum += float(w @ m.err)
        w = PT @ w
        if k in (200, 1000, 4000):
            prec[k] = float(w @ target)
    return dict(rule=rule, q=q, C=C, sigma=sigma, aware=aware, E=E, pre_switch_error=pre_err,
                fine_calibration_at_switch=pre_fine_e, T_rec=Trec, P_rec=prec, mean_error_4000_after=cum / 4000)


if __name__ == "__main__":
    out = []
    for E in (5, 20, 40):
        for rule in ("S", "D"):
            for (q, C, sg, th, aware, name) in ((0, 8, 0.5, TH_SIL, False, "silence blind"),
                                                 (0, 8, 0.5, TH_SIL, True, "silence aware"),
                                                 (0, 16, 0.25, TH_SIL, False, "silence blind patient"),
                                                 (100, 8, 0.5, TH_P100, False, "probe q=100")):
                res = analyse(rule, q, C, sg, th, aware, E)
                res["reader"] = name
                out.append(res)
                print(E, rule, name, "T_rec", round(res["T_rec"], 1), "P_rec", {k: round(v, 4) for k, v in res["P_rec"].items()},
                      "err4000", round(res["mean_error_4000_after"], 4), "pre", round(res["pre_switch_error"], 4), flush=True)
    json.dump(out, open("m4_reformation_output.json", "w"), indent=1)
