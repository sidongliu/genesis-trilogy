"""Informed root checks, derived from the paper equations; no Claude imports.

Finite exact certificates and interval witnesses, not a long Monte Carlo replay.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import json
import mpmath as mp

HERE = Path(__file__).resolve().parent
mp.mp.dps = 75
mp.iv.dps = 65


def majority(n, eta):
    return sum(F(comb(n,k))*eta**k*(1-eta)**(n-k)*
               (1 if 2*k > n else F(1,2) if 2*k == n else 0)
               for k in range(n+1))


def maintenance():
    rows, certificates = {}, 0
    for eta, d, h in product((F(1,10), F(1,5)),
                             (F(0), F(1,20)),
                             (F(1,10), F(1,3))):
        K, V, p = 16, F(7,5), 1-h
        previous = F(-1)
        for s in range(1,13):
            losses = [F(s,2*K)] + [
                (w*(d+(1-2*d)*majority(w-1,eta))+F(s-w,2))/K
                for w in range(1,s+1)]
            A = [sum(F(comb(m,w))*p**w*h**(m-w)*losses[w]
                     for w in range(m+1)) for m in range(s+1)]
            B = [F(s,2*K)-am for am in A]
            cstar = V*B[s]/(h*s)
            assert cstar > previous
            previous = cstar
            for m in range(s+1):
                assert B[m] <= F(m,s)*B[s]
            for factor in (F(0),F(1,3),F(1),F(2)):
                c = factor*cstar
                cbias = min(c,cstar)
                gc = V*A[s]+cbias*h*s
                bias = [V*l+cbias*(s-w)-gc for w,l in enumerate(losses)]
                for w in range(s+1):
                    for a in range(s-w+1):
                        m = w+a
                        expected = sum(F(comb(m,j))*p**j*h**(m-j)*bias[j]
                                       for j in range(m+1))
                        residual = V*losses[w]+c*a+expected-gc-bias[w]
                        assert residual >= 0
                        if c <= cstar and a == s-w:
                            assert residual == 0
                        certificates += 1
    K, eta, d, h = 8, F(1,10), F(1,20), F(1,10)
    for s in range(1,6):
        loss = lambda w: (w*(d+(1-2*d)*majority(w-1,eta))+
                          F(s-w,2))/K if w else F(s,2*K)
        A = sum(F(comb(s,w))*(1-h)**w*h**(s-w)*loss(w)
                for w in range(s+1))
        cstar = (F(s,2*K)-A)/(h*s)
        c = F(43,100)
        # Exact law of the component's observed score Z.
        law = {}
        for w in range(s+1):
            pw = F(comb(s,w))*(1-h)**w*h**(s-w)
            dw = d+(1-2*d)*majority(w-1,eta) if w else F(1,2)
            outcomes = [(F(0),F(K-s,K)),
                        (F(1,2),F(w,K)*(1-dw)+F(s-w,2*K)),
                        (F(-1,2),F(w,K)*dw+F(s-w,2*K))]
            for value, probability in outcomes:
                z = value-c*(s-w)
                law[z] = law.get(z,F(0))+pw*probability
        mu = sum(z*pz for z,pz in law.items())
        assert sum(law.values()) == 1
        assert mu == s*h*(cstar-c)
        assert max(law)-min(law) <= 1+c*s
        rows[s] = dict(threshold=str(cstar), threshold_decimal=float(cstar),
                       mu_at_043=str(mu), mu_decimal=float(mu))
    return dict(exact_Bellman_residuals=certificates, rows=rows,
                scope="Finite algebra checks at sampled parameters, backed by the all-size paper proof.")


def h2(x, ctx=mp):
    return -x*ctx.log(x)-(1-x)*ctx.log(1-x)


def subject():
    iv = mp.iv
    I = iv.mpf
    overlap = I('.8')**7
    gains = [I('.90')*iv.sqrt(1-overlap**2),
             I('.98')*iv.sqrt(1-overlap**2)]
    states = [(sign,level) for sign in (1,-1) for level in (0,1)]
    d, s, kappa, delta = I('.05'), I('.979992'), I('.00225388'), I('.0003')
    def absolute(x):
        if x.a >= 0: return x
        if x.b <= 0: return -x
        raise ValueError("Undecided absolute-value branch")
    def positive_part(x):
        if x.a > 0: return x
        if x.b < 0: return I(0)
        raise ValueError("Undecided optional-food branch")
    def signed_gain(j):
        return states[j][0]*gains[states[j][1]]
    def step(b,eta):
        return [sum(b[i]*((1-eta) if states[i][0]==states[j][0] else eta)*
                         ((1-delta) if states[i][1]==states[j][1] else delta)
                         for i in range(4)) for j in range(4)]
    def posterior(word,eta):
        b = [I('.25')]*4
        for n,ch in enumerate(word):
            if n: b = step(b,eta)
            if ch != 'x':
                y = 1 if ch == '+' else -1
                b = [b[j]*(1+y*signed_gain(j))/2 for j in range(4)]
                total = sum(b)
                b = [x/total for x in b]
        return b
    def confidence(b):
        return (1+absolute(sum(b[j]*states[j][0] for j in range(4))))/2
    def copy_entropy(z):
        return h2((1+iv.sqrt(overlap**2+(1-overlap**2)*z*z))/2,iv)
    def terminal(b):
        m = sum(b[j]*signed_gain(j) for j in range(4))
        v = sum(b[j]*gains[states[j][1]]**2 for j in range(4))
        val = -h2((1+absolute(m))/2,iv)
        for y in (1,-1):
            prob = (1+y*m)/2
            my = (m+y*v)/(1+y*m)
            val += prob*positive_part(copy_entropy(0)-copy_entropy(absolute(my))-
                          h2((1+s*absolute(my))/2,iv)-kappa/2)
        return val
    def difference(b,eta):
        r1 = d+s*(1-2*d)
        return d*((r1-d)*terminal(step(step(b,eta),eta))-kappa*(2-r1))
    def bounds(x):
        return [mp.nstr(mp.mpf(x.a),24),mp.nstr(mp.mpf(x.b),24)]
    result = {}
    for word, lo, hi in (('-x----++++','.00219156','.00219157'),
                          ('++-+------','-.00017820','-.00017819')):
        eta = I('.0002'); b = posterior(word,eta); dq = difference(b,eta)
        assert dq.a > mp.mpf(lo) and dq.b < mp.mpf(hi)
        result[word] = dict(confidence=bounds(confidence(b)),difference=bounds(dq))
    a,b = '-+++xxx+-+', '+--x-+--+-'
    lo,hi = '.00019999976122194292','.00019999976122194293'
    gaplo = confidence(posterior(a,I(lo)))-confidence(posterior(b,I(lo)))
    gaphi = confidence(posterior(a,I(hi)))-confidence(posterior(b,I(hi)))
    assert (gaplo.b < 0 and gaphi.a > 0) or (gaplo.a > 0 and gaphi.b < 0)
    eta = I([lo,hi])
    for word, lower, upper in ((a,'.00025611','.00025612'),
                              (b,'-.00084537','-.00084536')):
        dq = difference(posterior(word,eta),eta)
        assert dq.a > mp.mpf(lower) and dq.b < mp.mpf(upper)
        result[word] = dict(confidence=bounds(confidence(posterior(word,eta))),
                           difference=bounds(dq))
    return dict(rational_bracket=[lo,hi],
                confidence_gap_at_endpoints=[bounds(gaplo),bounds(gaphi)],
                witnesses=result, interval_digits=iv.dps,
                precision_scope="Interval endpoints prove existence, not uniqueness; no rounded-centre claim.")


def received_p6b():
    incoming = HERE / "received_P6b"
    manifest = json.loads((HERE / "P6b_received.json").read_text())
    import hashlib
    for row in manifest:
        assert hashlib.sha256((incoming/row['path']).read_bytes()).hexdigest() == row['sha256']
    rows = json.loads((incoming/"scripts/m4_reformation_output.json").read_text())
    table = [dict(rule=r["rule"], reader=r["reader"], E=r["E"],
                  T_rec=r["T_rec"], P_set_at_4000=r["P_rec"]["4000"])
             for r in rows if r["rule"] == "D"]
    # This is a data receipt, not an independent replay of the sparse-chain solves.
    return dict(files=len(manifest), corrected_M4_D_rows=table,
                status="Saved final JSON replaces stale candidate table. Sparse solves not independently replayed.",
                scope="P_rec is set occupancy at time t, not cumulative hitting probability.")


if __name__ == "__main__":
    out = dict(subject=subject(),maintenance=maintenance(),received_P6b=received_p6b())
    (HERE/"checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
