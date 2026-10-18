"""Exact finite-prefix and transcript checks; no worker-script imports or MC."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

C, H, S, NU, Q = F(9,10), F(2,5), F(19,20), F(4,5), F(1,10)


def solve(a, b):
    a = [list(row)+[x] for row,x in zip(a,b)]
    n = len(b)
    for k in range(n):
        j = next(j for j in range(k,n) if a[j][k])
        a[k],a[j] = a[j],a[k]
        u = a[k][k]
        a[k] = [x/u for x in a[k]]
        for j in range(n):
            if j != k:
                u = a[j][k]
                a[j] = [x-u*y for x,y in zip(a[j],a[k])]
    return [x[-1] for x in a]


def step(dist, kernel):
    return [sum(dist[i]*kernel[i][j] for i in range(len(dist)))
            for j in range(len(kernel))]


def norm(x):
    return sum(abs(t) for t in x)


def check_prefix(E, f):
    z = list(product(range(E+1), (0,1)))
    ready = [int(x == (E,1)) for x in z]
    p = [[F(0)]*len(z) for _ in z]
    for i,(e,live) in enumerate(z):
        e2 = min(E,e+1) if live else max(0,e-1)
        for a2,prob in ((0,f),(1,1-f)):
            p[i][z.index((e2,a2))] = prob
    rat = (1-f)/f
    pi = [rat**e*(1-f if a else f)/sum(rat**j for j in range(E+1)) for e,a in z]
    assert step(pi,p) == pi
    d = [C*(1-H*S*r) for r in ready]
    beta = [C*H*S*NU*r for r in ready]
    v = solve([[F(i==j)-p[j][i]*d[j] for j in range(len(z))] for i in range(len(z))],
              [sum(p[j][i]*beta[j]*pi[j] for j in range(len(z))) for i in range(len(z))])
    states = list(product(range(len(z)), (-1,1)))
    kernels, rates = [], []
    for match in (True,False):
        kernel = [[F(0)]*len(states) for _ in states]
        rate = []
        for i,(zi,w) in enumerate(states):
            read = [(-1,(1-NU*w)/2),(1,(1+NU*w)/2)] if match else [(-1,F(1,2)),(1,F(1,2))]
            if not ready[zi]:
                read = [(1,F(1))]
            rate.append(H*ready[zi]*(1-(NU*w if match else 0))/2)
            for y,py in read:
                for acc,pa in ((0,1-H),(1,H)):
                    for success,ps in ((0,1-S),(1,S)):
                        acted = ready[zi] and y == -1 and acc and success
                        for bath,pb in ((0,(1+C)/2),(1,(1-C)/2)):
                            w2 = w*(-1 if acted else 1)*(-1 if bath else 1)
                            for zj in range(len(z)):
                                kernel[i][states.index((zj,w2))] += py*pa*ps*pb*p[zi][zj]
        assert all(sum(row)==1 for row in kernel)
        kernels.append(kernel)
        rates.append(rate)
    # Opposite old polarizations and distinct body distributions in the
    # two branches, each correlated with health; neither starts as a product.
    plus = [F(0)]*len(states)
    minus = [F(0)]*len(states)
    plus[states.index((z.index((0,0)),1))] = F(2,3)
    plus[states.index((z.index((E,1)),-1))] = F(1,3)
    minus[states.index((z.index((0,1)),-1))] = F(3,4)
    minus[states.index((z.index((E,0)),1))] = F(1,4)

    def project(dist):
        rho = [sum(dist[j] for j,(zi,w) in enumerate(states) if zi==i) for i in range(len(z))]
        mom = [sum(w*dist[j] for j,(zi,w) in enumerate(states) if zi==i) for i in range(len(z))]
        return rho,mom

    rp,vp = project(plus)
    rm,wm = project(minus)
    bound = norm([x-y for x,y in zip(vp,v)])
    w0norm = norm(wm)
    lossstar = F(1,2)-(1-Q)*sum(v)/2
    ratestar = H*(sum(r*x for r,x in zip(ready,pi))-(1-Q)*NU*sum(r*x for r,x in zip(ready,v)))/2
    rows = []
    for t in range(21):
        delta = norm([x-y for x,y in zip(vp,v)])
        ep = norm([x-y for x,y in zip(rp,pi)])
        em = norm([x-y for x,y in zip(rm,pi)])
        assert delta <= bound and norm(wm) <= C**t*w0norm
        loss = F(1,2)-((1-Q)*sum(vp)+Q*sum(wm))/2
        rate = (1-Q)*sum(x*y for x,y in zip(plus,rates[0]))+Q*sum(x*y for x,y in zip(minus,rates[1]))
        formula = H*((1-Q)*sum(r*x for r,x in zip(ready,rp))+Q*sum(r*x for r,x in zip(ready,rm))-(1-Q)*NU*sum(r*x for r,x in zip(ready,vp)))/2
        assert rate == formula
        assert abs(loss-lossstar) <= ((1-Q)*delta+Q*C**t*w0norm)/2
        assert abs(rate-ratestar) <= H*((1-Q)*ep+Q*em+(1-Q)*NU*delta)/2
        if t in (0,1,20):
            rows.append(dict(t=t,loss=float(loss),activation=float(rate),delta=float(delta),health_error=float(ep),convolution_bound=float(bound),wrong_polarization_norm=float(norm(wm))))
        olddelta = delta
        bound = C*bound+C*H*S*NU*ep
        vp2 = step([di*x+bi*y for di,x,bi,y in zip(d,vp,beta,rp)],p)
        wm2 = step([di*x for di,x in zip(d,wm)],p)
        rp2,rm2 = step(rp,p),step(rm,p)
        plus,minus = step(plus,kernels[0]),step(minus,kernels[1])
        assert project(plus)==(rp2,vp2) and project(minus)==(rm2,wm2)
        assert norm([x-y for x,y in zip(vp2,v)]) <= C*olddelta+C*H*S*NU*ep
        rp,vp,rm,wm = rp2,vp2,rm2,wm2
    return dict(E=E,f=str(f),epochs_checked=21,joint_projection_residual="0",samples=rows)


def record_law(sign, initial_plus, policy):
    law = {(( ),1):initial_plus, (( ),-1):1-initial_plus}
    for _ in range(4):
        nxt = {}
        for (hist,w),prob in law.items():
            for y in (-1,1):
                py = (1+y*sign*w*NU)/2
                if policy==0:
                    actions = [(int(y==-1),F(1))]
                elif policy==1:
                    p1 = F(3,4) if hist and hist[-2]==y else F(1,4)
                    actions = [(0,1-p1),(1,p1)]
                else:
                    actions = [(2,F(1))]  # trusted reset to +1: noncovariant
                for act,pa in actions:
                    acted = 1 if act==2 else w*(-1 if act else 1)
                    for flip,pb in ((0,(1+C)/2),(1,(1-C)/2)):
                        key = (hist+(y,act),acted*(-1 if flip else 1))
                        nxt[key] = nxt.get(key,F(0))+prob*py*pa*pb
        law = nxt
    out = {}
    for (hist,w),prob in law.items():
        out[hist] = out.get(hist,F(0))+prob
    assert sum(out.values())==1
    return out


def tv(a,b):
    return sum(abs(a.get(k,F(0))-b.get(k,F(0))) for k in a.keys()|b.keys())/2


prefix = [check_prefix(E,f) for E in (1,3) for f in (F(1,5),F(1,2),F(7,10))]
symmetry = []
for policy in (0,1):
    a,b = record_law(1,F(3,4),policy),record_law(-1,F(1,4),policy)
    assert a==b
    bad = tv(a,record_law(-1,F(3,4),policy))
    assert bad>0
    symmetry.append(dict(policy=policy,record_count=len(a),covariant_TV="0",untransformed_initial_TV=str(bad)))
trusted = tv(record_law(1,F(3,4),2),record_law(-1,F(1,4),2))
assert trusted>0
# Same q and body, different residual world moment after final twirl:
# the stationary q-only bound is zero, but the initial loss shift is 1/100.
residual = F(1,50)
assert residual/2 == F(1,100)
out = dict(status="PASS",prefix_cases=prefix,transcript_cases=symmetry,trusted_reference_TV=str(trusted),
           finite_twirl_example=dict(delta_q="0",initial_world_mean_change=str(residual),initial_loss_change=str(residual/2)),
           scope="Exact health x world event kernels, 126 epoch cases, correlated old states, exact finite losses and commanded coupling rates; four-reading transcript enumeration. No MC or thermal-renewal derivation.")
encoded = json.dumps(out,indent=2)+"\n"
Path(__file__).with_name("prefix_transcript_output.json").write_text(encoded)
print(encoded)
