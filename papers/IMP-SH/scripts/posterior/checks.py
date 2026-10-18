"""Independent checks for the resumed W/SH manuscripts (no L imports)."""
from __future__ import annotations
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

def phi(x):
    x = np.asarray(x)
    return ((1+x)*np.log1p(x)+(1-x)*np.log1p(-x))/2

def evolve(v, command, outcome, kappa, nu, c, dep, h, success, sign=1):
    w = np.array([-1., 1.])
    if command == kappa:
        a = v * (1 + outcome * sign * nu * w) / 2
    else:
        a = ((1+dep)*v+(1-dep)*v[::-1])/4
    flip = h * success
    a = (1-flip)*a + flip*a[::-1]
    return ((1+c)*a+(1-c)*a[::-1])/2

def policy_kl(seed, nu, c, dep, depth=8):
    rng = np.random.default_rng(seed)
    # Same policy, private randomness fixed, across both hypotheses.
    level = [(np.array([.5,.5]), np.array([.5,.5]))]
    increments = []
    potential = []
    a = np.arctanh(nu)
    for t in range(depth):
        nex = []
        inc = 0.
        joint = 0.
        for v, vp in level:
            command = int(rng.integers(2))
            hs = rng.random(2)
            p, pp = v.sum(), vp.sum()
            m = (v[1]-v[0])/p
            mp = (vp[1]-vp[0])/pp
            joint += p * (2*float(phi(m)) + np.arctanh(mp)**2)
            for iy, y in enumerate([-1, 1]):
                vv = evolve(v, command, y, 0, nu, c, dep, hs[iy], .83)
                vvp = evolve(vp, command, y, 1, nu, c, dep, hs[iy], .83)
                py, ppy = vv.sum()/p, vvp.sum()/pp
                inc += p*py*math.log(py/ppy)
                nex.append((vv, vvp))
        bound_potential = c*c*a*a*(1-c**(2*t))/(1-c*c)
        bound_increment = nu*nu*bound_potential/(2*(1-nu*nu))
        assert joint <= bound_potential+2e-12, (joint,bound_potential)
        assert inc <= bound_increment+2e-12, (inc,bound_increment)
        increments.append([inc,bound_increment])
        potential.append([joint,bound_potential])
        level = nex
    return {"increments": increments, "potential": potential}

def gauge_check():
    rng = np.random.default_rng(4912)
    level = [(np.array([.5,.5]), np.array([.5,.5]))]
    for _ in range(7):
        nex=[]
        for v,vp in level:
            command=int(rng.integers(2))
            hs=rng.random(2)
            for j,y in enumerate([-1,1]):
                a=evolve(v,command,y,0,.7,.83,.5,hs[j],.72,1)
                b=evolve(vp,command,y,0,.7,.83,.5,hs[j],.72,-1)
                nex.append((a,b))
        level=nex
    return max(float(np.max(np.abs(a-b[::-1]))) for a,b in level)

def rate(nu,c,ngrid=12001):
    lim = math.tanh(c*math.atanh(nu)/(1-c))
    grid=np.linspace(-lim,lim,ngrid)
    p=np.zeros(ngrid);p[ngrid//2]=1
    maps=[]
    for y in [-1,1]:
        dest=c*(grid+nu*y)/(1+nu*y*grid)
        z=(dest+lim)*(ngrid-1)/(2*lim)
        lo=np.floor(z).astype(int);lo=np.clip(lo,0,ngrid-2)
        maps.append((lo,z-lo,(1+nu*y*grid)/2))
    for iteration in range(100000):
        nxt=np.zeros(ngrid)
        for lo,frac,prob in maps:
            nxt+=np.bincount(lo,weights=p*prob*(1-frac),minlength=ngrid)
            nxt+=np.bincount(lo+1,weights=p*prob*frac,minlength=ngrid)
        change=np.abs(nxt-p).sum()
        p=nxt
        if change<1e-13: break
    return {"rate":float(p@phi(nu*grid)),"iterations":iteration,"residual":float(change),
            "strong_bound":nu*nu*c*c*math.atanh(nu)**2/(2*(1-nu*nu)*(1-c*c)),
            "leading":nu**4*c*c/(2*(1-c*c))}

def q(n,e):
    return sum(F(math.comb(n,k))*min((1-e)**k*e**(n-k),e**k*(1-e)**(n-k)) for k in range(n+1))/2

def edge_distribution(m, rho):
    p=(1+rho)/2
    law=defaultdict(F)
    for k in range(m+1):
        lp=p**k*(1-p)**(m-k)
        lm=(1-p)**k*p**(m-k)
        a=abs((lp-lm)/(lp+lm))
        weight=F(math.comb(m,k))*(lp+lm)/2
        law[a]+=weight
    return law

def combine(law1,law2):
    result=defaultdict(F)
    for x,wx in law1.items():
        for y,wy in law2.items():
            tilt=1+x*y
            if tilt:
                result[(x+y)/tilt]+=wx*wy*tilt
    assert sum(result.values())==1
    return result

def exact_tree(edge,depth):
    law={F(-1):F(1,2),F(1):F(1,2)}
    rows=[]
    for lev in range(1,depth+1):
        branch=defaultdict(F)
        for a,pa in edge.items():
            for m,pm in law.items():branch[a*m]+=pa*pm
        law=combine(branch,branch)
        risk=(1-sum(abs(m)*p for m,p in law.items()))/2
        rows.append({"depth":lev,"states":len(law),"risk":float(risk),
                     "q":float(sum(m*m*p for m,p in law.items()))})
    return rows

def population_tree(edge,depth=40,n=250000,seed=99212):
    rng=np.random.default_rng(seed)
    aval=np.array([float(a) for a in edge]);prob=np.array([float(p) for p in edge.values()])
    msgs=np.ones(n)
    result=[]
    for lev in range(1,depth+1):
        halves=[]
        for _ in range(2):
            a=rng.choice(aval,size=n,p=prob)
            s=np.where(rng.random(n)<(1+a)/2,1.,-1.)
            halves.append(a*s*msgs[rng.integers(n,size=n)])
        x,y=halves
        msgs=(x+y)/(1+x*y)
        if lev in (1,2,3,5,10,20,40):
            result.append({"depth":lev,"risk":float(np.mean(msgs<0)+np.mean(msgs==0)/2),
                           "posterior_second_moment":float(np.mean(msgs**2))})
    return result

def main():
    checks={}
    runs=[]
    for case,(nu,c,dep) in enumerate([(.05,.6,.8),(.4,.9,.3),(.8,.4,.95),(.2,.95,1.)]):
        for seed in range(10):
            runs.append(policy_kl(case*100+seed,nu,c,dep))
    ratios=[a/b for r in runs for a,b in r["increments"] if b>0]
    checks["adaptive_KL"]={"cases":len(runs),"depth":8,"largest_ratio":max(ratios),"example":runs[14]}
    checks["sign_gauge_max_residual"]=gauge_check()
    checks["fixed_command_rates"]={f"nu={nu},c={c}":rate(nu,c) for nu,c in[(.05,.6),(.1,.6),(.1,.9),(.4,.6)]}
    # Elementary exact binary branch calculation used in the new full-posterior threshold.
    rho=F(16,25)
    e=(1-rho)/2
    edge=edge_distribution(2,rho)
    Q=sum(a*a*p for a,p in edge.items())
    assert Q==2*rho*rho/(1+rho*rho)
    rs=1-2*q(2,e)
    assert rs==rho
    checks["two_record_edge"]={"law":[[str(a),str(p)]for a,p in edge.items()],"Q_exact":str(Q),"full_threshold_factor":float(2*Q),"sign_threshold_factor":float(2*rs*rs)}
    checks["full_exact_tree"]=exact_tree(edge,3)
    checks["full_population_tree"]=population_tree(edge)
    checks["sign_population_tree"]=population_tree({rho:F(1)})
    checks["new_uniform_risk_bound"]=float((1-(2*Q-1)/Q)/2)
    # Standard independent-link risk and old fixed-allocation entries.
    eta=F(1,10);er=2*eta*(1-eta);nu=1-2*eta
    risks={}
    for b in [3,6,9,12,18,24,32]:
        choices=[]
        for na in range(b+1):
            for nr in range((b-na)//2+1):
                rr=(1-nu*(1-2*q(na,eta))*(1-2*q(nr,er)))/2
                choices.append((rr,na+2*nr,na,nr))
        rr,used,na,nr=min(choices)
        risks[str(b)]={"risk":float(rr),"reads":used,"anchor":na,"relation":nr}
    checks["fixed_allocation"]=risks
    checks["nonergodic_imprint"]={"q":.2,"good_branch_mean":.9*.4*.8/(1-.9*.6),"bad_branch_mean":0.,"sign_error_floor_with_known_good_mean":.1}
    paths=[ROOT/"papers/IMP-W/Imprint_World_as_Imprint.tex",ROOT/"papers/IMP-SH/Imprint_Stable_Hulls.tex",
           ROOT/"research/autonomous_claude_20261004/agentL_imprint/cand_W/Imprint_World_as_Imprint.tex",
           ROOT/"research/autonomous_claude_20261004/agentL_imprint/cand_SH/Imprint_Stable_Hulls.tex"]
    checks["source_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths}
    (HERE/"checks_output.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))

if __name__=="__main__":main()
