"""Actual same-body diagnostic calibration and reversible continuation.
Informed by the root-proposed extension of HAFF-C; this independently written
implementation is not an independent discovery or a model-free certificate.
"""
import itertools, json, math
from fractions import Fraction as F

e=d=nu=F(1,10)
mu,q=F(1,20),F(1,50)
m=3
def calibration(bits,u):
    D,*tail=bits
    blanks=tail[:m]; ports=tail[m:2*m]; flag=tail[-1]
    for i in range(m):
        D,blanks[i]=blanks[i],D
        ports[i]^=D^u
    flag^=int(sum(ports)>m//2)
    return (D,*blanks,*ports,flag)

calbits=list(itertools.product((0,1),repeat=2*m+2))
for u in (0,1):
    assert len(set(calibration(x,u) for x in calbits))==len(calbits)
    wrong=F(0)
    for D in (0,1):
        total=F(0); err=F(0)
        for noises in itertools.product((0,1),repeat=m):
            weight=F(1)
            for n in noises: weight*=e if n else 1-e
            out=calibration((D,0,0,0,*noises,0),u)
            assert out[0]==0
            total+=weight
            err+=weight*(out[-1]!=u)
        assert total==1
        assert err==F(7,250)
        wrong=err

def continuation(bits,u):
    D,W,C,B,R,Q,A,Fw,J,G,b,V,flag=bits
    C^=D^u
    if C^flag: D,B=B,D
    R^=W
    R^=D&Q
    b,V=V,b
    b^=R^A
    W^=Fw
    G^=D
    D^=(1^G)&J
    return D,W,C,B,R,Q,A,Fw,J,G,b,V,flag

allbits=list(itertools.product((0,1),repeat=13))
for u in (0,1):
    assert len(set(continuation(x,u) for x in allbits))==len(allbits)

R0=q+(1-2*q)*(mu+nu-2*mu*nu)
def joint(x,flag,u):
    # all named inputs, retaining spent ports and actuator state
    probs=(x,F(1,2),e,F(0),nu,F(1,2),mu,q,d,F(0),F(0),F(0))
    risk=damage=repair=F(0)
    for bits in itertools.product((0,1),repeat=12):
        weight=F(1)
        for bit,p in zip(bits,probs): weight*=p if bit else 1-p
        if not weight: continue
        out=continuation((*bits,flag),u)
        risk+=weight*(out[10]!=out[1])
        damage+=weight*out[0]
        repair+=weight*(out[2]^flag)
    a=e if flag==u else 1-e
    assert risk==R0+(F(1,2)-R0)*a*x
    assert damage==d+(1-d)*a*x
    assert repair==a+(1-2*a)*x
    return risk,damage,repair

rows=[]
for a in (e,1-e):
    x=d/(1-(1-d)*a); z=a*x
    r=a+(1-2*a)*x; risk=R0+(F(1,2)-R0)*z
    for u in (0,1):
        flag=u if a==e else 1-u
        for xp in (F(0),F(1),x): joint(xp,flag,u)
    xt=F(0)
    for _ in range(40):
        assert xt<=x
        xt=d+(1-d)*a*xt
    rows.append(dict(a=a,x=x,z=z,r=r,risk=risk))
delta=F(7,250)
risk=(1-delta)*rows[0]["risk"]+delta*rows[1]["risk"]
rate=(1-delta)*rows[0]["r"]+delta*rows[1]["r"]
L=int(1/rate); omega=1/rate-L
def G(L): return L-(1-(1-d)**L)/d
zcal=rate*((1-omega)*G(L)+omega*G(L+1))
calendar=R0+(F(1,2)-R0)*zcal
assert L==5
assert risk<calendar
def h(p): return -p*math.log(p)-(1-p)*math.log(1-p)
out=dict(
    calibration_full_permutation=256, continuation_full_permutation=8192,
    delta=delta, healthy_risk=R0, branches=rows,
    ensemble_risk=risk,ensemble_repair_rate=rate,
    calendar_gaps=[L,L+1],calendar_risk=calendar,
    named_calibration_purity=m*(2*math.log(2)-h(float(e)))+math.log(2),
    scope="Independent calibration runs; same long-run average repair rate, not pathwise use; finite banks and all outputs retained."
)
def encode(x):
    if isinstance(x,F): return {"exact":str(x),"float":float(x)}
    raise TypeError
print(json.dumps(out,default=encode,indent=2))

