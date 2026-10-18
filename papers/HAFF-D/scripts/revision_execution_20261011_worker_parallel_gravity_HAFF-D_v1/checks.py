"""Finite checks of new response/retained-state estimates, not a continuum audit."""
from pathlib import Path
import hashlib, json, re
import numpy as np
from fractions import Fraction as Q
from scipy.integrate import quad, solve_ivp

base = Path(__file__).resolve().parent
class Poly:
    def __init__(self, terms): self.terms={a:Q(b) for a,b in terms.items() if b}
    def __add__(self,other):
        if not isinstance(other,Poly): other=Poly({(0,0,0):other})
        out=dict(self.terms)
        for p,q in other.terms.items(): out[p]=out.get(p,Q(0))+q
        return Poly(out)
    __radd__=__add__
    def __neg__(self): return Poly({p:-q for p,q in self.terms.items()})
    def __sub__(self,other): return self+-other
    def __rsub__(self,other): return -self+other
    def __mul__(self,other):
        if not isinstance(other,Poly): other=Poly({(0,0,0):other})
        out={}
        for p,q in self.terms.items():
            for r,s in other.terms.items():
                exponent=tuple(x+y for x,y in zip(p,r))
                out[exponent]=out.get(exponent,Q(0))+q*s
        return Poly(out)
    __rmul__=__mul__
    def __pow__(self,n):
        out=Poly({(0,0,0):1})
        for j in range(n):out=out*self
        return out
    def der(self,j):
        out={}
        for p,q in self.terms.items():
            if p[j]:
                r=list(p);r[j]-=1;out[tuple(r)]=q*p[j]
        return Poly(out)
u=Poly({(1,0,0):1});v=Poly({(0,1,0):1});k=Poly({(0,0,1):1})
F=1+u*u  # no finite second moment over the future half-line
a=1+k*(Q(1,2)*u*u+Q(1,4)*u**4)
b=-k*(u+Q(1,3)*u**3);c=k*(Q(1,3)*u**3+Q(1,5)*u**5)
D=1+u*v;N=a+b*u+c*v-a*u*v
equations=[N.der(0).der(0)+k*F*D,N.der(1).der(1),
           D*N.der(0).der(1)-u*N.der(0)-v*N.der(1)+N]
assert all(not x.terms for x in equations)
residuals=["0"]*3
invariant=N*N+(D*N.der(0)-v*N)*(D*N.der(1)-u*N)-D*D*(a*a+b*c)
assert not invariant.terms

rng=np.random.default_rng(20261012)
worst={"force":0.,"energy":0.,"hamiltonian":0.}
Z=np.kron(np.diag([1.,-1.]),np.eye(4))
P=np.kron(np.eye(2),np.kron(np.diag([0.,1.]),np.eye(2)))
clock=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
clock=clock.conj().T@clock/50
lam,chi,d,Y=.2,.05,-.5,2.
LH=lam+chi*(Y+abs(d))
def hc(phi,y): return clock+.5*np.eye(8)+lam*(phi-3)*Z+chi/2*(y-d)**2*P
for _ in range(200):
    psis=[]
    for j in range(2):
        psi=rng.normal(size=8)+1j*rng.normal(size=8)
        psis.append(psi/np.linalg.norm(psi))
    phis=rng.uniform(2.9,3.1,2); ys=rng.uniform(-Y,Y,2)
    p=[float(np.vdot(x,P@x).real) for x in psis]
    fy=[chi*(ys[j]-d)*p[j] for j in range(2)]
    norm=np.linalg.norm(psis[0]-psis[1]); dz=max(abs(phis[0]-phis[1]),abs(ys[0]-ys[1]))
    h=[hc(phis[j],ys[j]) for j in range(2)]
    actual=abs(fy[0]-fy[1]); bound=chi*abs(ys[0]-ys[1])+2*chi*(Y+abs(d))*norm
    assert actual<=bound+1e-13
    worst["force"]=max(worst["force"],actual/bound)
    dh=np.linalg.norm(h[0]-h[1],2)
    assert dh<=LH*dz+1e-13
    worst["hamiltonian"]=max(worst["hamiltonian"],dh/(LH*dz))
    hs=max(np.linalg.norm(x,2) for x in h)
    de=abs(np.vdot(psis[0],h[0]@psis[0]).real-np.vdot(psis[1],h[1]@psis[1]).real)
    eb=LH*dz+2*hs*norm
    assert de<=eb+1e-13
    worst["energy"]=max(worst["energy"],de/eb)

# A coupled, entangled finite-state trajectory checks the Duhamel--Gronwall
# calculation. This is its ODE structure, not the full JT apparatus.
eps=1e-4
def rhs(pert):
    def fun(t,state):
        x=state[0].real; psi=state[1:]
        h=.1*Z+.1*x*P+pert*P
        dx=-.2*x+.1*np.vdot(psi,P@psi).real
        return np.r_[dx,-1j*h@psi]
    return fun
psi=rng.normal(size=8)+1j*rng.normal(size=8);psi/=np.linalg.norm(psi)
times=np.linspace(0,4,201)
sol=[solve_ivp(rhs(e),[0,4],np.r_[.2,psi],t_eval=times,rtol=1e-11,atol=1e-13) for e in [0.,eps]]
err=np.abs(sol[0].y[0]-sol[1].y[0])+np.linalg.norm(sol[0].y[1:]-sol[1].y[1:],axis=0)
L=.3
envelope=eps*np.expm1(L*times)/L
assert np.all(err<=envelope+2e-11)

result={"prefix_symbolic_residuals":residuals,"prefix_invariant_residual":"0",
        "retained_state_bound_ratio_maxima":worst,
        "coupled_ODE_actual_final_error":float(err[-1]),"coupled_ODE_envelope":float(envelope[-1]),
        "scope":"Finite symbolic response; finite retained-state inequalities; coupled ODE structure. Not a continuum source, full JT numerical rerun or independent audit."}
print(json.dumps(result,ensure_ascii=False,indent=2))
(base/"CHECK_RESULTS.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
