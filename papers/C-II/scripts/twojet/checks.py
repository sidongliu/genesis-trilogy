"""Exact finite two-jet identities and nonlinear radial diagnostic; no quantum audit."""
from fractions import Fraction as Q
from pathlib import Path
import json,re
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

class P:
    # powers (epsilon,t,x), truncated through epsilon^2
    def __init__(self,terms):self.a={k:Q(v) for k,v in terms.items() if v and k[0]<=2}
    def __add__(self,b):
        if not isinstance(b,P):b=P({(0,0,0):b})
        a=dict(self.a)
        for k,v in b.a.items():a[k]=a.get(k,Q(0))+v
        return P(a)
    __radd__=__add__
    def __neg__(self):return P({k:-v for k,v in self.a.items()})
    def __sub__(self,b):return self+-b
    def __rsub__(self,b):return -self+b
    def __mul__(self,b):
        if not isinstance(b,P):b=P({(0,0,0):b})
        a={}
        for k,v in self.a.items():
            for l,w in b.a.items():
                m=tuple(i+j for i,j in zip(k,l))
                if m[0]<=2:a[m]=a.get(m,Q(0))+v*w
        return P(a)
    __rmul__=__mul__
    def der(self,i):
        a={}
        for k,v in self.a.items():
            if k[i]:m=list(k);m[i]-=1;a[tuple(m)]=v*k[i]
        return P(a)
    def d(self,mu):return self.der(mu+1) if mu<2 else P({})
    def __pow__(self,n):
        out=P({(0,0,0):1})
        for _ in range(n):out=out*self
        return out
    def exp(self):return 1+self+Q(1,2)*self*self # input order epsilon

e=P({(1,0,0):1});t=P({(0,1,0):1});x=P({(0,0,1):1})
f=t*t+Q(1,3)*x*x+Q(1,5)*t*x
v=1+2*t
exact={}
for D in [3,4,5]:
    sig=[-1]+[1]*(D-1); xi=Q(D-2,4*(D-1)); a=Q(D-2,2)
    fac=(2*e*f).exp();inv=(-2*e*f).exp()
    g=lambda i,j:sig[i]*fac if i==j else P({})
    gi=lambda i,j:sig[i]*inv if i==j else P({})
    Gamm=[[[e*((f.d(j) if k==i else 0)+(f.d(i) if k==j else 0)
                 -(sig[i]*sig[k]*f.d(k) if i==j else 0))
              for j in range(D)]for i in range(D)]for k in range(D)]
    Ric=[[sum((Gamm[k][i][j].d(k)-Gamm[k][i][k].d(j)
                +sum((Gamm[k][k][l]*Gamm[l][i][j]
                      -Gamm[k][j][l]*Gamm[l][i][k] for l in range(D)),P({}))
                for k in range(D)),P({}))for j in range(D)]for i in range(D)]
    scalar=sum((gi(i,i)*Ric[i][i] for i in range(D)),P({}))
    Einstein=[[Ric[i][j]-Q(1,2)*g(i,j)*scalar for j in range(D)]for i in range(D)]
    phi=(-a*e*f).exp()*v;phi2=phi*phi
    def cov2(s,i,j):return s.d(i).d(j)-sum((Gamm[k][i][j]*s.d(k) for k in range(D)),P({}))
    box2=sum((gi(i,i)*cov2(phi2,i,i)for i in range(D)),P({}))
    boxphi=sum((gi(i,i)*cov2(phi,i,i)for i in range(D)),P({}))
    assert not (boxphi-xi*scalar*phi).a
    kin=sum((gi(i,i)*phi.d(i)*phi.d(i) for i in range(D)),P({}))
    full=[[e*(phi.d(i)*phi.d(j)-Q(1,2)*g(i,j)*kin
              +xi*(g(i,j)*box2-cov2(phi2,i,j))+xi*Einstein[i][j]*phi2)
           for j in range(D)]for i in range(D)]
    flat=[[v.d(i)*v.d(j)-Q(1,2)*(sig[i]if i==j else 0)*sum(sig[k]*v.d(k)*v.d(k) for k in range(D))
           +xi*((sig[i]if i==j else 0)*sum(sig[k]*(v*v).d(k).d(k)for k in range(D))-(v*v).d(i).d(j))
           for j in range(D)]for i in range(D)]
    predicted=[[e*(1-(D-2)*e*f)*flat[i][j]for j in range(D)]for i in range(D)]
    assert all(not(full[i][j]-predicted[i][j]).a for i in range(D)for j in range(D))
    trace=sum((gi(i,i)*full[i][i]for i in range(D)),P({}));assert not trace.a
    def ward(T):return [sum((gi(i,i)*(T[i][j].d(i)-sum((Gamm[k][i][i]*T[k][j]
                                   +Gamm[k][i][j]*T[i][k]for k in range(D)),P({})))
                               for i in range(D)),P({}))for j in range(D)]
    assert all(not z.a for z in ward(full))
    omitted=[[full[i][j]-e*xi*Einstein[i][j]*phi2 for j in range(D)]for i in range(D)]
    assert any(z.a for z in ward(omitted))
    exact[D]={"wave_residual":0,"conformal_source_residual":0,"trace_residual":0,
              "Ward_residual":0,"omitted_xi_G_term_fails_Ward":True}

radial={}
R=.8;alpha=.7
for d in [2,3,4]:
    # Omega=1: normalizes area/volume, retains dimension factors independently.
    def delta(eps):
        proper=lambda r:quad(lambda s:np.sqrt(1-eps*eps*alpha*alpha*s*s),0,r,epsabs=2e-13)[0]
        r=brentq(lambda rr:proper(rr)-R,R,R*1.01,xtol=1e-14)
        V=quad(lambda s:s**(d-1)*np.sqrt(1-eps*eps*alpha*alpha*s*s),0,r,epsabs=2e-13)[0]
        F=r**(d-1)-(d-1)/R*V
        return (F-R**(d-1)/d)/(eps*eps)
    extrap=(4*delta(.005)-delta(.01))/3
    expected=(d-1)/(2*(d+2))*alpha*alpha*R**(d+1)
    rel=abs(extrap-expected)/expected
    assert rel<3e-7
    radial[d]={"two_jet_coefficient":extrap,"exact_coefficient":expected,"relative_error":rel}

ranks={}
for d in [2,3,4]:
    normals=[np.r_[1.,np.zeros(d)]];b=.6
    for i in range(d):
        for s in [-1,1]:
            n=np.zeros(d);n[i]=s;normals.append(np.r_[np.cosh(b),np.sinh(b)*n])
    for i in range(d):
        for j in range(i+1,d):
            n=np.zeros(d);n[i]=n[j]=1/np.sqrt(2);normals.append(np.r_[np.cosh(b),np.sinh(b)*n])
    cols=[(i,j)for i in range(d+1)for j in range(i,d+1)]
    mat=np.array([[(1 if i==j else 2)*u[i]*u[j] for i,j in cols]for u in normals])
    rank=int(np.linalg.matrix_rank(mat));assert rank==len(cols)
    ranks[d]={"rank":rank,"symmetric_tensor_dimension":len(cols)}

base=Path(__file__).resolve().parent
out={"exact_polynomial_source_tests":exact,"flat_bent_slice_radial_test":radial,
     "boosted_two_jet_tensor_design":ranks,
     "scope":"Exact finite two-jet classical identities on a conformal metric, NOT an Einstein-coupled quantum apparatus. Bent-slice radial quadrature and finite tensor designs. Original numerical tables, continuum BKM, renormalized quantum Ward, curved modular response NOT rerun/proved."}
(base/'CHECK_RESULTS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
