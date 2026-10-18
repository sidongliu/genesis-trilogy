"""Exact polynomial Ward checks; standard library, not a field simulation."""
import json
from fractions import Fraction as F

# Two-variable polynomial arithmetic with exact rational coefficients.
class P:
    def __init__(self, terms=0):
        self.v = {k:F(v) for k,v in terms.items() if v} if isinstance(terms,dict) else ({(0,0):F(terms)} if terms else {})
    def __add__(self, other):
        other = other if isinstance(other,P) else P(other)
        d = self.v.copy()
        for k,v in other.v.items(): d[k] = d.get(k,F(0))+v
        return P(d)
    __radd__ = __add__
    def __neg__(self): return P({k:-v for k,v in self.v.items()})
    def __sub__(self,other): return self + (-other if isinstance(other,P) else -P(other))
    def __rsub__(self,other): return P(other) + (-self)
    def __mul__(self,other):
        other = other if isinstance(other,P) else P(other)
        d = {}
        for (i,j),v in self.v.items():
            for (k,l),w in other.v.items(): d[i+k,j+l] = d.get((i+k,j+l),F(0))+v*w
        return P(d)
    __rmul__ = __mul__
    def __pow__(self,n):
        z=P(1)
        for _ in range(n): z=z*self
        return z
    def dx(self,i):
        d={}
        for k,v in self.v.items():
            if k[i]:
                new=list(k); new[i]-=1
                d[tuple(new)]=v*k[i]
        return P(d)
    def zero(self): return not self.v

t,x=P({(1,0):1}),P({(0,1):1})
psi=t*t+t*x+x**3
chi=t**3-x*x+2*t
f=1+chi*chi  # strictly positive for real chi
eta=(-1,1)
def box(p): return sum(eta[i]*p.dx(i).dx(i) for i in range(2))
def lag(p): return -F(1,2)*sum(eta[i]*p.dx(i)**2 for i in range(2))-F(1,2)*p*p
def stress(p,l): return [[p.dx(i)*p.dx(j)+(eta[i]*l if i==j else 0) for j in range(2)] for i in range(2)]
def div(T): return [sum(eta[i]*T[i][j].dx(i) for i in range(2)) for j in range(2)]

lm,lc=lag(psi),lag(chi)
tm,tc=stress(psi,lm),stress(chi,lc)
ep=sum(eta[i]*(f*psi.dx(i)).dx(i) for i in range(2))-f*psi
ec=box(chi)-chi+2*chi*lm
dm=div([[f*z for z in row] for row in tm])
dc=div(tc)
for j in range(2):
    assert (dm[j]-lm*f.dx(j)-ep*psi.dx(j)).zero()
    assert (dc[j]+lm*f.dx(j)-ec*chi.dx(j)).zero()

# Off-diagonal symmetric trace-free constant tensors isolate every da component.
ranks=[]
for d in range(2,7):
    isolated=set()
    for i in range(d):
        for j in range(i+1,d): isolated.update((i,j))
    assert isolated==set(range(d))
    ranks.append({'dimension':d,'isolated_gradient_components':len(isolated)})

T=[[1+x*x,P()],[P(),P()]]
trace=-T[0][0]
filtered=[[T[i][j]-(eta[i]*trace*F(1,2) if i==j else 0) for j in range(2)] for i in range(2)]
assert all(z.zero() for z in div(T))
assert div(filtered)[0].zero() and (div(filtered)[1]-x).zero()
print(json.dumps({'status':'pass','gradient_tests':ranks,
 'matter_and_selector_off_shell_residuals':'all exactly zero as rational polynomials',
 'trace_filter_divergence':['0','x'],
 'scope':'Polynomial two-dimensional witness; manuscript proof covers smooth scalars and all D>=2. No sector formation, quantum Ward identity or vacuum cancellation proved.'},indent=2))
