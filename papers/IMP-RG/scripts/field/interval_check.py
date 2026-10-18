"""Directed intervals and bounded midpoint error certify the finite controller gap.

No black-box numerical Gaussian CDF or quadrature error estimate is trusted.
Phi uses an integrated exponential Taylor polynomial with a proved remainder.
"""
from pathlib import Path
import json
from mpmath import iv

HERE=Path(__file__).resolve().parent
iv.dps=55
I=iv.mpf; zero=I(0); one=I(1); D=I(3)/20; delta=one/2; L=32
root2pi=iv.sqrt(2*iv.pi)
def phi(x):return iv.exp(-x*x/2)/root2pi
def Phi(x):
    # Taylor remainder for exp(-t²/2), integrated from 0 to x.
    order=48; term=x; total=term
    for k in range(order):
        term*=(-x*x)*(2*k+1)/(2*(k+1)*(2*k+3));total+=term
    rem=abs(x)**(2*order+3)/(2**(order+1))
    for k in range(1,order+2):rem/=k
    rem/=2*order+3
    eps=(rem/root2pi).b
    return one/2+total/root2pi+I([-eps,eps])
def benefit(m):return 2*D*max(abs(m)-D/2,zero)
def expected_b(m,tau):
    x=(m-D/2)/tau;y=(-m-D/2)/tau
    return 2*D*tau*(phi(x)+x*Phi(x)+phi(y)+y*Phi(y))

ks=[2*iv.pi*j/L for j in range(L)]
def amp(ell,j):
    if j==0:return one
    return iv.sin(ell*ks[j]/2)/(ell*iv.sin(ks[j]/2))
amps={ell:[amp(ell,j) for j in range(L)] for ell in [2,4]}
v=zero;c0=zero;cf=zero;v2=zero;cz=zero
for i in range(L):
    for j in range(L):
        k=one/10+4*iv.sin(ks[i]/2)**2+4*iv.sin(ks[j]/2)**2
        a=amps[4][i]*amps[4][j]/L
        z=amps[2][i]*amps[2][j]/L
        v+=a*a/k;c0+=a*a*iv.exp(-k*delta)/k;cf+=a*a*iv.exp(-2*k*delta)/k
        v2+=z*z/k
        cz+=a*z*iv.cos(ks[i]+ks[j])*iv.exp(-k*delta)/k
VR=v+one/1000;beta=cf/VR;sd=cf/iv.sqrt(VR)
ports=[]
for Vz,Cz,cost in [(v2+one/1000,cz,one/1000),(VR,c0,I(14)/1000)]:
    den=Vz-Cz*Cz/VR;kf=Cz*(1-cf/VR)
    q=kf*kf/den;bf=kf/den;br=beta-bf*Cz/VR
    ports.append(dict(Vz=Vz,tau=iv.sqrt(q),q=q,bf=bf,br=br,cost=cost))
def score(m,p):return expected_b(m,p['tau'])-benefit(m)-p['cost']

# Exact decimal endpoint brackets and stored twenty-fractional-bit thresholds.
brackets=[(I('.1239057909'),I('.1239057910')),(I('.2851370899'),I('.2851370901'))]
f0=lambda r:score(beta*r,ports[1])-score(beta*r,ports[0])
f1=lambda r:score(beta*r,ports[0])
for fn,(lo,hi) in zip([f0,f1],brackets):
    assert fn(lo).a>zero and fn(hi).b<zero
    t=I(round(float(((lo+hi)/2).mid)*2**20))/2**20
    assert max(abs(t-lo).b,abs(t-hi).b)<=one/2**21
assert min(p['tau'].a for p in ports)>D/2

# Lower bound the nonnegative gain integral on [0,3/10].
# Product Lipschitz bound: g<=2D*tau_max*sqrt(2/pi), |g'|<=4D;
# folded N(0,sd²) density <=sqrt(2/pi)/sd, |density'|<=1/sd².
T=I(3)/10; count=1024; step=T/count
maximum_tau=max(p['tau'].b for p in ports)
sqrt2overpi=iv.sqrt(2/iv.pi)
lip=4*D*sqrt2overpi/sd+(2*D*maximum_tau*sqrt2overpi)/(sd*sd)
lower=zero
for i in range(count):
    m=step*(i+one/2)
    g=max([zero]+[score(m,p).a for p in ports])
    density=2*phi(m/sd)/sd
    lower+=(g*density).a*step
lower-=lip.b*T*step/4
base=v-expected_b(zero,sd)
ideal_upper=(base-lower).b
fixed=[base]+[v-expected_b(zero,iv.sqrt(sd*sd+p['q']))+p['cost'] for p in ports]
fixed_lower=min(x.a for x in fixed)

# Clipping's Gaussian tail uses Phi_bar(z)<=phi(z)/z, no CDF calls.
A=I(4);B=16
def eta(V):
    z=A/iv.sqrt(V)
    return A/(2**B-1)+iv.sqrt(2*V*(z+1/z)*phi(z))
eR=eta(VR)
cR=max([abs(beta).b]+[abs(p['br']).b for p in ports])
quant=8*D*abs(beta)*eR+4*D*(cR*eR+sum(abs(p['bf'])*eta(p['Vz']) for p in ports))
threshold=8*D*abs(beta)/2**21
decoder=4*D*(2*A+1)/2**17
eps=one/100000
force=2*eps*(iv.sqrt(v)+D)+eps*eps
regret=(quant+threshold+decoder+force).b
finite_upper=ideal_upper+regret
assert finite_upper<fixed_lower
out=dict(method='Directed 55-digit intervals; exact finite lattice, bounded Taylor CDF, midpoint Lipschitz error',
         midpoint_points=count,gaussian_series_order=48,
         ideal_risk_upper=str(ideal_upper),ideal_fixed_lower=str(fixed_lower),
         finite_regret_upper=str(regret),finite_risk_upper=str(finite_upper),
         strictly_positive_gap_lower=str(fixed_lower-finite_upper),
         claim='Finite-record one-round rule strictly beats every history-independent choice in the declared one-read, three-force menu.',
         scope='No repeated-controller precision, quantum reader, total apparatus energy or long-horizon optimality certificate.')
(HERE/'INTERVAL_CERTIFICATE.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
