"""Forward squared-band bounds and same-walk speed intervals; not norm tomography."""
import numpy as np
import mpmath as mp

rng=np.random.default_rng(20261012)
I=np.eye(2);X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]).astype(complex)
Id=np.eye(4)
base=[np.kron(X,b) for b in [X,Y,Z]]
beta0=np.kron(Z,I)
opnorm=lambda a:np.linalg.norm(a,2)
herm=lambda a:(a+a.conj().T)/2
for trial in range(100):
    alpha=[b+.02*herm(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))) for b in base]
    beta=beta0+.01*herm(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    q=rng.uniform(-1,1,3);mu=rng.uniform(-.5,.5)
    E=.003*herm(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    Rij=[[.5*(a@b+b@a)-(Id if i==j else 0) for j,b in enumerate(alpha)] for i,a in enumerate(alpha)]
    Rib=[a@beta+beta@a for a in alpha];Rb=beta@beta-Id
    delta=sum(abs(q[i]*q[j])*opnorm(Rij[i][j]) for i in range(3) for j in range(3))
    delta+=abs(mu)*sum(abs(q[i])*opnorm(Rib[i]) for i in range(3))+mu*mu*opnorm(Rb)
    L=sum(abs(q[i])*opnorm(alpha[i]) for i in range(3))+abs(mu)*opnorm(beta)
    e=opnorm(E);bound=delta+2*L*e+e*e
    H=sum(q[i]*alpha[i] for i in range(3))+mu*beta+E
    S=float(q@q+mu*mu)
    eig=np.linalg.eigvalsh(H)
    assert np.max(abs(eig*eig-S))<=bound+1e-12
    assert np.max(abs(abs(eig)-np.sqrt(S)))<=np.sqrt(bound)+1e-12
    if S>bound:
        assert np.max(abs(abs(eig)-np.sqrt(S)))<=bound/(np.sqrt(S)+np.sqrt(S-bound))+1e-12
print('PASS: 100 calibrated residual/remainder spectral checks')

# Trace-isometry counterexample remains a local unitary two-shift symbol.
H=np.diag([1.,2.]);Q=2.5
assert np.trace(H@H)/2==Q
assert opnorm(H@H-Q*I)==1.5

# Exact fixed-block obstruction at unequal sizes and arbitrary off-diagonal mixing.
for sizes in [(2,2),(2,3),(3,4)]:
    for _ in range(20):
        s1,s2=sizes;Q1,Q2=rng.uniform(.1,2,2)
        A1=np.diag(np.sqrt(Q1)*np.where(np.arange(s1)%2,1,-1))
        A2=np.diag(np.sqrt(Q2)*np.where(np.arange(s2)%2,1,-1))
        V=rng.normal(size=sizes)+1j*rng.normal(size=sizes)
        A=np.block([[A1,V],[V.conj().T,A2]])
        square=A@A;lam=np.trace(square).real/(s1+s2)
        value=np.linalg.norm(square-lam*np.eye(s1+s2),'fro')**2
        assert value>=.5*min(sizes)*(Q1-Q2)**2-1e-10
print('PASS: 60 fixed-block mixing checks; no large lattice or RG replay')

mp.mp.dps=60
v=mp.mpf('.6');V=mp.mpf('.95');M=mp.mpf(10000)
r=2/v*mp.sqrt(mp.log(160)/M)
b=mp.asin(r/(V-r))/20
lo=mp.mpf('.3')-2*b;hi=mp.mpf('.3')+2*b
ceff_lo=mp.sqrt(hi*mp.cot(hi));ceff_hi=mp.sqrt(lo*mp.cot(lo))
vg_lo=mp.cos(hi);vg_hi=mp.cos(lo)
assert vg_hi<ceff_lo<ceff_hi<1
assert mp.mpf('.9838969')<=ceff_lo and ceff_hi<=mp.mpf('.9856636')
assert mp.mpf('.9527616')<=vg_lo and vg_hi<=mp.mpf('.9578408')
print('angle_radius',mp.nstr(b,30))
print('worst_good_event_theta',mp.nstr(lo,30),mp.nstr(hi,30))
print('ceff_interval',mp.nstr(ceff_lo,30),mp.nstr(ceff_hi,30))
print('group_interval',mp.nstr(vg_lo,30),mp.nstr(vg_hi,30))
print('PASS: simultaneous finite-record three-speed separation')
