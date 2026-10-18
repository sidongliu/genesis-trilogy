"""Actual walk window and finite rest-read budget; informed worker derivation."""
import mpmath as mp
import numpy as np
from scipy.integrate import quad

mp.mp.dps=70
pi=mp.pi
cot=lambda x: mp.cot(x)
D=lambda t: t*cot(t)-(1-t/pi)**2
A=lambda k: k*cot(k)+k*k/3
bisect=lambda f,l,r: _bisect(f,mp.mpf(l),mp.mpf(r))
def _bisect(f,l,r):
    for _ in range(260):
        mid=(l+r)/2
        if f(mid)>0:l=mid
        else:r=mid
    return (l+r)/2
tc=bisect(D,'.1','1.5')
ks=bisect(A,'1','2.8')
print('theta_c',mp.nstr(tc,55),'k_star',mp.nstr(ks,55))
for s in ['.01','.1','.3','1','1.4','1.5']:
    t=mp.mpf(s);C=t*cot(t)
    om=lambda k: mp.acos(mp.cos(t)*mp.cos(k))
    op=lambda k: mp.cos(t)*mp.sin(k)/mp.sin(om(k))
    mu2=lambda k: om(k)**2-C*k*k
    for j in range(1,100):
        k=pi*j/100
        assert k*op(k)-om(k)<0
        if D(t)<=0:assert mu2(k)>0
    if D(t)>0:
        kt=bisect(mu2,mp.mpf('.000001'),pi)
        assert mu2(kt*.99)>0 and mu2((kt+pi)/2)<0
        print('theta',s,'k_theta',mp.nstr(kt,30))
    else:print('theta',s,'all_open_BZ_real')
assert A(mp.mpf('2.5'))<0
for k in [mp.mpf('.1'),mp.mpf('1'),mp.mpf('2')]:assert 0<A(k)<1

# Actual field coin: the Gaussian characteristic function is the exact channel.
t=mp.mpf('.3');N=mp.mpf(16);tau=mp.mpf(1)
vq=1/(2*N+1);mq2=4*N*(N+1)/(2*N+1)
lam2=t*t/mq2;gamma=2*lam2*vq/tau
assert mp.almosteq(gamma,t*t/(2*tau*N*(N+1)))
n=10;M=10000;v=mp.mpf('.6');zeta=mp.mpf('.05')
radius=2/v*mp.sqrt(mp.log(4/zeta)/M)
visibility=mp.exp(-gamma*n*tau)
phase_error=mp.asin(radius/(mp.mpf('.99')-radius))
assert visibility>.99 and radius<mp.mpf('.99')/2
print('optimal_Gamma',mp.nstr(gamma,25),'coherent_Gamma',mp.nstr(t*t/(2*N*tau),25))
print('n10_visibility',mp.nstr(visibility,25),'vector_radius',mp.nstr(radius,25))
print('worst_V=.99_theta_error',mp.nstr(phase_error/(2*n),25))
print('ports',2*M*n,'read_ports',2*M,'source_preps',2*M,'read_bits',2*M)
global_radius=2/v*mp.sqrt(mp.log(8/zeta)/M)
Vmin=mp.exp(-n*pi*pi/(8*N*(N+1)))
V=mp.mpf('.95')
beta1=mp.asin(global_radius/V)
betan=mp.asin(global_radius/(V-global_radius))/(2*n)
assert Vmin>V and global_radius<V/2
assert beta1+betan<pi/(2*n)
print('global_Vmin',mp.nstr(Vmin,25),'global_radius',mp.nstr(global_radius,25))
print('coarse_error',mp.nstr(beta1,25),'fine_error',mp.nstr(betan,25))
print('branch_margin',mp.nstr(pi/(2*n)-beta1-betan,25))
print('global_field_pulses',2*M*(n+1),'global_read_ports',4*M)
# Informed full-domain check: independent perturbations in the two error disks.
for theta in np.linspace(0,np.pi/2,101):
    amp1=np.exp(-theta**2/(2*16*17))
    ampn=amp1**n
    true1=amp1*np.array([np.sin(2*theta),np.cos(2*theta)])
    truen=ampn*np.array([np.sin(2*n*theta),np.cos(2*n*theta)])
    for phi1 in np.linspace(0,2*np.pi,9)[:-1]:
        est1=true1+float(global_radius)*np.array([np.sin(phi1),np.cos(phi1)])
        arg1=np.arctan2(est1[0],est1[1])
        # Closest point of the allowed positive semicircle by Euclidean distance.
        coarse_candidates=[0.,np.pi]+([arg1] if 0<=arg1<=np.pi else [])
        coarse=min(coarse_candidates,key=lambda a:np.linalg.norm(est1-np.linalg.norm(est1)*np.array([np.sin(a),np.cos(a)])))/2
        for phin in np.linspace(0,2*np.pi,9)[:-1]:
            estn=truen+float(global_radius)*np.array([np.sin(phin),np.cos(phin)])
            raw=np.arctan2(estn[0],estn[1])/(2*n)
            lifts=[raw+j*np.pi/n for j in range(-2,n+3)]
            fine=np.clip(min(lifts,key=lambda a:abs(a-coarse)),0,np.pi/2)
            assert abs(fine-theta)<float(betan)+1e-12
print('PASS: global paid phase unwrap on 6464 boundary perturbations')
Y=np.array([[0,-1j],[1j,0]]);I=np.eye(2);Z=np.diag([1.,-1.]);X=np.array([[0.,1.],[1.,0.]])
rot=np.cos(float(t))*I-1j*np.sin(float(t))*Y
chi=float(mp.exp(-gamma))
rho=(I+Z)/2
for _ in range(n):rho=rot@((1+chi)*rho/2+(1-chi)*Y@rho@Y/2)@rot.conj().T
assert abs(np.trace(Z@rho).real-float(visibility*mp.cos(2*n*t)))<1e-14
assert abs(np.trace(X@rho).real-float(visibility*mp.sin(2*n*t)))<1e-14
# Same supplied normalized finite-ring mode, actual shift and actual read coupling.
mode=np.ones(4)/2;ringrho=np.outer(mode,mode)
shift=np.roll(np.eye(4),1,axis=0)
proj0=(I+Z)/2;proj1=(I-Z)/2
walkshift=np.kron(shift,proj0)+np.kron(shift.T,proj1)
joint=np.kron(ringrho,rho)
assert np.linalg.norm(walkshift@joint@walkshift.conj().T-joint)<1e-14
eta=(I+float(v)*Z)/2
readU=np.kron(proj0,I)+np.kron(proj1,X)
hadamard=(X+Z)/np.sqrt(2)
for axis,basis in [(Z,I),(X,hadamard)]:
    readjoint=readU@np.kron(basis@rho@basis.conj().T,eta)@readU.conj().T
    measured=np.trace(np.kron(I,Z)@readjoint).real
    assert abs(measured-float(v)*np.trace(axis@rho).real)<1e-14
print('PASS: finite-ring zero mode and actual mixed-memory X/Z records')

# Retained table: explicitly normalized truncated Gaussian on [-pi,pi].
for center in [0,.2,.5,1.]:
    row=[]
    for sd in [.01,.05,.1,.2]:
        weight=lambda k: np.exp(-(k-center)**2/(2*sd*sd))
        norm=quad(weight,-np.pi,np.pi,points=[center],epsabs=1e-11)[0]
        ev=quad(lambda k: np.arccos(np.cos(.2)*np.cos(k))*weight(k),-np.pi,np.pi,points=[center],epsabs=1e-11)[0]/norm
        ek=quad(lambda k: k*weight(k),-np.pi,np.pi,points=[center],epsabs=1e-11)[0]/norm
        value=np.sqrt(ev*ev-.2/np.tan(.2)*ek*ek)/.2-1
        row.append(f'{value:+.4f}')
    print('bias table',center,*row)
print('PASS: finite window, actual coin iteration, finite read budget and retained table')
