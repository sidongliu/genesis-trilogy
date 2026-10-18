"""Root self-review in other representations; not cross-model certification."""
from pathlib import Path
import json, math
import numpy as np
import sympy as sp
from scipy.linalg import expm,eigh
from scipy.integrate import solve_ivp
from scipy.stats import binom
HERE=Path(__file__).resolve().parent

# Direct coordinate geometry, rather than the junction algebra in the first script.
v,x,L,k=sp.symbols('v x L k',positive=True)
C=sp.Function('C')(v);f=(x*x-C)/L**2
g=sp.Matrix([[-f,1],[1,0]]);gi=g.inv();coords=[v,x]
G=[[[sp.simplify(sum(gi[a,d]*(sp.diff(g[d,b],coords[c])+sp.diff(g[d,c],coords[b])-sp.diff(g[b,c],coords[d]))/2 for d in range(2))) for c in range(2)] for b in range(2)] for a in range(2)]
box=sum(gi[a,b]*(-G[1][a][b]) for a in range(2) for b in range(2))
Evv=sp.simplify(g[0,0]*box+G[1][0][0]-g[0,0]*x/L**2)
assert sp.simplify(Evv-sp.diff(C,v)/(2*L**2))==0
b,w,acc,Cv=sp.symbols('b w acc Cv',real=True)
vd=1/(b-w);bd=(w*acc+x*w/L**2-Cv*vd/(2*L**2))/b
av=-vd*vd*(bd-acc)+x*vd*vd/L**2
ax=acc+(f*x/L**2+sp.diff(C,v)/(2*L**2))*vd*vd-2*x*vd*w/L**2
K=sp.factor((-w*av+vd*ax).subs({C:x*x-L**2*(b*b-w*w),sp.diff(C,v):Cv}))
assert sp.simplify(K-(acc+x/L**2+Cv*vd*vd/(2*L**2))/b)==0

# Invariant barriers: these prove globality of the source/clock sector only.
R,a,h=sp.symbols('R a h',positive=True)
d=sp.symbols('d',positive=True)
dp=(h-R*d)/a-d*d/2;rd=R*d
upper=sp.factor((dp+2*h*rd/R**2).subs(d,2*h/R))
lower=sp.factor((dp+h*rd/(2*R**2)).subs(d,h/(2*R)))
assert sp.simplify(upper-(-h/a+2*h*h/R**2))==0
assert sp.simplify(lower-(h/(2*a)+h*h/(8*R**2)))==0

I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex)
Z=np.diag([1,-1]);n=(I-Z)/2;sm=np.array([[0,1],[0,0]],complex)
def embed(A,j,N):
    out=np.array([[1.]],complex)
    for z in range(N):out=np.kron(out,A if z==j else I)
    return out
def fermion(j,N):
    out=np.array([[1.]],complex)
    for z in range(N):out=np.kron(out,Z if z<j else sm if z==j else I)
    return out
N=4;gap=.1;hop=.01;beta=np.log(9)/gap
H=sum(gap*embed(n,j,N) for j in range(N))+sum(hop*(embed(sm,j,N).conj().T@embed(sm,j+1,N)+embed(sm,j+1,N).conj().T@embed(sm,j,N)) for j in range(N-1))
Hb=sum(gap*embed(n,j,N-1) for j in range(N-1))+sum(hop*(embed(sm,j,N-1).conj().T@embed(sm,j+1,N-1)+embed(sm,j+1,N-1).conj().T@embed(sm,j,N-1)) for j in range(N-2))
tau=expm(-beta*Hb);tau/=np.trace(tau)
hs=np.diag(np.full(N,gap))+np.diag(np.full(N-1,hop),1)+np.diag(np.full(N-1,hop),-1)
res=[]
for t in [1,100,191.58529851,500]:
    U=expm(-1j*H*t);u=expm(-1j*hs*t);alpha=u[0,0]
    nb=np.array([[np.trace(tau@fermion(j,N-1).conj().T@fermion(l,N-1)) for l in range(N-1)] for j in range(N-1)])
    base=abs(alpha)**2*.1+(u[0,1:]@nb@u[0,1:].conj()).real
    mx=0
    for rho in [np.diag([1.,0]),np.diag([0.,1]),np.array([[.5,.5],[.5,.5]]),np.array([[.5,-.5j],[.5j,.5]])]:
        out=U@np.kron(rho,tau)@U.conj().T
        reduced=np.trace(out.reshape(2,8,2,8),axis1=1,axis2=3)
        pop=abs(alpha)**2*(rho[1,1].real-.1)+base
        pred=np.array([[1-pop,alpha.conjugate()*rho[0,1]],[alpha*rho[1,0],pop]])
        mx=max(mx,float(np.linalg.norm(reduced-pred)))
    assert mx<1e-12
    res.append(dict(time=t,channel_matrix_residual=mx))

# A complete finite Hamiltonian, battery + idle clock + always-on outlet.
m=16;r=1;J=.05;smallg=1e-5;levels=5;Q=1
HD=np.diag([0,gap]);HB=np.diag(np.arange(levels)*gap)
H0=np.kron(HD,np.eye(levels))+np.kron(I,HB)
V=np.zeros((2*levels,2*levels),complex)
for dat in range(2):
    for battery in range(levels):
        charge=dat+battery
        if 1<=charge<=levels-1:V[(1-dat)*levels+charge-(1-dat),dat*levels+battery]=1
        else:V[dat*levels+battery,dat*levels+battery]=1
assert np.linalg.norm(V.conj().T@V-np.eye(2*levels))<1e-12
clock=np.zeros((m+1,m+1),complex)
hist=np.zeros(((m+1)*2*levels,(m+1)*2*levels),complex)
for j in range(1,m+1):
    edge=J*np.sqrt(j*(m-j+1));clock[j,j-1]=clock[j-1,j]=edge
    op=V if j<=r else np.eye(2*levels)
    hist[j*2*levels:(j+1)*2*levels,(j-1)*2*levels:j*2*levels]=edge*op
    hist[(j-1)*2*levels:j*2*levels,j*2*levels:(j+1)*2*levels]=edge*op.conj().T
bare=np.kron(np.eye(m+1),H0)+J*m*np.eye(hist.shape[0])
hist+=bare
outlet=smallg*(np.kron(np.kron(sm.conj().T,np.eye(levels)),sm)+np.kron(np.kron(sm,np.eye(levels)),sm.conj().T))
Ht=np.kron(hist,I)+np.kron(np.eye(hist.shape[0]),gap*n)+np.kron(np.eye(m+1),outlet)+smallg*np.eye(hist.shape[0]*2)
Hfree=np.kron(np.kron(clock,np.eye(2*levels))+bare,I)+np.kron(np.eye(hist.shape[0]),gap*n)+np.kron(np.eye(m+1),outlet)+smallg*np.eye(hist.shape[0]*2)
ee,ev=eigh(Ht);ef,vf=eigh(Hfree)
assert ee.min()>-1e-12
battery=np.zeros(levels);battery[1:4]=np.sqrt(.5)*np.sin(np.pi*np.arange(1,4)/4)
# Columns are retained body/reference and bath purification labels.
initial=np.zeros((Ht.shape[0],4),complex)
for data in range(2):
    for bb in range(levels):
        for bath in range(2):initial[(data*levels+bb)*2+bath,2*data+bath]=battery[bb]*np.sqrt([.9,.1][bath]/2)
def evolve(eig,U,t,psi):return U@(np.exp(-1j*eig*t)[:,None]*(U.conj().T@psi))
T=np.pi/(2*J);p0=.9;t0=np.arcsin(np.sqrt(p0))/J
ck=evolve(*eigh(clock+J*m*np.eye(m+1)),t0,np.eye(m+1)[:,0,None])[:,0]
core=evolve(*eigh(H0),t0,V@initial[:2*levels*2].reshape(2*levels,2,4).transpose(0,1,2).reshape(2*levels,8)).reshape(2*levels,2,4)
# The free bath phase is also retained.
core*=np.exp(-1j*gap*np.arange(2)*t0)[None,:,None]
ideal0=np.einsum('c,dbf->cdbf',ck,core).reshape(Ht.shape[0],4)
actual=evolve(ee,ev,T,initial);ideal=evolve(ef,vf,T-t0,ideal0)
overlap=abs(np.vdot(actual,ideal));dist=np.sqrt(max(0,1-overlap*overlap))
P0=binom.cdf(r,m,p0);edges=J*np.sqrt(m)
certificate=smallg*t0+2*np.sqrt(P0)+4*edges*(T-t0)*np.sqrt(P0)
assert dist<=certificate+2e-12
energy_def=abs(np.vdot(actual,Ht@actual).real-np.vdot(initial,Ht@initial).real)
assert energy_def<1e-11

# A walk-series finite-lead error, not a claim about global thermal states.
first=257;z=40
tail_bound=2*np.exp(first*np.log(z)-math.lgamma(first+1))/(1-z/(first+1))

# Re-solve in proper time, carrying C rather than enforcing the mass junction.
# Different variables/integrator from the eta-time, junction-enforced run.
primary=json.loads((HERE/'RADIATING.json').read_text())
kap=.01;central=1.;phi0=3.;mass0=10.;stiffness=100.;cp0=5.1975;cm0=4.7975
slope0=-3*10/(1.95*2.05);phistar=phi0-slope0/stiffness
rest=mass0-slope0*slope0/(2*stiffness)-2.34
aa=kap*central/(24*np.pi)
proper_checks=[]
for row in primary['thermal_runs']:
    qheat=row['q_charged_eta']
    def proper_rhs(t,y):
        phi,vel,energy,cm,delta,eta,phase,di=y
        mass=rest+.5*stiffness*(phi-phistar)**2+energy
        bp=np.sqrt(vel*vel+phi*phi-cp0);bn=np.sqrt(vel*vel+phi*phi-cm)
        rr=np.sqrt(cm);edot=rr/(bn-vel);rp=rr*delta
        power=rp/kap*edot*edot
        acc=(bp*power-stiffness*(phi-phistar)*bp*bn)/mass-phi
        return [vel,acc,-power,2*rr*rp*edot,
            ((kap*qheat-rp)/aa-delta*delta/2)*edot,edot,phi-phi0,delta*delta*edot]
    sol=solve_ivp(proper_rhs,[0,80],[phi0,0,2.34,cm0,kap*qheat/np.sqrt(cm0),0,0,0],
        method='LSODA',rtol=2e-10,atol=2e-12,max_step=.025)
    assert sol.success
    yy=sol.y[:,-1]
    residual=max(abs(yy[0]-row['Phi_end']),abs(yy[2]-row['core_energy_end']),
        abs(yy[5]-row['eta_end']),abs(yy[6]-row['sensor_integral']))
    assert residual<2e-7
    plus=np.ones(2)/np.sqrt(2)
    probe=expm(-1j*(.02*80*I+.02*yy[6]*Z))@plus
    prob=(1+np.vdot(probe,Y@probe).real)/2
    assert abs(prob-row['sensor_probability_Yplus'])<1e-9
    proper_checks.append(dict(q=qheat,other_variables_integrator_residual=residual,probe_probability=prob))

result=dict(coordinate_geometry=dict(Evv=str(Evv),K=str(K)),
    source_clock_barriers=dict(upper=str(upper),lower=str(lower)),
    finite_spin_channel=res,
    complete_small_clock_outlet=dict(clock_states=m+1,battery_levels=levels,outlet_bound=smallg,
        actual_joint_purification_distance=float(dist),certificate=float(certificate),total_energy_residual=float(energy_def)),
    proper_time_runs_and_quantum_probe=proper_checks,
    finite_lead_walk_vector_bound_256sites_until_gt20=tail_bound,
    scope='Root-informed self-review, other representations. No independent model audit and no microscopic null-CFT/thermal factory inferred.')
(HERE/'ADVERSARIAL.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
