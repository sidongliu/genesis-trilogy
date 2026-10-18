"""Alternative time-domain current response and spatial stress integration.

Does not import check_contact.py. Discretizations check a stated continuum
identity; they are not an operator UV or finite-resource convergence proof.
"""
from pathlib import Path
import json, math
import numpy as np
from scipy.signal import fftconvolve
from scipy.linalg import expm

HERE=Path(__file__).resolve().parent
gamma=1/(2*math.pi)

def continuum(dt=.01,T=80,A=1.3):
    n=round(T/dt);dt=T/n;a=.2;I=10.;J=20.;k=1.;K=.1
    tt=np.arange(n+1)*dt
    G=gamma*np.exp(-tt*tt/(4*a*a))/(math.sqrt(math.pi)*a)
    # Implicit trapezoid for (theta,y,v,w), including the current history.
    L=np.array([[0,0,1,0],[0,0,0,1],[-k/I,k/I,-dt*G[0]/(2*I),0],
                [k/J,-(k+K)/J,0,0.]])
    B=np.eye(4)-dt*L/2
    Bi=np.linalg.inv(B)
    z=np.zeros((n+1,4));z[0,1]=A;q=np.zeros(n+1)
    for j in range(1,n+1):
        history=dt*(np.dot(G[1:j],z[j-1:0:-1,2])+.5*G[j]*z[0,2])
        prev=z[j-1];dp=np.array([prev[2],prev[3],(-k*(prev[0]-prev[1])-q[j-1])/I,
                              (-k*(prev[1]-prev[0])-K*prev[1])/J])
        rhs=prev+dt*dp/2;rhs[2]-=dt*history/(2*I)
        z[j]=Bi@rhs;q[j]=history+.5*dt*G[0]*z[j,2]
    v=z[:,2].copy();v[[0,-1]]*=.5
    # Spatial integration is independent of the mechanical-energy difference.
    nf=round(10*a/dt);xx=np.arange(-nf,nf+1)*dt
    f=np.exp(-xx*xx/(2*a*a))/(math.sqrt(2*math.pi)*a)
    h=fftconvolve(v[::-1],f)*dt
    x=np.arange(len(h))*dt-nf*dt
    Efield=gamma*np.trapezoid(h*h,x)
    Em=.5*I*z[-1,2]**2+.5*J*z[-1,3]**2+.5*k*(z[-1,0]-z[-1,1])**2+.5*K*z[-1,1]**2
    # x>2 is a deliberately explicit far-side cutoff; Gaussian tails remain.
    out=x>2
    Eout=gamma*np.trapezoid(h[out]**2,x[out])
    return dict(dt=dt,time=T,A=A,final_theta=z[-1,0],final_y=z[-1,1],
        final_mechanical_energy=Em,spatial_field_excess=Efield,far_side_x_greater_2=Eout,
        energy_residual=Em+Efield-.55*A*A,profile_integral=float(np.trapezoid(f,xx)),
        time8_theta=float(z[round(8/dt),0]),max_velocity=float(np.max(abs(z[:,2]))))

def covariance_audit():
    # New three-mode regulator, assembled directly as completed squares.
    om=np.array([.3,.9,1.8]);cc=np.array([.05,.12,.22]);mass=np.r_[10.,20.,np.ones(3)]
    K=np.zeros((5,5));K[0,0]=1+np.sum(cc**2/om**2);K[0,1]=K[1,0]=-1
    K[1,1]=1.1;K[0,2:]=K[2:,0]=-cc;K[2:,2:]=np.diag(om**2)
    G=np.zeros((10,10));G[:5,:5]=K;G[5:,5:]=np.diag(1/mass)
    O=np.zeros((10,10));O[:5,5:]=np.eye(5);O[5:,:5]=-np.eye(5)
    S=expm(O@G*13.7)
    # A product canonical Gaussian is deliberately not an interacting Gibbs reset.
    V=np.zeros((10,10));V[:5,:5]=np.diag([.3,.4,1/(2*om[0]),1/(2*om[1]),1/(2*om[2])])
    V[5:,5:]=np.diag([1/(4*.3),1/(4*.4),om[0]/2,om[1]/2,om[2]/2])
    Vp=S@V@S.T
    energy=.5*np.trace(G@V);after=.5*np.trace(G@Vp)
    uncertainty=np.linalg.eigvalsh(Vp+1j*O/2)
    return dict(positive_H_minimum_eigenvalue=float(np.min(np.linalg.eigvalsh(G))),
        symplectic_residual=float(np.max(abs(S@O@S.T-O))),
        covariance_energy_residual=float(after-energy),
        uncertainty_minimum=float(min(uncertainty)),
        evolved_theta_field_covariance=float(np.max(abs(Vp[0,2:5]))),
        reference_assumption='closed symplectic map; no independent-platform review')

if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    rows=[continuum(dt) for dt in [.02,.01,.005]]
    cov=covariance_audit()
    assert abs(rows[-1]['energy_residual'])<2e-6
    assert cov['symplectic_residual']<1e-11 and abs(cov['covariance_energy_residual'])<1e-11
    assert cov['uncertainty_minimum']>-1e-11
    result=dict(continuum=rows,quantum_covariance=cov,
        interpretation='independent numerical representations by the same informed root; not a continuum channel certificate')
    (HERE/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
