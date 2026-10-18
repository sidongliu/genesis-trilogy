"""One classical field trajectory: history, paid reads, bounded force, work.

All units are nondimensional; task reading charges are not heat.
This is root informed development, not a second-model review.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
L=32; MU=.1; DT=.5; READ_NOISE=.001; D=.15
ELLS=[2,4]; COSTS=[.001,.014]
wave=2*np.pi*np.fft.fftfreq(L)
K=MU+4*np.sin(wave[:,None]/2)**2+4*np.sin(wave[None,:]/2)**2

def block(ell):
    x=np.zeros((L,L)); x[:ell,:ell]=1/ell**2
    return np.fft.fft2(x,norm='ortho')

def covariance(a,b,t=0):
    return float(np.sum((a.conj()*b).real*np.exp(-K*t)/K))

def phi(z):return np.exp(-z*z/2)/np.sqrt(2*np.pi)

def h(m,tau):
    z=np.abs(m)/tau
    return 2*tau*phi(z)-2*np.abs(m)*ndtr(-z)

def benefit(m):return 2*D*np.maximum(np.abs(m)-D/2,0)

def meanbenefit(m,tau):
    if tau==0:return benefit(m)
    x=(np.asarray(m)-D/2)/tau; y=(-np.asarray(m)-D/2)/tau
    return 2*D*tau*(phi(x)+x*ndtr(x)+phi(y)+y*ndtr(y))

def plant():
    a=block(4); norm2=1/16; v=covariance(a,a)
    VR=v+READ_NOISE; Cfr=covariance(a,a,2*DT); C0r=covariance(a,a,DT)
    alpha=float(np.sum(abs(a)**2*(-np.expm1(-K*DT))/K))/norm2
    base=dict(v=v,VR=VR,Cfr=Cfr,C0r=C0r,norm2=norm2,alpha=alpha,
              U=D/alpha,sd=Cfr/np.sqrt(VR),past_gain=Cfr/VR)
    ports=[]
    for ell,cost in zip(ELLS,COSTS):
        z=block(ell); Vz=covariance(z,z)+READ_NOISE
        Cz=covariance(a,z,DT); C0z=covariance(a,z)
        vz=Vz-Cz*Cz/VR
        kf=Cz-Cfr*Cz/VR; k0=C0z-C0r*Cz/VR
        q=kf*kf/vz
        ports.append(dict(ell=ell,cost=cost,Vz=Vz,Cz=Cz,C0z=C0z,
                          conditional_variance=vz,kf=kf,k0=k0,q=q,tau=np.sqrt(q)))
    base['ports']=ports
    return base

def run():
    p=plant(); sd=p['sd']; U=p['U']; a=p['alpha']; ports=p['ports']
    score=lambda m,j:meanbenefit(m,ports[j]['tau'])-benefit(m)-ports[j]['cost']
    # The more informative port costs more; both have positive selection intervals.
    cross=brentq(lambda m:score(m,1)-score(m,0),0,1)
    stop=brentq(lambda m:score(m,0),0,1)
    assert 0<cross<stop and score(0,1)>score(0,0)>0
    density=lambda m:2*phi(m/sd)/sd
    probability=[quad(density,lo,hi,epsabs=1e-13)[0]
                 for lo,hi in [(0,cross),(cross,stop),(stop,np.inf)]]
    gain=quad(lambda m:score(m,1)*density(m),0,cross,epsabs=1e-13)[0]
    gain+=quad(lambda m:score(m,0)*density(m),cross,stop,epsabs=1e-13)[0]
    no_read=p['v']-meanbenefit(0,sd)
    fixed=[no_read]+[p['v']-meanbenefit(0,np.sqrt(sd*sd+t['q']))+t['cost'] for t in ports]
    adaptive=no_read-gain
    # Charge counts and physical squared terminal observable are different outputs.
    readcharge=probability[0]*ports[1]['cost']+probability[1]*ports[0]['cost']
    physical_loss=adaptive-readcharge

    def meanwork(m,j):
        difference=m*(1-p['C0r']/p['Cfr'])
        if j<0:
            activation=float(m>D/2)
            term=-U*difference*activation
        else:
            t=ports[j]; tau=t['tau']
            pos=ndtr((m-D/2)/tau); neg=ndtr((-m-D/2)/tau)
            activation=pos+neg
            term=-U*(difference*(pos-neg)+(1-t['k0']/t['kf'])*tau*
                     (phi((m-D/2)/tau)+phi((-m-D/2)/tau)))
        return (term+a*U*U*activation)/p['norm2']

    work=sum(quad(lambda m:meanwork(m,j)*density(m),lo,hi,epsabs=1e-11,
                  points=[D/2] if lo<D/2<hi else None)[0]
             for lo,hi,j in [(0,cross,1),(cross,stop,0),(stop,np.inf,-1)])
    work_fixed=[quad(lambda m:meanwork(m,j)*density(m),0,D/2,epsabs=1e-11)[0]+
                quad(lambda m:meanwork(m,j)*density(m),D/2,np.inf,epsabs=1e-11)[0]
                for j in [-1,0,1]]
    erasure=[p['v']]+[p['v']-meanbenefit(0,t['Cz']/np.sqrt(t['Vz']))+t['cost'] for t in ports]

    # Orthogonal finite-precision observation errors give a robust *risk* bound.
    # Histogram threshold approximation plus finite record ADCs checked separately.
    roots=dict(coarse_to_fine_mean=cross,fine_to_no_read_mean=stop,
               coarse_to_fine_record=cross/p['past_gain'],
               fine_to_no_read_record=stop/p['past_gain'])
    maxres=0
    for m in np.linspace(-.8,.8,161):
        for t in ports:
            integral=quad(lambda z:benefit(m+t['tau']*z)*phi(z),-12,12,
                          points=[q for q in [(-D/2-m)/t['tau'],(D/2-m)/t['tau']] if abs(q)<12],
                          epsabs=1e-12)[0]
            maxres=max(maxres,abs(integral-meanbenefit(m,t['tau'])))
    assert maxres<2e-12
    result=dict(model=dict(L=L,mu=MU,dt=DT,read_noise=READ_NOISE,
                           displacement=D,reading_prices=COSTS,price_units='terminal square-loss, not energy'),
                plant=p,thresholds=roots,selection_probabilities=dict(coarse=probability[0],fine=probability[1],none=probability[2]),
                net_risks=dict(no_read=fixed[0],always_fine=fixed[1],always_coarse=fixed[2],
                               history_selected=adaptive,best_fixed=min(fixed),history_erased_best=min(erasure)),
                physical_terminal_loss=physical_loss,expected_read_charge=readcharge,
                reads_per_run=sum(probability[:2]),
                switching_work=dict(history_selected=work,none=work_fixed[0],fine=work_fixed[1],coarse=work_fixed[2],units='kBT of supplied classical bath; excludes reader'),
                residuals=dict(absolute_normal_mean=maxres))
    (HERE/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
