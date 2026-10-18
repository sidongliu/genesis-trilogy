"""Operator-level checks, separate from trajectory/covariance quadrature.

An effective oscillator realizes a specified vacuum Q variance. This checks
the detector record and conditional parity, not a finite-mode approximation
to the complete gravitational apparatus.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm
import sympy as sp

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'RESULTS.json').read_text())

def symbolic():
    a,b,g,u,k,ld,r,dz=sp.symbols('a b g u k L R dz',real=True)
    speed=(b*u*u+2*a*u-g)/(2*ld*r)
    f=dz**2/(4*speed**2)
    da=k*u*f*speed; db=-k*f*speed; dg=k*u*u*f*speed
    dc=sp.factor(2*a*da+db*g+b*dg)
    assert sp.simplify(dc-k*ld*r*dz**2/2)==0
    assert sp.simplify(-dc/(2*r)+k*ld*dz**2/4)==0
    p,amp,T=sp.symbols('x A T',real=True,positive=True)
    exact=sp.integrate((12*amp*p*(1-p*p)**2/T)**2,(p,-1,1))*T/8
    assert sp.simplify(exact-512*amp**2/(385*T))==0
    return dict(invariant_derivative=str(dc),clock_source_energy=str(exact),residuals_zero=True)

def matrices():
    rows=[]
    physical=[r for r in data['driven'] if r['kappa']==.05]
    for n in [16,24,32]:
        a=np.diag(np.sqrt(np.arange(1,n)),1)
        q=a+a.T; number=a.T@a; vacuum=np.eye(n)[0]
        parity=np.diag((-1.)**np.arange(n))
        for row in physical:
            k=row['k']; qsensor=np.sqrt(k)*q
            plus=expm(1j*qsensor)@vacuum; minus=expm(-1j*qsensor)@vacuum
            states=[(plus+minus)/2,(plus-minus)/(2j)]
            probabilities=[float(np.vdot(s,s).real) for s in states]
            assert abs(probabilities[1]-row['flip_probability'])<2e-11
            conditioned=[]
            energy_before=energy_after=0.
            lam=.2
            # Reuse this effective mode. Do NOT reset it after the sensor read.
            disp=expm(-1j*lam*q)
            for bit,s in enumerate(states):
                p=probabilities[bit]; sigma=np.outer(s,s.conj())/p
                assert np.linalg.norm(parity@sigma@parity-sigma)<2e-14
                qmean=np.trace(sigma@q).real
                assert abs(qmean)<1e-13
                qsquare=np.trace(sigma@q@q).real
                population=.9 if bit==0 else .5
                moved=disp@sigma@disp.conj().T
                before=np.trace(sigma@number).real
                after=np.trace(((1-population)*sigma+population*moved)@number).real
                energy_before+=p*before; energy_after+=p*after
                conditioned.append(dict(bit=bit,probability=p,quadrature_mean=float(qmean),
                    quadrature_variance=float(qsquare),next_population=population))
            predicted=lam**2*(.9-.4*probabilities[1])
            residual=abs(energy_after-energy_before-predicted)
            assert residual<2e-9
            rows.append(dict(cutoff=n,r=row['r'],conditioned=conditioned,
                probability_residual=abs(probabilities[1]-row['flip_probability']),
                same_mode_source_energy_increment=float(energy_after-energy_before),
                predicted_increment=predicted,energy_residual=residual,
                same_mode_reset=False))
    return rows

out=dict(symbolic=symbolic(),matrix=matrices(),
    independence='Same root informed checks; no independent-model audit.')
(HERE/'OPERATORS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
