"""Finite linear force ramps stay within the certified displacement tolerance."""
from pathlib import Path
import json
import numpy as np
from checks import K, block, DT, plant

HERE=Path(__file__).resolve().parent;p=plant()
tau=5e-6/(2*p['U']);x=K*tau
# (expm1(x)/x-1)/x, evaluated by an absolutely convergent finite series.
def s(x):
    out=np.full_like(x,.5);term=out.copy()
    for n in range(1,14):
        term*=x/(n+2);out+=term
    return out
front=np.exp(-K*DT)*tau*s(x)
back=tau*s(-x)
rect=-np.expm1(-K*DT)/K
fr=rect-front-back
a=block(4)
alpha=float(np.sum(abs(a)**2*fr))/p['norm2']
change=p['U']*(p['alpha']-alpha)
assert 0<change<5e-6
result=dict(ramp_duration=tau,max_force_slope=p['U']/tau,
            alpha_rectangular=p['alpha'],alpha_ramped=alpha,
            displacement_change=change,
            certified_change_bound=5e-6,remaining_amplitude_allowance=5e-6,
            work='Actual ramp work is -u integral f_prime(s) B^T X_s ds; table gives rectangular work only.',
            scope='Known envelope, K, clock and calibrated amplitude supplied; force-device total energy uncomputed.')
(HERE/'RAMPS.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
