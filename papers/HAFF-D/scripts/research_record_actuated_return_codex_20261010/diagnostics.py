"""Audit retained trajectory diagnostics and late record window, not halt."""
from pathlib import Path
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    rows=[]
    with np.load(HERE/'trajectory_lam0.2_chi0.05.npz') as data:
        for name in ['low','high']:
            a=data[name]
            late=a[a[:,0]>=60]
            rows.append(dict(branch=name,record_range_60_100=float(np.ptp(late[:,1])),
                record_flow_integral_60_100=float(np.trapezoid(late[:,18],late[:,0])),
                final_clock_energy=float(a[-1,19]),clock_energy_change=float(a[-1,19]-a[0,19]),
                maximum_clock_change=float(max(abs(a[:,19]-a[0,19]))),
                minimum_core_margin=float(min(a[:,15])),minimum_exterior=float(min(a[:,16])),
                minimum_mass=float(min(a[:,4]))))
        difference=data['high']-data['low']
        rows.append(dict(maximum_power_difference_after_60=float(max(abs(difference[data['high'][:,0]>=60,5])))))
    slope=-30/(1.95*2.05)
    accel=[]
    for delta in [-.1,.1]:
        bm=math.sqrt(2.05**2-delta)
        accel.append(-slope*bm*(bm-.1)/10-3)
    gprod=math.prod(math.pi/160*math.sqrt(j*(33-j)) for j in [1,2,3])
    coeff=.8*gprod**2*.2*(accel[1]-accel[0])/(6*math.factorial(3)*math.factorial(2)*6)
    sourcecoeff=-2/(2*math.pi)*.5*.05*(.5+.5)*coeff/(10**2*20*10*11*12)
    result=dict(actual_initial_accelerations=accel,delta_acceleration=accel[1]-accel[0],
        leading_record_t9_coefficient=coeff,leading_proper_power_t13_coefficient=sourcecoeff,
        record_windows=rows,scope='Sampled finite window and analytic leading coefficient; no permanent halt or certified global interval')
    assert coeff != 0 and sourcecoeff != 0
    (HERE/'DIAGNOSTICS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
