"""Check the weak-contact expansion on the inherited two backgrounds."""
from pathlib import Path
import json
from checks import initial,evolve,thermal_k,fractional_k
import numpy as np
HERE=Path(__file__).resolve().parent
base=[thermal_k(initial(r)[1]**2+initial(r)[2]*initial(r)[3],1.)[0] for r in [.5,.9]]
leading=base[1]-base[0]
rows=[]
for eps in [.5,.25,.125,.0625,.03125]:
    probs=[]
    for r in [.5,.9]:
        sol=evolve(initial(r),.05,eps)
        k=fractional_k(sol,eps,320)
        probs.append(float(-np.expm1(-2*k)/2))
    gap=probs[1]-probs[0]
    assert gap>0
    rows.append(dict(amplitude=eps,record_gap=gap,
        scaled_gap=gap/eps**2,leading_variance_gap=leading,
        clock_source_energy=512*eps**2/(385*8)))
assert abs(rows[-1]['scaled_gap']/leading-1)<.001
(HERE/'WEAK.json').write_text(json.dumps(dict(rows=rows,scope='Numerical asymptotic check, not a uniform interval certificate.'),indent=2)+'\n')
print(json.dumps(rows,indent=2))
