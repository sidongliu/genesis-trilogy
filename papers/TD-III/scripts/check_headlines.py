"""Short rechecks only; no historical Monte Carlo replay or new science."""
from pathlib import Path
import importlib.util
import json
from fractions import Fraction as F

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('retained_maintenance',here/'maintenance/checks.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result={'positive_drift_repair':module.subject()}
p,z,u,w=F(9,50),F(41,50),F(40,41),F(1,10)
loss=lambda k:(1-u**k)/2
K=5
rate=(w+sum(z**j*loss(j) for j in range(1,K)))/sum(z**j for j in range(K))
assert rate==F(2089311,43698622)
value={K:w}
for k in range(K-1,0,-1):
    value[k]=loss(k)-rate+p*w+z*value[k+1]
    assert value[k]<w
assert -rate+p*w+z*value[1]==0
assert loss(K)>rate
result['adaptive_reference']={'exact_rate':str(rate),'decimal':float(rate),'threshold':K}
result['scope']='Retained 65-digit interval repair equations and exact rational Bellman certificate rerun; no long scans.'
(here/'headline_output.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
