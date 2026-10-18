"""Finite adaptive instrument witness; no claim of general tomography."""
import json
from pathlib import Path
import numpy as np

I=np.eye(2); X=np.array([[0.,1.],[1.,0.]])
rho=(I+X)/2
def evolve(r,dephase): return np.diag(np.diag(r)) if dephase else r
def instrument(r,history,y):
    # State-dependent Z outcome, followed by an outcome/history-controlled flip.
    a=.2 if sum(history)%2 else .8
    p=np.array([a,1-a]) if y==0 else np.array([1-a,a])
    k=np.diag(np.sqrt(p)); q=k@r@k
    return X@q@X if (sum(history)+y)%2 else q
def law(dephase,n):
    states={():rho}
    for _ in range(n):
        nxt={}
        for h,r in states.items():
            for y in (0,1): nxt[h+(y,)]=instrument(evolve(r,dephase),h,y)
        states=nxt
    return {h:float(np.trace(r)) for h,r in states.items()}
errors=[]
for n in range(1,8):
    p,q=law(False,n),law(True,n)
    errors.append(max(abs(p[h]-q[h]) for h in p))
    assert abs(sum(p.values())-1)<1e-12 and max(errors)<1e-12
xp=(I+X)/2
outside=[float(np.trace(xp@evolve(rho,d))) for d in (False,True)]
assert outside==[1.,.5]
out={'status':'pass','maximum_record_probability_errors_n1_to7':errors,
     'enlarged_permission_X_plus_probabilities':outside,
     'scope':'One adaptive qubit witness and outside-permission countercheck; general statement proved in text.'}
Path('CHECK_OUTPUT.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
