"""Exact rational reconstruction of the finite diagnosis and compression claims."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
e,c=F(1,10),F(1,20)
def likelihood(i,a,y):
    true=-1 if i==a else 1
    return 1-e if y==true else e
def branches(p,a):
    for y in [-1,1]:
        unnorm=[p[i]*likelihood(i,a,y) for i in range(3)]
        q=sum(unnorm)
        yield q,tuple(x/q for x in unnorm)
def optimal(p,n):
    stop=1-max(p)
    if not n:return stop
    return min(stop,*(c+sum(q*optimal(b,n-1) for q,b in branches(p,a)) for a in [1,2]))
def fixed(p,seq):
    if not seq:return 1-max(p)
    return c+sum(q*fixed(b,seq[1:]) for q,b in branches(p,seq[0]))
p=(F(1,3),)*3
value=optimal(p,2)
lists={str(seq):fixed(p,seq) for n in range(3) for seq in product([1,2],repeat=n)}
assert value==F(29,120)
assert min(lists.values())==F(13,50)
post=[next(b for q,b in branches(p,a) if b[a]==F(9,11)) for a in [1,2]]
mixture=tuple(sum(b[i] for b in post)/2 for i in range(3))
full=sum(1-max(b) for b in post)/2
compressed=1-max(mixture)
assert full==F(2,11) and compressed==F(6,11)
out=dict(adaptive_risk=str(value),fixed_list_risks={k:str(v) for k,v in lists.items()},
         compression=dict(posteriors=[[str(x) for x in b] for b in post],
                          mixed=[str(x) for x in mixture],full_failure=str(full),
                          compressed_failure=str(compressed),penalty=str(compressed-full)),
         routine_recurrent_bound_100=float(F(1,4)+F(3,4)*F(9,10)**100),
         finite_gate_upper=float(value+F(6,10000)*(1+2*c)))
Path(__file__).with_name('check_output.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
