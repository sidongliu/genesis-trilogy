"""Exact rerouting/formation checks and independent CPTP training-loss stress check."""
from fractions import Fraction as F
from itertools import combinations
from math import comb, sqrt
import json, random
from pathlib import Path
def qm(m):
    return sum(F(comb(m,k))*F(1,10)**k*F(9,10)**(m-k)*
               (1 if 2*k>m else F(1,2) if 2*k==m else 0) for k in range(m+1))
def loss(m): return F(1,20)+F(9,10)*qm(m)
edges=list(combinations(range(4),2))
polys={name:[F(0)]*7 for name in ['direct','path']}
for mask in range(64):
    live=[ed for j,ed in enumerate(edges) if mask>>j&1]
    erased=6-len(live)
    conn={0}
    while True:
        updated=conn|{v for u,v in live if u in conn}|{u for u,v in live if v in conn}
        if updated==conn:break
        conn=updated
    counts=dict(direct=sum(0 in ed for ed in live),path=len(conn)-1)
    for name,m in counts.items():
        for k in range(len(live)+1):
            polys[name][erased+k]+=loss(m)*(-1)**k*comb(len(live),k)
for q in polys.values():q[0]-=loss(3)
assert polys['direct']==[F(0),F(243,1250),F(-243,1250),F(531,1250),F(0),F(0),F(0)]
assert polys['path']==[F(0),F(0),F(0),F(774,1250),F(243,1250),F(-972,1250),F(486,1250)]
assert F(1,2)-loss(3)==F(531,1250)
def formation(alpha,E=111,h=F(1,10)):
    fo,wo=[1/alpha],[F(0)]
    for e in range(1,E):
        fo.append(1+alpha*wo[-1]+(1-alpha)*fo[-1])
        wo.append((wo[-1]-1-h*fo[-1])/(1-h))
    W0=1-wo[-1]
    W=[W0+x for x in wo]+[F(0)]
    G=[W0+x for x in fo]+[F(0)]
    for e in range(E):
        assert W[e]==1+(1-h)*W[e+1]+h*G[e+1]
        e0=max(0,e-1)
        assert G[e]==1+alpha*W[e0]+(1-alpha)*G[e0]
    return dict(mean=float(G[0]),exact=str(G[0]),verified_first_step_equations=2*E)
times=dict(natural=formation(F(9,200)),all_repair=formation(F(9,10)))
assert abs(times['all_repair']['mean']-139.59375)<1e-12
assert abs(times['natural']['mean']-68994.56750217099)<1e-8
def mul(a,b):return [[sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
def unitary(rng):
    a,b,c,d=[rng.gauss(0,1) for _ in range(4)]
    norm=sqrt(a*a+b*b+c*c+d*d)
    a,b,c,d=[x/norm for x in [a,b,c,d]]
    return [[complex(a,b),complex(c,d)],[complex(-c,d),complex(a,-b)]]
rng=random.Random(63121)
max_violation=-1
max_overlap_sum=0
for _ in range(2000):
    gamma,r=rng.random(),rng.random()
    pre,post=unitary(rng),unitary(rng)
    Ks=[mul(post,mul([[1,0],[0,sqrt(1-gamma)]],pre)),
        mul(post,mul([[0,sqrt(gamma)],[0,0]],pre))]
    fi=sum(abs(K[0][0]+K[1][1])**2 for K in Ks)/4
    fz=sum(abs(K[0][0]-K[1][1])**2 for K in Ks)/4
    value=(1+r)*fi/2+(1-r)*fz/2
    max_overlap_sum=max(max_overlap_sum,fi+fz)
    max_violation=max(max_violation,value-(1+r)/2)
assert max_overlap_sum<=1+1e-12 and max_violation<=1e-12
out=dict(rerouting_coefficients={name:[str(x) for x in q] for name,q in polys.items()},
         formation=times,training_bound_random_CPTP=dict(cases=2000,max_overlap_sum=max_overlap_sum,
         max_violation=max_violation,scope='Illustrative numerical stress check; analytical Choi proof is universal.'))
Path(__file__).with_name('check_output.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
