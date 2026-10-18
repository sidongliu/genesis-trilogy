"""Exact finite decision trees: policy receives records, never the fault label."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
STATES=((-1,1,1),(1,-1,1),(1,1,-1))
NAMES=('world','sensor','record_frame')
PORTS=('sensor','record_frame')

def likelihood(states,port,outcome,eps):
    axis=1 if port=='sensor' else 2
    return tuple(1-eps if x[axis]==outcome else eps for x in states)

def solver(states,eps,cost):
    @lru_cache(None)
    def solve(prior,budget):
        cause=max(range(len(prior)),key=lambda i:prior[i])
        error=1-prior[cause]
        best=dict(value=error,error=error,reads=F(0),operation='repair',
                  cause=cause,children={})
        if budget:
            for port in PORTS:
                val=cost;err=F(0);reads=F(1);children={}
                for y in (-1,1):
                    ls=likelihood(states,port,y,eps)
                    mass=tuple(p*l for p,l in zip(prior,ls))
                    py=sum(mass)
                    if not py:continue
                    post=tuple(x/py for x in mass)
                    child=solve(post,budget-1)
                    val+=py*child['value'];err+=py*child['error']
                    reads+=py*child['reads']
                    children[str(y)]=dict(prob=py,posterior=post,policy=child)
                if val<best['value']:
                    best=dict(value=val,error=err,reads=reads,operation=port,
                              cause=None,children=children)
        return best
    return solve

def fixed_risk(states,prior,eps,ports):
    error=F(0)
    for ys in product((-1,1),repeat=len(ports)):
        mass=list(prior)
        for port,y in zip(ports,ys):
            ls=likelihood(states,port,y,eps)
            mass=[p*l for p,l in zip(mass,ls)]
        error+=sum(mass)-max(mass)
    return error

def jsonable(x):
    if isinstance(x,F):return dict(exact=str(x),decimal=float(x))
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    return x

def main():
    prior=(F(1,3),)*3
    assert {a*b*c for a,b,c in STATES}=={-1}
    eps=F(1,10);c=F(1,20)
    policy=solver(STATES,eps,c)(prior,2)
    assert policy['value']==F(29,120)
    assert policy['error']==F(4,25)
    assert policy['reads']==F(49,30)
    assert policy['children']['-1']['policy']['operation']=='repair'
    assert policy['children']['1']['policy']['operation']=='record_frame'
    fixed=[]
    for n in range(3):
        for ports in product(PORTS,repeat=n):
            er=fixed_risk(STATES,prior,eps,ports)
            fixed.append(dict(ports=ports,error=er,reads=n,value=er+c*n))
    bestfixed=min(r['value'] for r in fixed)
    assert bestfixed==F(13,50)
    assert bestfixed-policy['value']==F(11,600)
    grid=[]
    for e in [F(0),F(1,100),F(1,10),F(1,5),F(2,5)]:
        for charge in [F(0),F(1,100),F(1,20),F(1,10),F(2,5),F(1,2),F(3,5)]:
            p=solver(STATES,e,charge)(prior,2)
            f=min(fixed_risk(STATES,prior,e,ports)+charge*n
                  for n in range(3) for ports in product(PORTS,repeat=n))
            assert p['value']<=f
            if e==0:assert p['value']==min(F(2,3),F(5,3)*charge)
            grid.append(dict(epsilon=e,cost=charge,value=p['value'],error=p['error'],reads=p['reads']))
    # Any single chosen sign flip makes the old product +1, even if repair is wrong.
    repairs=[]
    for i,x in enumerate(STATES):
        for command in range(3):
            out=tuple(-v if j==command else v for j,v in enumerate(x))
            assert out[0]*out[1]*out[2]==1
            assert (out==(1,1,1))==(i==command)
            repairs.append(dict(fault=NAMES[i],command=NAMES[command],
                                routine_after=1,restored=i==command))
    # Broadening the family changes the early-stopping advantage.
    four=STATES+((-1,-1,-1),)
    p4=solver(four,F(0),c)((F(1,4),)*4,2)
    # The fourth cause needs three sign flips, so this result is diagnosis only.
    assert p4['error']==0 and p4['reads']==2
    delta=F(1,10000)
    finite_regret=6*delta*(1+2*c)
    assert policy['value']+finite_regret<bestfixed
    result=dict(model='Three labelled commuting pointer registers, one unknown fault, two paid local diagnostic ports, actual one-bit repair.',
        epsilon=eps,read_task_price=c,adaptive=policy,fixed=fixed,best_fixed=bestfixed,
        strict_gap=bestfixed-policy['value'],finite_gate_delta=delta,
        finite_risk_upper=policy['value']+finite_regret,finite_regret=finite_regret,
        exact_grid=grid,repair_truth_table=repairs,
        four_cause_diagnosis=dict(error=p4['error'],reads=p4['reads']),
        replay_independent_repair_error=F(2,3),
        phase_before_query='All routine product records have the same law; no fault label or hidden body bit enters the policy.',
        limitations='Given fault family, reference ports, independent noise, clock and control permissions; no claim of phenomenal experience or total heat.')
    (HERE/'RESULTS.json').write_text(json.dumps(jsonable(result),indent=2)+'\n')
    print(json.dumps(jsonable({k:result[k] for k in ['adaptive','best_fixed','strict_gap','finite_risk_upper']}),indent=2))

if __name__=='__main__':main()
