"""Alternative exact path and entropy calculations; same root, informed audit."""
from pathlib import Path
from fractions import Fraction as F
import itertools,json,math
import numpy as np
from scipy.stats import binom
HERE=Path(__file__).resolve().parent

def exact_continuing():
    states=list(itertools.product(range(2),repeat=3));actions=[(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
    observations=states;h=F(1,20);eps=F(1,10)
    noise={z:h**sum(z)*(1-h)**(3-sum(z)) for z in states}
    xor=lambda x,a:tuple(z^w for z,w in zip(x,a))
    def predict(q):
        return {x:sum(q[y]*noise[xor(x,y)] for y in states) for x in states}
    def likelihood(x,o):
        return int(sum(x)%2==o[0])*((1-eps) if x[1]==o[1] else eps)*((1-eps) if x[2]==o[2] else eps)
    def choose(q):
        scores=[]
        for a in actions:
            post={x:q[xor(x,a)] for x in states};nxt=predict(post)
            scores.append(q[a]+sum(max(nxt[b]*likelihood(b,o) for b in actions) for o in observations))
        return actions[max(range(4),key=lambda j:scores[j])]
    branches=[({x:F(x==(0,0,0)) for x in states},F(1))];out=[]
    for t in range(3):
        nxt=[];fail=F(0);pulse=F(0)
        for q,weight in branches:
            pred=predict(q)
            for o in observations:
                un={x:pred[x]*likelihood(x,o) for x in states};prob=sum(un.values())
                if not prob:continue
                posterior={x:p/prob for x,p in un.items()};a=choose(posterior)
                qpost={x:posterior[xor(x,a)] for x in states}
                fail+=weight*prob*(1-qpost[(0,0,0)]);pulse+=weight*prob*(a!=(0,0,0))
                nxt.append((qpost,weight*prob))
        assert sum(w for _,w in nxt)==1
        out.append(dict(round=t+1,branches=len(nxt),failure=str(fail),failure_float=float(fail),
            repair_probability=str(pulse)));branches=nxt
    return out

def kernels():
    h=F(1,20);E=[0,3,5,6];a=(1-h)**3+3*h*h*(1-h);b=1-a
    alpha0=(1-h)*(1-2*h)/a;alpha1=h*(1-2*h)/b
    N=[h**x.bit_count()*(1-h)**(3-x.bit_count()) for x in range(8)]
    K0=np.array([[float(N[x^y]/a) for y in E] for x in E])
    K1=np.array([[float(N[x^y^1]/b) for y in E] for x in E])
    U=np.ones((4,4))/4
    assert np.max(np.abs(K0-(alpha0.__float__()*np.eye(4)+(1-float(alpha0))*U)))<1e-14
    # Odd conditional noise is uniform minus a contracted translated delta.
    P=np.zeros((4,4))
    for i,x in enumerate(E):P[i,E.index(x^6)]=1
    assert np.max(np.abs(K1-((1+float(alpha1))*U-float(alpha1)*P)))<1e-14
    assert a*alpha0+b*alpha1==1-2*h
    return dict(expected_contraction=str(a*alpha0+b*alpha1),finite_success_bound_t100=.25+.75*float((1-2*h)**100))

def mixture_entropy():
    # Identical independent mode pairs conditioned on ONE shared controller bit.
    p=.37;a=.15;b=.35
    vals=[]
    for n in [2,8,32,128,512]:
        k=np.arange(n+1);P0=binom.pmf(k,n,a);P1=binom.pmf(k,n,b);mix=(1-p)*P0+p*P1
        positive=mix>0
        # All equal-weight microstates with k occupations.
        from scipy.special import gammaln
        logcomb=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
        S=float(np.sum(mix[positive]*(logcomb[positive]-np.log(mix[positive]))))
        ent=lambda x:-x*math.log(x)-(1-x)*math.log(1-x)
        conditional=n*((1-p)*ent(a)+p*ent(b));gaussian=n*ent((1-p)*a+p*b)
        holevo=S-conditional
        assert -1e-11<=holevo<=ent(p)+1e-10
        vals.append(dict(modes=n,conditional_entropy=conditional,source_entropy=S,
            program_information=holevo,gaussian_overestimate=gaussian-S))
    return vals

if __name__=='__main__':
    out=dict(exact_three_rounds=exact_continuing(),routine_kernels=kernels(),
        common_record_entropy=mixture_entropy(),audit_type='same root, alternative representation; not independent-model review')
    (HERE/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
