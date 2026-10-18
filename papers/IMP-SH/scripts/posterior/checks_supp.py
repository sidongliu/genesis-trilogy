"""New Sol checks, independently written from the inherited branch script.

Checks the two-filter inequality on arbitrary posterior pairs, quantum/classical
one-step maps, raw-history root risks, and weighted-estimator second moments.
No imports of either predecessor's checking code.
"""
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def phi(m):
    return ((1+m)*math.log1p(m)+(1-m)*math.log1p(-m))/2

def local_potential_checks():
    largest = -1.
    count = 0
    for nu, c, dep, success in itertools.product(
            [.02,.3,.75,.95], [.0,.2,.8,.99], [.1,.5,1.], [0.,.4,1.]):
        a=math.atanh(nu)
        for m, mp in itertools.product(np.linspace(-.97,.97,15), repeat=2):
            before=2*phi(m)+math.atanh(mp)**2
            for matched in [False,True]:
                after=0.
                for y in [-1,1]:
                    probability=(1+y*nu*m)/2 if matched else .5
                    truepost=(m+y*nu)/(1+y*nu*m) if matched else dep*m
                    falsepost=dep*mp if matched else (mp+y*nu)/(1+y*nu*mp)
                    # Feedback probabilities chosen differently for both outcomes.
                    factor=(1-2*success*(.15 if y==1 else .93))*c
                    truepost*=factor
                    falsepost*=factor
                    after+=probability*(2*phi(truepost)+math.atanh(falsepost)**2)
                residual=after-c*c*(before+a*a)
                largest=max(largest,residual)
                assert residual<2e-12, (nu,c,m,mp,matched,residual)
                count+=1
    return {"posterior_pairs_and_controls":count,"max_recurrence_residual":largest}

def quantum_checks():
    I=np.eye(2);X=np.array([[0.,1.],[1.,0.]]);Z=np.diag([1.,-1.])
    maxdiff=0.
    for g,m,matched,y,flip in itertools.product(
            [.1,.8,2.],[-.91,.0,.62],[False,True],[-1,1],[.0,.3,1.]):
        nu=math.erf(g/math.sqrt(2));D=math.exp(-g*g/2);c=.86
        O=Z if matched else X
        P=(I+O)/2;Q=(I-O)/2;rho=(I+m*Z)/2
        out=(1+y*nu)/2*P@rho@P+(1-y*nu)/2*Q@rho@Q
        out+=D/2*(P@rho@Q+Q@rho@P)
        out=(1-flip)*out+flip*X@out@X
        out=np.diag(np.diag(out))
        out=(1+c)/2*out+(1-c)/2*X@out@X
        prob=(1+y*nu*m)/2 if matched else .5
        post=(m+y*nu)/(1+y*nu*m) if matched else D*m
        expected=prob*(I+c*(1-2*flip)*post*Z)/2
        maxdiff=max(maxdiff,float(np.max(np.abs(out-expected))))
    assert maxdiff<1e-14
    # Strict pointer vs Lueders contraction: analytic half-line CS, numerical check.
    ratios=[math.exp(-g*g/2)/math.sqrt(
        math.erfc(g/math.sqrt(2))*(2-math.erfc(g/math.sqrt(2))))
        for g in [.01,.1,.5,1.,2.,4.]]
    assert all(x<1 for x in ratios)
    return {"quantum_classical_max_residual":maxdiff,"pointer_lueders_ratios":ratios}

def raw_tree_depth_one():
    # Enumerate root, exactly anchored leaf values and ALL two-record edge histories.
    rho=F(16,25)
    weights={}
    for leaves in itertools.product([-1,1],repeat=2):
        for records in itertools.product([-1,1],repeat=4):
            masses=[]
            for root in [-1,1]:
                p=F(1,8)
                for e in range(2):
                    rel=root*leaves[e]
                    for y in records[2*e:2*e+2]:
                        p*= (1+rho*rel*y)/2
                masses.append(p)
            weights[leaves+records]=masses
    norm=sum(sum(v)for v in weights.values())
    risk=sum(min(v)for v in weights.values())
    assert norm==1 and risk==F(13365,156250)
    # Root estimator's normalized second moment from raw histories.
    second=F(0);cross=F(0)
    s=F(512,881)
    for history,(pminus,pplus) in weights.items():
        leaves=history[:2];records=history[2:]
        z=F(0)
        for e in range(2):
            ys=records[2*e:2*e+2]
            lp=np.prod([F(1)+rho*y for y in ys])
            lm=np.prod([F(1)-rho*y for y in ys])
            mean=(lp-lm)/(lp+lm)
            z+=mean*leaves[e]
        z/=2*s
        second+=(pminus+pplus)*z*z
        cross+=(pplus-pminus)*z
    assert cross==1 and second==1/(2*s)+F(1,2)
    return {"histories":len(weights),"risk_exact":str(risk),
            "weighted_second_moment":str(second),"root_cross_moment":str(cross)}

def weighted_moment_recurrence():
    s=F(512,881);b=2
    mean=F(1);second=F(1);rows=[]
    for depth in range(1,21):
        second=b*s*second+b*(b-1)*s*s*mean*mean
        mean=b*s*mean
        normalized=second/mean**2
        explicit=(b*s)**(-depth)+F(b-1,b)*sum((b*s)**(-j)for j in range(depth))
        assert normalized==explicit
        assert normalized<=F((b-1)*s,b*s-1)
        if depth in [1,2,3,10,20]:
            rows.append({"depth":depth,"normalized_second_moment":float(normalized)})
    return rows

def mixture_activation():
    q=F(40489,1000000);c=F(9,10);h=F(2,5);nu=F(4,5)
    good=c*h*nu/(1-c*(1-h))
    mix=(1-q)*good
    actual=(1-q)*h*(1-nu*good)/2+q*h/2
    naive=h*(1-nu*mix)/2
    # The exact mixed formula equals this simplified expression; previous manuscript
    # formula happened to give the same algebraic rate despite its faulty interpretation.
    assert actual==naive
    return {"good_branch_mean":float(good),"ensemble_mean":float(mix),
            "activation_rate":float(actual),"q_over_two_error_floor":float(q/2)}

def original_reference_protocol():
    p0=F(9,10);p1=F(1,2)
    fixed=[]
    for n in [0,2,4,8,16,32]:
        q=sum(F(math.comb(n,k))*min(p0**k*(1-p0)**(n-k),
                  p1**k*(1-p1)**(n-k))for k in range(n+1))/2
        fixed.append({"n":n,"q":float(q),"risk":float(F(1,10)+F(2,5)*q)})
    sequential=[]
    for delta in [F(1,20),F(1,50)]:
        active={(0,0):(F(1),F(1))}
        terminal=[]
        for n in range(33):
            nxt={}
            for (nn,k),(a,b) in active.items():
                assert nn==n
                posterior_error=min(a,b)/(a+b)
                if posterior_error<=delta or n==32:
                    terminal.append((n,k,a,b,posterior_error<=delta))
                    continue
                for kk,aa,bb in [(k+1,a*p0,b*p1),(k,a*(1-p0),b*(1-p1))]:
                    u,v=nxt.get((n+1,kk),(F(0),F(0)))
                    nxt[n+1,kk]=(u+aa,v+bb)
            active=nxt
        assert sum(a for _,_,a,_,_ in terminal)==1
        assert sum(b for _,_,_,b,_ in terminal)==1
        q=sum(min(a,b)for _,_,a,b,_ in terminal)/2
        mean=sum(n*(a+b)for n,_,a,b,_ in terminal)/2
        missed=sum(a+b for _,_,a,b,ok in terminal if not ok)/2
        sequential.append({"delta":float(delta),"mean_reads":float(mean),
                           "risk":float(F(1,10)+F(2,5)*q),"cap_without_target":float(missed)})
    return {"fixed":fixed,"sequential":sequential}

def main():
    out={"local_potential":local_potential_checks(),"pointer":quantum_checks(),
         "raw_history_tree":raw_tree_depth_one(),
         "weighted_moments":weighted_moment_recurrence(),
         "branch_mixture":mixture_activation(),
         "reference_protocol":original_reference_protocol()}
    (HERE/"checks_supp_output.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
