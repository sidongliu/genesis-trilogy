"""SH: actual mixed-port instrument and joint record/action enumeration.
The exact-leaf comparison retains its supplied boundary labels; the noisy-anchor
variant obtains actual anchor records with the same fresh port preparation.
No imports of root or historical checking scripts; not a novelty claim.
"""
import itertools, json, math
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
signs=(-1,1)
nu=F(4,5); chi=F(9,10); zeta=F(1)
V=F(1); w0=F(1,40); wX=F(1,20)
lam=w0+wX/2
def prob(n,g=nu): return (1+g*n)/2

# Complete instrument including an old reference, not effects alone.
I=np.eye(2); X=np.array([[0,1],[1,0]])
P=np.diag([1,0]); Q=I-P
port=np.diag([float((1+nu)/2),float((1-nu)/2)])
U=np.kron(np.kron(P,I),I)+np.kron(np.kron(Q,I),X)
assert np.max(abs(U.conj().T@U-np.eye(8)))==0
residual=0.
# A full matrix-unit basis on S x old reference includes all joint inputs.
for row,col in itertools.product(range(4),repeat=2):
    rho=np.zeros((4,4),complex);rho[row,col]=1
    evolved=U@np.kron(rho,port)@U.conj().T
    for s,y in itertools.product(signs,repeat=2):
        outcome=(1-s*y)//2
        inds=np.arange(outcome,8,2)
        actual=evolved[np.ix_(inds,inds)]
        pp=np.kron(P,I);qq=np.kron(Q,I)
        target=float((1+y*nu*s)/2)*pp@rho@pp
        target+=float((1-y*nu*s)/2)*qq@rho@qq
        residual=max(residual,float(np.max(abs(actual-target))))
assert residual<1e-15

def pair_gate(bits,u,v):
    w,na,nb=bits
    return w,na^w^u,nb^w^v
for u,v in itertools.product((0,1),repeat=2):
    assert len(set(pair_gate(x,u,v) for x in
                   itertools.product((0,1),repeat=3)))==8

def pair_law(root,leaf):
    law=defaultdict(F)
    for w,na,nb in itertools.product(signs,repeat=3):
        weight=F(1,2)*prob(na)*prob(nb)
        # Actual two CNOTs and fixed polarity conventions on one carrier.
        ya,yb=root*w*na,leaf*w*nb
        law[(ya,yb)]+=weight
    for ya,yb in itertools.product(signs,repeat=2):
        expected=(1+nu*nu*root*leaf*ya*yb)/4
        assert law[(ya,yb)]==expected
    assert sum(law.values())==1
    return law

def histories(anchor_signal):
    joint=defaultdict(lambda:[F(0),F(0)])
    for root,v1,v2 in itertools.product(signs,repeat=3):
        pairs=[pair_law(root,v) for v in (v1,v1,v2,v2)]
        for outcomes in itertools.product(*[list(p) for p in pairs]):
            p=F(1,8)
            for law,ys in zip(pairs,outcomes): p*=law[ys]
            raw=tuple(y for pair in outcomes for y in pair)
            for n1,n2 in itertools.product(signs,repeat=2):
                ap=prob(n1,anchor_signal)*prob(n2,anchor_signal)
                if not ap: continue
                # Signal=1 is the declared exact boundary; nu is one physical
                # noisy healthy-reference reading, with both port outputs kept.
                anchors=(v1*n1,v2*n2)
                joint[anchors+raw][(root+1)//2]+=p*ap
    assert sum(sum(v) for v in joint.values())==1
    return joint

def compress(joint):
    compressed=defaultdict(lambda:[F(0),F(0)])
    for H,masses in joint.items():
        products=(H[2]*H[3],H[4]*H[5],H[6]*H[7],H[8]*H[9])
        options=[]
        for i in (0,2):
            a,b=products[i:i+2]
            options.append([(a,F(1))] if a==b else
                           [(-1,F(1,2)),(1,F(1,2))])
        for (s1,p1),(s2,p2) in itertools.product(*options):
            M=H[:2]+(s1,s2)
            for idx,p in enumerate(masses): compressed[M][idx]+=p*p1*p2
    # Only signs and anchor labels, not the random tie coins/counts, in M.
    assert sum(sum(v) for v in compressed.values())==1
    return compressed

def action_gate(bits,u,a):
    w,n,success,flip=bits
    n^=w^u
    y=1-2*n
    if a*y==-1 and success: w^=1
    w^=flip
    return w,n,success,flip
for u,a in itertools.product((0,1),signs):
    assert len(set(action_gate(bits,u,a) for bits in
                   itertools.product((0,1),repeat=4)))==16

def physical_gain(puw,a,success=zeta):
    """Conditional reading and actual record-controlled correction."""
    gain=F(0); pulse=F(0)
    branches=defaultdict(lambda:[F(0),F(0),F(0),F(0)])
    for (u,w),mass in puw.items():
        for n in signs:
            py=mass*prob(n); y=u*w*n
            requested=int(a*y==-1)
            pulse+=py*requested
            for succeeded in (0,1):
                ps=success if succeeded else 1-success
                for flip in signs:
                    pf=(1+chi*flip)/2
                    final=w*(-1 if requested and succeeded else 1)*flip
                    base_mean=chi*w
                    gain+=py*ps*pf*V*(final-base_mean)/2
                    k=(u+1)//2*2+(final+1)//2
                    branches[y][k]+=py*ps*pf
    gain-=w0+wX*pulse
    return gain,branches

def stats(joint):
    value=risk=F(0)
    for H,masses in joint.items():
        weight=sum(masses); m=(masses[1]-masses[0])/weight
        risk+=min(masses)
        predicted=max(F(0),V*chi*zeta*nu*abs(m)/2-lam)
        a=1 if m>=0 else -1
        puw={(u,w):masses[(u+1)//2]/weight/2 for u,w in
             itertools.product(signs,repeat=2)}
        actual,_=physical_gain(puw,a)
        assert max(F(0),actual)==predicted
        value+=weight*predicted
    return dict(risk=risk,value=value,states=len(joint))

full=histories(F(1)); onlysign=compress(full)
fullstats=stats(full); signstats=stats(onlysign)
assert fullstats["risk"]==F(2673,31250)
assert signstats["risk"]==F(9,50)
assert fullstats["value"]==F("0.254949808")
assert signstats["value"]==F("0.19516")
noisy=histories(nu)
noisystats=stats(noisy); noisysign=stats(compress(noisy))
assert noisystats["value"]>noisysign["value"]

# General joint posteriors, including biased/correlated worlds.
joint_checks=0
for m,mu,t in itertools.product((F(-1,5),F(0),F(1,5)),
                               (F(-3,10),F(1,10)),
                               (F(-2,5),F(0),F(3,10))):
    puw={(u,w):(1+u*m+w*mu+u*w*t)/4 for u,w in
         itertools.product(signs,repeat=2)}
    if min(puw.values())<0: continue
    success=F(4,5)
    formula=max(F(0),nu*abs(V*chi*success*m+wX*t)/2-
                V*chi*success*mu/2-w0-wX/2)
    values=[]
    for a in signs:
        gain,post=physical_gain(puw,a,success)
        values.append(gain)
        for y,masses in post.items():
            py=sum(masses)
            den=1+y*nu*t
            assert py==den/2
            upd=((m+y*nu*mu)/den,(mu+y*nu*m)/den,(t+y*nu)/den)
            fy=1-2*success*int(a*y==-1)
            actual_m=sum(p*((1 if k//2 else -1)) for k,p in
                         enumerate(masses))/py
            actual_mu=sum(p*((1 if k%2 else -1)) for k,p in
                          enumerate(masses))/py
            actual_t=sum(p*((1 if k//2 else -1))*
                         ((1 if k%2 else -1)) for k,p in
                         enumerate(masses))/py
            assert (actual_m,actual_mu,actual_t)==(
                upd[0],chi*fy*upd[1],chi*fy*upd[2])
    assert max(F(0),*values)==formula
    joint_checks+=1

s=F(512,881); alpha=F(143,512)
floor=V*chi*zeta*nu*alpha/2-lam
assert floor==F(647,12800)
output=dict(full_instrument_old_reference_residual=residual,
            pair_full_permutation=8,action_full_permutation=16,
            exact_boundary=dict(full=fullstats,sign=signstats),
            one_noisy_anchor_per_leaf=dict(full=noisystats,sign=noisysign),
            edge_second_moment=s,alpha=alpha,all_depth_value_floor=floor,
            general_joint_settings=joint_checks,
            fresh_port_purity_nats=math.log(2)-
                (-.1*math.log(.1)-.9*math.log(.9)),
            scope="Same edge reads; sign memory excludes tie coins/raw counts. Exact boundaries are additional input. Noisy anchors use actual fresh ports. No replay of historic grids.")
def encode(x):
    if isinstance(x,F): return {"exact":str(x),"float":float(x)}
    raise TypeError
print(json.dumps(output,default=encode,indent=2))

