"""HAFF-F actual controlled-X, coherent echo and driven thermal swaps.
Independent implementation of candidate formulas; finite-dimensional checks.
No claim of a chiral exhaust or battery-complete autonomous apparatus.
"""
import itertools, json, math
import numpy as np

def entropy(rho):
    es=np.linalg.eigvalsh((rho+rho.conj().T)/2)
    return -sum(float(t)*math.log(float(t)) for t in es if t>1e-14)
def red(rho,keep,n):
    keep=list(keep);rest=[i for i in range(n) if i not in keep]
    a=rho.reshape([2]*(2*n))
    a=a.transpose(keep+rest+[n+i for i in keep]+[n+i for i in rest])
    a=a.reshape(2**len(keep),2**len(rest),2**len(keep),2**len(rest))
    return np.trace(a,axis1=1,axis2=3)
def gate(n,control,target):
    a=np.zeros((2**n,2**n))
    for j in range(2**n):
        bits=[(j>>(n-1-i))&1 for i in range(n)]
        bits[target]^=bits[control]
        k=sum(b<<(n-1-i) for i,b in enumerate(bits))
        a[k,j]=1
    return a
def kronall(ms):
    a=np.array([[1.]])
    for m in ms:a=np.kron(a,m)
    return a
def h(t):
    return 0. if t in (0,1) else -t*math.log(t)-(1-t)*math.log(1-t)
def cmi(rho,x,e,k,n):
    return entropy(red(rho,x+k,n))+entropy(red(rho,e+k,n))-entropy(red(rho,k,n))-entropy(red(rho,x+e+k,n))
rows=[]
for alpha in (0.,.2,.8,1.):
    eps=(1-alpha)/2
    for R in (1,2,3,5):
        n=R+1
        rho=kronall([np.eye(2)/2]+[np.diag([1-eps,eps])]*R)
        before=entropy(rho)
        for j in range(1,n):
            u=gate(n,0,j);rho=u@rho@u.T
        se=entropy(rho);sj=entropy(red(rho,[0],n));eb=entropy(red(rho,list(range(1,n)),n))
        ir=sj+eb-se
        chis=[]
        for j in range(1,n):
            se_j=red(rho,[0,j],n)
            chi=entropy(red(rho,[j],n))-sum(.5*entropy(2*se_j[x*2:(x+1)*2,x*2:(x+1)*2]) for x in (0,1))
            chis.append(chi)
            assert abs(chi-(math.log(2)-h(eps)))<3e-14
        assert abs(se-before)<3e-14
        assert abs(eb-(R*h(eps)+ir))<3e-14
        # Entire actual joint state supplies the posterior, not assumed channels.
        diag=np.diag(rho).real.reshape(2,-1);weights=diag.sum(axis=0)
        cond=sum(p*h(diag[1,y]/p) for y,p in enumerate(weights) if p>0)
        assert abs(cond-(math.log(2)-ir))<3e-14
        if R==1:
            u=gate(2,1,0);out=u@rho@u.T
            expected=np.kron(np.diag([1-eps,eps]),np.eye(2)/2)
            assert np.max(abs(out-expected))<1e-14
        rows.append(dict(alpha=alpha,ports=R,one_port_information=chis[0],joint_information=ir,joint_entropy=se))

# Correlated maximally mixed new port, retained classical key: actual XOR.
rho=np.zeros((8,8))
for x,k in itertools.product((0,1),repeat=2):
    j=4*x+2*k+k;rho[j,j]=.25
u=gate(3,0,2);out=u@rho@u.T
cin=entropy(rho)-entropy(red(rho,[0,1],3))
info=cmi(out,[0],[2],[1],3)
assert abs(cin)<1e-14 and abs(info-math.log(2))<1e-14
assert abs(entropy(red(out,[0],3))+entropy(red(out,[2],3))-entropy(red(out,[0,2],3)))<1e-14

# Quantum-reference conditional inequality with two possibly correlated ports.
rng=np.random.default_rng(82117);min_slack=10.
for trial in range(40):
    blocks=[]
    for x in (0,1):
        a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
        a=a@a.conj().T;a/=np.trace(a);blocks.append(a/2)
    rho=np.zeros((16,16),complex);out=rho.copy()
    for x,a in enumerate(blocks):
        rho[8*x:8*(x+1),8*x:8*(x+1)]=a
        v,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
        v=np.kron(np.eye(2),v)
        out[8*x:8*(x+1),8*x:8*(x+1)]=v@a@v.conj().T
    budget=2*math.log(2)-(entropy(rho)-entropy(red(rho,[0,1],4)))
    actual=cmi(out,[0],[2],[1],4)+cmi(out,[0],[3],[1],4)
    slack=budget-actual;min_slack=min(min_slack,slack)
    assert slack>=-3e-13

# Coherent first contact, repeated contact, and intervening source flip.
c=math.sqrt(.5);rot=np.array([[c,-c],[c,c]])
u=np.block([[np.eye(2),np.zeros((2,2))],[np.zeros((2,2)),rot]])
xs=np.kron(np.array([[0.,1.],[1.,0.]]),np.eye(2))
psi=np.array([1.,0.,1.,0.])/math.sqrt(2)
echo=[]
for name,v in (("first",u@psi),("second_no_flip",u@u@psi),("second_flip",u@xs@u@psi)):
    rho=np.outer(v,v)
    ss=entropy(red(rho,[0],2));ee=entropy(red(rho,[1],2));joint=entropy(rho)
    echo.append(dict(stage=name,source_entropy=ss,port_entropy=ee,joint_entropy=joint,mutual_information=ss+ee-joint))
assert abs(echo[0]["mutual_information"]-2*h((1+c)/2))<3e-14
assert abs(echo[-1]["mutual_information"])<3e-14
assert np.max(abs(u@xs@u-np.kron(np.array([[0.,1.],[1.,0.]]),rot)))<1e-14

# One-stage renewal is an 8-input reversible XOR/SWAP/XOR on X,C,B.
eps=.05;p=.12;q=p+(1-2*p)*eps
gap=math.log((1-eps)/eps)
rho=np.zeros((8,8))
for x,noise,bath in itertools.product((0,1),repeat=3):
    y=x^noise;j=4*x+2*y+bath
    rho[j,j]=.5*(q if noise else 1-q)*(eps if bath else 1-eps)
perm=np.zeros((8,8))
for x,y,bath in itertools.product((0,1),repeat=3):
    error=y^x;ynew=bath^x;newbath=error
    perm[4*x+2*ynew+newbath,4*x+2*y+bath]=1
out=perm@rho@perm.T
target=np.diag([.5*(1-eps),.5*eps,.5*eps,.5*(1-eps)])
assert np.max(abs(red(out,[0,1],3)-target))<1e-14
heat=gap*(red(out,[2],3)[1,1]-eps)
assert abs(heat-gap*(q-eps))<1e-14
assert abs(entropy(out)-entropy(rho))<1e-14
steps=[]
limit=h(q)-h(eps)
for m in (1,4,16,64,256,1024):
    ts=np.linspace(q,eps,m+1)
    price=sum((a-b)*math.log((1-b)/b) for a,b in zip(ts[:-1],ts[1:]))
    assert price>=limit-1e-14
    # Full bath output is product eta(t_(i-1)); its relative entropy
    # accounts exactly for the finite-step excess over entropy decrease.
    relative=sum(a*math.log(a/b)+(1-a)*math.log((1-a)/(1-b)) for a,b in zip(ts[:-1],ts[1:]))
    assert abs(price-limit-relative)<3e-13
    steps.append(dict(stages=m,heat_per_register_kBT=price,excess=price-limit))
print(json.dumps(dict(mixed_ledger=rows,key_conditional_information=info,
 quantum_reference_trials=40,minimum_conditional_bound_slack=min_slack,
 coherent_echo=echo,renewal_q=q,renewal_entropy_per_register=limit,
 one_stage_heat_per_register_kBT=float(heat),thermal_swap_convergence=steps),indent=2))
