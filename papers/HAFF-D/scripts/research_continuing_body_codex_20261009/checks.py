"""Root-informed, independent-form checks; no second-model certification.

Finite Fock tests check operator identities, not a continuous-field apparatus.
Probabilities and decision tables below use explicit branches, not simulation.
"""
from pathlib import Path
import json
import math
import numpy as np
from scipy.linalg import expm
from scipy.stats import norm
import sympy as sp

HERE = Path(__file__).resolve().parent
out = {}
Z = np.diag([1., -1.]); I = np.eye(2)
Y = np.array([[0., -1j], [1j, 0.]])
rng = np.random.default_rng(20261009)

def reduced_body(rho, n):
    return np.einsum('aibi->ab', rho.reshape(2, n, 2, n))

def instrument_tests(n=24):
    b = np.diag(np.sqrt(np.arange(1, n)), 1)
    Q = b + b.T
    P = np.diag((-1.) ** np.arange(n)); odd = (np.eye(n)-P)/2
    R = np.block([[np.eye(n), np.zeros((n,n))], [np.zeros((n,n)), P]])
    # Ordering: logical body, field, meter.
    M = np.kron(I, expm(-1j*math.pi/2*np.kron(odd,Y)))
    CZ = np.eye(4*n, dtype=complex)
    for field in range(n):
        CZ[(n+field)*2+1, (n+field)*2+1] = -1
    comp = M.conj().T @ CZ @ M
    indices = np.arange(0,4*n,2)
    pointer = float(np.max(np.abs(comp[np.ix_(indices,indices)]-R)))
    pointer_return = float(np.max(np.abs(comp[np.ix_(indices+1,indices)])))
    generator = float(np.max(np.abs(R @ np.kron(Z,Q) @ R - np.kron(I,Q))))
    echo = []; vacuum = []; partial = []
    for m in [-.56,-.1,0.,.04,.7]:
        k=.2; U=expm(-1j*m*math.sqrt(k)*np.kron(Z,Q))
        D=expm(-1j*m*math.sqrt(k)*Q)
        echo.append(float(np.max(np.abs(R@U@R-np.kron(I,D)))))
        # Exact truncated-vacuum Kraus operators; compare the full Choi matrix.
        choi = [np.zeros((4,4),complex), np.zeros((4,4),complex)]
        for j in range(n):
            K = (R@U).reshape(2,n,2,n)[:,j,:,0]
            v=K.reshape(4); choi[j%2] += np.outer(v,v.conj())
        vec=I.reshape(4); target=np.outer(vec,vec)
        r=math.exp(-2*k*m*m)
        vacuum.append(max(float(np.max(np.abs(choi[s]-(1+(-1)**s*r)/2*target))) for s in [0,1]))
        # Partial collector: sum coherent-state number amplitudes explicitly.
        for xi in [.6,.99,1.]:
            t=k*m*m
            C=[np.zeros((4,4),complex),np.zeros((4,4),complex)]
            for j in range(n):
                ampA=math.exp(-xi*t/2)*(-1j*m*math.sqrt(k*xi))**j/math.sqrt(math.factorial(j))
                for ell in range(n):
                    ampE=math.exp(-(1-xi)*t/2)*(-1j*m*math.sqrt(k*(1-xi)))**ell/math.sqrt(math.factorial(ell))
                    K=ampA*ampE*(I if ell%2==0 else Z)
                    v=K.reshape(4); C[j%2]+=np.outer(v,v.conj())
            re=math.exp(-2*(1-xi)*t); ra=math.exp(-2*xi*t)
            vZ=Z.reshape(4)
            base=(1+re)/2*target+(1-re)/2*np.outer(vZ,vZ)
            partial.append(max(float(np.max(np.abs(C[s]-(1+(-1)**s*ra)/2*base))) for s in [0,1]))
    # Thermal and arbitrary correlated input: the sandwich is field-only.
    A=rng.normal(size=(2*n,2*n))+1j*rng.normal(size=(2*n,2*n))
    rho=A@A.conj().T; rho/=np.trace(rho)
    U=expm(-1j*.37*np.kron(Z,Q)); E=R@U@R
    corr=float(np.max(np.abs(reduced_body(E@rho@E.conj().T,n)-reduced_body(rho,n))))
    tests=dict(cutoff=n,meter_R=pointer,meter_return=pointer_return,
               generator=generator,echo=max(echo),vacuum_instrument=max(vacuum),
               partial_instrument=max(partial),correlated_input_body=corr)
    assert max(v for key,v in tests.items() if key!='cutoff')<2e-12,tests
    return tests

out['finite_pointer_and_instruments']=instrument_tests()

# Retained-oscillator dispersive gate and its energy-constrained area error.
num=np.diag(np.arange(24)); P1=np.diag([0.,1.])
Rnum=expm(-1j*math.pi*np.kron(P1,num))
Rideal=np.diag(np.r_[np.ones(24),(-1.)**np.arange(24)])
assert np.max(np.abs(Rnum-Rideal))<2e-14
delta=.002
A=rng.normal(size=48)+1j*rng.normal(size=48); A/=np.linalg.norm(A)
Uerr=expm(-1j*delta*np.kron(P1,num)); B=Uerr@A
distance=math.sqrt(max(0,1-abs(np.vdot(A,B))**2))
occupation=float(np.vdot(A,np.kron(I,num)@A).real)
bound=min(1,math.sqrt(2*abs(delta)*occupation))
assert distance<=bound
out['dispersive_control']=dict(gate_residual=float(np.max(np.abs(Rnum-Rideal))),
    area_error=delta,occupation=occupation,trace_error=distance,bound=bound,
    scope='Retained oscillator, prescribed switching; capture/controller costs not derived.')

# Homodyne displacement: check mean and variance against exact infinite-mode law.
n=64; b=np.diag(np.sqrt(np.arange(1,n)),1); Q=b+b.T; P=1j*(b.T-b)
v=np.eye(n)[:,0]; m=.56; k=.2
v=expm(-1j*m*math.sqrt(k)*Q)@v
mean=float(np.vdot(v,P@v).real); var=float(np.vdot(v,P@P@v).real-mean**2)
assert abs(mean+2*m*math.sqrt(k))<1e-12 and abs(var-1)<1e-12
out['signed_readout']=dict(mean=mean,variance=var,expected_mean=-2*m*math.sqrt(k))

# Full collection leaves arbitrary content unchanged through an adaptive tree.
def tree(depth, posterior, mass=1.):
    if depth==0: return mass
    alpha=np.array([.8,1.2]); mu=posterior@alpha; nu=posterior@(alpha**2)
    a=mu/nu+.15*(depth%2)
    p=(1+np.exp(-2*k*(1-alpha*a)**2))/2
    return sum(tree(depth-1, posterior*lik/(posterior@lik), mass*(posterior@lik))
               for lik in [p,1-p])
out['adaptive_tree_mass']=tree(7,np.array([.5,.5]))
assert abs(out['adaptive_tree_mass']-1)<1e-12

# Exact finite-copy calibration damage, including the held state.
alpha=1.1; h=.5; N=4096; exponent=4*N*k*(1+alpha**2*h**2)
out['calibration_damage']=dict(exponent_multiplier=exponent,
    maximum_uncollected_fraction_for_error_01=-math.log(.98)/exponent,
    error_at_collection_99=(1-math.exp(-exponent*.01))/2)

alphas=np.array([.8,1.2]); prior=np.array([.5,.5]); c=.001
def value(p):
    return float(1-(p@alphas)**2/(p@(alphas**2)))
v0=value(prior); a0=float((prior@alphas)/(prior@(alphas**2)))
table=[]
for ap in [.5,1.,1.3,1.5,2.]:
    pe=(1+np.exp(-2*k*(1-alphas*ap)**2))/2
    future=0; postcommands=[]
    for lik in [pe,1-pe]:
        probability=float(prior@lik); post=prior*lik/probability
        future+=probability*value(post)
        postcommands.append(float((post@alphas)/(post@(alphas**2))))
    delta=v0-future; excess=float(prior@((1-alphas*ap)**2))-v0
    threshold=(excess+c)/delta if delta>1e-14 else None
    # Direct branch enumeration for M=168 matches the decision reduction.
    inquiry=excess+c+168*(future-v0)
    table.append(dict(probe=ap,posterior_commands=postcommands,expected_future=future,
        delta=delta,extra_source_plus_price=excess+c,threshold=threshold,net_cost_M168=inquiry))
assert table[1]['threshold'] is None and 167<table[2]['threshold']<168
out['priced_inquiry']=dict(k=k,apparatus_price_Ef=c,prior=[.5,.5],gains=alphas.tolist(),
                          best_command=a0,baseline_source=v0,table=table)

M=100; a=1.3; xi0=.9; xi1=.99
residual=(1-alphas*a)**2
past=np.exp(-2*20*k*(1-xi0)*residual)
gain=float(prior@(past*(np.exp(-2*M*k*(1-xi1)*residual)-np.exp(-2*M*k*(1-xi0)*residual)))/2)
freshgain=float(prior@(np.exp(-2*M*k*(1-xi1)*residual)-np.exp(-2*M*k*(1-xi0)*residual))/2)
assert 0<gain<freshgain
out['repair_decision']=dict(M=M,command=a,xi_before=xi0,xi_after=xi1,
    value_held_history=gain,value_incorrect_fresh_state=freshgain,past_steps=20)

# Drift Lipschitz constants and the joint gain/collection estimator.
max_ratio=0
for _ in range(10000):
    alpha=rng.uniform(.7,1.3); xi=rng.uniform(.8,1)
    da=rng.uniform(-.001,.001); dx=rng.uniform(-.001,.001); ap=rng.uniform(-.5,.5)
    if not .7<=alpha+da<=1.3 or not .8<=xi+dx<=1: continue
    f=lambda al,xx:math.exp(-2*k*xx*(1-al*ap)**2)
    bound=4*k*.5*(1+1.3*.5)*abs(da)+2*k*(1+1.3*.5)**2*abs(dx)
    max_ratio=max(max_ratio,abs(f(alpha+da,xi+dx)-f(alpha,xi))/bound)
assert max_ratio<1
alpha=1.1; xi=.97; h=.5
logs={a:-2*k*xi*(1-alpha*a)**2 for a in [0.,h,-h]}
K=-logs[0.]/2; ahat=(logs[h]-logs[-h])/(8*h*K)
assert abs(ahat-alpha)<1e-12 and abs(K/k-xi)<1e-12
out['joint_drift_estimator']=dict(alpha=ahat,collection=K/k,random_lipschitz_max_ratio=max_ratio,
    scope='Random derivative checks supplement the analytic rectangle bound; not a drift simulation.')

# Identical logical noise laws, different sources, and a reference reconstruction.
a=sp.symbols('a',real=True)
g1=sp.Matrix([1,0]); g2=sp.Matrix([1,1])
h1=sp.Matrix([0,sp.Rational(1,2)]); h2=sp.Matrix([2,sp.Rational(1,2)])
W1=sp.diag(1,4); W2=sp.diag(4,1)
v=g1-a*g2; w=h1-a*h2
assert sp.expand((v.T*W1*v)[0]-(w.T*W1*w)[0])==0
def gram(x,y,W):
    G=sp.Matrix.hstack(x,y); return G.T*W*G
CA=gram(g1,g2,sp.eye(2)); CB=gram(h1,h2,sp.eye(2))
assert (gram(g1,g2,W1)+gram(g1,g2,W2))/5==CA
assert (gram(h1,h2,W1)+gram(h1,h2,W2))/5==CB
out['source_ambiguity']=dict(common_noise=str(sp.expand((v.T*W1*v)[0])),
    source_A=str(sp.expand((v.T*v)[0])),source_B=str(sp.expand((w.T*w)[0])),
    source_at_noise_optimum_A=str((v.T*v)[0].subs(a,sp.Rational(1,5))),
    source_at_noise_optimum_B=str((w.T*w)[0].subs(a,sp.Rational(1,5))),
    source_optimum_A='1/2',source_optimum_B='1/17',reference_reconstruction='C=(D1+D2)/5')

# Explicit errors around six means verify the logarithmic coefficient certificate.
k=.2; h=.5; limit=1.3; rmin=.08; eta=.001; worst=0
for _ in range(5000):
    logs=np.log(rng.uniform(rmin+.003,1-.003,(2,3)))
    r=np.exp(logs); pert=np.clip(r+rng.uniform(-eta,eta,(2,3)),rmin/2,1.)
    def recover(z):
        l=np.log(z)
        d11=-l[:,0]/(2*k); d12=(l[:,1]-l[:,2])/(8*k*h)
        d22=-(l[:,1]+l[:,2]-2*l[:,0])/(4*k*h*h)
        return np.array([d11.sum(),d12.sum(),d22.sum()])/5
    C=recover(r); Cp=recover(pert); aa=rng.uniform(-limit,limit)
    error=abs((Cp-C)@np.array([1,-2*aa,aa*aa]))
    bound=2*eta/(5*k*rmin)*(1+limit/h+2*limit*limit/(h*h))
    worst=max(worst,error/bound)
assert worst<1
out['source_finite_record_bound_check']=dict(random_max_ratio=worst,
    note='Random mean perturbations only; analytic bounds cover the full event.')

# Finite digitized signed readout: no exact real-valued sample is retained.
N=4096; Ymax=10.; Bmean=1.; sigma=math.sqrt(5); q=.01; zeta=.01
eta=Ymax*math.sqrt(2*math.log(8/zeta)/N)+q/2+2*sigma*norm.pdf((Ymax-Bmean)/sigma)
worst=0
for _ in range(200):
    means=np.array([[1.,0.],[.5,-.5]])
    raw=rng.normal(means[:,:,None],np.array([1.,2.])[None,:,None]/math.sqrt(.8),(2,2,N))
    digital=np.round(np.clip(raw,-Ymax,Ymax)/q)*q
    empirical=digital.mean(axis=2)
    estimate_g1=empirical[0]; estimate_g2=(empirical[0]-empirical[1])/.5
    aa=rng.uniform(-1.3,1.3)
    actual=np.array([1.,0.])-aa*np.array([1.,1.])
    estimate=estimate_g1-aa*estimate_g2
    ev=math.sqrt(2)*eta*(1+2*1.3/.5)
    worst=max(worst,float(np.linalg.norm(actual-estimate)/ev))
assert worst<1
for mu in np.linspace(-Bmean,Bmean,21):
    lo=(-Ymax-mu)/sigma; hi=(Ymax-mu)/sigma
    expected=(mu*(norm.cdf(hi)-norm.cdf(lo))+sigma*(norm.pdf(lo)-norm.pdf(hi))
              -Ymax*norm.cdf(lo)+Ymax*norm.sf(hi))
    assert abs(expected-mu)<=2*sigma*norm.pdf((Ymax-Bmean)/sigma)+1e-14
out['digitized_signed_source']=dict(trials_per_command=N,repetitions=200,
    settings=[0,.5],quantum_model_variance_P=[1,4],bin_width=q,clipping=Ymax,
    bias_bound=2*sigma*norm.pdf((Ymax-Bmean)/sigma),mean_error_bound=eta,
    sample_vector_bound_max_ratio=worst,bits_per_species=math.ceil(math.log2(math.ceil(2*Ymax/q)+2)),
    scope='Gaussian output law derived from the echo; finite digitized statistics, not a detector simulation.')

(HERE/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
