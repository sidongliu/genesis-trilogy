"""Finite matrices, exact conditional kernels, and independent-path simulation.

Computed research artifacts, not a proof assistant or independent-model review.
"""
from pathlib import Path
from fractions import Fraction as F
import itertools, json, math
import numpy as np
from scipy.linalg import expm
from scipy.stats import binom

HERE = Path(__file__).resolve().parent

def entropy(rho):
    v=np.linalg.eigvalsh(rho)
    assert v.min()>-2e-10
    v=v[v>1e-14]
    return float(-np.dot(v,np.log(v)))

def partial(rho,keep,dims):
    n=len(dims); a=rho.reshape(tuple(dims)*2); ds=list(dims)
    for j in reversed(range(n)):
        if j not in keep:
            a=np.trace(a,axis1=j,axis2=j+len(ds));ds.pop(j)
    return a.reshape(math.prod(ds),math.prod(ds))

def kron(*xs):
    out=np.array([[1.]])
    for x in xs:out=np.kron(out,x)
    return out

def positive_clock(gates,J):
    m=len(gates);d=len(gates[0]); H=np.eye((m+1)*d)*J*m
    H=H.astype(complex)
    for j,U in enumerate(gates,1):
        g=J*math.sqrt(j*(m-j+1));s=slice(j*d,(j+1)*d);t=slice((j-1)*d,j*d)
        H[s,t]=g*U;H[t,s]=g*U.conj().T
    return H

def formed():
    X=np.array([[0,1],[1,0]],complex);I=np.eye(2)
    relay=kron(np.diag([1,0]),I,I)+kron(np.diag([0,1]),I,X)
    H=positive_clock([relay]+[np.eye(8)]*7,.02)
    T=math.pi/.04;U=expm(-1j*H*T)
    vec=np.zeros(72,complex);vec[0:8]=np.array([0,1,1,0,0,1,1,0])/2
    target=np.zeros(72,complex);target[-8:]=relay@vec[:8]
    e=np.linalg.norm(U@vec-np.exp(-1j*.16*T)*(-1j)**8*target)
    eps=.1;nu=1-2*eps
    rows=[]
    for n in [8,32,64,128]:
        pbad=binom.cdf((n-1)//2,n,(1+nu**2)/2)
        if n%2==0:pbad+=.5*binom.pmf(n//2,n,(1+nu**2)/2)
        rows.append(dict(n=n,frame_error=float(pbad),reads=2*n))
    # The frame can reside in parity of the body rather than the named relay.
    Eplus=np.zeros((4,2));Eplus[1,0]=1;Eplus[2,1]=1
    Eminus=np.zeros((4,2));Eminus[0,0]=1;Eminus[3,1]=1
    decoder=np.zeros((4,4))
    for a,b in itertools.product(range(2),repeat=2):
        decoder[2*a+(b^a),2*a+b]=1
    assert np.array_equal(decoder@Eplus,np.array([[0,0],[1,0],[0,0],[0,1]]))
    assert np.array_equal(decoder@Eminus,np.array([[1,0],[0,0],[0,1],[0,0]]))
    assert e<2e-12 and np.linalg.eigvalsh(H).min()>-2e-12
    return dict(matrix_error=e,clock_states=9,clock_energy=.16,time=T,
        learned_sign=rows,frame_recoverable_from_body_parity=True,
        input_scope='held dual-rail qubit, coherent reference allowed; no storage noise in matrix check',
        noise_certificate='add 16 gamma T during this two-site installation, plus training and wrong-frame exposures')

def thermal():
    # Two frequencies, two ports at each; occupation-number basis.
    freqs=[1.,2.];Th=.7;To=1.4;p=.37;angles=[.2,1.1]
    probs=[];energies=[]
    for w in freqs:
        a=1/(1+math.exp(w/Th));b=1/(1+math.exp(w/To))
        probs.append(np.diag([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b]))
        energies.append(np.diag([0,w,w,2*w]))
    K=np.zeros((4,4));K[1,2]=K[2,1]=1
    initial=kron(np.diag([1-p,p]),*probs)
    blocks=[kron(*[expm(-1j*th*K) for _ in freqs]) for th in angles]
    V=kron(np.diag([1,0]),blocks[0])+kron(np.diag([0,1]),blocks[1])
    H0=kron(np.eye(2),energies[0],np.eye(4))+kron(np.eye(2),np.eye(4),energies[1])
    final=V@initial@V.conj().T;dims=[2,2,2,2,2]
    cold=partial(final,[1,3],dims);hot=partial(final,[2,4],dims);control=partial(final,[0],dims)
    cold0=partial(initial,[1,3],dims);hot0=partial(initial,[2,4],dims)
    E=np.diag([0,2,1,3]);Q=float(np.trace(E@(cold-cold0)).real)
    def relG(r,r0):
        return -entropy(r)-float(np.trace(r@np.diag(np.log(np.diag(r0)))).real)
    Dh=relG(hot,hot0);Dc=relG(cold,cold0)
    Itot=entropy(hot)+entropy(cold)+entropy(control)-entropy(final)
    residual=(1/Th-1/To)*Q-Dh-Dc-Itot
    h=lambda q: -q*math.log(q)-(1-q)*math.log(1-q)
    ah=[1/(1+math.exp(w/Th)) for w in freqs];ao=[1/(1+math.exp(w/To)) for w in freqs]
    chis=np.sin(angles)**2
    marg=[[(1-ch)*a+ch*b for a,b in zip(ah,ao)] for ch in chis]
    condS=sum(pr*sum(h(x) for x in xs) for pr,xs in zip([1-p,p],marg))
    mean=[(1-p)*marg[0][i]+p*marg[1][i] for i in range(2)]
    gaussianS=sum(h(x) for x in mean)
    covariance=p*(1-p)*(chis[1]-chis[0])**2*(ao[0]-ah[0])*(ao[1]-ah[1])
    actual_cov=float(np.trace(cold@np.diag([0,0,0,1])).real)-mean[0]*mean[1]
    assert abs(actual_cov-covariance)<1e-13
    assert abs(residual)<1e-12 and condS<=entropy(cold)+1e-12<=gaussianS+1e-12
    Hclock=positive_clock([V]+[np.eye(32)]*3,.03)+kron(np.eye(5),H0)
    assert np.linalg.eigvalsh(Hclock).min()>-1e-12
    comm=np.linalg.norm(Hclock@kron(np.eye(5),H0)-kron(np.eye(5),H0)@Hclock)
    evo=expm(-1j*Hclock*(math.pi/.06))
    expected=expm(-1j*H0*(math.pi/.06))@V
    transfer=evo[-32:,:32]/(np.exp(-1j*.12*math.pi/.06)*(-1j)**4)
    assert np.linalg.norm(transfer-expected)<2e-12
    return dict(transferred_energy=Q,ledger_residual=residual,source_covariance=covariance,
        source_entropy=entropy(cold),conditional_source_entropy=condS,
        covariance_only_gaussian_entropy=gaussianS,program_holevo=entropy(cold)-condS,
        program_entropy=h(p),clock_mean_energy=.12,clock_cutoff=.24,clock_commutator=comm,
        autonomous_endpoint_error=float(np.linalg.norm(transfer-expected)),
        total_bare_cutoff=6.,Dh=Dh,Dc=Dc,total_output_information=Itot,
        unbounded_energy_counterexample=[dict(distance=e,occupation=round(1/e),energy=1.) for e in [.1,.01,.001]])

def damage_matrix(h, exact=False):
    rows=[]
    for x in range(8):
        rows.append([h**((x^y).bit_count())*(1-h)**(3-(x^y).bit_count()) for y in range(8)])
    return rows if exact else np.array(rows,dtype=float)

def rule(obs):
    parity,sg,sm=obs
    guess=(parity^sg^sm)| (sg<<1) | (sm<<2)
    if guess in [0,1,2,4]:return guess
    return 0

def stationary_current(h,eps):
    T=damage_matrix(h,True); P=[[F(0) for _ in range(8)] for _ in range(8)]
    for x,y,sg,sm in itertools.product(range(8),range(8),range(2),range(2)):
        parity=y.bit_count()%2; action=rule((parity,sg,sm))
        pg=(1-eps) if sg==((y>>1)&1) else eps
        pm=(1-eps) if sm==((y>>2)&1) else eps
        P[x][y^action]+=T[x][y]*pg*pm
    assert all(sum(row)==1 for row in P)
    # Exact rational Gaussian elimination for pi P = pi.
    A=[[P[j][i]-(i==j) for j in range(8)]+[F(0)] for i in range(7)]
    A.append([F(1)]*8+[F(1)])
    for k in range(8):
        pivot=next(i for i in range(k,8) if A[i][k])
        A[k],A[pivot]=A[pivot],A[k];fac=A[k][k];A[k]=[v/fac for v in A[k]]
        for i in range(8):
            if i!=k:
                fac=A[i][k];A[i]=[v-fac*w for v,w in zip(A[i],A[k])]
    pi=[row[-1] for row in A]
    assert sum(pi)==1 and all(v>=0 for v in pi)
    rate=F(0)
    for x,y,sg,sm in itertools.product(range(8),range(8),range(2),range(2)):
        act=rule((y.bit_count()%2,sg,sm))
        pg=(1-eps) if sg==((y>>1)&1) else eps
        pm=(1-eps) if sm==((y>>2)&1) else eps
        if act:rate+=pi[x]*T[x][y]*pg*pm
    return dict(h=str(h),eps=str(eps),restoration_failure=str(1-pi[0]),
        failure=float(1-pi[0]),repair_rate=str(rate),rate=float(rate))

def recurrent_sim(seed=91001,n=16000,steps=600,burn=200):
    rng=np.random.default_rng(seed);h=.05;eps=.1
    states=np.zeros((3,n),int);belief=np.zeros((n,8));belief[:,0]=1
    T=damage_matrix(h);idx=np.arange(8)
    cumulative=np.zeros((3,n));pulses=np.zeros((3,n));current_hist=[]
    for t in range(steps):
        # Independent tapes for damage and read noise; paired across policies.
        fault=np.sum((rng.random((n,3))<h)*(1<<np.arange(3)),axis=1)
        states^=fault
        flipg=rng.random(n)<eps;flipm=rng.random(n)<eps
        for k in range(3):
            x=states[k]; parity=np.array([z.bit_count()%2 for z in x])
            if k==0:
                action=parity.copy() # routine-only: world flip on odd parity.
            else:
                sg=((x>>1)&1)^flipg;sm=((x>>2)&1)^flipm
                if k==1:
                    guess=(parity^sg^sm)|(sg<<1)|(sm<<2)
                    action=np.where(np.isin(guess,[0,1,2,4]),guess,0)
                else:
                    belief=belief@T
                    like=((idx.bit_count() if False else np.array([z.bit_count()%2 for z in idx]))[None,:]==parity[:,None]).astype(float)
                    like*=np.where(((idx[None,:]>>1)&1)==sg[:,None],1-eps,eps)
                    like*=np.where(((idx[None,:]>>2)&1)==sm[:,None],1-eps,eps)
                    belief*=like;belief/=belief.sum(axis=1,keepdims=True)
                    opts=np.array([0,1,2,4]);action=opts[np.argmax(belief[:,opts],axis=1)]
                    belief=np.take_along_axis(belief,idx[None,:]^action[:,None],axis=1)
                    if len(current_hist)<3 and t>burn:
                        for i in range(n):
                            if action[i]!= np.where(np.isin((parity[i]^sg[i]^sm[i])|(sg[i]<<1)|(sm[i]<<2),opts),(parity[i]^sg[i]^sm[i])|(sg[i]<<1)|(sm[i]<<2),0):
                                current_hist.append(dict(t=t,parity=int(parity[i]),sg=int(sg[i]),sm=int(sm[i]),
                                    prior_body=belief[i].tolist(),action=int(action[i])))
                                break
            states[k]^=action
            if t>=burn:
                cumulative[k]+=(states[k]!=0);pulses[k]+=(action!=0)
    cumulative/=steps-burn;pulses/=steps-burn
    rows=[]
    for k,name in enumerate(['routine only','two current pilots','persistent greedy filter']):
        rows.append(dict(policy=name,failure=float(cumulative[k].mean()),
            se=float(cumulative[k].std(ddof=1)/math.sqrt(n)),repair_rate=float(pulses[k].mean()),
            reads_per_round=1 if k==0 else 3,
            scope='explicit policy; no all-policy optimum claim; full body retained'))
    return dict(seed=seed,trajectories=n,steps=steps,burn=burn,h=h,eps=eps,rows=rows,
        history_changes_actions=current_hist,processor='8 binary64 posterior masses in simulation, not a proved finite precision implementation')

def recurrent():
    h=F(1,20);a=(1-h)**3+3*h*h*(1-h);b=3*h*(1-h)**2+h**3
    alpha0=(1-h)*(1-2*h)/a;alpha1=h*(1-2*h)/b
    exact=[stationary_current(F(1,20),F(0)),stationary_current(F(1,20),F(1,10)),
        stationary_current(F(1,10),F(1,10))]
    sim=recurrent_sim()
    assert abs(sim['rows'][0]['failure']-.75)<4*sim['rows'][0]['se']+.001
    assert abs(sim['rows'][1]['failure']-exact[1]['failure'])<4*sim['rows'][1]['se']
    return dict(routine_contraction=dict(alpha_even=str(alpha0),alpha_odd=str(alpha1),
        maximum=float(max(alpha0,alpha1)),asymptotic_success=.25),exact_current=exact,simulation=sim)

if __name__=='__main__':
    for name,fun in [('FORMED',formed),('THERMAL',thermal),('RECURRENT',recurrent)]:
        result=fun();(HERE/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(name,json.dumps(result))
