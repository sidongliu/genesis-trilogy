"""New root implementation; no Claude program is imported or executed."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import json
import math
import re
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

def field():
    k = np.arange(64)*2*np.pi/64
    lap = 4*np.sin(k/2)**2
    s = lap[:,None]+lap[None,:]
    a = lap[:,None]**2+lap[None,:]**2
    v = lambda mu,g: float(np.mean(1/(mu+s+g*a)))
    gamma = brentq(lambda g:v(.09,g)-v(.1,0),0,.1,xtol=1e-15)
    tc,tf = 1.5222951844903065,1.445716072545341
    p0 = np.array([erfc(tc/np.sqrt(2)),erfc(tf/np.sqrt(2))])
    p1 = np.array([erfc(tc*np.sqrt(.09/.1)/np.sqrt(2)),
                   erfc(tf*np.sqrt(v(.1,0)/v(.1,1/12))/np.sqrt(2))])
    return dict(gamma=gamma,site=[v(.1,0),v(.09,gamma),v(.1,1/12)],
                p0=p0.tolist(),p1=p1.tolist(),quantizers=[tc,tf])

SETUP=field()
P0=np.array(SETUP['p0']); P1=np.array(SETUP['p1'])

def bayes(n,port):
    n=np.asarray(n)
    p,q=P0[port],P1[port]
    slope=np.log(q*(1-p)/(p*(1-q)))
    intercept=n*np.log((1-q)/(1-p))
    crossing=-intercept/slope
    if slope>0:
        k=np.floor(crossing).astype(int)+1
        err=(binom.sf(k-1,n,p)+binom.cdf(k-1,n,q))/2
    else:
        k=np.ceil(crossing).astype(int)-1
        err=(binom.cdf(k,n,p)+binom.sf(k,n,q))/2
    return np.where(n==0,.5,err)

def history(eps,C):
    states=list(product(range(2),range(2),range(1,C+1)))
    ix={s:i for i,s in enumerate(states)}
    transition=np.zeros((len(states),len(states))); reward=np.zeros(len(states))
    for J,b,c in states:
        i=ix[(J,b,c)]
        for alt in (0,1):
            p=P1[b] if alt and J==b else P0[b]
            fire=float(binom.sf(552,4000,p) if b==0 else binom.cdf(553,4000,p))
            reward[i]+=.5*((1-fire) if alt else fire)
            # This implementation enumerates the firing and private-coin branches.
            for detected in (0,1):
                obsprob=fire if detected else 1-fire
                for coin in (0,1):
                    bb,cc=b,c
                    if detected: cc=min(C,c+1)
                    elif coin:
                        cc-=1
                        if cc==0: bb,cc=1-b,1
                    for switch in (0,1):
                        weight=.25*obsprob*(eps if switch else 1-eps)
                        transition[i,ix[(J^switch,bb,cc)]]+=weight
    a=transition.T-np.eye(len(states)); a[-1,:]=1
    rhs=np.zeros(len(states)); rhs[-1]=1
    pi=np.linalg.solve(a,rhs)
    assert pi.min()>-1e-10
    residual=float(np.max(np.abs(pi@transition-pi)))
    assert residual<1e-12 and np.max(np.abs(transition.sum(axis=1)-1))<1e-12
    return dict(eps=eps,C=C,loss=float(pi@reward),stationary_residual=residual,
                wrong=float(sum(pi[ix[s]] for s in states if s[0]!=s[1])))

def allocation():
    n=np.arange(4001)
    errors=(bayes(n,0)+bayes(4000-n,1))/2
    best=int(np.argmin(errors))
    bc=np.sqrt(P0*P1)+np.sqrt((1-P0)*(1-P1))
    beta=-np.log(bc)
    lower=.5*(1-np.sqrt(1-np.exp(-4000*max(beta))))
    rows=[history(eps,C) for eps,C in [(1e-5,16),(1e-4,16),(1e-3,8),(1e-2,4),(.5,16)]]
    # Independent direct likelihood sums check the tail implementation.
    residual=0.
    for port in (0,1):
        for m in range(33):
            k=np.arange(m+1)
            direct=.5*np.minimum(binom.pmf(k,m,P0[port]),binom.pmf(k,m,P1[port])).sum()
            residual=max(residual,abs(float(bayes(m,port))-direct))
    assert residual<1e-13 and rows[1]['loss']<lower<errors[best]
    return dict(setup=SETUP,all_4001_splits=dict(best=best,loss=float(errors[best])),
                bhattacharyya_exponents=beta.tolist(),universal_fixed_lower=float(lower),
                best_known_regime=float((bayes(4000,0)+bayes(4000,1))/2),
                tail_vs_direct_residual=residual,history=rows)

def spectral():
    L=64; k=np.arange(L)*2*np.pi/L
    K=.1+4*np.sin(k[:,None]/2)**2+4*np.sin(k[None,:]/2)**2
    def covariance_weights(ell):
        # Direct finite Fourier transform of the physical block, not alias formulas.
        block=np.zeros((L,L)); block[:ell,:ell]=1/ell**2
        transform=np.fft.fft2(block)
        w=np.abs(transform)**2/(L**2*K)
        return w.ravel(),K.ravel()
    rows=[]; grid_error=0.
    for ell in (1,2,4,8,16,32,64):
        w,rates=covariance_weights(ell)
        rates,ix=np.unique(np.round(rates,13),return_inverse=True)
        wg=np.bincount(ix,weights=w); keep=wg>1e-24
        rates,wg=rates[keep],wg[keep]
        a=np.exp(-.2*rates); var=float(wg.sum())
        row=dict(scale=ell,variance=var,rates={})
        for points in (8192,16384):
            omega=2*np.pi*(np.arange(points)+.5)/points
            density=np.zeros(points)
            for weight,aa in zip(wg,a):
                density+=weight*(1-aa**2)/(1+aa**2-2*aa*np.cos(omega))
            for noise in (0.,1e-4,1e-2):
                information=.5*(math.log(var+noise)-float(np.log(density+noise).mean()))
                key=str(noise)
                if points==8192: row['rates'][key]=information
                else:
                    grid_error=max(grid_error,abs(information-row['rates'][key]))
                    row['rates'][key]=information
        assert row['rates']['0.0']>=row['rates']['0.0001']>=row['rates']['0.01']
        rows.append(row)
    assert grid_error<1e-9
    assert max(rows,key=lambda x:x['rates']['0.0001'])['scale']==16
    assert max(rows,key=lambda x:x['rates']['0.01'])['scale']==4
    return dict(rows=rows,two_grid_residual=grid_error,
                rate_type="Passive stationary Gaussian KL rate, nats per ideal continuous record.")

def age_step(st,E,aware,live):
    b,c,e0,e1=st; ages=[e0,e1]
    # No useful task result is returned if the requested port is not ready.
    ready=bool(live and ages[b]==E)
    new_b,new_c=b,c
    if not ready and (not aware):
        new_c-=1
        if new_c==0: new_b,new_c=1-b,1
    for i in (0,1):
        ages[i]=min(E,ages[i]+1) if i==b and live else max(0,ages[i]-1)
    return (new_b,new_c,*ages),ready

def age_trap():
    tested=0
    for E in range(1,8):
        for b,e0,e1 in product((0,1),range(E+1),range(E+1)):
            st=(b,1,e0,e1)
            if (e0,e1)[b]>=E: continue
            for live in (False,True):
                ns,ready=age_step(st,E,False,live)
                assert not ready and ns[1]==1 and ns[0]!=b
                assert ns[2+ns[0]]<E and ns[2+1-ns[0]]<=E
                ns2,ready2=age_step(ns,E,False,True)
                assert not ready2 and ns2[2+ns2[0]]<E
                tested+=1
    recovery=[]
    for E in range(2,9):
        p=F(99,100)
        # Exact first passage for a held requested port; independent post-repair availability.
        states=list(product(range(E+1),(0,1)))
        transient=[s for s in states if s!=(E,1)]
        ix={s:i for i,s in enumerate(transient)}
        Q=np.zeros((len(transient),len(transient)))
        for e,live in transient:
            ee=min(E,e+1) if live else max(0,e-1)
            for ll,prob in ((1,p),(0,1-p)):
                if (ee,ll) in ix: Q[ix[(e,live)],ix[(ee,ll)]]+=float(prob)
        times=np.linalg.solve(np.eye(len(Q))-Q,np.ones(len(Q)))
        bound=1+float((1-p**(E+1))/((1-p)*p**(E+1)))
        assert times.max()<=bound+1e-10
        recovery.append(dict(E=E,worst_mean_time=float(times.max()),run_bound=bound))
    return dict(trap_branch_checks=tested,recovery=recovery,
                invariant="Counter c=1 and age of requested port < E; readiness is tested before updating age.")

def exact_readiness():
    rows=[]; residuals=0
    for E,h in product(range(1,13),(F(1,100),F(1,10),F(1,2),F(3,4))):
        p=1-h; d=p-h
        if d:
            z0=F(E,1)/d+h/p-h*h/(p*d*d)*(1-(h/p)**E)
            increments=[-(1-(h/p)**j)/d for j in range(1,E+1)]
        else:
            z0=F(E*E+3*E+1)
            increments=[F(-2*j) for j in range(1,E+1)]
        z=[z0]
        for inc in increments: z.append(z[-1]+inc)
        t=lambda e,live: (F(0) if e==E else 1+z[e+1]) if live else 1+z[max(0,e-1)]
        for e in range(E+1):
            assert z[e]==p*t(e,1)+h*t(e,0)
            for live in (0,1):
                if (e,live)==(E,1): continue
                ee=min(E,e+1) if live else max(0,e-1)
                assert t(e,live)==1+p*t(ee,1)+h*t(ee,0)
                assert t(e,live)<=t(0,0)
                residuals+=1
        if E in (2,5,12): rows.append(dict(E=E,h=float(h),worst_time=float(1+z0)))
    return dict(exact_fraction_bellman_equalities=residuals,examples=rows)

def source_structure():
    rows=[]
    for pid,name in [('IMP-RG','Imprint_RG_Filtering.tex'),('IMP-CHAIN','Imprint_Chain.tex')]:
        s=(ROOT/'papers'/pid/name).read_text()
        labels=re.findall(r'\\label\{([^}]+)\}',s)
        refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',s)
        items=set(re.findall(r'\\bibitem\{([^}]+)\}',s))
        cited={c.strip() for block in re.findall(r'\\cite\{([^}]+)\}',s) for c in block.split(',')}
        assert len(labels)==len(set(labels)),pid
        assert set(refs)<=set(labels),(pid,set(refs)-set(labels))
        assert cited<=items,(pid,cited-items)
        rows.append(dict(paper=pid,labels=len(labels),cited=len(cited)))
    return rows

def main():
    results=dict(allocation=allocation(),spectral=spectral(),age_trap=age_trap(),
                 exact_readiness=exact_readiness())
    if '--sources' in __import__('sys').argv: results['sources']=source_structure()
    (HERE/'checks.json').write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
