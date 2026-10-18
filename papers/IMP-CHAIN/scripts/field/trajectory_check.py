"""Second representation: actual full lattice trajectories, no reset after reading.

Uses the previously developed rule. It is root self-check, not blind review.
Policy inputs: old record; one chosen current record. Hidden field never supplied.
"""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'RESULTS.json').read_text()); p=r['plant']
L=32; mu=.1; dt=.5; noise=.001; D=.15
wave=2*np.pi*np.fft.fftfreq(L)
K=mu+4*np.sin(wave[:,None]/2)**2+4*np.sin(wave[None,:]/2)**2
decay=np.exp(-K*dt); innovation=np.sqrt(-np.expm1(-2*K*dt)/K)
a=np.zeros((L,L)); a[:4,:4]=1/16
Bvec=16*a; response=np.fft.ifft2(np.fft.fft2(Bvec)*(-np.expm1(-K*dt))/K).real
assert abs(np.sum(a*response)-p['alpha'])<2e-15
t1=r['thresholds']['coarse_to_fine_record']; t2=r['thresholds']['fine_to_no_read_record']

def metrics(values):
    return dict(mean=float(np.mean(values)),se=float(np.std(values,ddof=1)/np.sqrt(len(values))))

def run(seed,N=40000):
    rng=np.random.default_rng(seed)
    stats={name:{key:[] for key in ['risk','physical','work','read','activation']}
           for name in ['adaptive','none','fine','coarse','erased']}
    remaining=N
    while remaining:
        n=min(500,remaining); remaining-=n
        xpast=np.fft.ifft2(np.fft.fft2(rng.normal(size=(n,L,L)),axes=(-2,-1))/np.sqrt(K),axes=(-2,-1)).real
        R=np.mean(xpast[:,:4,:4],axis=(1,2))+np.sqrt(noise)*rng.normal(size=n)
        x0=np.fft.ifft2(np.fft.fft2(xpast,axes=(-2,-1))*decay+
                       np.fft.fft2(rng.normal(size=(n,L,L)),axes=(-2,-1))*innovation,axes=(-2,-1)).real
        y0=np.mean(x0[:,:4,:4],axis=(1,2))
        z=[np.mean(x0[:,:ell,:ell],axis=(1,2))+np.sqrt(noise)*rng.normal(size=n) for ell in [2,4]]
        xfree=np.fft.ifft2(np.fft.fft2(x0,axes=(-2,-1))*decay+
                          np.fft.fft2(rng.normal(size=(n,L,L)),axes=(-2,-1))*innovation,axes=(-2,-1)).real
        # All policies share environmental innovations and hypothetical reader noises.
        # Only the chosen z enters the controller; other z is for paired diagnostics.
        batch={}
        for name in stats:
            if name=='adaptive':
                j=np.where(abs(R)<t1,1,np.where(abs(R)<t2,0,-1))
            elif name=='none':j=np.full(n,-1)
            elif name=='fine':j=np.zeros(n,dtype=int)
            else:j=np.ones(n,dtype=int)
            m=p['past_gain']*R
            for k,port in enumerate(p['ports']):
                ind=j==k
                if name=='erased':m[ind]=port['Cz']/port['Vz']*z[k][ind]
                else:m[ind]+=port['kf']/port['conditional_variance']*(z[k][ind]-port['Cz']/p['VR']*R[ind])
            u=-p['U']*np.sign(m)*(abs(m)>D/2)
            xend=xfree+u[:,None,None]*response
            yend=np.mean(xend[:,:4,:4],axis=(1,2))
            charge=np.where(j==0,.001,np.where(j==1,.014,0))
            work=u*np.sum(Bvec*(xend-x0),axis=(1,2))
            batch[name]=yend*yend+charge
            # Quantized/rounded adaptive policy; not a quantization of the baselines.
            quant=lambda x:np.round((np.clip(x,-4,4)+4)*65535/8)*8/65535-4
            Rq=quant(R); jq=np.where(abs(Rq)<np.round(t1*2**20)/2**20,1,
                         np.where(abs(Rq)<np.round(t2*2**20)/2**20,0,-1))
            mq=np.round(p['past_gain']*2**16)/2**16*Rq
            for k,port in enumerate(p['ports']):
                ind=jq==k; bf=port['kf']/port['conditional_variance']
                cR=p['past_gain']-bf*port['Cz']/p['VR']
                mq[ind]=np.round(cR*2**16)/2**16*Rq[ind]+np.round(bf*2**16)/2**16*quant(z[k][ind])
            mq=np.round(mq*2**16)/2**16
            uq=-p['U']*np.sign(mq)*(abs(mq)>D/2)
            yq=np.mean(xfree[:,:4,:4],axis=(1,2))+p['alpha']*uq
            cq=np.where(jq==0,.001,np.where(jq==1,.014,0))
            for key,value in [('risk',yend*yend+charge),('physical',yend*yend),
                              ('work',work),('read',j>=0),('activation',u!=0)]:
                stats[name][key].append(value)
            if name=='adaptive':
                stats[name].setdefault('finite_risk',[]).append(yq*yq+cq)
        for name in stats:
            if name!='adaptive':
                stats[name].setdefault('risk_minus_adaptive',[]).append(batch[name]-batch['adaptive'])
    return {name:{key:metrics(np.concatenate(chunks)) for key,chunks in vals.items()} for name,vals in stats.items()}

out={'model':'Full 32x32 real field FFT trajectories; given Gaussian sensor law; noisy finite force.',
     'seeds':[],'independence':'Separate physical representation; same informed root and previously read formulas.'}
for seed in [80101,80102,80103]:
    row=run(seed); out['seeds'].append(dict(seed=seed,runs=40000,results=row))
    print(seed,json.dumps(row),flush=True)
(HERE/'TRAJECTORIES.json').write_text(json.dumps(out,indent=2)+'\n')
