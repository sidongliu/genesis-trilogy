"""Independent root implementation of this batch's symbolic and finite checks."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib
import json
import math
import re
import sys
import numpy as np
import sympy as s
from scipy.integrate import quad
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

XSTAR=brentq(lambda x:np.tan(x/2)-x,2.,2.8)
ZETA=(1-np.cos(XSTAR))/XSTAR

def two_chiral():
    u,v,k=s.symbols('u v k',real=True)
    # Constant stresses suffice to check the exact swapped-coordinate particular solutions.
    f,g=s.symbols('f g',real=True)
    A=-k*f*u**2/2; B=-k*f*u**3/6
    C=-k*g*v**2/2; D=-k*g*v**3/6
    phi=(A+v*B+C+u*D)/(1+u*v)
    residuals=[s.diff(phi,u,2)+2*v/(1+u*v)*s.diff(phi,u)+k*f,
               s.diff(phi,v,2)+2*u/(1+u*v)*s.diff(phi,v)+k*g,
               s.diff(phi,u,v)+2*phi/(1+u*v)**2]
    assert all(s.simplify(x)==0 for x in residuals)
    a,b,c,p=s.symbols('a b c p')
    Ku,Kv,duu,dvv=s.symbols('Ku Kv du dv')
    x,y=s.symbols('x y')
    residual=(p-a)+(p+a)*x*y-b*x-c*y-s.Function('K')(x,y)
    assert s.diff(residual,x)==(p+a)*y-b-s.diff(s.Function('K')(x,y),x)
    assert s.diff(residual,y)==(p+a)*x-c-s.diff(s.Function('K')(x,y),y)
    # General differentiable stresses, not only the constant-source special case.
    Af,Bf,Ah,Bh=s.Function('Af')(u),s.Function('Bf')(u),s.Function('Ah')(v),s.Function('Bh')(v)
    ffun,hfun=s.Function('f')(u),s.Function('h')(v)
    general=(Af+v*Bf+Ah+u*Bh)/(1+u*v)
    rules={s.diff(Af,u,2):-k*ffun,s.diff(Bf,u,2):-k*u*ffun,
           s.diff(Ah,v,2):-k*hfun,s.diff(Bh,v,2):-k*v*hfun,
           s.diff(Bf,u):u*s.diff(Af,u)-Af,s.diff(Bh,v):v*s.diff(Ah,v)-Ah}
    generic=[s.diff(general,u,2)+2*v/(1+u*v)*s.diff(general,u)+k*ffun,
             s.diff(general,v,2)+2*u/(1+u*v)*s.diff(general,v)+k*hfun,
             s.diff(general,u,v)+2*general/(1+u*v)**2]
    assert all(s.simplify(x.subs(rules))==0 for x in generic)
    return {'three_field_equation_residuals':[str(s.simplify(x)) for x in residuals],
            'general_differentiable_source_residuals':[str(s.simplify(x.subs(rules))) for x in generic],
            'echo_residual_derivatives_checked':True}

def rational_inverse():
    a,b,c,p=Q(3,2),Q(-1,7),Q(1,3),Q(4)
    # K is bilinear after the two positive impulsive sources, so roots and noise residuals are rational.
    kap,ef,eg,uf,vg=Q(1,20),Q(1,1000),Q(1,2000),Q(1,2),Q(-1,4)
    def K(u,v): return -kap*ef*(u-uf)*(1+v*uf)-kap*eg*(v-vg)*(1+u*vg)
    times=[Q(1),Q(2),Q(3)]; returns=[]
    for u in times:
        intercept=(p-a)-b*u-K(u,Q(0))
        slope=(p+a)*u-c-K(u,Q(1))+K(u,Q(0))
        returns.append(-intercept/slope)
    theta=s.Matrix([s.Rational(x.numerator,x.denominator) for x in (a,b,c)])
    cases=[]
    for noise in (Q(0),Q(1,10**8),Q(-1,10**7)):
        measured=[v+noise*(i+1) for i,v in enumerate(returns)]
        M=s.Matrix([[1-u*v,u,v] for u,v in zip(times,measured)])
        y=s.Matrix([p*(1+u*v)-K(u,v) for u,v in zip(times,measured)])
        recovered=M.inv()*y; residual=y-M*theta
        assert recovered-theta==M.inv()*residual
        e2=((recovered-theta).T*(recovered-theta))[0]
        fb=sum(x*x for x in M.inv())*(residual.T*residual)[0]
        assert e2<=fb
        if noise==0: assert recovered==theta
        cases.append(dict(noise=str(noise),exact_identity=True,squared_bound=True))
    return cases

def echo_example():
    # A causally compact switch, not the earlier full-line scattering packet.
    center,width,kappa=3.,.25,.05
    def stress_raw(u):
        z=(u-center)/width
        if abs(z)>=1: return 0.
        gp=-2*z*np.exp(-1/(1-z*z))/(width*(1-z*z)**2)
        return gp*gp/4
    norm=quad(stress_raw,center-width,center+width,epsabs=1e-12)[0]
    F=lambda u:.25*stress_raw(u)/norm
    moments=np.array([quad(lambda u:u**j*F(u),center-width,center+width,
                           epsabs=1e-12)[0] for j in range(3)])
    assert abs(moments[0]-.25)<1e-12 and abs(moments[1]-.75)<1e-12
    phib,alpha=3.,.25; emits=np.array([4.,6.,9.])
    clock_factor=2*np.sqrt(alpha)/(1-alpha)
    rows=[]
    for population in (.9,.5):
        coeff=np.array([1+kappa*population*moments[1],
                        -kappa*population*moments[0],kappa*population*moments[2]])
        a,b,c=coeff; invariant=a*a+b*c
        # Inside the usual larger-dilaton cutoff. Outward rays have fixed v;
        # reflected inward rays have fixed u, determined by the receive timestamp.
        returns=-alpha/emits
        recv=(a-phib+c*returns)/((a+phib)*returns-b)
        M=np.column_stack([1-recv*returns,recv,returns])
        y=phib*(1+recv*returns)
        reconstructed=np.linalg.solve(M,y)
        assert np.max(abs(reconstructed-coeff))<1e-11
        assert np.all(recv>emits) and np.all(recv*returns>-1)
        sample=np.linspace(4.,float(max(recv)),80)
        local_phi=(a*(1+alpha)+b*sample-c*alpha/sample)/(1-alpha)
        assert np.all(local_phi>np.sqrt(invariant)) and np.all(local_phi<phib)
        delay=clock_factor*np.log(recv/emits)
        rows.append(dict(population=population,coefficients=coeff.tolist(),invariant=invariant,
                         echoes=returns.tolist(),receive_coordinates=recv.tolist(),
                         proper_return_delays=delay.tolist(),inverse_norm=float(np.linalg.norm(np.linalg.inv(M),2))))
    center_C=(rows[0]['invariant']+rows[1]['invariant'])/2
    for row in rows: row['next_projection_angle']=np.pi/4+10*(row['invariant']-center_C)
    dt=float(np.max(np.abs(np.array(rows[0]['proper_return_delays'])-np.array(rows[1]['proper_return_delays']))))
    assert dt>0 and all(0<r['next_projection_angle']<np.pi/2 for r in rows)
    # Exact source compensation, with independently supplied finite chiral fluxes.
    # This checks a bulk model. It does not derive the reflecting wall's emission law.
    ef,eg=1e-5,2e-5; uf,vg=3.6,-.15
    def K(u,v):
        return -kappa*ef*max(0.,u-uf)*(1+v*uf)-kappa*eg*max(0.,v-vg)*(1+u*vg)
    compensated=[]
    for row in rows:
        a,b,c=row['coefficients']; uu=[]; vv=-alpha/emits
        for t,v in zip(emits,vv):
            fn=lambda u:(a+b*u+c*v-a*u*v+K(u,v))/(1+u*v)-phib
            uu.append(brentq(fn,t,3.99*t,xtol=1e-14))
        uu=np.array(uu); M=np.column_stack([1-uu*vv,uu,vv]); kin=np.array([K(u,v) for u,v in zip(uu,vv)])
        truth=np.array(row['coefficients']); exact=np.linalg.solve(M,phib*(1+uu*vv)-kin)
        naive=np.linalg.solve(M,phib*(1+uu*vv))
        delu=np.array([1.,-.8,.7])*1e-8; measured=uu+delu
        Mt=np.column_stack([1-measured*vv,measured,vv])
        kt=np.array([K(u,v) for u,v in zip(measured,vv)])
        recovered=np.linalg.solve(Mt,phib*(1+measured*vv)-kt)
        residual=phib*(1+measured*vv)-kt-Mt@truth
        error=np.linalg.norm(recovered-truth)
        bound=np.linalg.norm(np.linalg.inv(Mt),2)*np.linalg.norm(residual)
        Ctrue=a*a+b*c; Chat=recovered[0]**2+recovered[1]*recovered[2]
        Cbound=np.sqrt(4*a*a+b*b+c*c)*bound+bound*bound
        assert np.max(abs(exact-truth))<1e-10 and error<=bound+1e-11 and abs(Chat-Ctrue)<=Cbound+1e-11
        compensated.append(dict(population=row['population'],source_compensation_residual=float(np.max(abs(exact-truth))),
            naive_coefficient_bias=float(np.linalg.norm(naive-truth)),measured_coefficient_error=float(error),
            error_bound=float(bound),invariant_error=float(abs(Chat-Ctrue)),invariant_bound=float(Cbound)))
    return dict(source_moments=moments.tolist(),source_support=[center-width,center+width],
                kappa=kappa,phib=phib,observer_alpha=alpha,emit_coordinates=emits.tolist(),
                branches=rows,maximum_delay_difference=dt,
                delay_only_input_energy_lower_at_error_point_1=(1-2*np.sqrt(.1*.9))/(ZETA*dt),
                compensated=compensated,scope='Bulk mean-source inverse; wall/clock/probe stress calibration and timing POVM remain supplied.')

def delay_bound():
    rng=np.random.default_rng(709)
    maximum_violation=0.; examples=[]
    # Includes mixed input on sensor plus arbitrary reference qubit; the retained ancilla is not discarded first.
    for j in range(80):
        energies=rng.uniform(0,6,4); dt=rng.uniform(.01,1.5)
        Z=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)); rho=Z@Z.conj().T; rho/=np.trace(rho)
        phase=np.kron(np.diag(np.exp(-1j*dt*energies)),np.eye(2))
        out=phase@rho@phase.conj().T
        trace=.5*np.abs(np.linalg.eigvalsh(rho-out)).sum()
        E=float(np.trace(rho@np.kron(np.diag(energies),np.eye(2))).real)
        z=ZETA*E*dt
        bound=1. if z>=1 else np.sqrt(z*(2-z))
        maximum_violation=max(maximum_violation,trace-bound)
        assert trace<=bound+1e-12
        if j<3: examples.append(dict(energy=E,delay=dt,trace_distance=float(trace),bound=float(bound)))
    # Counterexample to extrapolating the statement to channels with a separate unpriced marker.
    marker=np.diag([1.,-1.]); state=np.ones((2,2))/2
    assert .5*np.abs(np.linalg.eigvalsh(state-marker@state@marker)).sum()>1-1e-12
    # Sharpness is over the full model class with opposite branch delays, not every fixed sensor.
    sharp=[]
    for error in (0.,.01,.1,.3,.49):
        target=2*np.sqrt(error*(1-error)); prob=(1-target)/(1-np.cos(XSTAR))
        psi=np.array([np.sqrt(1-prob),np.sqrt(prob/2),np.sqrt(prob/2)])
        after=psi*np.exp(-1j*np.array([0.,XSTAR,-XSTAR]))
        D=.5*np.abs(np.linalg.eigvalsh(np.outer(psi,psi)-np.outer(after,after.conj()))).sum()
        E=prob*XSTAR
        assert abs(D-np.sqrt(1-target*target))<1e-12
        assert abs(E-(1-target)/ZETA)<1e-12
        sharp.append(dict(error=error,mean_energy=E,helstrom_error=(1-D)/2,excited_probability=prob))
    return dict(random_mixed_ancilla_cases=80,maximum_violation=maximum_violation,examples=examples,
                sharp_signed_delay_family=sharp,scalar_constant=ZETA,scalar_maximizer=XSTAR,
                qualification='Only a branch-dependent translation of independently initialized probe inputs; a separate readable marker is not covered.')

def structure():
    rows=[]
    for pid,name in [('HAFF-D','HAFF_D_manuscript.tex'),('QR-B','QRAIF_B_manuscript.tex')]:
        text=(ROOT/'papers'/pid/name).read_text()
        labels=re.findall(r'\\label\{([^}]+)\}',text); refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
        cited={k.strip() for block in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',text) for k in block.split(',')}
        items=set(re.findall(r'\\bibitem\{([^}]+)\}',text))
        assert len(labels)==len(set(labels)) and set(refs)<=set(labels) and cited<=items
        invisible=[dict(line=text[:i].count('\n')+1,codepoint=f'U+{ord(ch):04X}')
                   for i,ch in enumerate(text) if ord(ch) in (0x200b,0x200c,0x200d,0x2060,0xfeff)]
        rows.append(dict(paper=pid,labels=len(labels),cited=len(cited),invisible_characters=invisible,
                         statistical_watermark='not tested; no removal guarantee'))
    return rows

def inventory():
    # Current local hashes only, not a re-run of the earlier corpus science audit or queue mutation.
    rows=[]
    for entry in json.loads((ROOT/'coordination/paper_inventory.json').read_text()):
        pid=entry['paper']; path=ROOT.parent/entry['path']; prov=json.loads((path.parent/'PROVENANCE.json').read_text())
        text=path.read_text(); revisions=prov.get('later_revisions',[]); digest=hashlib.sha256(path.read_bytes()).hexdigest()
        hashes=[r.get('sha256') for r in revisions]
        rows.append(dict(paper=pid,path=str(path.relative_to(ROOT)),sha256=digest,lines=len(text.splitlines()),
             differs_from_july=digest!=prov['source_sha256'],
             hash_registered=(digest==prov['source_sha256'] or digest in hashes),
             last_recorded_revision=(revisions[-1].get('round','') if revisions else ''),
             current_full_science_and_prose_acceptance='not inferred from metadata',
             post_14_independent_audit='pending'))
    assert len(rows)==29 and len({r['paper'] for r in rows})==29
    (HERE/'CURRENT_CORPUS.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    return dict(papers=len(rows),registered=sum(r['hash_registered'] for r in rows),
                unchanged_from_july=[r['paper'] for r in rows if not r['differs_from_july']])

def main():
    results=dict(two_chiral=two_chiral(),rational_inverse=rational_inverse(),echo_example=echo_example(),delay_bound=delay_bound())
    if '--sources' in sys.argv: results['sources']=structure()
    if '--inventory' in sys.argv: results['inventory']=inventory()
    (HERE/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
