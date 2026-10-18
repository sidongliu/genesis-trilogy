"""Own tensor-neighbour evolution and Ward/record checks; not a platform audit.

Does not import check_return. A different matrix representation and RK45
integrator retain the two-column old purification throughout the coupled ODE.
"""
from pathlib import Path
import json
import math
import numpy as np
import sympy as sy
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent

def ward():
    bp,bm,w,phi,m,a,pp,pm,kap,ll = sy.symbols('bp bm w phi m a pp pm kap ll', positive=True)
    acc = (bp*pm-bm*pp-a*bp*bm)/m-phi/ll**2
    dc_p = -2*kap*ll**2*pp*(bp+w)
    dc_m = 2*kap*ll**2*pm*(bm-w)
    dbp = (w*acc+phi*w/ll**2-dc_p/(2*ll**2))/bp
    dbm = (w*acc+phi*w/ll**2-dc_m/(2*ll**2))/bm
    residual = sy.factor((dbm-dbp-kap*(a*w-pp-pm)).subs(bm,bp+kap*m))
    assert residual == 0, residual
    return 'mass-junction derivative identically zero after beta_minus=beta_plus+kappa*M'

def run(delta):
    count = 33
    omega = math.pi/160
    mean = 32*omega
    q = np.arange(1,count)
    weights = omega*np.sqrt(q*(count-q))
    z = np.repeat([1.,-1.],4)
    record = np.tile([0.,0.,1.,1.],2)
    cx = np.array([[0,1],[1,0]], complex)
    proj = (np.eye(2)+np.array([[0,-1j],[1j,0]]))/2
    read = np.kron(np.eye(2)-proj,np.eye(4))+np.kron(proj,np.kron(cx,np.eye(2)))
    swap = np.eye(8,dtype=complex)[:,[0,4,2,6,1,5,3,7]]
    assert np.max(abs(read.conj().T@read-np.eye(8))) < 1e-15
    assert np.max(abs(swap@swap-np.eye(8))) < 1e-15
    def graph(psi):
        out = mean*psi.copy()
        out[1:] += weights[:,None,None]*psi[:-1]
        out[:-1] += weights[:,None,None]*psi[1:]
        for node, gate in [(3,read),(4,swap)]:
            out[node] += weights[node-1]*((gate-np.eye(8))@psi[node-1])
            out[node-1] += weights[node-1]*((gate.conj().T-np.eye(8))@psi[node])
        return out
    slope = -30/(1.95*2.05)
    center = 3-slope/100
    potential = lambda x: 50*(x-center)**2
    potential_prime = lambda x: 100*(x-center)
    rest = 10-potential(3)-.95-mean-.04
    cm = 9-2.05**2+delta
    cp = 9-(math.sqrt(9-cm)-.1)**2
    initial = np.zeros(15+count*8*2,dtype=complex)
    initial[:15] = [0,.5,0,math.sqrt(2*(.95-.55*.25)/20),3,0,cp,cm,0,0,0,0,0,0,0]
    psi = initial[15:].reshape(count,8,2)
    psi[0,[0,1,4,5],0] = math.sqrt(.9)/2
    psi[0,[0,1,4,5],1] = math.sqrt(.1)*np.array([1,1,-1,-1])/2
    def core(psi,x,y):
        hv = graph(psi)+(.04+.2*(x-3)*z[None,:,None]+.025*(y+.5)**2*record[None,:,None])*psi
        energy = np.vdot(psi,hv).real
        p = np.sum(abs(psi)**2*record[None,:,None]).real
        zz = np.sum(abs(psi)**2*z[None,:,None]).real
        return hv,energy,p,zz
    def components(state):
        th,y,vel,dy,x,dx,cp,cm = state[:8].real
        psi = state[15:].reshape(count,8,2)
        hv,ec,p,zz = core(psi,x,y)
        e = 5*vel**2+10*dy**2+.5*(th-y)**2+.05*y*y
        mass = rest+potential(x)+e+ec
        bp,bm = math.sqrt(dx*dx+x*x-cp),math.sqrt(dx*dx+x*x-cm)
        force_y = .05*(y+.5)*p
        force_phi = .2*zz
        totalpower = vel*vel/(2*math.pi)
        return th,y,vel,dy,x,dx,cp,cm,psi,hv,ec,e,mass,bp,bm,p,zz,force_y,force_phi,totalpower
    def derivative(t,state):
        th,y,vel,dy,x,dx,cp,cm,psi,hv,ec,e,mass,bp,bm,p,zz,fy,fp,power = components(state)
        out = np.empty_like(state)
        out[:15] = [vel,dy,(-(th-y)-vel/(2*math.pi))/10,
            (-(y-th)-.1*y-fy)/20,dx,
            ((bp-bm)*power/2-(potential_prime(x)+fp)*bp*bm)/mass-x,
            -.01*power*(bp+dx),.01*power*(bm-dx),1/(bp+dx),1/(bm-dx),
            math.sqrt(cm)/(bm-dx),power,fy*dy,fp*dx,potential_prime(x)*dx]
        out[15:] = (-1j*hv).reshape(-1)
        return out
    times = np.linspace(0,100,1001)
    sol = solve_ivp(derivative,(0,100),initial,method='RK45',rtol=1e-10,
        atol=2e-12,max_step=.025,t_eval=times)
    assert sol.success,sol.message
    rows,flow_slack,ledger = [],[],[]
    for i,t in enumerate(times):
        state = sol.y[:,i]
        th,y,vel,dy,x,dx,cp,cm,psi,hv,ec,e,mass,bp,bm,p,zz,fy,fp,power = components(state)
        norm = np.vdot(psi,psi).real
        dp = 2*np.vdot(psi*record[None,:,None],-1j*hv).real
        edge = 2*weights[2]*np.linalg.norm(psi[2])*np.linalg.norm(psi[3])
        flow_slack.append(abs(dp)-edge)
        qout,wy,wphi,wu = state[[11,12,13,14]].real
        ledger.append([norm-1,bm-bp-.01*mass,e+qout+wy-.95,ec-mean-.04-wy-wphi,potential(x)-potential(3)-wu])
        rows.append([p,ec,e,mass,power,x,cp,cm,zz,np.vdot(psi,graph(psi)).real])
    own = np.array(rows)
    with np.load(HERE/'trajectory_lam0.2_chi0.05.npz') as data:
        reference = data['low' if delta<0 else 'high'][:,[1,2,3,4,5,6,7,8,9,19]]
    errs = np.max(abs(own-reference),axis=0)
    assert np.max(errs) < 3e-8,errs
    ledger = np.asarray(ledger)
    assert np.max(abs(ledger)) < 3e-8,ledger
    assert max(flow_slack) < 2e-12,max(flow_slack)
    print('independent tensor/RK45 branch',delta,'max difference',float(max(errs)),flush=True)
    return dict(delta_Cminus=delta,maximum_difference=float(max(errs)),
        differences=dict(zip(['pR','core','mechanical','mass','proper_power','Phi','Cplus','Cminus','Zprobe','clock'],map(float,errs))),
        maximum_ledger_norm_junction_error=float(np.max(abs(ledger))),
        record_flow_bound_maximum_violation=float(max(flow_slack)),
        final_export=float(sol.y[11,-1].real)), own

if __name__ == '__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    report = dict(ward_identity=ward(),representation='tensor nearest-neighbour, no imported primary matrices',
        integrator='RK45, primary uses DOP853',old_reference='two columns retained',
        independent_platform_review='not performed; informed root self-audit')
    a,ta = run(-.1)
    b,tb = run(.1)
    report.update(runs=[a,b],maximum_source_power_difference=float(max(abs(tb[:,4]-ta[:,4]))))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
