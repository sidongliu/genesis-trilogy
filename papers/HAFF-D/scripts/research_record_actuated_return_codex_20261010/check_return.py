"""An always-on quantum record acts on the same scalar material action.

Classical mechanics and JT, complete purified quantum internal core.
There is no measurement collapse, external feedback switch or supplied p_R.
"""
from pathlib import Path
import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix, eye, kron, csr_matrix

HERE = Path(__file__).resolve().parent
I, J, k, K = 10., 20., 1., .1
kap, L, gamma = .01, 1., 1/(2*math.pi)
phi0, M0, stiff = 3., 10., 100.
D = 2.
bm0, bp0 = D+kap*M0/2, D-kap*M0/2
cm0 = phi0**2-bm0**2
slope = -phi0*M0/(bp0*bm0)
star = phi0-slope/stiff
E0, y0, target = .95, .5, -.5
m, read_edge, Tclock = 32, 3, 80.
jc = math.pi/(2*Tclock)
offset = .04
clock_mean = jc*m
rest = M0-stiff*(phi0-star)**2/2-E0-clock_mean-offset
ident = np.eye(2)
xx = np.array([[0,1],[1,0]], complex)
yy = np.array([[0,-1j],[1j,0]], complex)
zz = np.diag([1.,-1.])
py = (ident+yy)/2
cy = np.kron(ident-py, np.eye(4))+np.kron(py, np.kron(xx, ident))
sw = np.zeros((8,8), complex)
for p in range(2):
    for r in range(2):
        for b in range(2):
            sw[b*4+r*2+p,p*4+r*2+b] = 1
dim = 8*(m+1)
base = lil_matrix((dim, dim), dtype=complex)
for j in range(1, m+1):
    gate = cy if j == read_edge else sw if j == read_edge+1 else np.eye(8)
    edge = jc*math.sqrt(j*(m-j+1))
    base[j*8:(j+1)*8,(j-1)*8:j*8] = edge*gate
    base[(j-1)*8:j*8,j*8:(j+1)*8] = edge*gate.conj().T
hist = base.tocsr()+clock_mean*eye(dim, format='csr')
zp = kron(eye(m+1), csr_matrix(np.kron(zz, np.eye(4))), format='csr')
pr = kron(eye(m+1), csr_matrix(np.kron(ident, np.kron(np.diag([0.,1.]), ident))), format='csr')
plus = np.ones(2)/math.sqrt(2)
minus = np.array([1.,-1.])/math.sqrt(2)
blank = np.kron(np.array([1.,0.]), plus)
# Columns are the held old reference Q; it is never reset or discarded.
psi0 = np.zeros((dim,2), complex)
psi0[:8,0] = math.sqrt(.9)*np.kron(plus, blank)
psi0[:8,1] = math.sqrt(.1)*np.kron(minus, blank)
ng = 15

def u(phi):
    return stiff*(phi-star)**2/2

def up(phi):
    return stiff*(phi-star)

def eme(th,y,v,vy):
    return I*v*v/2+J*vy*vy/2+k*(th-y)**2/2+K*y*y/2

def expectations(phi, y, psi, lam, chi):
    hv = hist@psi+offset*psi+lam*(phi-phi0)*(zp@psi)+chi*(y-target)**2/2*(pr@psi)
    ec = float(np.vdot(psi,hv).real)
    zr = float(np.vdot(psi,zp@psi).real)
    rr = float(np.vdot(psi,pr@psi).real)
    return hv, ec, zr, rr

def initial(delta):
    cm = cm0+delta
    bm = math.sqrt(phi0**2-cm)
    cp = phi0**2-(bm-kap*M0)**2
    # theta,y,v,vy,Phi,w,C+,C-,u+,v-,eta,Qout,Wy,Wphi,int_Uprime_w
    z = np.array([0.,y0,0.,math.sqrt(2*(E0-.55*y0*y0)/J),
        phi0,0.,cp,cm,0.,0.,0.,0.,0.,0.,0.], complex)
    return np.concatenate([z,psi0.ravel()])

def solve(delta, lam=.2, chi=.05, method='DOP853', rtol=2e-10, end=100.):
    ini = initial(delta)
    def rhs(t,state):
        th,y,v,vy,phi,w,cp,cm,uu,vv,eta,qout,wy,wphi,wu = state[:ng].real
        psi = state[ng:].reshape(dim,2)
        hv,ec,zr,rr = expectations(phi,y,psi,lam,chi)
        e = eme(th,y,v,vy)
        mass = rest+u(phi)+e+ec
        bp = math.sqrt(w*w+(phi*phi-cp)/L**2)
        bm = math.sqrt(w*w+(phi*phi-cm)/L**2)
        power = gamma*v*v/2
        fy = chi*(y-target)*rr
        fp = lam*zr
        eff = up(phi)+fp
        dz = [v,vy,(-k*(th-y)-gamma*v)/I,(-k*(y-th)-K*y-fy)/J,
            w,(bp*power-bm*power-eff*bp*bm)/mass-phi/L**2,
            -2*kap*L**2*power*(bp+w),2*kap*L**2*power*(bm-w),
            1/(bp+w),1/(bm-w),math.sqrt(cm)/(L**2*(bm-w)),2*power,
            fy*vy,fp*w,up(phi)*w]
        return np.concatenate([np.asarray(dz,complex),(-1j*hv).ravel()])
    sol = solve_ivp(rhs,[0.,end],ini,method=method,rtol=rtol,atol=rtol/50,
        max_step=.04,dense_output=True)
    assert sol.success,sol.message
    times = np.linspace(0.,end,1001)
    vals = sol.sol(times)
    columns = []
    for idx,t in enumerate(times):
        th,y,v,vy,phi,w,cp,cm,uu,vv,eta,qout,wy,wphi,wu = vals[:ng,idx].real
        psi = vals[ng:,idx].reshape(dim,2)
        hv,ec,zr,rr = expectations(phi,y,psi,lam,chi)
        e = eme(th,y,v,vy)
        mass = rest+u(phi)+e+ec
        bp = math.sqrt(w*w+phi*phi-cp)
        bm = math.sqrt(w*w+phi*phi-cm)
        pclock = np.sum(abs(psi.reshape(m+1,8,2))**2,axis=(1,2))
        # The only edge that changes R is the actual CY edge.
        a = psi[(read_edge-1)*8:read_edge*8]
        b = psi[read_edge*8:(read_edge+1)*8]
        flow_bound = 2*jc*math.sqrt(read_edge*(m-read_edge+1))*np.linalg.norm(a)*np.linalg.norm(b)
        columns.append([t,rr,ec,e,mass,gamma*v*v,phi,cp,cm,zr,
            np.vdot(psi,psi).real,bm-bp-kap*mass,e+qout+wy-E0,
            ec-(clock_mean+offset)-wy-wphi,u(phi)-u(phi0)-wu,
            offset-abs(lam*(phi-phi0)),phi-math.sqrt(cm),pclock[read_edge-1]+pclock[read_edge],flow_bound,
            np.vdot(psi,hist@psi).real])
    table = np.asarray(columns)
    assert np.min(table[:,4])>0 and np.min(table[:,15])>0 and np.min(table[:,16])>0
    assert np.max(abs(table[:,10]-1))<2e-7
    assert np.max(abs(table[:,11:15]))<2e-7
    pick = [100,200,400,600,800,1000]
    report = dict(delta_Cminus=delta,lambda_sensor=lam,chi_feedback=chi,method=method,
        proper_end=end,initial_mass=M0,initial_mechanical_energy=E0,clock_mean=clock_mean,
        clock_spectral_cutoff=2*clock_mean,rest_mass=rest,old_reference_dimension=2,
        maximum_norm_error=float(np.max(abs(table[:,10]-1))),
        maximum_junction_error=float(np.max(abs(table[:,11]))),
        maximum_mechanical_ledger_error=float(np.max(abs(table[:,12]))),
        maximum_core_ledger_error=float(np.max(abs(table[:,13]))),
        maximum_potential_work_error=float(np.max(abs(table[:,14]))),
        minimum_core_positive_margin=float(np.min(table[:,15])),
        minimum_exterior=float(np.min(table[:,16])),
        maximum_probe_force=float(lam*np.max(abs(table[:,9]))),
        final_record_probability=float(table[-1,1]),final_export=float(vals[11,-1].real),
        Cminus_change=float(vals[7,-1].real-ini[7].real),
        checkpoints=[dict(proper_time=float(table[q,0]),p_record=float(table[q,1]),
            outgoing_power=float(table[q,5]),controller_energy=float(table[q,2]),
            clock_energy=float(table[q,19])) for q in pick],
        scope='Complete quantum internal core on one classical scalar/semiclassical JT mean action; no quantum geometry or thermal renewal')
    return report,table,vals

if __name__ == '__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    results = []
    for lam,chi in [(.2,.05),(0.,.05),(.2,0.)]:
        pair = [solve(d,lam,chi) for d in [-.1,.1]]
        dif = pair[1][1]-pair[0][1]
        results.append(dict(runs=[v[0] for v in pair],
            maximum_record_difference=float(np.max(abs(dif[:,1]))),
            maximum_source_power_difference=float(np.max(abs(dif[:,5]))),
            cumulative_export_difference=float(pair[1][0]['final_export']-pair[0][0]['final_export'])))
        np.savez_compressed(HERE/f'trajectory_lam{lam}_chi{chi}.npz',
            columns=np.array(['tau','pR','core','mechanical','mass','Ptotal','Phi','Cplus','Cminus','Zprobe',
                'norm','junction','mechanical_balance','core_balance','potential_balance','positivity','exterior',
                'record_edge_probability','record_flow_bound','clock_energy']),
            low=pair[0][1],high=pair[1][1])
        print('finished',lam,chi,results[-1]['maximum_source_power_difference'],flush=True)
    (HERE/'RETURN.json').write_text(json.dumps(dict(clock_states=m+1,read_edge=read_edge,
        physical_internal_dimension=dim,purification_columns=2,runs=results),indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)
