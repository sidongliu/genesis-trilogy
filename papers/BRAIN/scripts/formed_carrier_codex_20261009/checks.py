"""Finite record experiment and exact noisy local compiler, root self-check."""
from pathlib import Path
from collections import deque
import itertools
import json
import math
import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
K = 4
D = 2**K
ETA = .1
NU = 1-2*ETA
GAMMA = 2e-5
AMPLITUDE = math.pi
HORIZON = 4096.
GROUP = np.array([0, 1, 1, 0])
SIGNS = np.array([1, 1, -1, -1])
G = SIGNS[:, None]*np.eye(2)[GROUP]
BITS = ((np.arange(D)[:, None] >> np.arange(K-1, -1, -1)) & 1)
AVALS = 2*BITS@G
RATES = -.5*GAMMA*np.sum((AVALS[:, None]-AVALS[None, :])**2, axis=2)
EDGES = [(0, 1), (1, 2), (2, 3)]
PAIRS = list(itertools.combinations(range(K), 2))

def basis(occupied):
    index = sum(1 << (K-1-i) for i in occupied)
    v = np.zeros(D, dtype=complex)
    v[index] = 1
    return v

ESEED = np.column_stack([basis([1]), basis([0])])
INPUTS = np.column_stack([np.outer(ESEED[:, a], ESEED[:, b].conj()).ravel(order='F')
                         for a, b in [(0,0), (1,1), (0,1)]])

def frame(i, j, sign):
    return np.column_stack([basis([j]), basis([i])]) if sign == 1 else \
        np.column_stack([basis([]), basis([i,j])])

def swap_perm(i, j):
    changed = BITS.copy()
    changed[:, [i,j]] = changed[:, [j,i]]
    return changed@(1 << np.arange(K-1, -1, -1))

def flip_perm(j):
    return np.arange(D) ^ (1 << (K-1-j))

def route(i, j):
    """Shortest local SWAP word for the two labels; known hardware, no noise labels."""
    start = (0,1)
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        pos, word = queue.popleft()
        if pos == (i,j):
            return word
        for a,b in EDGES:
            new = tuple(b if x == a else a if x == b else x for x in pos)
            if new not in seen:
                seen.add(new)
                queue.append((new, word+[('swap',a,b)]))
    raise AssertionError('Hardware graph disconnected')

def gate_perm(gate):
    return swap_perm(gate[1],gate[2]) if gate[0] == 'swap' else flip_perm(gate[1])

def hamiltonian(gate):
    p = gate_perm(gate)
    perm = csr_matrix((np.ones(D), (p, np.arange(D))), shape=(D,D))
    return AMPLITUDE*(eye(D, format='csr')-perm)/2

GENERATORS = {}
def generator(gate):
    if gate not in GENERATORS:
        h = hamiltonian(gate)
        GENERATORS[gate] = (-1j*(kron(eye(D),h)-kron(h.T,eye(D)))
                            +diags(RATES.ravel(order='F'))).tocsr()
    return GENERATORS[gate]

def evolve(word):
    states = INPUTS.copy()
    ideal = ESEED.copy()
    for gate in word:
        states = expm_multiply(generator(gate), states)
        ideal = ideal[gate_perm(gate)]
    return states, ideal

def decode_graph(sums, n):
    edge = 25*np.abs(sums) > 8*n
    negative = edge & (sums < 0)
    # Prefer a negative relation (dark even code); otherwise first present edge.
    has_negative = np.any(negative, axis=1)
    chosen = np.where(has_negative, np.argmax(negative,axis=1), np.argmax(edge,axis=1))
    has_edge = np.any(edge,axis=1)
    selected_sign = np.where(has_negative,-1,1)
    # No learned edge leaves the initial odd encoding in place.
    chosen = np.where(has_edge, chosen, 0)
    return 2*chosen+(selected_sign == -1)

def experiments(coefficients):
    budgets = [8,16,32,64,128,256,512]
    blocks = []
    for seed in [63101,63102,63103]:
        rng = np.random.default_rng(seed)
        runs = 20000
        sums = np.zeros((runs,len(PAIRS)),dtype=np.int32)
        out = {}
        for t in range(1,max(budgets)+1):
            source = rng.choice([-1,1],size=(runs,2))
            errors = np.where(rng.random((runs,K)) < ETA,-1,1)
            readings = source[:,GROUP]*SIGNS*errors
            sums += np.column_stack([readings[:,i]*readings[:,j] for i,j in PAIRS])
            if t in budgets:
                f = decode_graph(sums,t)
                values = np.array([coefficients[x]['risk'](t) for x in f])
                counts = np.bincount(f,minlength=12)
                true_edge = np.array([GROUP[i] == GROUP[j] for i,j in PAIRS])
                true_sign = np.array([SIGNS[i]*SIGNS[j] for i,j in PAIRS])
                learned_edge = 25*np.abs(sums) > 8*t
                correct = np.all(learned_edge == true_edge,axis=1) & np.all(
                    ~true_edge | (np.sign(sums) == true_sign),axis=1)
                durations = np.array([coefficients[x]['time'] for x in f])
                u = dict(mean=float(values.mean()), second=float(np.mean(values**2)),
                    graph_correct=float(correct.mean()), counts=counts.tolist(),
                    gate_count=float(durations.mean()), runs=runs)
                out[t] = u
        blocks.append(dict(seed=seed,rows=out))
    table = []
    for n in budgets:
        rows = [b['rows'][n] for b in blocks]
        mean = sum(r['mean'] for r in rows)/3
        count = sum(r['runs'] for r in rows)
        counts = np.sum([r['counts'] for r in rows],axis=0)
        selected_risks = np.array([coefficients[x]['risk'](n) for x in range(12)])
        variance = float(np.sum(counts*(selected_risks-mean)**2)/count)
        se = math.sqrt(variance/count)
        average_gates = sum(r['gate_count'] for r in rows)/3
        worst_gates = max(v['time'] for v in coefficients.values())
        bound = min(1.,(1-math.exp(-4*GAMMA*n))/2
            +min(1,K*(K-1)*math.exp(-n*NU**4/8))/2+16*GAMMA*worst_gates)
        table.append(dict(records=n,reads=K*n,risk=mean,se=se,
            graph_correct=sum(r['graph_correct'] for r in rows)/3,
            selection_counts=counts.tolist(),average_gate_count=average_gates,
            metric_charge=average_gates*math.pi**2,
            finite_risk_certificate=bound,
            priced_account=mean+1e-5*K*n+1e-5*average_gates*math.pi**2))
    return blocks, table

def main():
    coefficients = {}
    numerical_frames = []
    max_cp_defect = 0.
    max_tp_residual = 0.
    for p,(i,j) in enumerate(PAIRS):
        for sign in [1,-1]:
            word = route(i,j)+([('flip',j)] if sign == -1 else [])
            states, ideal = evolve(word)
            e = frame(i,j,sign)
            assert np.max(np.abs(ideal-e)) < 1e-15
            matrices = [states[:,a].reshape(D,D,order='F') for a in range(3)]
            c = np.block([[matrices[0], matrices[2]],
                          [matrices[2].conj().T,matrices[1]]])/2
            target = np.r_[e[:,0],e[:,1]]/math.sqrt(2)
            idealc = np.outer(target,target.conj())
            delta = float(np.sum(np.abs(np.linalg.eigvalsh(c-idealc)))/2)
            cp = max(0.,float(-np.linalg.eigvalsh(c).min()))
            tp = max(abs(np.trace(matrices[0])-1),abs(np.trace(matrices[1])-1),
                     abs(np.trace(matrices[2])))
            max_cp_defect = max(max_cp_defect,cp)
            max_tp_residual = max(max_tp_residual,float(tp))
            assert delta <= 16*GAMMA*len(word)+1e-12
            u = float((np.vdot(e[:,0],matrices[0]@e[:,0])+
                       np.vdot(e[:,1],matrices[1]@e[:,1])).real/4)
            v = float(np.vdot(e[:,0],matrices[2]@e[:,1]).real/2)
            variance = float(np.sum((G[i]-sign*G[j])**2))
            t = len(word)
            def risk(n,u=u,v=v,variance=variance,t=t):
                remaining = HORIZON-n-t
                assert remaining >= 0
                return 1-u-v*math.exp(-4*GAMMA*n-2*GAMMA*remaining*variance)
            index = 2*p+(sign == -1)
            coefficients[index] = dict(risk=risk,time=t)
            numerical_frames.append(dict(index=index,pair=[i,j],sign=sign,
                circuit=word,duration=t,variance=variance,u=u,v=v,
                migration_choi_halftrace=delta,cp_defect=cp,tp_residual=float(tp)))

    # Independent numerical representation: direct matrix ODE instead of vector exponentials.
    word = route(0,3)+[('flip',3)]
    direct = INPUTS.copy()
    for gate in word:
        h = hamiltonian(gate).toarray()
        def rhs(t,z):
            out = []
            for a in range(3):
                rho = z.reshape(D*D,3)[:,a].reshape(D,D,order='F')
                out.append((-1j*(h@rho-rho@h)+RATES*rho).ravel(order='F'))
            return np.column_stack(out).ravel()
        run = solve_ivp(rhs,[0,1],direct.ravel(),method='DOP853',rtol=1e-11,atol=1e-13)
        assert run.success
        direct = run.y[:,-1].reshape(D*D,3)
    exponential,_ = evolve(word)
    ode_residual = float(np.max(np.abs(exponential-direct)))
    assert ode_residual < 5e-10

    # Exact memory-erasure and same-code source identities for correct pairs.
    source = []
    for pair,sign in [((0,3),-1),((0,1),1)]:
        i,j = pair
        e = frame(i,j,sign)
        diag_a = [np.diag(AVALS[:,s]) for s in range(2)]
        compressed = [e.conj().T@a@e for a in diag_a]
        energy = sum(e.conj().T@a@a@e for a in diag_a)
        source.append(dict(pair=pair,sign=sign,compressed=[a.real.tolist() for a in compressed],
            stress_coefficient_matrix=energy.real.tolist()))
    # Positive-orientation protected comparison (same block, artificially equal signs).
    gp = G.copy(); gp[3] = gp[0]
    ap = 2*BITS@gp
    e = frame(0,3,1)
    positive_source = sum(e.conj().T@np.diag(ap[:,s]**2)@e for s in range(2))
    assert np.max(np.abs(positive_source-4*np.eye(2))) < 1e-15
    dark_source = np.array(source[0]['stress_coefficient_matrix'])
    assert np.max(np.abs(dark_source)) < 1e-15

    rng = np.random.default_rng(77301)
    max_robustness = 0.
    for _ in range(10000):
        d = rng.normal(size=(2,3))
        d /= np.linalg.norm(d,axis=1)[:,None]
        d *= rng.random((2,1))*.03
        variance = np.sum((d[0]+d[1])**2)
        max_robustness = max(max_robustness,variance/(4*.03**2))
        assert variance <= 4*.03**2+1e-15

    blocks,table = experiments(coefficients)
    result = dict(model='Fixed signed two-block diagnostic family and four-site effective Lindblad noise; root informed self-check.',
        parameters=dict(K=K,eta=ETA,gamma=GAMMA,amplitude=AMPLITUDE,horizon=HORIZON,
            groups=GROUP.tolist(),signs=SIGNS.tolist(),hardware_edges=EDGES,
            diagnostic_trial_time=1.,initial_dual_rails=[0,1],record_price=1e-5,metric_price=1e-5),
        baseline_risk=(1-math.exp(-4*GAMMA*HORIZON))/2,
        seed_variance=2.,frames=numerical_frames,table=table,seed_blocks=blocks,
        checks=dict(max_cp_defect=max_cp_defect,max_tp_residual=max_tp_residual,
            independent_matrix_ode_residual=ode_residual,
            dark_source=dark_source.tolist(),positive_source=positive_source.real.tolist(),
            max_robustness_ratio=max_robustness),
        limitations=['Diagnostic/storage shared parameter map and independence supplied.',
            'Lindblad bath energy and continuous gate stress not specified.',
            'Finite sampled histories on one fixed four-site noise arrangement, not universal performance.',
            'No actual decoder, biological experiment, independent model review or experience certification.'])
    (HERE/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(table=table,baseline=result['baseline_risk'],checks=result['checks']),indent=2))

if __name__ == '__main__':
    main()
