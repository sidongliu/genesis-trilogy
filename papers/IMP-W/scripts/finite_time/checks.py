"""Root calculations from the candidate equations, not imports of Claude code.

The reviewer saw reports and candidate text first. This is informed review.
This file checks small finite claims; it is not a replay of the long simulations.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
import json
import argparse
from pathlib import Path
import mpmath as mp
import numpy as np

mp.mp.dps = 80


def entropy(p):
    return -p * mp.log(p) - (1-p) * mp.log(1-p) if 0 < p < 1 else mp.mpf(0)


def subject():
    overlap = mp.mpf('.8')**7
    gains = [mp.mpf('.90')*mp.sqrt(1-overlap**2),
             mp.mpf('.98')*mp.sqrt(1-overlap**2)]
    states = [(sign, level) for sign in (1, -1) for level in (0, 1)]
    def transition(eta):
        return mp.matrix([[((1-eta) if t[0] == u[0] else eta) *
                           (mp.mpf('.9997') if t[1] == u[1] else mp.mpf('.0003'))
                           for u in states] for t in states])
    def posterior(word, eta):
        K = transition(eta)
        b = mp.matrix([[mp.mpf('.25')]*4])
        for record in word:
            b = b*K
            if record != 'x':
                y = 1 if record == '+' else -1
                for j, (sgn, level) in enumerate(states):
                    b[j] *= (1+y*sgn*gains[level])/2
                b /= sum(b)
        return b
    def confidence(b):
        return (1+abs(sum(b[j]*t[0] for j,t in enumerate(states))))/2
    def copy_entropy(x):
        return entropy((1+mp.sqrt(overlap**2+(1-overlap**2)*x*x))/2)
    s, kappa, d = mp.mpf('.979992'), mp.mpf('.00225388'), mp.mpf('.05')
    def working_value(b):
        m = sum(b[j]*t[0]*gains[t[1]] for j,t in enumerate(states))
        value = -entropy((1+abs(m))/2)
        for y in (1,-1):
            prob = (1+y*m)/2
            by = mp.matrix([[b[j]*(1+y*t[0]*gains[t[1]])/(2*prob)
                             for j,t in enumerate(states)]])
            my = abs(sum(by[j]*t[0]*gains[t[1]] for j,t in enumerate(states)))
            food = mp.log(2)-entropy((1+s*my)/2)
            reset = mp.log(2)-copy_entropy(0)+copy_entropy(my)
            value += prob*max(mp.mpf(0), food-reset-kappa/2)
        return value
    def dq(b, eta):
        r1 = d+s*(1-2*d)
        return d*((r1-d)*working_value(b*transition(eta)**2)-kappa*(2-r1))
    a, b = '-+++xxx+-+', '+--x-+--+-'
    root = mp.findroot(lambda eta: confidence(posterior(a,eta))-
                       confidence(posterior(b,eta)),
                       (mp.mpf('.00019999'),mp.mpf('.00020001')))
    printed = mp.mpf('1.9999976122194e-4')
    checks = {}
    for word in ('-x----++++','++-+------',a,b):
        eta = mp.mpf('.0002') if word in ('-x----++++','++-+------') else root
        post = posterior(word,eta)
        checks[word] = dict(confidence=mp.nstr(confidence(post),35),
                           latch_difference=mp.nstr(dq(post,eta),35))
    # The interval proof can use this rational decimal bracket, not a rounded centre.
    lo = mp.floor(root*mp.mpf(10)**55)/mp.mpf(10)**55
    hi = lo+mp.mpf(10)**-55
    return dict(root=mp.nstr(root,65),
                printed_centre_error=mp.nstr(abs(root-printed),35),
                printed_1e30_claim_holds=bool(abs(root-printed)<mp.mpf('1e-30')),
                rational_bracket=[mp.nstr(lo,58),mp.nstr(hi,58)],
                confidence_gap_at_bracket=[mp.nstr(confidence(posterior(a,t))-
                                         confidence(posterior(b,t)),12) for t in (lo,hi)],
                witnesses=checks)


def graph_polynomials():
    edges = [(i,j) for i in range(4) for j in range(i+1,4)]
    def peer_error(n):
        if n == 0: return F(1,2)
        return sum(F(comb(n,k))*F(1,10)**k*F(9,10)**(n-k)*
                   (1 if 2*k>n else F(1,2) if 2*k==n else 0)
                   for k in range(n+1))
    def physical_error(n): return F(1,20)+F(9,10)*peer_error(n)
    result = {}
    baseline = physical_error(3)
    for routing in ('direct','paths'):
        coefficients = [F(0)]*7
        for removed in product((False,True), repeat=6):
            live = [e for e,dead in zip(edges,removed) if not dead]
            if routing == 'direct':
                reachable = {j for i,j in live if i == 0}
            else:
                reachable = {0}
                while True:
                    nxt = reachable | {v for e in live if set(e)&reachable for v in e}
                    if nxt == reachable: break
                    reachable = nxt
                reachable.remove(0)
            delta = physical_error(len(reachable))-baseline
            k = sum(removed)
            for j in range(7-k):
                coefficients[k+j] += delta*comb(6-k,j)*(-1)**j
        result[routing] = [str(c) for c in coefficients]
    result['baseline'] = str(baseline)
    return result


def maintenance():
    def vote_error(n):
        if n == 0: return .5
        return sum(comb(n,k)*.1**k*.9**(n-k)*
                   (1 if 2*k>n else .5 if 2*k==n else 0) for k in range(n+1))
    def losses(s):
        return np.array([(w*(.05+.9*vote_error(w-1)) if w else 0)/8+
                         (s-w)/16 for w in range(s+1)])
    def all_policies(s,r):
        tables = []
        for w in range(s+1):
            actions = []
            for repair in range(s-w+1):
                row = np.zeros(s+1)
                for recover in range(s-w-repair+1):
                    prob = comb(s-w-repair,recover)*r**recover*(1-r)**(s-w-repair-recover)
                    available = w+repair+recover
                    for after in range(available+1):
                        row[after] += prob*comb(available,after)*.9**after*.1**(available-after)
                actions.append(row)
            tables.append(actions)
        out = []
        for actions in product(*(range(s-w+1) for w in range(s+1))):
            P = np.array([tables[w][a] for w,a in enumerate(actions)])
            A = P.T-np.eye(s+1); A[-1] = 1
            rhs = np.zeros(s+1); rhs[-1] = 1
            pi = np.linalg.solve(A,rhs)
            out.append((float(pi@losses(s)),float(pi@actions),actions))
        return out
    result = {}
    for s in range(2,6):
        costs = all_policies(s,0.)
        boundary = max(((s/16-task)/attempts for task,attempts,_ in costs if attempts>1e-12),default=0)
        full = next(t for t in costs if t[2] == tuple(s-w for w in range(s+1)))
        result[str(s)] = dict(all_deterministic_policies=len(costs),
                             boundary=boundary,
                             always_repair_boundary=(s/16-full[0])/full[1],
                             best_at_035=min(costs,key=lambda t:t[0]+.35*t[1]))
    costs = all_policies(4,.05)
    winner = min(costs,key=lambda t:t[0]+.362*t[1])
    result['positive_recovery'] = dict(policy=list(winner[2]),
                                     cost=winner[0]+.362*winner[1])
    return result


def structural_counterchecks():
    # A bounded positive Hamiltonian can reverse affine orientation, but this
    # reversal is NOT a symmetry of a protocol with a known ground-state baseline.
    H = np.diag([0.,1.]); X = np.array([[0.,1.],[1.,0.]])
    # K and G_w need not have K subset G_w: use the Klein four group.
    K = {(0,0),(1,0)}; Gw = {(0,0),(0,1)}
    # Intrinsic independent classical read errors can nevertheless be common errors.
    # A fixed supplied program can duplicate any learned controller's future kernel.
    return dict(bounded_positive_affine_reversal_residual=float(np.linalg.norm(X@H@X-(np.eye(2)-H))),
                reversal_preserves_known_ground=bool(np.allclose(X@np.array([1.,0.]),np.array([1.,0.]))),
                K_subset_Gw=K.issubset(Gw),normalizer_size=2,correct_kernel_size=len(K&Gw),
                independent_agreeing_wrong_probability=.1**2,
                copied_controller_intervention_law_difference=0.)


def formation_times():
    # Scalar elimination of the two-state/evidence first-passage equations.
    # F_e = 1 + alpha W_(e-1) + (1-alpha) F_(e-1)
    # W_(e-1) = 1 + (1-h) W_e + h F_e, with W_(E-1)=1.
    # Both are W_0 plus a rational offset; no stochastic simulation or large solve.
    E, h = 111, F(1,10)
    out = {}
    for name, alpha in [('never_repair',F(9,200)),('always_repair',F(9,10))]:
        f, w = 1/alpha, F(0)
        for _ in range(1,E):
            f = 1+alpha*w+(1-alpha)*f
            w = (w-1-h*f)/(1-h)
        t0 = 1-w+1/alpha
        out[name] = dict(mean_time=float(t0), rational_numerator=str(t0.numerator),
                         rational_denominator=str(t0.denominator))
    out['uniform_time_upper_bound'] = float(F(E+1)/(F(1,20)*F(9,10)**E))
    return out


def exact_maintenance_certificates():
    h, p, eta, d, K = F(1,10), F(9,10), F(1,10), F(1,20), 8
    def q(n):
        if n == 0: return F(1,2)
        return sum(F(comb(n,j))*eta**j*(1-eta)**(n-j)*
                   (1 if 2*j>n else F(1,2) if 2*j==n else 0) for j in range(n+1))
    def benefit(m):
        return sum(F(comb(m,w))*p**w*(1-p)**(m-w)*
                   (F(w,K)*(F(1,2)-d-(1-2*d)*q(w-1)) if w else F(0))
                   for w in range(m+1))
    out = {}
    for s in range(2,13):
        bs = benefit(s)
        critical = bs/(h*s)
        # All-repair Bellman gaps at the critical price, for every reachable
        # pre-failure working count m, are nonnegative rational numbers.
        gaps = [bs-benefit(m)-h*critical*(s-m) for m in range(s)]
        assert min(gaps) >= 0
        out[str(s)] = dict(critical_price=str(critical),
                          positive_nonzero_m_gaps=all(g>0 for g in gaps[1:]),
                          boundary_gap=str(gaps[0]))
    return out


def compact_noise_schedule():
    # Bloch-vector version of qubit dephasing about equatorial axes.
    # At stage k every dyadic axis j*pi/2**k is visited. The noise family
    # is countably infinite, every individual axis recurs forever, and its
    # cumulative exposure diverges. The partial dephasings are all CPTP.
    v = np.array([1.,0.,0.])
    ideal = v.copy()
    stages = []
    for k in range(6,15):
        n, eps = 2**k, 4.**(-k)
        for j in range(1,n+1):
            axis = np.array([np.cos(np.pi*j/n),np.sin(np.pi*j/n),0.])
            v = eps*v+(1-eps)*axis*np.dot(axis,v)
            ideal = axis*np.dot(axis,ideal)
        stages.append(dict(k=k,partial_endpoint=v.tolist(),norm=float(np.linalg.norm(v)),
                           ideal_endpoint=ideal.tolist()))
    # For a finite family the weighted-fair theorem predicts the common fixed point.
    rng = np.random.default_rng(20261008)
    axes = [np.array([1.,0.,0.]),np.array([0.,1.,0.])]
    w = np.array([.4,.3,.2])
    for step in range(500):
        axis = axes[step%2]
        theta = 1/(1+(step//2))
        w = (1-theta)*w+theta*axis*np.dot(axis,w)
    return dict(countably_many_axes=stages,
                finite_family_example_endpoint=w.tolist(),
                ideal_infinite_norm_lower_bound=float(np.exp(-np.pi**2/32)),
                partial_vs_ideal_uniform_error_bound=1/32)


def interval_root_bracket(subject_result):
    mp.iv.dps = 85
    iv = mp.iv
    ov = iv.mpf('0.8')**7
    gs = [iv.mpf('0.9')*iv.sqrt(1-ov**2),iv.mpf('0.98')*iv.sqrt(1-ov**2)]
    states = [(s,g) for s in (1,-1) for g in (0,1)]
    def conf(word, eta):
        b = [iv.mpf('0.25')]*4
        for record in word:
            b = [sum(b[j]*((1-eta) if src[0]==dst[0] else eta)*
                     (iv.mpf('0.9997') if src[1]==dst[1] else iv.mpf('0.0003'))
                     for j,src in enumerate(states)) for dst in states]
            if record != 'x':
                y = 1 if record=='+' else -1
                b = [bj*(1+y*sgn*gs[g])/2 for bj,(sgn,g) in zip(b,states)]
                total = sum(b)
                b = [bj/total for bj in b]
        return (1+abs(sum(bj*st[0] for bj,st in zip(b,states))))/2
    gaps = [conf('-+++xxx+-+',iv.mpf(t))-conf('+--x-+--+-',iv.mpf(t))
            for t in subject_result['rational_bracket']]
    assert gaps[0].a>0 and gaps[1].b<0
    return dict(dps=85,gap_enclosures=[str(g) for g in gaps],
                certified_sign_change=True)


def passive_information():
    nu, d = F(2,5), F(1,20)
    branches = {'':(F(1,2),F(1,2))}
    previous_entropy = 0.
    accumulated = 0.
    rows = []
    for length in range(1,11):
        next_branches = {}
        for word,(u,v) in branches.items():
            if word:
                u,v = (1-d)*u+d*v,d*u+(1-d)*v
            for y in (-1,1):
                next_branches[word+str(y)] = (u*(1+y*nu)/2,v*(1-y*nu)/2)
        branches = next_branches
        probs = [float(sum(b)) for b in branches.values()]
        joint_entropy = -sum(p*np.log(p) for p in probs)
        one_step = np.log(2)+previous_entropy-joint_entropy
        accumulated += one_step
        divergence = length*np.log(2)-joint_entropy
        rows.append(dict(n=length,divergence=float(divergence),one_step=float(one_step),
                         identity_residual=float(divergence-accumulated)))
        previous_entropy = joint_entropy
    assert max(abs(r['identity_residual']) for r in rows)<1e-12
    return rows


if __name__ == '__main__':
    out = dict(subject=subject(),graph=graph_polynomials(),
               maintenance=maintenance(),structural=structural_counterchecks(),
               formation=formation_times(),exact_maintenance=exact_maintenance_certificates(),
               compact_noise=compact_noise_schedule(),passive_information=passive_information())
    out['interval_root'] = interval_root_bracket(out['subject'])
    parser = argparse.ArgumentParser()
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.output:
        Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(dict(subject=out['subject'],formation=out['formation'],
                              positive_recovery=out['maintenance']['positive_recovery']),indent=2))
    else:
        print(json.dumps(out,indent=2))
