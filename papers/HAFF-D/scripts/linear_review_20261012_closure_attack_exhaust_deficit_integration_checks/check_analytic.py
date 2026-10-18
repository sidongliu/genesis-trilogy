"""Finite algebra checks for the exact direct-reset entropy obstruction.

No carrier simulation or source/clock existence claim. Results print to stdout.
"""
import json
import math


def h(p):
    return 0.0 if p in (0.0, 1.0) else -p * math.log(p) - (1.0-p)*math.log1p(-p)


epsilon, q = 0.1, 0.1
trace = 1.0-q
discriminant = math.sqrt((1.0-q)**2*(1.0-2.0*epsilon)**2
                         + 4.0*(1.0-2.0*q)**2*epsilon*(1.0-epsilon))
eigenvalues = sorted([0.5*(trace+discriminant), 0.5*(trace-discriminant),
                     q*epsilon, q*(1.0-epsilon)], reverse=True)
assert abs(sum(eigenvalues)-1.0) < 1e-14
assert min(eigenvalues) > 0.0
block_determinant = q*(2.0-3.0*q)*epsilon*(1.0-epsilon)
assert abs(0.25*(trace*trace-discriminant*discriminant) - block_determinant) < 1e-14

d_ring = 0.026503
eta = math.exp(-16.0)
e_H = 0.001
t = d_ring+2.0*math.asin(eta)+2.0*e_H
deficit = h(epsilon)-2.0*h(t)
assert deficit > 0.0
nu, central_charge = 1.0, 4.0
joint_maintenance = sum(-v*math.log(v) for v in eigenvalues)
T_H = 1.0/(2.0*math.pi)
T_star = T_H+6.0*nu*joint_maintenance/(math.pi*central_charge)

# Independent scalar check of finite-carrier Gibbs identity (not a CFT model).
energies = (0.0, 1.0, 2.0, 3.0)
beta = 0.7
Z = sum(math.exp(-beta*e) for e in energies)
thermal = [math.exp(-beta*e)/Z for e in energies]
state = (0.4, 0.3, 0.2, 0.1)
S = lambda p: sum(-v*math.log(v) for v in p if v)
D = sum(p*math.log(p/r) for p,r in zip(state,thermal))
gibbs_residual = D-beta*sum(e*(p-r) for e,p,r in zip(energies,state,thermal))+S(state)-S(thermal)
assert abs(gibbs_residual) < 1e-14

# Check scalar root h(epsilon)=2h(t) by bisection on [0,1/2].
lo, hi = 0.0, 0.5
for _ in range(80):
    middle = (lo+hi)/2.0
    if 2.0*h(middle) < h(epsilon):
        lo = middle
    else:
        hi = middle

print(json.dumps({
    "kind": "exact finite algebra and scalar arithmetic, not field simulation",
    "epsilon": epsilon, "q": q, "postnoise_spectrum": eigenvalues,
    "rank": 4, "block_determinant": block_determinant,
    "within_code_min_R_probability": sum(eigenvalues[-2:]),
    "within_code_pair_redundancy_nats": h(sum(eigenvalues[-2:])),
    "joint_A_R_noise_entropy_nats": joint_maintenance,
    "bare_A_noise_entropy_nats": h(epsilon+q*(1.0-2.0*epsilon))-h(epsilon),
    "illustrative_d_ring": d_ring, "illustrative_eta": eta,
    "illustrative_e_H": e_H, "certified_t_if_inputs_hold": t,
    "direct_pair_deficit_nats_per_cycle": deficit,
    "positive_deficit_t_threshold": (lo+hi)/2.0,
    "illustrative_T_star_for_joint_debit": T_star,
    "illustrative_Q_floor_excess_per_cycle": T_star*deficit,
    "illustrative_horizon_excess_per_cycle": 2.0*math.pi*T_star*deficit,
    "gibbs_identity_residual": gibbs_residual,
    "warnings": ["eta=e^-16 is an illustrative near-flat Γ=32 value, not a certified actual pulse",
                 "the referenced d_ring is a source example; no I_H or actual t was computed here",
                 "all gates, species, full task entropy and physical transport remain charged"]
}, indent=2))
