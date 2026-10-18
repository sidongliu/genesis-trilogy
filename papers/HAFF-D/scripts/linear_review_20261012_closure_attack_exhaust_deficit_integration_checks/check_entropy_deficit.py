"""Independent finite checks of the retained-correlation exhaust argument.

No continuum thermalizer, clock, moving wall or sharp-exhaust construction.
"""
import json
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import expit

def h(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p) if 0 < p < 1 else 0.

def entropy(p):
    return float(-sum(x*math.log(x) for x in np.ravel(p) if x > 0))

def markov_words(n, p, strength):
    probs = []
    words = []
    for k in range(1 << n):
        word = [(k >> j) & 1 for j in range(n)]
        q = p if word[0] else 1-p
        for j in range(1, n):
            r = (1-strength)*p+strength*word[j-1]
            q *= r if word[j] else 1-r
        probs.append(q)
        words.append(word)
    return np.array(probs), np.array(words)

n, eps, strength, error = 7, .2, .02, .003
px, words = markov_words(n, eps, strength)
hd = np.sum(words[:, None, :] != words[None, :, :], axis=2)
xy = px[:, None]*error**hd*(1-error)**(n-hd)
assert abs(xy.sum()-1) < 1e-12
py = xy.sum(axis=0)
mi = entropy(px)+entropy(py)-entropy(xy)
t = strength*max(eps, 1-eps)+error
bound = n*(h(eps)-2*h(t))
qx, _ = markov_words(n, .25, .65)
qy, _ = markov_words(n, .27, .4)
dxy = float(np.sum(xy*np.log(xy/(qx[:, None]*qy[None, :]))))
dx = float(np.sum(px*np.log(px/qx)))
dy = float(np.sum(py*np.log(py/qy)))
assert mi >= bound
assert abs(dxy-mi-dx-dy) < 1e-12

# Exact quantum CAR reference with correlations along each species and no
# independence assumed across successive temporal packets within a species.
def car(n):
    z = np.diag([1., -1.]); low = np.array([[0., 1.], [0., 0.]])
    out = []
    for k in range(n):
        op = np.array([[1.]])
        for j in range(n):
            op = np.kron(op, z if j < k else low if j == k else np.eye(2))
        out.append(op)
    return out

ns, beta = 3, .8
one = np.diag([.7, 1.1, 1.4])+np.diag([.2, .17], 1)+np.diag([.2, .17], -1)
a = car(2*ns)
many = np.zeros((1 << (2*ns),)*2, complex)
for offset in (0, ns):
    for i in range(ns):
        for j in range(ns):
            many += one[i,j]*a[offset+i].conj().T@a[offset+j]
levels = np.linalg.eigvalsh(one)
logz_single = float(np.logaddexp(0, -beta*levels).sum())
diagonal = np.zeros(1 << (2*ns))
for k in range(1 << ns):
    occupied = k.bit_count()
    # Both species have the same bit word; mode 0 is the most significant.
    diagonal[(k << ns)|k] = eps**occupied*(1-eps)**(ns-occupied)
energy = float(np.dot(diagonal, np.diag(many).real))
full_d = -entropy(diagonal)+beta*energy+2*logz_single
qx_marginal, _ = markov_words(ns, eps, 0.)
single_d = -entropy(qx_marginal)+beta*energy/2+logz_single
quantum_mi = ns*h(eps)
assert abs(full_d-quantum_mi-2*single_d) < 1e-12
assert single_d >= 0

# Finite Gibbs identity: at the entropy-matched temperature the excess
# energy is exactly T_* D, even for a non-Gaussian correlated output.
pair_energies = np.array([.3,.9])
target_entropy = h(eps)
def thermal_entropy(b):
    return sum(h(float(p)) for p in expit(-b*pair_energies))
b_star = brentq(lambda b: thermal_entropy(b)-target_entropy, .001, 100)
e_actual = eps*pair_energies.sum()
e_star = float(np.dot(pair_energies, expit(-b_star*pair_energies)))
logz = float(np.logaddexp(0, -b_star*pair_energies).sum())
d_star = -target_entropy+b_star*e_actual+logz
assert abs(e_actual-e_star-d_star/b_star) < 1e-12
print(json.dumps({
    'scope':'Finite algebra/entropy diagnostics; no continuum apparatus or attainability proof',
    'adaptive_correlated_words':{'N':n,'epsilon':eps,'one_step_distance_bound':t,
        'actual_mutual_information':mi,'chain_lower_bound':bound,
        'product_species_reference_D':dxy,'D_minus_I':dx+dy,
        'identity_residual':abs(dxy-mi-dx-dy)},
    'quantum_temporally_correlated_reference':{'packets_per_species':ns,
        'D':full_d,'cross_species_MI':quantum_mi,'single_species_D':single_d,
        'identity_residual':abs(full_d-quantum_mi-2*single_d)},
    'entropy_matched_gibbs_identity':{'T_star':1/b_star,'S':target_entropy,
        'actual_energy':float(e_actual),'minimum_energy':e_star,'D':float(d_star),
        'energy_gap':float(e_actual-e_star),'identity_residual':abs(e_actual-e_star-d_star/b_star)},
    'assertions_passed':True},indent=2))
