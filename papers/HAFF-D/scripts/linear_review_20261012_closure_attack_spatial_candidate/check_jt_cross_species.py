"""Finite-core diagnostic of a weak continuum charge identity, not a QFT cutoff proof."""
import json
import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln

C = 2.0
Delta = 1.0
nm = 8
d = nm + 1  # Vacuum plus the first nm one-particle descendants.
kp = np.zeros((d, d), dtype=complex)
for n in range(nm - 1):
    kp[n + 2, n + 1] = np.sqrt((n + 1) * (n + 2 * Delta))
kminus = kp.T.conj()
k0 = np.diag([0] + [Delta + n for n in range(nm)])
k1 = (kp + kminus) / 2
k2 = (kp - kminus) / (2j)
coeff = np.exp((gammaln(np.arange(nm) + 2 * Delta) - gammaln(np.arange(nm) + 1) - gammaln(2 * Delta)) / 2)
obs = np.zeros((d, d), dtype=complex)
obs[1:, 0] = coeff
obs[0, 1:] = coeff
matter_state = np.zeros(d, dtype=complex)
matter_state[:2] = 1 / np.sqrt(2)

rows = []
for ng in [12, 20, 32, 48]:
    a = np.diag(np.sqrt(np.arange(1, ng)), 1)
    chi = (a + a.T) / np.sqrt(2)
    momentum = (a - a.T) / (1j * np.sqrt(2))
    ech = expm(chi)
    e2ch = expm(2 * chi)
    dress = expm(Delta * chi)
    psi = np.zeros((ng, d, d), dtype=complex)
    psi[0] = np.outer(matter_state, matter_state)
    def geom(matrix, x):
        return np.einsum('ab,bjk->ajk', matrix, x)
    def species(matrix, x, which):
        return np.einsum('ab,ibk->iak', matrix, x) if which == 1 else np.einsum('ab,ijb->ija', matrix, x)
    def total(matrix, x):
        return species(matrix, x, 1) + species(matrix, x, 2)
    def kinetic(x):
        return geom(momentum, x) - total(k2, x)
    def ham(x):
        return kinetic(kinetic(x)) / (16 * C) + geom(ech, total(k0 - k1, x)) / (4 * C) + geom(e2ch, x) / (4 * C)
    def a1(x):
        return geom(dress, species(obs, x, 1))
    def a2(x):
        return geom(dress, species(obs, x, 2))
    double_comm = a1(ham(a2(psi))) - a1(a2(ham(psi))) - ham(a2(a1(psi))) + a2(ham(a1(psi)))
    value = np.vdot(psi, double_comm)
    target = Delta * Delta * np.vdot(psi, a1(a2(psi))) / (2 * C)
    rows.append({'geometry_modes': ng, 'one_particle_descendant_modes': nm,
                 'double_commutator_real': float(value.real), 'double_commutator_imag': float(value.imag),
                 'predicted_real': float(target.real), 'absolute_residual': float(abs(value - target)),
                 'continuum_gaussian_prediction': float(np.exp(Delta * Delta) * Delta * Delta / (2 * C))})
print(json.dumps({'C': C, 'Delta': Delta, 'check_type': 'finite-core weak charge identity; no continuum cutoff certificate', 'rows': rows}, indent=2))
