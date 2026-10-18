"""Check the CP-map extension against explicit hidden-path/Kraus enumeration."""
from pathlib import Path
import itertools
import json
import math
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
I = np.eye(2)
Z = np.diag([1., -1.])
X = np.array([[0., 1.], [1., 0.]])
H = np.array([[1., 1.], [1., -1.]]) / math.sqrt(2)
GATES = [H, expm(-1j * math.pi / 5 * X), Z]
ALPHA = [.6, .6, 1.4, 1.4]
XI = [.75, .99, .75, .99]
T = np.array([[.96, 0., .04, 0.], [.144, .816, .006, .034],
              [.04, 0., .96, 0.], [.006, .034, .144, .816]])
K = .6

def command(j, history):
    return .7 if j == 0 or history[-1] == 0 else 1.3

def laws(x, a):
    tau = math.exp(-2 * K * (1 - XI[x]) * (1 - ALPHA[x] * a) ** 2)
    p = (1 + math.exp(-2 * K * XI[x] * (1 - ALPHA[x] * a) ** 2)) / 2
    return tau, (p, 1 - p)

def filtered_maps(record):
    # Matrices acting on vec_F(rho), initially weighted identity channels.
    maps = [.25 * np.eye(4, dtype=complex) for _ in range(4)]
    b = np.ones(4) / 4
    prob = 1.
    for j, s in enumerate(record):
        likelihood = []
        next_maps = [np.zeros((4, 4), complex) for _ in range(4)]
        a = command(j, record[:j])
        for x in range(4):
            tau, p = laws(x, a)
            likelihood.append(p[s])
            phase = np.diag([1., tau, tau, 1.])
            gate = np.kron(GATES[j].conj(), GATES[j])
            for y in range(4):
                next_maps[y] += T[x, y] * p[s] * gate @ phase @ maps[x]
        likelihood = np.array(likelihood)
        q = float(b @ likelihood)
        maps = [m / q for m in next_maps]
        b = (b * likelihood) @ T / q
        prob *= q
    return prob, sum(maps)

def enumerated_map(record):
    out = np.zeros((4, 4), complex)
    for states in itertools.product(range(4), repeat=3):
        weight = .25 * T[states[0], states[1]] * T[states[1], states[2]]
        laws_here = [laws(states[j], command(j, record[:j])) for j in range(3)]
        likelihood = weight * math.prod(p[record[j]] for j, (_, p) in enumerate(laws_here))
        for flips in itertools.product(range(2), repeat=3):
            mass = likelihood * math.prod((1 + (-1) ** flips[j] * laws_here[j][0]) / 2
                                          for j in range(3))
            unitary = I.astype(complex)
            for j in range(3):
                unitary = GATES[j] @ (Z if flips[j] else I) @ unitary
            out += mass * np.kron(unitary.conj(), unitary)
    return out

def choi(channel):
    result = np.zeros((4, 4), complex)
    for i, j in itertools.product(range(2), repeat=2):
        basis = np.zeros((2, 2)); basis[i, j] = 1
        mapped = (channel @ basis.reshape(4, order='F')).reshape((2, 2), order='F')
        result += np.kron(mapped, basis) / 2
    return result

def main():
    residuals = []
    total_prob = 0.
    minimum = 1.
    for record in itertools.product(range(2), repeat=3):
        probability, channel = filtered_maps(record)
        explicit = enumerated_map(record)
        residuals.append(float(np.max(abs(probability * channel - explicit))))
        total_prob += probability
        matrix = choi(channel)
        minimum = min(minimum, float(np.linalg.eigvalsh(matrix).min()))
        # Trace preservation for all matrix units, not just one logical state.
        trace_row = np.array([1., 0., 0., 1.])
        assert np.max(abs(trace_row @ channel - trace_row)) < 2e-13
    assert max(residuals) < 2e-13 and abs(total_prob - 1) < 2e-13 and minimum > -2e-13
    report = dict(horizon=3, records=8, logical_gates='H, exp(-i*pi*X/5), Z',
                  explicit_hidden_and_phase_paths_per_record=512,
                  max_map_residual=max(residuals), total_record_probability=total_prob,
                  minimum_conditional_choi_eigenvalue=minimum,
                  scope='Root second representation, not independent-model certification.')
    (HERE / 'joint_channel_checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
