"""Finite autonomous history-clock benchmark, not a local field-contact model."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm, block_diag

HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
I = np.eye(2)
dim = 16  # sensor, retained body, two initially thermal reset ports

def on_sensor(U):
    return np.kron(U, np.eye(8))

def swap_sensor(port):
    mat = np.zeros((dim, dim))
    for j in range(dim):
        bits = [(j >> (3-k)) & 1 for k in range(4)]
        bits[0], bits[port] = bits[port], bits[0]
        target = sum(bits[k] << (3-k) for k in range(4))
        mat[target, j] = 1.
    return mat

def controlled_body():
    return block_diag(np.eye(8), np.kron(X, np.eye(4)))

def run():
    gates = [on_sensor(expm(-.27j*X)), controlled_body(), swap_sensor(2),
             on_sensor(expm(-.39j*X)), controlled_body(), swap_sensor(3)]
    m, J = len(gates), .7
    walk = np.zeros((m+1, m+1))
    path = [np.eye(dim)]
    for gate in gates:
        path.append(gate@path[-1])
    for j in range(1, m+1):
        walk[j, j-1] = walk[j-1, j] = J*np.sqrt(j*(m-j+1))
    W = block_diag(*path)
    H0 = np.kron(walk, np.eye(dim))
    H = W@H0@W.conj().T + J*m*np.eye((m+1)*dim)
    T = np.pi/(2*J)
    U = expm(-1j*T*H)
    launch = np.eye((m+1)*dim)[:, :dim]
    desired = np.zeros_like(launch, dtype=complex)
    phase = np.exp(-1j*J*m*T)*(-1j)**m
    desired[m*dim:(m+1)*dim] = phase*path[-1]
    residual = np.linalg.norm(U@launch-desired, 2)
    assert residual < 3e-14
    returned = expm(-2j*T*H)@launch
    return_residual = np.linalg.norm(returned-launch, 2)
    assert return_residual < 4e-14
    rows = []
    for delta in [.001, .02, .1]:
        actual = expm(-1j*(T+delta)*H)@launch
        block = actual[m*dim:(m+1)*dim]
        prob = np.trace(block.conj().T@block).real/dim
        exact_prob = np.cos(J*delta)**(2*m)
        assert abs(prob-exact_prob) < 2e-14
        # Common scalar energy shift is removed only for this operational error.
        operational = np.linalg.norm(np.exp(1j*J*m*delta)*actual-desired, 2)
        assert operational <= J*m*abs(delta)+2e-14
        rows.append(dict(timing_error=delta, arrival_probability=prob,
                         exact_probability=exact_prob, operator_error=operational,
                         operator_bound=J*m*abs(delta)))
    end = np.zeros((m+1, m+1)); end[m, m] = 1.
    halt_commutator = np.linalg.norm(walk@end-end@walk, 2)
    assert halt_commutator > 0
    result = dict(gates=m, clock_dimension=m+1, data_dimension=dim,
        coupling_scale=J, arrival_time=T, spectrum_min=float(np.linalg.eigvalsh(H).min()),
        spectrum_max=float(np.linalg.eigvalsh(H).max()), initial_clock_energy=J*m,
        endpoint_operator_residual=residual, roundtrip_undo_residual=return_residual,
        timing=rows, halt_commutator=halt_commutator,
        meaning='One autonomous finite unitary circuit at an arrival; roundtrip undoes all gates.',
        missing='No stable halt, continuum switch, energy-intertwining battery, physical local wall or Gibbs-port transport. The positive energy shift is retained in the resource account.')
    (HERE/'CLOCK.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    run()
