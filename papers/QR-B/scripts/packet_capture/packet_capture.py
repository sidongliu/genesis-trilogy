"""Sequential finite-port collection; an independent full linear-optics check."""
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent

def design(n, cap):
    f = 1 / math.sqrt(n)
    y = 0.
    angles = []
    for _ in range(n):
        angle = min(cap, math.atan2(f, y))
        angles.append(angle)
        y = y * math.cos(angle) + f * math.sin(angle)
    return np.array(angles), y * y

def full_modes(angles):
    """Propagate all port annihilators, not the scalar design recursion."""
    n = len(angles)
    matrix = np.eye(n + 1, dtype=complex)
    for j, theta in enumerate(angles):
        rows = matrix[[j, n]].copy()
        matrix[j] = math.cos(theta) * rows[0] - 1j * math.sin(theta) * rows[1]
        matrix[n] = -1j * math.sin(theta) * rows[0] + math.cos(theta) * rows[1]
    prepared = np.r_[np.ones(n) / math.sqrt(n), 0.]
    output = matrix @ prepared
    return dict(xi=float(abs(output[-1]) ** 2),
                remainder=float(np.sum(abs(output[:-1]) ** 2)),
                norm_error=float(abs(np.linalg.norm(output) ** 2 - 1)),
                unitarity_error=float(np.linalg.norm(matrix @ matrix.conj().T - np.eye(n + 1))))

def main():
    cap = .5
    rows = []
    for n in (8, 16, 32, 64, 128, 148, 256):
        angles, xi = design(n, cap)
        check = full_modes(angles)
        assert abs(check['xi'] - xi) < 2e-13 and check['unitarity_error'] < 2e-12
        rows.append(dict(ports=n, cap=cap, xi=xi, deficit=n * (1 - xi),
                         pulse_area_sum=float(angles.sum()), checks=check))
    full_angles = np.array([math.atan2(1., math.sqrt(j)) for j in range(16)])
    full = full_modes(full_angles)
    assert abs(full['xi'] - 1) < 1e-13
    # Independent discrete control enumeration for a two-port permitted grid.
    f = 1 / math.sqrt(2)
    allowed = [0., .25, .5]
    exhaustive = max((f * math.sin(a) * math.cos(b) + f * math.sin(b)) ** 2
                     for a in allowed for b in allowed)
    greedy, continuous_value = design(2, .5)
    assert np.allclose(greedy, [.5, .5]) and abs(exhaustive - continuous_value) < 1e-14
    report = dict(rows=rows, unrestricted_16_port_capture=full,
                  two_port_grid_exhaustive=exhaustive,
                  min_uniform_ports_for_99_percent=148,
                  caveat='Exact finite collision ports and supplied pulse clock; not a full continuous-field trap or thermal apparatus.')
    (HERE / 'packet_capture.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
