"""Root checks separate from the candidate compiler implementation.

Exact diagonal-span and transition-frequency arithmetic, and a coherent
old-reference code test. No field/clock/thermal attainability simulation.
"""
import itertools
import json
import math
import numpy as np
import sympy as sp

span = []
frequencies = []
for m in (4, 6, 8):
    edges = list(itertools.combinations(range(m), 2))
    index = {edge: j for j, edge in enumerate(edges)}
    rows = []
    for a, b, c, d in itertools.combinations(range(m), 4):
        for positive, negative in (((a,b,c,d), (a,d,b,c)),
                                   ((a,c,b,d), (a,d,b,c))):
            row = [0] * len(edges)
            for u, v in (positive[:2], positive[2:]):
                row[index[tuple(sorted((u,v)))]] += 1
            for u, v in (negative[:2], negative[2:]):
                row[index[tuple(sorted((u,v)))]] -= 1
            rows.append(row)
    rank = sp.Matrix(rows).rank()
    assert rank == len(edges)-m
    vertex = sp.Matrix([[int(v in edge) for v in range(m)] for edge in edges])
    assert vertex.rank() == m
    assert sp.Matrix(rows)*vertex == sp.zeros(len(rows), m)
    span.append({'m': m, 'quadrilateral_rank': rank, 'missing_vertex_directions': m})
    beta = {edge: 5**j for edge, j in index.items()}
    alpha = [5**(len(edges)+j) for j in range(m)]
    k = m//2
    values = []
    for a, b in edges:
        other = [j for j in range(m) if j not in (a,b)]
        for occupied in itertools.combinations(other, k-1):
            delta = alpha[b]-alpha[a]+sum(beta[tuple(sorted((b,s)))]-beta[tuple(sorted((a,s)))] for s in occupied)
            assert delta != 0
            values.append(abs(delta))
    assert len(set(values)) == len(values)
    frequencies.append({'m': m, 'distinct_up_to_sign': len(values)})

L = 2
m = 4*L
negative = sum(1 << j for j in range(m) if j % 4 in (1,3))
source = []
for a, b in itertools.product((0,3,12,15), repeat=L):
    source.append((a | (b << 4)) ^ negative)
assert all(s.bit_count() == 2*L for s in source)
active = next(r for r in range(1,m+1) if math.comb(r,r//2) >= 4**L and 0 <= 2*L-r//2 <= m-r)
fixed = 1 << active
target = [s | fixed for s in range(1 << active) if s.bit_count() == active//2][:len(source)]
assert active == 6 and len(set(target)) == 16
sector = [s for s in range(1 << m) if s.bit_count() == 2*L]
mapping = dict(zip(source, target))
remaining_source = [s for s in sector if s not in mapping]
remaining_target = [s for s in sector if s not in target]
mapping.update(zip(remaining_source, remaining_target))
assert len(set(mapping.values())) == len(sector)

rng = np.random.default_rng(20261012)
amplitude = rng.normal(size=(len(source),3))+1j*rng.normal(size=(len(source),3))
amplitude /= np.linalg.norm(amplitude)
before = np.zeros((1 << m,3), dtype=complex)
after = np.zeros_like(before)
for j, s in enumerate(source):
    before[s] = amplitude[j]
    after[mapping[s]] = amplitude[j]
reference_residual = np.linalg.norm(before.conj().T@before-after.conj().T@after)
fixed_probability = sum(np.vdot(after[s],after[s]).real for s in range(1 << m) if (s >> active) == 1)
assert reference_residual < 1e-14 and abs(fixed_probability-1) < 1e-14
print(json.dumps({'scope':'Exact finite algebra and retained-reference diagnostic only',
                  'diagonal_span':span, 'transition_frequencies':frequencies,
                  'two_cycle_code':{'full_neutral_dimension':len(sector), 'support_dimension':len(source),
                                    'active_modes':active, 'fixed_mode_probability':fixed_probability,
                                    'old_reference_residual':float(reference_residual)},
                  'assertions_passed':True}, indent=2))
