"""Finite-action, finite-window decisions on one held logical state.

Policy search uses the analytical instrument. Verification separately propagates
hidden-state path masses, phase flips and material source costs. No old scripts
are imported. Costs are declared model inputs, not total apparatus heat.
"""
from functools import lru_cache
from pathlib import Path
import itertools
import json
import math
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ALPHA = np.array([.6, .6, 1.4, 1.4])
XI = np.array([.75, .99, .75, .99])
K = .6
W = 8.
SOURCE_PRICE = .05
READ_PRICE = .002
REPAIR_PRICE = .12
COMMANDS = (.7, 1., 1.3)
HORIZON = 4
T = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        gain = .04 if i // 2 != j // 2 else .96
        collection = (float(j % 2 == 0) if i % 2 == 0 else
                      (.15 if j % 2 == 0 else .85))
        T[i, j] = gain * collection
assert np.allclose(T.sum(axis=1), 1)
PRIOR = np.array([.25, .25, .25, .25])
REPAIR_TO = np.array([1, 1, 3, 3])

def repair_vec(v, flag):
    if not flag:
        return v.copy()
    out = np.zeros(4)
    for i in range(4):
        out[REPAIR_TO[i]] += v[i]
    return out

def branches(b, c, action):
    assert abs(b.sum() - 1) < 1e-12 and min(b) >= -1e-12
    assert min(c) >= -1e-12 and max(c - b) < 1e-12
    a, read, repair = action
    b = repair_vec(b, repair)
    c = repair_vec(c, repair)
    mismatch2 = (1 - ALPHA * a) ** 2
    retain = np.exp(-2 * K * (1 - XI) * mismatch2)
    p = (1 + np.exp(-2 * K * XI * mismatch2)) / 2
    cost = SOURCE_PRICE * float(b @ mismatch2) + read * READ_PRICE + repair * REPAIR_PRICE
    if not read:
        return cost, [(1., b @ T, (c * retain) @ T)]
    out = []
    for likelihood in (p, 1 - p):
        q = float(b @ likelihood)
        if q > 0:
            out.append((q, (b * likelihood / q) @ T,
                        (c * likelihood * retain / q) @ T))
    return cost, out

@lru_cache(None)
def solve(n, queries, repairs, b_tuple, c_tuple):
    b = np.array(b_tuple)
    c = np.array(c_tuple)
    if n == 0:
        return W * (1 - float(c.sum())) / 2, None
    best_value = math.inf
    best_action = None
    for action in itertools.product(COMMANDS, range(min(1, queries) + 1),
                                    range(min(1, repairs) + 1)):
        cost, children = branches(b, c, action)
        value = cost + sum(q * solve(n - 1, queries - action[1], repairs - action[2],
                                    tuple(bb), tuple(cc))[0] for q, bb, cc in children)
        if value < best_value:
            best_value, best_action = value, action
    return best_value, best_action

def policy(n, queries, repairs, b, c):
    value, action = solve(n, queries, repairs, tuple(b), tuple(c))
    node = {'n': n, 'value': value, 'action': action,
            'b': b.tolist(), 'c': c.tolist()}
    if n:
        _, children = branches(b, c, action)
        node['children'] = [policy(n - 1, queries - action[1], repairs - action[2], bb, cc)
                            for _, bb, cc in children]
    return node

def exact_paths(node, mass, phase_mass):
    """No normalized belief recursion: integrate true hidden/phase path masses."""
    if node['n'] == 0:
        return np.array([W * (mass.sum() - phase_mass.sum()) / 2,
                         mass.sum() - phase_mass.sum(), 0., 0., 0.])
    a, read, repair = node['action']
    bm = repair_vec(mass, repair)
    cm = repair_vec(phase_mass, repair)
    result = np.zeros(5)
    for x in range(4):
        mismatch2 = (1 - ALPHA[x] * a) ** 2
        result[0] += bm[x] * (SOURCE_PRICE * mismatch2 + read * READ_PRICE + repair * REPAIR_PRICE)
        result[2] += bm[x] * mismatch2
        result[3] += bm[x] * read
        result[4] += bm[x] * repair
    next_mass = [np.zeros(4) for _ in node['children']]
    next_coherence = [np.zeros(4) for _ in node['children']]
    for x in range(4):
        m2 = (1 - ALPHA[x] * a) ** 2
        p_even = (1 + math.exp(-2 * K * XI[x] * m2)) / 2
        phase = math.exp(-2 * K * (1 - XI[x]) * m2)
        outcomes = (p_even, 1 - p_even) if read else (1.,)
        for s, p in enumerate(outcomes):
            for y in range(4):
                next_mass[s][y] += bm[x] * p * T[x, y]
                next_coherence[s][y] += cm[x] * p * phase * T[x, y]
    for s, child in enumerate(node['children']):
        result += exact_paths(child, next_mass[s], next_coherence[s])
    return result

def simulate(node, c0, trials=200000, seed=91009):
    """Explicit independent hidden transitions, records and logical phase flips."""
    rng = np.random.default_rng(seed)
    x = rng.choice(4, size=trials, p=PRIOR)
    phase_flip = rng.random(trials) < (1 - c0[x] / PRIOR[x]) / 2
    cost = np.zeros(trials)
    source = np.zeros(trials)
    queries = np.zeros(trials)
    repairs = np.zeros(trials)
    active = [(node, np.arange(trials))]
    while active:
        current, indices = active.pop()
        if not current['n']:
            continue
        a, read, repair = current['action']
        if repair:
            x[indices] = REPAIR_TO[x[indices]]
        xx = x[indices]
        m2 = (1 - ALPHA[xx] * a) ** 2
        source[indices] += m2
        queries[indices] += read
        repairs[indices] += repair
        cost[indices] += SOURCE_PRICE * m2 + read * READ_PRICE + repair * REPAIR_PRICE
        phase_flip[indices] ^= rng.random(len(indices)) < (1 - np.exp(-2 * K * (1 - XI[xx]) * m2)) / 2
        if read:
            odd = rng.random(len(indices)) >= (1 + np.exp(-2 * K * XI[xx] * m2)) / 2
        draw = rng.random(len(indices))
        x[indices] = (draw[:, None] > np.cumsum(T[xx], axis=1)).sum(axis=1)
        if read:
            for s in (0, 1):
                active.append((current['children'][s], indices[odd == bool(s)]))
        else:
            active.append((current['children'][0], indices))
    cost += W * phase_flip
    values = np.array([cost, phase_flip, source, queries, repairs])
    return {'mean': values.mean(axis=1).tolist(),
            'standard_error': (values.std(axis=1, ddof=1) / math.sqrt(trials)).tolist(),
            'trials': trials, 'seed': seed}

def summarize(node, c):
    v = exact_paths(node, PRIOR, c)
    assert abs(v[0] - node['value']) < 2e-12
    return {'objective': v[0], 'entanglement_infidelity': v[1] / 2,
            'source_coefficient_sum': v[2], 'expected_retained_bits': v[3],
            'expected_repairs': v[4], 'first_action': node['action']}

def main():
    start = time.monotonic()
    nodes = {}
    rows = {}
    for queries, repairs, name in [(0, 0, 'no_reads_no_repair'), (0, 1, 'no_reads'),
                                   (2, 0, 'no_repair'), (2, 1, 'joint')]:
        solve.cache_clear()
        nodes[name] = policy(HORIZON, queries, repairs, PRIOR, PRIOR)
        rows[name] = summarize(nodes[name], PRIOR)
        rows[name]['solver_states'] = solve.cache_info().currsize
        print(name, json.dumps(rows[name]), flush=True)
    damaged = PRIOR * np.exp(-2 * 20 * K * (1 - XI) * (1 - ALPHA * 1.3) ** 2)
    solve.cache_clear()
    damaged_node = policy(HORIZON, 2, 1, PRIOR, damaged)
    rows['damaged_history'] = summarize(damaged_node, damaged)
    rows['joint']['monte_carlo'] = simulate(nodes['joint'], PRIOR)
    rows['damaged_history']['monte_carlo'] = simulate(damaged_node, damaged, seed=91010)
    params = dict(alpha=ALPHA.tolist(), xi=XI.tolist(), k=K, W=W,
                  source_price=SOURCE_PRICE, read_price=READ_PRICE,
                  repair_price=REPAIR_PRICE, commands=COMMANDS, horizon=HORIZON,
                  transition=T.tolist(), prior=PRIOR.tolist(),
                  damaged_initial_coherence_mass=damaged.tolist())
    report = dict(parameters=params, rows=rows, seconds=time.monotonic() - start,
                  policy=nodes['joint'], damaged_policy=damaged_node)
    (HERE / 'loop_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'rows': rows, 'seconds': report['seconds']}), flush=True)

if __name__ == '__main__':
    main()
