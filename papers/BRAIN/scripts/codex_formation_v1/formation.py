"""Finite record-driven routing. No true partition/sign enters learn().

Training is simulated at the actual joint-record level. Held-out task risk
is then integrated exactly over fresh source/noise signs, conditional on
the learned routing (floating-point polynomial arithmetic, not Monte Carlo).
"""
from __future__ import annotations

import argparse
from collections import deque
from functools import lru_cache
import json
import platform
from math import comb, exp, log, ceil
from pathlib import Path

import numpy as np

K = 8
ETA = .1
NU = 1 - 2 * ETA
BATH = .05


def signs(rng, shape):
    return (2 * rng.integers(0, 2, size=shape) - 1).astype(np.int8)


def environment(rng, reps, singleton=False):
    labels = np.empty((reps, K), dtype=np.int8)
    for row in labels:
        order = rng.permutation(K)
        row[order] = np.arange(K) if singleton else np.repeat([0, 1], 4)
    return labels, signs(rng, (reps, K))


def records(rng, labels, orient, n):
    reps = len(labels)
    source = signs(rng, (reps, n, K))
    values = np.take_along_axis(source, labels[:, None, :], axis=2)
    values = values * orient[:, None, :]
    noise = np.where(rng.random((reps, n, K)) < ETA, -1, 1)
    return (values * noise).astype(np.int8)


def moments(y):
    y64 = y.astype(np.int64)
    return np.einsum('rti,rtj->rij', y64, y64) / y.shape[1]


def learn(corr):
    """Only empirical correlations, eta, and a predeclared ordering are used."""
    edge = np.where(np.abs(corr) > NU * NU / 2, np.sign(corr), 0).astype(np.int8)
    np.fill_diagonal(edge, 1)
    component = np.full(K, -1, dtype=np.int8)
    orientation = np.ones(K, dtype=np.int8)
    conflicts = 0
    for root in range(K):
        if component[root] >= 0:
            continue
        component[root] = root
        queue = deque([root])
        while queue:
            i = queue.popleft()
            for j in range(K):
                if i == j or edge[i, j] == 0:
                    continue
                expected = orientation[i] * edge[i, j]
                if component[j] < 0:
                    component[j] = root
                    orientation[j] = expected
                    queue.append(j)
                elif orientation[j] != expected:
                    conflicts += 1
    return edge, component, orientation, conflicts // 2


def true_edges(labels, orient):
    return (labels[:, None] == labels[None, :]) * orient[:, None] * orient[None, :]


def group_polynomial(coeffs):
    # Distribution of sum_j a_j epsilon_j, stored from -m to m.
    poly = np.array([1.])
    for a in coeffs:
        one = np.array([ETA, 0., 1 - ETA]) if a == 1 else np.array([1 - ETA, 0., ETA])
        poly = np.convolve(poly, one)
    return poly


@lru_cache(maxsize=None)
def risk_from_groups(target_coeffs, independent_coeffs):
    poly = group_polynomial(target_coeffs)
    for coeffs in independent_coeffs:
        p = group_polynomial(coeffs)
        poly = np.convolve(poly, (p + p[::-1]) / 2)
    middle = (len(poly) - 1) // 2
    assert abs(float(poly.sum()) - 1.) < 1e-12
    return float(poly[:middle].sum() + .5 * poly[middle])


def task_risk(labels, orient, learned, target=0):
    _, component, routing, _ = learned
    coeffs = {}
    for j in range(K):
        if j == target or component[j] != component[target]:
            continue
        a = int(routing[target] * routing[j] * orient[j] * orient[target])
        coeffs.setdefault(int(labels[j]), []).append(a)
    target_coeffs = tuple(sorted(coeffs.pop(int(labels[target]), [])))
    other = tuple(sorted(tuple(sorted(c)) for c in coeffs.values()))
    return risk_from_groups(target_coeffs, other)


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {'mean': float(a.mean()), 'se_across_histories': float(a.std(ddof=1) / np.sqrt(a.size)),
            'histories': int(a.size)}


def static_block(seed, reps, ns):
    env_rng, train_rng, donor_env_rng, donor_rng, control_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    labels, orient = environment(env_rng, reps)
    donor_labels, donor_orient = environment(donor_env_rng, reps)
    y = records(train_rng, labels, orient, max(ns))
    donor = records(donor_rng, donor_labels, donor_orient, max(ns))
    command = signs(control_rng, y.shape)
    physical_raw_active = command * y
    assert np.array_equal(command * physical_raw_active, y)
    # The passive artifact and true carrier experiment share exactly y's law.
    # Its response ignores commands, so de-rotation destroys pair correlations.
    artifact_active = command * y
    out = {}
    for n in ns:
        corr = moments(y[:, :n])
        donor_corr = moments(donor[:, :n])
        artifact_corr = moments(artifact_active[:, :n])
        scrambled = y[:, :n].copy()
        for r in range(reps):
            for j in range(K):
                scrambled[r, :, j] = scrambled[r, control_rng.permutation(n), j]
        shuffled_corr = moments(scrambled)
        rows = {name: [] for name in ['own_risk', 'donor_risk', 'broken_pair_risk',
                                      'exact_graph', 'components', 'artifact_any_edge']}
        for r in range(reps):
            learned = learn(corr[r])
            rows['own_risk'].append(task_risk(labels[r], orient[r], learned))
            rows['donor_risk'].append(task_risk(labels[r], orient[r], learn(donor_corr[r])))
            rows['broken_pair_risk'].append(task_risk(labels[r], orient[r], learn(shuffled_corr[r])))
            rows['exact_graph'].append(np.array_equal(learned[0], true_edges(labels[r], orient[r])))
            rows['components'].append(len(set(learned[1].tolist())))
            rows['artifact_any_edge'].append(np.any(np.triu(learn(artifact_corr[r])[0], 1)))
        out[str(n)] = rows
    return out


def dynamic_block(seed, reps, window=128, length=256):
    env_rng, data_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    first_labels, first_orient = environment(env_rng, reps)
    reversed_orient = first_orient.copy()
    reversed_orient[:, 0] *= -1
    independent_labels, independent_orient = environment(env_rng, reps, singleton=True)
    restored_labels, restored_orient = environment(env_rng, reps)
    envs = [(first_labels, first_orient), (first_labels, reversed_orient),
            (independent_labels, independent_orient), (restored_labels, restored_orient)]
    history = np.concatenate([records(data_rng, lab, ori, length) for lab, ori in envs], axis=1)
    frozen_corr = moments(history[:, length-window:length])
    frozen = [learn(c) for c in frozen_corr]
    out = []
    for phase in range(4):
        for offset in [0, 16, 32, 64, 96, 128, 192, 256]:
            t = phase * length + offset
            # Frozen control is acquired at the predeclared clock time 256.
            # Do not evaluate it earlier with future calibration records.
            if t < length:
                continue
            # Test uses a fresh sample from this phase, never a training sample.
            corr = moments(history[:, t-window:t])
            lab, ori = envs[phase]
            risk, frozen_risk, comp, exact = [], [], [], []
            for r in range(reps):
                learned = learn(corr[r])
                risk.append(task_risk(lab[r], ori[r], learned))
                frozen_risk.append(task_risk(lab[r], ori[r], frozen[r]))
                comp.append(len(set(learned[1].tolist())))
                exact.append(np.array_equal(learned[0], true_edges(lab[r], ori[r])))
            out.append({'phase': phase, 'post_switch_training_trials': offset,
                        'risk': risk, 'frozen_risk': frozen_risk,
                        'components': comp, 'exact_graph': exact})
    return out


def check_small_exact():
    from fractions import Fraction as F
    from itertools import product
    e, d = F(1, 10), F(1, 20)
    estimate, after = F(0), F(0)
    for source in [-1, 1]:
        for noise in product([-1, 1], repeat=3):
            pr = F(1, 2)
            for z in noise:
                pr *= e if z == -1 else 1-e
            guess = 1 if sum(source*z for z in noise) > 0 else -1
            estimate += pr * (guess != source)
            controlled = source * guess
            for bath in [-1, 1]:
                after += pr * (d if bath == -1 else 1-d) * (controlled*bath == -1)
    assert estimate == F(7, 250) and after == F(47, 625)
    assert abs(risk_from_groups((1, 1, 1), ()) - float(estimate)) < 1e-14
    assert abs(risk_from_groups((-1, -1, -1), ()) - .972) < 1e-14
    return {'q_three_peers_exact': str(estimate), 'world_risk_exact': str(after),
            'stale_reversal_risk': .972, 'stale_reversal_world_risk': .9248}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reps', type=int, default=400)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = [8, 16, 32, 64, 128, 256]
    seeds = [27001, 27002, 27003]
    blocks = [static_block(seed, args.reps, ns) for seed in seeds]
    static = []
    for n in ns:
        row = {'n': n, 'training_reads': K*n,
               'graph_failure_bound': min(1., K*(K-1)*exp(-n*NU**4/8))}
        for name in blocks[0][str(n)]:
            merged = sum((b[str(n)][name] for b in blocks), [])
            row[name] = summarize(merged)
            row[name]['block_means'] = [float(np.mean(b[str(n)][name])) for b in blocks]
        own = sum((b[str(n)]['own_risk'] for b in blocks), [])
        row['world_risk'] = summarize([BATH+(1-2*BATH)*q for q in own])
        for control in ['donor_risk', 'broken_pair_risk']:
            ctrl = sum((b[str(n)][control] for b in blocks), [])
            row[control+'_minus_own'] = summarize(np.array(ctrl)-np.array(own))
        static.append(row)
    dynamics = [dynamic_block(s+10000, args.reps) for s in seeds]
    dynamic = []
    for index in range(len(dynamics[0])):
        base = dynamics[0][index]
        row = {key: base[key] for key in ['phase', 'post_switch_training_trials']}
        for name in ['risk', 'frozen_risk', 'components', 'exact_graph']:
            row[name] = summarize(sum((b[index][name] for b in dynamics), []))
        dynamic.append(row)
    output = {'environment': {'python': platform.python_version(), 'numpy': np.__version__},
              'parameters': {'K': K, 'eta': ETA, 'bath': BATH, 'seeds': seeds,
                             'histories_per_seed': args.reps,
                             'task_risk': 'exact conditional finite polynomial summation',
                             'dynamic_window': 128, 'phase_length': 256},
              'exact_checks': check_small_exact(), 'static': static, 'dynamic': dynamic,
              'capacity': {'pair_count': comb(K, 2), 'counter_bits_at_256': ceil(log(513,2)),
                           'pair_counter_bits': comb(K,2)*ceil(log(513,2)),
                           'window_record_bits': K*128, 'graph_bits': 2*comb(K,2)},
              'caveats': ['Known eta, source family, aligned acquisition, physical flips and candidate connectivity.',
                          'Readout learning forms routing; it does not infer unique causal structure from passive correlation.',
                          'Dynamic curves are fresh held-out tasks at each snapshot, not one continuously controlled world.',
                          'Conditional integration removes task Monte Carlo but not finite-history uncertainty.']}
    Path(args.output).write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps({'exact': output['exact_checks'], 'static': [
        {'n': r['n'], 'risk': r['own_risk']['mean'], 'graph': r['exact_graph']['mean'],
         'donor': r['donor_risk']['mean'], 'artifact_any_edge': r['artifact_any_edge']['mean']}
        for r in static]}, indent=2))


if __name__ == '__main__':
    main()
