"""Exact held-out risks and fresh simulations of physical availability."""
import itertools
import json
import math
from pathlib import Path

import numpy as np


def majority_error(m, eta):
    return math.fsum(math.comb(m,k)*eta**k*(1-eta)**(m-k)
                     * (1 if k>m/2 else 0.5 if 2*k==m else 0)
                     for k in range(m+1))


def exact_task(q, eta=0.1, bath=0.05):
    # Explicitly sum all operating masks, carrier values, readout errors and bath flips.
    total = 0.0
    for mask in itertools.product((0,1), repeat=4):
        pm = math.prod(q if v else 1-q for v in mask)
        for target in (-1,1):
            for noise in itertools.product((-1,1), repeat=3):
                pn = math.prod(eta if e == -1 else 1-eta for e in noise)
                votes = sum(mask[j+1]*target*noise[j] for j in range(3))
                pflip = 0.0 if not mask[0] else 1.0 if votes<0 else 0.0 if votes>0 else 0.5
                pre_negative = (1-pflip)*(target<0)+pflip*(target>0)
                total += pm*0.5*pn*(bath+(1-2*bath)*pre_negative)
    return total


def certificate(n, pairs=6, delta=0.05):
    return np.sqrt(2*np.log(math.pi**2*pairs*n*n/(3*delta))/n)


def availability_run(r, h, seed, steps=2400, trials=800):
    rng = np.random.default_rng(seed)
    k = 4
    q = r/(r+h) if r else 0.0
    active = rng.random((trials,k)) < q if r else np.ones((trials,k), dtype=bool)
    ij = np.array(list(itertools.combinations(range(k),2)))
    i, j = ij[:,0], ij[:,1]
    counts = np.zeros((trials,len(ij)), dtype=np.int64)
    sums = np.zeros_like(counts)
    signs = np.array([1,-1,1,-1])
    true_mean = np.where(i//2==j//2, 0.64*signs[i]*signs[j], 0.0)
    violations = np.zeros(trials, bool)
    acquire = 0
    repair_attempts = 0
    for _ in range(steps):
        # Current hardware mask is known before fresh physical source and readout noise.
        source = 2*rng.integers(0,2,(trials,2))-1
        noise = np.where(rng.random((trials,k)) < 0.1,-1,1)
        values = source[:,[0,0,1,1]]*signs*noise
        pair_mask = active[:,i]&active[:,j]
        counts += pair_mask
        sums += pair_mask*values[:,i]*values[:,j]
        acquire += int(active.sum())
        repair_attempts += int((~active).sum()) if r else 0
        safe_n = np.maximum(counts,1)
        bad = (counts>0)&(np.abs(sums/safe_n-true_mean)>certificate(safe_n))
        violations |= bad.any(axis=1)
        draw = rng.random((trials,k))
        active = np.where(active, draw>=h, draw<r)
    nstar = next(n for n in range(1,100000) if certificate(n) < 0.32)
    certified = (certificate(np.maximum(counts,1))<0.32).all(axis=1)&(counts>0).all(axis=1)
    graph_correct = np.all((np.abs(sums/np.maximum(counts,1))>0.32)==(true_mean!=0),axis=1)
    graph_correct &= np.all((true_mean==0)|(np.sign(sums)==np.sign(true_mean)),axis=1)
    return dict(r=r,h=h,q=q,steps=steps,histories=trials,seed=seed,
                minimum_certifying_count=nstar,mean_pair_count=float(counts.mean()),
                asymptotic_pair_throughput=q*q,
                mean_reads_per_round=acquire/(trials*steps),
                mean_repair_attempts_per_round=repair_attempts/(trials*steps),
                uniform_certificate_violations=int(violations.sum()),
                certified_fraction=float(certified.mean()),graph_correct_fraction=float(graph_correct.mean()),
                operating_at_end=float(active.mean()))


def main():
    rows = []
    for q in (0.0,0.25,0.5,0.8,1.0):
        average_risk = sum(math.comb(3,m)*q**m*(1-q)**(3-m)*majority_error(m,0.1)
                           for m in range(4))
        formula = (1-q)/2+q*(0.05+0.9*average_risk)
        direct = exact_task(q)
        assert abs(direct-formula) < 2e-15
        rows.append(dict(q=q,available_peer_risk=average_risk,formula=formula,
                         explicit_enumeration=direct,residual=direct-formula))
    # Illustrate failure of outcome-selected sampling under independent fair sources.
    wrong = [(a,b) for a,b in itertools.product((-1,1),repeat=2) if a*b==1]
    assert sum(a*b for a,b in wrong)/len(wrong)==1
    runs = [availability_run(0.2,0.05,710071),availability_run(0.0,0.05,710072)]
    assert runs[0]["mean_pair_count"] > 1000 and runs[0]["certified_fraction"] == 1
    assert runs[1]["operating_at_end"] == 0
    assert all(x["uniform_certificate_violations"] == 0 for x in runs)
    out = dict(exact_held_out_task=rows,availability_runs=runs,
               postselected_independent_correlation=1,
               scope="Fresh root implementation. The proof supplies confidence, not zero empirical violations. Hardware law and repair port are inputs.")
    Path(__file__).with_name("checks_output.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
