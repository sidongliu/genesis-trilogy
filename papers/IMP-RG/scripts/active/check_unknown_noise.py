"""Exact non-Gaussian response check; no equilibrium or large MC."""
from fractions import Fraction as F
from pathlib import Path
import json

a, lam, b, B, U, cap = F(3,5), F(2,3), F(13,10), F(4,5), F(3,5), F(1,25)
noise_laws = [((F(-1,5), F(1,2)), (F(1,5), F(1,2))),
              ((F(-1,10), F(3,4)), (F(3,10), F(1,4)))]
rows = []
for law in noise_laws:
    assert sum(x*p for x,p in law) == 0
    variance = sum(x*x*p for x,p in law)
    assert variance <= cap
    for duration in (1,2):
        decay = a**duration
        response = B*(1-decay)/lam
        innovation_variance = (1-decay**2)/lam
        for old in (F(-3), F(0), F(2), F(7)):
            score_law = []
            for u in (-U,U):
                for noise, p in law:
                    score = u*(b*(decay*old+response*u)+noise)/U**2
                    score_law.append((score,p/2))
            mean = sum(x*p for x,p in score_law)
            total_variance = sum((x-mean)**2*p for x,p in score_law) + b*b*innovation_variance/U**2
            exact_formula = (b*b*decay**2*old**2 + b*b*innovation_variance+variance)/U**2
            upper = (b*b*decay**2*old**2+b*b*innovation_variance+cap)/U**2
            assert mean == b*response and total_variance == exact_formula and total_variance <= upper
            rows.append(dict(noise_second_moment=str(variance), duration_multiple=duration, old_state=str(old), exact_response=str(mean), exact_variance=str(total_variance), cap_bound=str(upper)))

# Noise that follows the coin violates the stated independence condition.
epsilon = F(1,10)
bad_extra_response = epsilon/U
assert bad_extra_response != 0
out = dict(status="PASS",cases=rows,independence_failure_bias=str(bad_extra_response),
           scope="Exact coin/read-noise enumeration plus exact OU innovation variance; unknown centered non-Gaussian read noise only. No likelihood/filter extension or large trajectory simulation.")
encoded = json.dumps(out,indent=2)+"\n"
Path(__file__).with_name("unknown_noise_output.json").write_text(encoded)
print(encoded)
