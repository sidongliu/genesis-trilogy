"""Directed interval certificate for the explicit terminal clock.
Uses a binomial lower-tail Chernoff upper bound, not grid integration.
"""
from pathlib import Path
import json
from mpmath import iv
HERE=Path(__file__).resolve().parent;iv.dps=80
m=100000;r=2;T=iv.mpf(80);t0=iv.mpf(78)
J=iv.pi/(2*T);mu=m*iv.cos(J*t0)**2
assert float(mu.a)>r
log_tail=-mu+r+r*iv.log(mu/r)
sqrt_tail=iv.exp(log_tail/2)
A=J*sum(iv.sqrt(j*(m-j+1)) for j in range(m-r+1,m+1))
late=iv.mpf('0.00032')*(T-t0)
bound=2*A*t0*sqrt_tail+2*sqrt_tail+late
assert float(bound.b)<.000641
result=dict(interval_precision_decimal=80,mu=str(mu),chernoff_log_upper=str(log_tail),
    bound=str(bound),claimed_guard='.000641',clock_mean=str(J*m),
    scope='Directed numeric guard for the analytic full-reference bound, not joint gravity certification.')
(HERE/'CERTIFICATE.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
