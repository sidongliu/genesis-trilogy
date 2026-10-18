"""Root different response/finite-precision checks; no worker imports."""
from fractions import Fraction as F
import json
cases=0;worst=F(0)
# Exact nonGaussian independent symmetric readout and noise moments.
lam=F(2,3); b=F(13,10);B=F(4,5);U=F(3,5)
for a in [F(3,5),F(9,25)]:
    f=(1-a)/lam
    for state in [F(-3),F(0),F(2),F(7)]:
        for noise in [[(F(-1,10),F(1,2)),(F(1,10),F(1,2))],
                      [(F(-1,5),F(1,4)),(F(0),F(1,2)),(F(1,5),F(1,4))]]:
            y=[];mz=F(0)
            for sign in [-1,1]:
                u=sign*U
                for xi,p in noise:
                    z=b*(a*state+B*f*u)+xi
                    weight=p/2
                    y.append((u*z/U**2,weight));mz+=weight*z*z
            mean=sum(v*p for v,p in y)
            assert mean==b*B*f
            cases+=1
# Deterministic clipping and quantization inequality, valid without Gaussian tails.
quant_checks=0
for A in [F(1),F(3),F(10)]:
    for bits in [2,4,8]:
        step=2*A/(2**bits-1)
        for z in [F(j,10) for j in range(-200,201)]:
            clipped=max(-A,min(A,z))
            index=round((clipped+A)/step)
            quant=-A+step*index
            bound=step/2+z*z/(4*A)
            assert abs(quant-z)<=bound
            quant_checks+=1
# Markov perturbation pays both duration means; use eta_total in the existing ratio certificate.
out={"conditional_response_exact_cases":cases,"finite_quantizer_inequality_cases":quant_checks,
"unknown_noise":"centered independent finite second moments; not a Gaussian posterior",
"finite_record_certificate":"failure <= 2Q/(n eta^2)+2[step/2+M_Z/(4A)]/(U epsilon); use eta+epsilon in parameter bounds",
"scope":"finite acquisition and arithmetic; no physical analog readout factory or autonomous erasure claim"}
print(json.dumps(out,indent=2))
