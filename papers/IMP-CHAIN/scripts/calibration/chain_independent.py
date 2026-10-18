"""Second-party finite enumeration after reading CHAIN report and manuscript.

No code from the root implementation was read or executed.  This reproduces
the Fraction calculation first executed directly in the development tool.
"""
from fractions import Fraction as F
from math import comb
import json


def main():
    p=F(197,250)
    nu,c,h=F(4,5),F(9,10),F(2,5)
    lam=c*(1-h)
    drive=c*h*nu
    rows=[]
    for n in [0,2,4,8,16,32,64]:
        wrong=F(0)
        for k in range(n+1):
            likelihood_zero=p**k*(1-p)**(n-k)
            likelihood_one=F(1,2)**n
            action=0 if likelihood_zero>=likelihood_one else 1
            error_branch=likelihood_one if action==0 else likelihood_zero
            wrong+=F(comb(n,k),2)*error_branch
        loss=F(1,2)-(1-wrong)*drive/(2*(1-lam))
        # Pulse probabilities averaged separately over fixed matched/wrong worlds.
        pulse=(1-wrong)*h*(1-nu*drive/(1-lam))/2+wrong*h/2
        assert pulse==h*((1-nu)/2+nu*loss)
        rows.append(dict(n=n,q=float(wrong),loss=float(loss),pulse=float(pulse)))
    maxbits=max((197**k*53**(n-k)+125**n).bit_length()
                for n in range(65) for k in range(n+1))
    assert maxbits==488
    return dict(rows=rows,max_numerator_plus_denominator_bits=maxbits,
                count_states=65*66//2,
                physical_carrier_error=float(F(1,2)-c*nu/4),
                specified_access_error=float(F(1,2)-c*nu**2/4),
                perfect_interface_loss=float(F(1,2)-drive/(2*(1-lam))))


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
