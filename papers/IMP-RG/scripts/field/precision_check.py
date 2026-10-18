"""Explicit finite ADC, lookup thresholds, arithmetic and force-error certificate."""
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr
from checks import plant, phi, READ_NOISE, D

HERE=Path(__file__).resolve().parent
p=plant(); r=json.loads((HERE/'RESULTS.json').read_text())
B=16; A=4.; step=2*A/(2**B-1)
def eta(v):
    z=A/np.sqrt(v)
    return step/2+np.sqrt(2*v*(z*phi(z)+ndtr(-z)))
eR=eta(p['VR']); eZ=[eta(t['Vz']) for t in p['ports']]
beta=p['past_gain']; bz=[t['Cz']/p['VR'] for t in p['ports']]
bf=[t['kf']/t['conditional_variance'] for t in p['ports']]
cR=[beta]+[beta-b*z for b,z in zip(bf,bz)]
selection=8*D*beta*eR
command=4*D*(max(abs(c) for c in cR)*eR+sum(abs(b)*e for b,e in zip(bf,eZ)))
threshold_error=8*D*beta*2**-21
# Two decoder coefficients and final arithmetic result rounded to binary grids.
decoder_error=4*D*((2*A+1)*2**-17)
force_error=2*1e-5*(np.sqrt(p['v'])+D)+1e-10
total=selection+command+threshold_error+decoder_error+force_error
upper=r['net_risks']['history_selected']+total
assert upper<r['net_risks']['best_fixed']
coefficients=[beta]+[c for j in range(2) for c in [cR[j+1],bf[j]]]
assert all(0<c<1 for c in coefficients)
integer_coefficients=[round(c*2**16) for c in coefficients]
# R=4(2*code-65535)/65535; two decoder terms, final division rounds M*2^16.
decoder_numerator=4*65535*2*(2**16-1)
read_comparison_numerator=4*65535*2**20
assert max(decoder_numerator,read_comparison_numerator)<2**39
out=dict(adc_bits=B,clip=A,steps=step,eta_past=eR,eta_ports=eZ,
         selection_regret=selection,command_regret=command,
         threshold_regret=threshold_error,decoder_regret=decoder_error,
         force_regret=force_error,total_regret=total,finite_risk_upper=upper,
         ideal_fixed_lower=r['net_risks']['best_fixed'],
         retained_record_bits=16,transient_record_bits=16,
         read_choice_bits=2,force_choice_bits=2,
         constant_decoder_codes=integer_coefficients,constant_decoder_bits=80,
         two_threshold_constant_bits=40,
         signed_accumulator_bits=40,revised_mean_register_bits=21,
         thresholds_fractional_bits=20,decoder_fractional_bits=16,
         note='Logical register sizes; program, guard bits, clock, ADC hardware and physical storage separate. Numerical evaluation of proved explicit formulas, not interval arithmetic.')
(HERE/'PRECISION.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
