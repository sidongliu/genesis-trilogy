"""Directed-interval continuum survival and a finite piecewise-linear drive.

No frequency discretization enters this certificate. The bath moments are exact
integrals for the specified smooth band. Interval precision and truncation are
recorded, and every rounded pulse coefficient is checked against its interval.
"""
from pathlib import Path
import json
import math
import mpmath as mp
import platform

HERE=Path(__file__).resolve().parent
iv=mp.iv
iv.dps=120
B=iv.mpf(5); T=iv.mpf(16); D=1/(2*iv.pi)
G2=16*B*D/15
ORDER=400
EVEN=ORDER//2
mom=[iv.mpf(1)]
mu=[16*D*B**(2*j+1)/((2*j+1)*(2*j+3)*(2*j+5)) for j in range(EVEN)]
for n in range(1,EVEN+1):
    mom.append(sum((mu[j]*mom[n-1-j] for j in range(n)),iv.mpf(0)))
coef=[(-1)**j*mom[j]/math.factorial(2*j) for j in range(EVEN+1)]
L=B+iv.sqrt(G2)
tail=(L*T)**(ORDER+1)/math.factorial(ORDER+1)
tail_hi=tail.b

def interval(t):
    t=iv.mpf(t)
    x=t*t
    z=coef[-1]
    for c in reversed(coef[:-1]): z=z*x+c
    return z+iv.mpf([-tail_hi,tail_hi])

def bounds(z):
    return [math.nextafter(float(z.a),-math.inf),math.nextafter(float(z.b),math.inf)]

def upper_float(z):
    # Float conversion is used only with outward expansion for saved coarse bounds.
    return math.nextafter(float(z.b),math.inf)

def main():
    bins=512; q=iv.mpf(1)/65536
    nodes=[]
    for j in range(bins+1):
        r=interval(T*(1-iv.mpf(j)/bins))
        mid=(float(r.a)+float(r.b))/2
        value=round(mid*65536)/65536
        diff=abs(r-iv.mpf(value))
        assert diff.b <= q/2+iv.mpf('1e-14')
        assert -1/64 <= value <= 1
        nodes.append(value)
    rT=interval(T)
    rabs=max(abs(rT.a),abs(rT.b))
    xi_min=1-rabs**2
    interpolation=G2*(T/bins)**2/8
    coefficient_error=q/2+iv.mpf('1e-14')
    envelope_error=interpolation+coefficient_error
    # Plancherel over the entire frequency line; restricting to the band reduces norm.
    sigma=iv.sqrt(2*iv.pi*D*T)*envelope_error
    # Optional additional bounded envelope error, duration and arrival mismatch.
    waveform=iv.mpf('0.00001')
    delta_duration=iv.mpf('0.00001')
    delta_arrival=iv.mpf('0.00001')
    extra_source=iv.sqrt(2*iv.pi*D*T)*waveform
    sigma_actual=sigma+extra_source
    switch_l1=iv.mpf('0.00001')
    clock=L*delta_duration+B*delta_arrival+iv.sqrt(G2)*switch_l1
    nu_max=iv.sqrt(1-rT**2).b
    loss_ratio=(rabs*nu_max+sigma_actual
                +clock*(nu_max+sigma_actual)) / (iv.sqrt(xi_min)-sigma_actual)
    loss_upper=loss_ratio**2
    k_upper=(1+sigma_actual/iv.sqrt(xi_min))**2
    k_lower=(1-sigma_actual/iv.sqrt(xi_min))**2
    exposure=4*4096*iv.mpf('0.2')*k_upper*loss_upper*(1+iv.mpf('1.1')**2*iv.mpf('.5')**2)
    damage=(1-iv.exp(-exposure))/2
    assert loss_upper.b < iv.mpf('0.000004733494809').a
    assert damage.b < iv.mpf('.01').a
    beta=iv.sqrt(iv.mpf('.2')/(1-rT**2))
    beta_index=round((float(beta.a)+float(beta.b))/2*2**24)
    beta_encoded=iv.mpf(beta_index)/2**24
    beta_error=abs(beta_encoded/beta-1)
    assert beta_error.b < iv.mpf('0.0000001').a
    result=dict(model=dict(omega=20,band=5,density='1/(2*pi)',time=16,
        interval_digits=iv.dps,taylor_order=ORDER,density_shape='(1-(delta/B)^2)^2'),survival_interval=bounds(rT),
        software=dict(python=platform.python_version(),mpmath=mp.__version__),
        survival_interval_decimal=str(rT),
        taylor_tail_upper=upper_float(tail),ideal_capture_lower=math.nextafter(float(xi_min.a),-math.inf),
        pulse=dict(bins=bins,node_count=len(nodes),amplitude_quantum=1/65536,
            endpoint_interval_check=True,linear_interpolation_bound=upper_float(interpolation),
            coefficient_error_bound=upper_float(coefficient_error),
            nominal_mode_error_bound=upper_float(sigma),
            additional_envelope_error=1e-5,arrival_error=1e-5,duration_error=1e-5,
            collector_switch_l1_error=1e-5,
            total_source_mode_error_bound=upper_float(sigma_actual),
            values=nodes),
        compiled_loss_upper=upper_float(loss_upper),
        actual_k_relative_interval=[math.nextafter(float(k_lower.a),-math.inf),upper_float(k_upper)],
        repeated_query_damage_upper=upper_float(damage),
        resource=dict(fixed_table_bits=513*17,normalization_label_bits=24,
            normalization_label=beta_index,
            normalization_relative_error_bound=upper_float(beta_error),
            alphabet='[-1/64,1] in steps 1/65536; 66561 labels',
            query_count=8192,serial_drive_capture_duration=8192*32,
            nominal_query_source_energy=42680.32,
            actual_query_source_energy_interval=bounds(iv.mpf('42680.32')*iv.mpf([k_lower.a,k_upper.b])),
            free_remainder_energy_upper=upper_float(iv.mpf('42680.32')*k_upper*loss_upper),
            clock_and_carrier='Specified separately',
            field_modes='Actual continuum; numerical grid is not a physical bank'),
        scope='Directed interval bound for declared effective Hamiltonian; no full apparatus certificate')
    (HERE/'SMOOTH_CERTIFICATE.json').write_text(json.dumps(result,indent=2)+'\n')
    brief={k:v for k,v in result.items() if k not in ['pulse']}
    brief['pulse']={k:v for k,v in result['pulse'].items() if k!='values'}
    print(json.dumps(brief,indent=2))

if __name__=='__main__': main()

