"""Exact finite-band dynamics with analytic continuum error certificates.

The quadrature dimension is a numerical resolution, not a bank of physical ports.
All times and frequencies below are dimensionless, and energies are per hbar.
"""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import simpson

HERE = Path(__file__).resolve().parent
OMEGA, BAND, GAMMA = 20., 5., 1.
DENSITY = GAMMA / (2*np.pi)
GNORM = np.sqrt(16*BAND*DENSITY/15)

def matrix(n):
    delta = -BAND + (np.arange(n)+.5)*2*BAND/n
    edges = np.linspace(-BAND,BAND,n+1)
    primitive = edges-2*edges**3/(3*BAND**2)+edges**5/(5*BAND**4)
    g = np.sqrt(DENSITY*np.diff(primitive))
    rows = np.r_[np.zeros(n, dtype=int), np.arange(1,n+1)]
    cols = np.r_[np.arange(1,n+1), np.zeros(n,dtype=int)]
    a = diags(np.r_[0., delta], format='csr')
    a = a + csr_matrix((np.r_[g,g], (rows,cols)), shape=(n+1,n+1))
    return a, delta, g

def evolve(a, v, t):
    return expm_multiply(-1j*t*a, v, traceA=0.)

def survival(n, t):
    a, _, _ = matrix(n)
    v = np.zeros(n+1, complex); v[0]=1
    out = evolve(a,v,t)
    eps = t*BAND/n
    r = abs(out[0])
    return dict(n=n, time=t, survival=out[0].real,
        imaginary=abs(out[0].imag), numerical_capture=1-r*r,
        survival_certificate_epsilon=eps,
        continuum_capture_lower=max(0., 1-(r+eps)**2),
        norm_residual=abs(np.vdot(out,out).real-1))

def compile_pulse(t, bins=512, q=1/65536, design_n=2048):
    cert=json.loads((HERE/'SMOOTH_CERTIFICATE.json').read_text())
    assert t == cert['model']['time']
    return np.array(cert['pulse']['values'])

def pulse_vector(delta,g,pulse,t):
    dt=t/(len(pulse)-1)
    z=delta*dt/2
    base=dt*np.sinc(z/np.pi)
    ratio=np.empty_like(z)
    small=abs(z)<.001
    ratio[small]=z[small]/3-z[small]**3/30+z[small]**5/840
    ratio[~small]=(np.sin(z[~small])-z[~small]*np.cos(z[~small]))/z[~small]**2
    first=1j*dt**2*ratio/2
    w=np.zeros(len(delta),complex)
    for j in range(len(pulse)-1):
        mean=(pulse[j]+pulse[j+1])/2
        slope=(pulse[j+1]-pulse[j])/dt
        w+=(mean*base+slope*first)*np.exp(1j*delta*(j+.5)*dt)
    return -1j*g*w

def compiled_capture(n,t,pulse):
    a, delta, g = matrix(n)
    w = pulse_vector(delta,g,pulse,t)
    v = np.r_[0j,w]
    out = evolve(a,v,t)
    norm = np.linalg.norm(w)
    lost = np.linalg.norm(out[1:])
    xi = abs(out[0])**2/norm**2
    dt = t/(len(pulse)-1)
    time_weight = sum(max(abs(pulse[j]),abs(pulse[j+1]))*dt*(j+1)*dt for j in range(len(pulse)-1))
    src_eps = GNORM*BAND/n*time_weight
    unitary_eps = t*BAND/n
    out_eps = src_eps+unitary_eps*norm
    lower = max(0.,1-((lost+out_eps)/(norm-src_eps))**2)
    k_relative = [(max(0.,1-src_eps/norm))**2,(1+src_eps/norm)**2]
    initial_energy = np.sum((OMEGA+delta)*abs(w)**2)
    receiver_energy = OMEGA*abs(out[0])**2
    released_energy = np.sum((OMEGA+delta)*abs(out[1:])**2)
    result = dict(n=n,time=t,pulse_bins=len(pulse)-1,pulse_nodes=len(pulse),numerical_capture=xi,
        continuum_capture_lower=lower,source_amplitude_norm=norm,
        source_error=src_eps,collector_error=unitary_eps,
        relative_actual_k_interval=k_relative,
        pulse_max=float(max(abs(pulse))),pulse_integral=float(np.trapezoid(pulse,dx=dt)),
        initial_energy_per_unit_drive=float(initial_energy),
        receiver_energy_per_unit_drive=float(receiver_energy),
        released_energy_per_unit_drive=float(released_energy),
        switch_work_per_unit_drive=float(receiver_energy+released_energy-initial_energy),
        source_carrier_energy_residual=float(initial_energy-OMEGA*norm**2),
        total_norm_residual=float(abs(np.vdot(out,out).real-norm**2)),
        receiver_phase_imaginary=float(abs(out[0].imag)))
    assert result['total_norm_residual'] < 1e-9
    assert abs(result['switch_work_per_unit_drive']) < 1e-8
    assert norm > src_eps and lower <= xi+1e-10
    return result

def independent_dense_check():
    from scipy.linalg import eigh
    a,delta,g = matrix(96)
    val,vec = eigh(a.toarray())
    t=4.3
    e=np.zeros(97,complex);e[0]=1
    dense=vec@(np.exp(-1j*t*val)*(vec.conj().T@e))
    sparse=evolve(a,e,t)
    # Matched input defined by the adjoint receiver row.
    adj=vec@(np.exp(1j*t*val)*(vec.conj().T@e))
    f=adj.copy();f[0]=0;f/=np.linalg.norm(f)
    captured=evolve(a,f,t)
    # Independently integrate the source envelope r(T-s) using dense survival.
    ts=np.linspace(0,t,2001)
    weights=abs(vec[0,:])**2
    rs=np.exp(-1j*np.outer(t-ts,val))@weights
    integral=simpson(rs[:,None]*np.exp(1j*np.outer(ts,delta)),x=ts,axis=0)
    generated=-1j*g*integral
    source_residual=np.max(abs(generated+adj[1:]))
    # Deliberately unmatched, far-detuned packet; no arbitrary-mode claim.
    wrong=np.zeros(97,complex);wrong[-1]=1
    wrong_out=evolve(a,wrong,t)
    return dict(sparse_dense_residual=float(max(abs(dense-sparse))),
        preparation_adjoint_residual=float(source_residual),
        matched_capture=float(abs(captured[0])**2),
        survival_formula=float(1-abs(dense[0])**2),
        wrong_single_frequency_capture=float(abs(wrong_out[0])**2),
        positive_hamiltonian_gap=float(OMEGA+min(val)),
        spectral_shape='(1-(delta/B)^2)^2')

def clock_bandwidth_and_recycling():
    # A finite, separately costed swap resets the receiver, including references.
    from scipy.linalg import expm
    cap=.7
    swap=expm(-1j*(np.pi/2)*np.array([[0.,1.],[1.,0.]]))
    amplitudes=swap@np.array([cap,0.],complex)
    markov=[]
    for x in [.5,1.,2.,10.,40.]:
        if x <= 2*np.log(2):
            xi=4/x*(1-np.exp(-x/2))**2
        else:
            xi=1-(2*np.log(2)-1)/x
        markov.append(dict(kappa_T=x,optimal_flat_packet_fraction=float(xi)))
    return dict(reset_receiver_amplitude=float(abs(amplitudes[0])),
        exported_occupation=float(abs(amplitudes[1])**2),
        markov_comparison_only=markov,
        capture_clock_amplitude_bound_coefficient=BAND+GNORM,
        full_thermal_apparatus='Not supplied or certified')

def main():
    rows=[]
    for t,n in [(2,2048),(5,8192),(10,32768),(16,131072),(20,131072)]:
        row=survival(n,t);rows.append(row)
        print('matched',json.dumps(row),flush=True)
    pulse=compile_pulse(16)
    (HERE/'SMOOTH_PULSE_COPY.json').write_text(json.dumps(dict(time=16,bins=len(pulse)-1,nodes=len(pulse),
        amplitude_quantum=1/4096,values=pulse.tolist()),indent=2)+'\n')
    compiled=[]
    for n in [4096,32768]:
        row=compiled_capture(n,16,pulse);compiled.append(row)
        print('compiled',json.dumps(row),flush=True)
    dense=independent_dense_check()
    assert dense['sparse_dense_residual'] < 1e-10
    assert dense['preparation_adjoint_residual'] < 1e-9
    assert abs(dense['matched_capture']-dense['survival_formula']) < 1e-10
    data=dict(parameters=dict(omega=OMEGA,band=BAND,density=DENSITY,spectral_shape='(1-(delta/B)^2)^2',
              gamma=GAMMA,coupling_norm=GNORM,
              simple_gap_lower=OMEGA-BAND-GNORM),
              matched_continuum=rows,compiled_pulse=compiled,
              independent_dense_check=dense,
              recycling=clock_bandwidth_and_recycling(),
              scope='Root informed exact linear dynamics and analytic bounds; no external audit')
    (HERE/'SMOOTH_RESULTS.json').write_text(json.dumps(data,indent=2)+'\n')
    print('checks complete',json.dumps(dense),flush=True)

if __name__=='__main__': main()

