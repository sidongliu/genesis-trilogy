"""Root's informed finite checks, not independent review or formal proof."""
from pathlib import Path
import json
import math
import numpy as np
import sympy as sy
from scipy.integrate import quad
from scipy.linalg import expm
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(49261)
I = np.eye(2); Z = np.diag([1., -1.]); X = np.array([[0., 1.], [1., 0.]])
Z1 = np.kron(Z, I); Z2 = np.kron(I, Z)
embed = np.eye(4)[:, [1, 2]]
results = {}

# Exact Schur channel from a centered Gaussian smearing variable.
K = .2
def multiplier(alpha, a):
    spectrum = np.diag(Z1 + alpha * a * Z2)
    return np.exp(-K / 2 * (spectrum[:, None] - spectrum[None, :])**2)

def channel(rho, alpha, a):
    return multiplier(alpha, a) * rho

max_residual = 0.
for _ in range(100):
    alpha = rng.uniform(.8, 1.2); a = rng.uniform(-1.6, 1.6)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2); psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj()); out = embed.T @ channel(embed @ rho @ embed.T, alpha, a) @ embed
    expected = rho * np.array([[1., math.exp(-2*K*(1-alpha*a)**2)],
                               [math.exp(-2*K*(1-alpha*a)**2), 1.]])
    max_residual = max(max_residual, np.max(np.abs(out - expected)))
    assert np.linalg.eigvalsh(multiplier(alpha, a)).min() > -1e-12
assert max_residual < 1e-13
results['schur_channel_max_residual'] = float(max_residual)
results['fixed_algebra_dimensions'] = {
    'generic_alpha_a_0.9': int(np.sum(np.isclose(multiplier(1., .9), 1.))),
    'aligned_alpha_a_1': int(np.sum(np.isclose(multiplier(1., 1.), 1.))),
    'decoupled_second_alpha_a_0': int(np.sum(np.isclose(multiplier(1., 0.), 1.)))}
assert results['fixed_algebra_dimensions'] == {
    'generic_alpha_a_0.9': 4, 'aligned_alpha_a_1': 6, 'decoupled_second_alpha_a_0': 8}

# Full body+mode evolution with the A^2 Magnus factor retained.
cutoff = 32
b = np.diag(np.sqrt(np.arange(1, cutoff)), 1); number = b.T @ b
vac = np.zeros(cutoff); vac[0] = 1.
rho_field = np.outer(vac, vac); field_parity = np.diag((-1.)**np.arange(cutoff))
fock_residual = 0.; energy_residual = 0.; parity_residual = 0.
for alpha, a in [(1.1, .7), (1.1, 1/1.1), (.8, 1.2), (1.2, 1.2)]:
    A = Z1 + alpha * a * Z2
    phase = expm(.37j * (A @ A))
    U = np.kron(phase, np.eye(cutoff)) @ expm(-1j * np.sqrt(K) * np.kron(A, b+b.T))
    # A^2 is not a scalar on the whole body, but it is scalar on the odd code.
    assert np.ptp(np.diag(A @ A)) > .1
    assert np.max(np.abs(embed.T @ (A @ A) @ embed - (1-alpha*a)**2 * I)) < 1e-14
    psi = np.array([1., 1j])/np.sqrt(2)
    rho = embed @ np.outer(psi, psi.conj()) @ embed.T
    joint = U @ np.kron(rho, rho_field) @ U.conj().T
    reduced = np.trace(joint.reshape(4, cutoff, 4, cutoff), axis1=1, axis2=3)
    fock_residual = max(fock_residual, np.max(np.abs(reduced - channel(rho, alpha, a))))
    energy = np.trace(joint @ np.kron(np.eye(4), number)).real
    energy_residual = max(energy_residual, abs(energy - K*(1-alpha*a)**2))
assert fock_residual < 1e-12 and energy_residual < 1e-12
results['finite_fock_cutoff'] = cutoff
results['finite_fock_channel_residual'] = float(fock_residual)
results['finite_fock_added_occupation_residual'] = float(energy_residual)

# Exact blind branches and the physical parity relation, including correlations.
a0 = 1.; d = .12
alpha_minus, alpha_plus = (1-d)/a0, (1+d)/a0
psi = np.array([1., 1j])/np.sqrt(2); logical = np.outer(psi, psi.conj())
def code_U(alpha, a):
    m = 1-alpha*a
    return expm(-1j*np.sqrt(K)*m*np.kron(Z, b+b.T))
Um = code_U(alpha_minus, a0); Up = code_U(alpha_plus, a0)
J = np.kron(I, field_parity)
parity_residual = np.max(np.abs(J @ Um @ J - Up))
assert parity_residual < 1e-13
results['blind_branch_parity_residual'] = float(parity_residual)
results['blind_branch_working_channel_difference'] = float(np.max(np.abs(
    multiplier(alpha_minus, a0)[1:3, 1:3] - multiplier(alpha_plus, a0)[1:3, 1:3])))
h = .2
contrast = [8*K*alpha*h*(1-alpha*a0) for alpha in [alpha_minus, alpha_plus]]
assert contrast[0] > 0 > contrast[1]
results['off_frame_log_contrasts'] = contrast

# Environment-assisted recovery is a counterexample to unconditional gain-
# acquisition necessity. Here the collector and conditional Z are permissions,
# not free operations. Test all six Pauli eigenstates and an entangled reference.
parity_correction_residual = 0.; parity_probability_residual = 0.
parity_energy_change = 0.; reference_residual = 0.
six_states = [np.array([1.,0.]), np.array([0.,1.]),
              np.array([1.,1.])/np.sqrt(2), np.array([1.,-1.])/np.sqrt(2),
              np.array([1.,1j])/np.sqrt(2), np.array([1.,-1j])/np.sqrt(2)]
even_mask = (np.arange(cutoff) % 2 == 0)
odd_mask = ~even_mask
for m in [-1.6, -.7, 0., .7, 1.6]:
    V = code_U(1-m, 1.) @ np.kron(I, vac[:,None])
    for psi in six_states:
        out = (V @ psi).reshape(2, cutoff)
        even = out[:, even_mask]; odd = Z @ out[:, odd_mask]
        recovered = even @ even.conj().T + odd @ odd.conj().T
        parity_correction_residual = max(parity_correction_residual,
            np.max(np.abs(recovered - np.outer(psi, psi.conj()))))
        p_even = np.sum(np.abs(even)**2)
        parity_probability_residual = max(parity_probability_residual,
            abs(p_even-(1+math.exp(-2*K*m*m))/2))
        original_energy = np.sum(np.abs(out)**2*np.arange(cutoff)[None,:])
        after_energy = (np.sum(np.abs(even)**2*np.arange(cutoff)[even_mask][None,:])
                      + np.sum(np.abs(odd)**2*np.arange(cutoff)[odd_mask][None,:]))
        parity_energy_change = max(parity_energy_change, abs(after_energy-original_energy))
    # reference/logical/field order; V acts only on the logical subsystem.
    bell = np.eye(2)/np.sqrt(2)
    entangled = np.einsum('ab,cdb->acd', bell, V.reshape(2,cutoff,2))
    branches = [entangled[:,:,even_mask],
                np.einsum('bc,acd->abd', Z, entangled[:,:,odd_mask])]
    restored = sum(np.einsum('abi,cdi->abcd', branch, branch.conj()).reshape(4,4)
                   for branch in branches)
    reference_residual = max(reference_residual,
        np.max(np.abs(restored - np.outer(bell.ravel(), bell.ravel().conj()))))
assert max(parity_correction_residual, parity_probability_residual,
           parity_energy_change, reference_residual) < 1e-12

# Partial collection: two output modes with coherent displacements. The parity
# correction removes the accessible factor but not the unobserved dephasing.
from scipy.special import factorial
partial_residual = 0.; partial_energy_residual = 0.
number_grid = np.arange(cutoff)
def coherent(beta):
    return np.exp(-abs(beta)**2/2)*beta**number_grid/np.sqrt(factorial(number_grid))
for xi in [0., .1, .5, .9, 1.]:
    for m in [-1.6, -.7, 0., .7, 1.6]:
        for psi in six_states:
            field_vectors = [np.outer(coherent(-1j*np.sqrt(K*xi)*m*z),
                                      coherent(-1j*np.sqrt(K*(1-xi))*m*z))
                             for z in [1.,-1.]]
            out = np.array([psi[s]*field_vectors[s] for s in range(2)])
            even = out[:,even_mask,:].reshape(2,-1)
            odd = Z @ out[:,odd_mask,:].reshape(2,-1)
            recovered = even @ even.conj().T + odd @ odd.conj().T
            factor = math.exp(-2*K*(1-xi)*m*m)
            expected = np.outer(psi,psi.conj())*np.array([[1.,factor],[factor,1.]])
            partial_residual = max(partial_residual, np.max(np.abs(recovered-expected)))
            energy = np.sum(np.abs(out)**2*(number_grid[:,None]+number_grid[None,:])[None,:,:])
            partial_energy_residual = max(partial_energy_residual,abs(energy-K*m*m))
assert max(partial_residual,partial_energy_residual) < 1e-12
results['environment_assisted_parity_recovery'] = dict(
    cutoff=cutoff, tested_residuals=[-1.6,-.7,0.,.7,1.6],
    full_channel_residual=float(parity_correction_residual),
    entangled_reference_residual=float(reference_residual),
    parity_probability_residual=float(parity_probability_residual),
    field_energy_change=float(parity_energy_change),
    partial_channel_residual=float(partial_residual),
    partial_total_occupation_residual=float(partial_energy_residual),
    scope='Vacuum field; full or specified partial collection; conditional logical Z. Gain-sign blindness survives. Passive acquisition bound is not an unconditional protection bound.')

# In a mixed thermal mode, odd output is not the same as a parity change.
# Keeping an input-parity bit makes exact correction possible again. This
# finite-mode test is not a global KMS parity-measurement apparatus.
thermal_output_residual = 0.; thermal_two_read_residual = 0.
thermal_parity_factor_residual = 0.
parity_masks = [even_mask, odd_mask]
for nbar in [.2, 1.]:
    ratio = nbar/(1+nbar)
    weights_thermal = (1-ratio)*ratio**np.arange(cutoff)
    weights_thermal /= np.sum(weights_thermal)
    p_even = np.sum(weights_thermal[even_mask])
    thermal_parity_factor_residual = max(thermal_parity_factor_residual,
        abs(2*p_even-1 - 1/(2*nbar+1)))
    for m in [0., .3, 1.1]:
        U = code_U(1-m,1.)
        for psi in six_states:
            rho = np.outer(psi,psi.conj())
            corrected_output = np.zeros((2,2),complex)
            corrected_two_read = np.zeros((2,2),complex)
            for incoming_parity in [0,1]:
                diag = weights_thermal*parity_masks[incoming_parity]
                joint = U @ np.kron(rho,np.diag(diag)) @ U.conj().T
                for outgoing_parity in [0,1]:
                    indices = np.nonzero(parity_masks[outgoing_parity])[0]
                    selected = joint.reshape(2,cutoff,2,cutoff)
                    selected = np.take(np.take(selected,indices,axis=1),indices,axis=3)
                    reduced = np.trace(selected,axis1=1,axis2=3)
                    R_out = I if outgoing_parity == 0 else Z
                    R_change = I if incoming_parity == outgoing_parity else Z
                    corrected_output += R_out @ reduced @ R_out
                    corrected_two_read += R_change @ reduced @ R_change
            expected = p_even*rho+(1-p_even)*Z @ rho @ Z
            thermal_output_residual = max(thermal_output_residual,
                np.max(np.abs(corrected_output-expected)))
            thermal_two_read_residual = max(thermal_two_read_residual,
                np.max(np.abs(corrected_two_read-rho)))
assert max(thermal_output_residual, thermal_two_read_residual) < 1e-12
assert thermal_parity_factor_residual < 1e-9
results['mixed_mode_preparation_record'] = dict(
    tested_mean_occupations=[.2,1.], cutoff=cutoff,
    output_only_channel_residual=float(thermal_output_residual),
    retained_input_parity_recovery_residual=float(thermal_two_read_residual),
    thermal_factor_truncation_residual=float(thermal_parity_factor_residual),
    scope='Finite thermal oscillator: output parity alone can damage an uncoupled code; input/output parity difference restores it. Not a continuous KMS detector or reset cost result.')

# Query-isometry overlap underwrites the adaptive acquisition lower bound;
# the calculation grants field-output access, not only the X readout.
overlap_residual = 0.
isometry_input = np.kron(I, vac[:,None])
for aa in [-.5, 0., .3, .5]:
    Va = code_U(.88, aa) @ isometry_input
    Vb = code_U(1.12, aa) @ isometry_input
    expected_overlap = math.exp(-K*aa*aa*(1.12-.88)**2/2)*I
    overlap_residual = max(overlap_residual, np.max(np.abs(Va.conj().T @ Vb-expected_overlap)))
assert overlap_residual < 1e-12
eps_needed = .01; failure = .01; M_needed = 100; a_dec = 1/1.2
b_needed = math.sqrt(-math.log1p(-2*eps_needed)/(2*M_needed*K))
assert 2*b_needed/a_dec < .4
count_lower = M_needed*a_dec*a_dec*math.log(1/(4*failure*(1-failure)))/(2*.5**2*(-math.log1p(-2*eps_needed)))
results['necessary_acquisition'] = dict(isometry_overlap_residual=float(overlap_residual),
    requested_M=M_needed, requested_error=eps_needed, failure_allowance=failure,
    calibration_command_cap=.5, decision_command_lower=a_dec,
    minimum_gain_separation=2*b_needed/a_dec, physical_query_lower_bound=count_lower,
    scope='code-supported Weyl interaction; classical adaptive settings; independent vacuum queries; passive operating storage discards field without recovery; no free gain label; not a heat/total apparatus bound')

# Three-setting Gram reconstruction and unavoidable nonparallel noise.
gram_residual = 0.
for _ in range(100):
    v = rng.normal(size=(2, 4)); C = v @ v.T; h = .4
    V = lambda a: float(C[0, 0]-2*a*C[0, 1]+a*a*C[1, 1])
    logs = [-2*K*V(a) for a in [0., h, -h]]
    recovered = np.array([-logs[0]/(2*K), (logs[1]-logs[2])/(8*K*h),
                          (2*logs[0]-logs[1]-logs[2])/(4*K*h*h)])
    gram_residual = max(gram_residual, np.max(np.abs(recovered - C[[0,0,1], [0,1,1]])))
    astar = C[0,1]/C[1,1]; floor = C[0,0]-C[0,1]**2/C[1,1]
    assert floor > -1e-12
    assert abs(V(astar)-floor) < 1e-11
assert gram_residual < 1e-12
results['gram_reconstruction_residual'] = float(gram_residual)
results['nonparallel_noise_example'] = {
    'g1': [1., 0.], 'g2': [1., .3],
    'best_a': 1/1.09, 'unavoidable_squared_mismatch': 1-1/1.09}

# A pair is chosen from actual probe records, not from its true Gram matrix.
Jpairs = 2; n_pair = 65536; pair_histories = 10000
pair_rng = np.random.default_rng(49262)
grid = np.arange(-96, 97)/64
matrices = [np.array([[1., 1.1], [1.1, 1.21]]), np.array([[1.,1.], [1.,1.09]])]
hp = .5; rlow = math.exp(-2*K*3.)
true_costs = []; selected_costs = []; estimated_costs = []
for C in matrices:
    vals = np.array([C[0,0]-2*a*C[0,1]+a*a*C[1,1] for a in [0.,hp,-hp]])
    means = np.exp(-2*K*vals)
    assert min(means) >= rlow
    readings = 2*pair_rng.binomial(n_pair, (1+means)/2, size=(pair_histories, 3))/n_pair-1
    logs = np.log(np.clip(readings, rlow/2, 1.))
    chat11 = -logs[:,0]/(2*K)
    chat12 = (logs[:,1]-logs[:,2])/(8*K*hp)
    chat22 = (2*logs[:,0]-logs[:,1]-logs[:,2])/(4*K*hp*hp)
    estimates_grid = chat11[:,None]-2*grid*chat12[:,None]+grid*grid*chat22[:,None]
    selected = np.argmin(estimates_grid, axis=1)
    costs = C[0,0]-2*grid*C[0,1]+grid*grid*C[1,1]
    true_costs.append(costs); selected_costs.append(costs[selected])
    estimated_costs.append(estimates_grid[np.arange(pair_histories), selected])
choice = np.argmin(np.stack(estimated_costs, axis=1), axis=1)
selected_variances = np.stack(selected_costs, axis=1)[np.arange(pair_histories), choice]
pair_eta = math.sqrt(2*math.log(6*Jpairs/.01)/n_pair)
pair_delta = pair_eta/(K*rlow)*(1+1.5/hp+2*1.5**2/hp**2)
assert pair_eta <= rlow/2
v_grid = min(min(x) for x in true_costs)
assert np.max(selected_variances) <= v_grid+2*pair_delta
results['finite_pair_selection_pilot'] = dict(N_per_setting=n_pair, pairs=Jpairs,
    independent_histories=pair_histories, grid_points=len(grid),
    parallel_pair_selection_fraction=float(np.mean(choice == 0)),
    selected_mean_squared_mismatch=float(np.mean(selected_variances)),
    selected_mean_error_100=float(np.mean(-np.expm1(-200*K*selected_variances)/2)),
    oracle_grid_variance=float(v_grid), conservative_oracle_variance_allowance=2*pair_delta,
    note='Pilot performance, not a proof that the conservative uniform variance bound is tight.')

# Finite stored counters and quantized commands: actual acquired data only.
alpha = 1.1; amin = .8; amax = 1.2; h = .5; zeta = .01; step = 1/4096
rmin = math.exp(-2*K*(1+amax*h)**2)
rplus = math.exp(-2*K*(1-alpha*h)**2)
rminus = math.exp(-2*K*(1+alpha*h)**2)
N = 1_000_000; histories = 20000; M = 100
eta = math.sqrt(2*math.log(4/zeta)/N)
delta = eta/(2*K*h*rmin)
bound_m = delta/amin + amax*step/2
assert eta <= rmin/2
def learn(n):
    # The two settings and every apparatus history have independent draws.
    means_plus = 2*rng.binomial(n, (1+rplus)/2, size=histories)/n-1
    means_minus = 2*rng.binomial(n, (1+rminus)/2, size=histories)/n-1
    plus = np.clip(means_plus, rmin/2, 1)
    minus = np.clip(means_minus, rmin/2, 1)
    estimates = np.clip(np.log(plus/minus)/(8*K*h), amin, amax)
    commands = np.round((1/estimates)/step)*step
    m = 1-alpha*commands
    losses = -np.expm1(-2*M*K*m*m)/2
    return estimates, commands, m, losses
estimates, commands, mismatches, losses = learn(N)
observed_fail = float(np.mean(np.abs(estimates-alpha) > delta))
assert observed_fail < zeta
assert np.max(np.abs(mismatches)) <= bound_m
results['finite_certificate'] = dict(N_per_setting=N, independent_histories=histories, M_ports=M,
    failure_allowance=zeta, eta=eta, alpha_error_bound=delta, mismatch_bound=bound_m,
    quantization_step=step, task_error_bound=-math.expm1(-2*M*K*bound_m**2)/2,
    observed_failure_fraction=observed_fail, observed_mean_error=float(np.mean(losses)),
    observed_mean_error_se=float(np.std(losses, ddof=1)/np.sqrt(histories)),
    counter_bits=2*math.ceil(math.log2(N+1)), trial_counter_bits=math.ceil(math.log2(2*N+1)),
    command_grid_points=math.ceil((1/amin-1/amax)/step)+2)
pilot_n = 4096
_, _, pilot_m, pilot_loss = learn(pilot_n)
frozen_m = 1-alpha; donor_m = 1-alpha/.9
results['finite_pilot_not_certificate'] = dict(N_per_setting=pilot_n, M_ports=M,
    learned_mean_error=float(np.mean(pilot_loss)),
    learned_mean_error_se=float(np.std(pilot_loss, ddof=1)/np.sqrt(histories)),
    frozen_error=-math.expm1(-2*M*K*frozen_m**2)/2,
    ideal_donor_error=-math.expm1(-2*M*K*donor_m**2)/2,
    learned_mean_squared_mismatch=float(np.mean(pilot_m**2)),
    frozen_squared_mismatch=frozen_m**2, ideal_donor_squared_mismatch=donor_m**2)

# A genuine compact smooth pulse. K is normalized by converged numerical
# one-particle integrals, not asserted to have an elementary closed form.
def bump(t):
    if abs(t) >= 1:
        return 0.
    return math.exp(-1/(1-t*t))
def dbump(t):
    if abs(t) >= 1:
        return 0.
    return -2*t*math.exp(-1/(1-t*t))/(1-t*t)**2
def bump_K(nodes, upper):
    t, wt = leggauss(nodes)
    w, ww = leggauss(nodes)
    w = (w+1)*upper/2; ww = ww*upper/2
    ft = np.array([bump(x) for x in t])
    hat = np.cos(w[:,None]*t[None,:]) @ (ft*wt)
    return float(np.sum(ww*w*hat*hat)/(4*math.pi))
ks = [bump_K(600, 100), bump_K(1000, 160), bump_K(1600, 240)]
assert max(ks)-min(ks) < 1e-8, ks
amp = math.sqrt(K/ks[-1]); centre = 3.
moments = [quad(lambda t: (centre+t)**j*amp**2*dbump(t)**2/4,
                -1, 1, epsabs=1e-11, epsrel=1e-11)[0] for j in range(3)]
assert abs(moments[1]-centre*moments[0]) < 1e-12

# Reused continuous field: real-space covariance, checked also in frequency
# space for two and three separated pulses. Independence is not assumed.
ts, weights = leggauss(300)
fvals = amp*np.array([bump(t) for t in ts])
ffweights = (fvals*weights)[:,None]*(fvals*weights)[None,:]
spacing = 3.
def cov_lag(lag):
    distance = ts[:,None]-ts[None,:]-lag*spacing
    return float(-np.sum(ffweights/(distance*distance))/(4*math.pi))
covs = [cov_lag(n) for n in range(1, 100)]
assert max(covs) < 0
train_K = {}
for M in [2, 3, 10, 100]:
    value = M*K + 2*sum((M-n)*covs[n-1] for n in range(1,M))
    assert 0 < value < M*K
    train_K[str(M)] = value
# Direct Fourier variance for M=2,3 with bounded high-frequency tail.
fs, fw = leggauss(2400); fs = (fs+1)*80.; fw = fw*80.
hat = np.cos(fs[:,None]*ts[None,:]) @ (weights*fvals)
frequency_residuals = []
for M in [2,3]:
    comb = np.sum(np.exp(-1j*fs[:,None]*spacing*np.arange(M)[None,:]), axis=1)
    from_spectrum = float(np.sum(fw*fs*hat*hat*np.abs(comb)**2)/(4*math.pi))
    frequency_residuals.append(abs(from_spectrum-train_K[str(M)]))
assert max(frequency_residuals) < 1e-8, frequency_residuals
# The covariance matrix is positive despite its negative off-diagonal entries.
matrix = np.array([[K if i==j else covs[abs(i-j)-1] for j in range(10)] for i in range(10)])
assert np.linalg.eigvalsh(matrix).min() > 0
opposite_K = 2*K-2*covs[0]
assert opposite_K > 2*K
results['one_reused_field'] = dict(spacing=spacing, support_width=2.,
    covariance_first_lag=covs[0], K_by_pulse_count=train_K,
    Fourier_vs_real_space_residuals=frequency_residuals,
    opposite_sign_two_pulse_K=opposite_K,
    covariance_matrix_min_eigenvalue=float(np.linalg.eigvalsh(matrix).min()),
    added_energy_100_coefficient=100*moments[0],
    note='Static logical storage, no interleaved noncommuting gates; one initial vacuum, not independent ports or a thermal exhaust.')
H0 = 1.; kappa = .05
def invariant(m2):
    a = H0+kappa*m2*moments[1]; bb = -kappa*m2*moments[0]; cc = kappa*m2*moments[2]
    return a*a+bb*cc
source_table = []
for tag, m2 in [('frozen', frozen_m*frozen_m), ('ideal_donor', donor_m*donor_m),
                ('pilot_mean_source', float(np.mean(pilot_m**2))),
                ('certificate_bound', bound_m**2)]:
    source_table.append(dict(setting=tag, m2=m2, added_energy_one_port=m2*moments[0],
                             invariant_mean_source=invariant(m2)))
results['compact_pulse'] = dict(support=[2.,4.], K_target=K,
    numerical_base_K_sequence=ks, amplitude=amp, moments= moments, source_table=source_table,
    calibration_added_energy=2*pilot_n*(1+alpha*alpha*h*h)*moments[0],
    note='Numerical quadrature convergence, not a rigorous integration error certificate. Population mean-source invariant is not mean branch invariant.')

# Exact retarded equations for arbitrary constant mismatch and source profile.
u,v,k,H,e0,e1,e2,m2 = sy.symbols('u v k H e0 e1 e2 m2', real=True)
a = H+k*m2*e1; bb = -k*m2*e0; cc = k*m2*e2
phi = (a+bb*u+cc*v-a*u*v)/(1+u*v)
eq1 = sy.simplify(sy.diff(phi,u,2)+2*v/(1+u*v)*sy.diff(phi,u))
eq2 = sy.simplify(sy.diff(phi,v,2)+2*u/(1+u*v)*sy.diff(phi,v))
eq3 = sy.simplify(sy.diff(phi,u,v)+2*phi/(1+u*v)**2)
inv = sy.simplify(phi**2+(1+u*v)**2*sy.diff(phi,u)*sy.diff(phi,v))
expected = H*H+2*k*H*m2*e1+k*k*m2*m2*(e1*e1-e0*e2)
assert eq1 == eq2 == eq3 == sy.simplify(inv-expected) == 0
results['symbolic_postpulse_JT_residuals'] = [str(x) for x in [eq1, eq2, eq3, sy.simplify(inv-expected)]]

(HERE / 'checks.json').write_text(json.dumps(results, indent=2) + '\n')
print(json.dumps(results, indent=2))
