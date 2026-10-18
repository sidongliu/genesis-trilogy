"""Root finite global rest-phase protocol; stdout only, informed derivation."""
import math
import json
import numpy as np

N, n, v, M, zeta = 16., 10, .6, 10000, .05
Vmin = .95
minimum_visibility = math.exp(-n*math.pi**2/(8*N*(N+1)))
assert minimum_visibility > Vmin
# Four independent +/-1/v means, joint failure probability <=zeta.
radius = 2/v*math.sqrt(math.log(8/zeta)/M)
coarse_error = math.asin(radius/Vmin)
fine_error = math.asin(radius/(Vmin-radius))/(2*n)
assert coarse_error+fine_error < math.pi/(2*n)

def coarse_read(vector):
    phase = math.atan2(vector[0], vector[1])
    if phase < 0:
        # The specified phase is in [0,pi]. Pick the closer endpoint;
        # this is the angular nearest-point projection, not free unwrapping.
        phase = 0. if math.cos(phase) >= 0 else math.pi
    return phase/2

def fine_read(vector, coarse):
    principal = math.atan2(vector[0],vector[1])/(2*n)
    branch = round((coarse-principal)/(math.pi/n))
    return min(math.pi/2,max(0.,principal+branch*math.pi/n))

max_coarse = max_final = 0.
checks = 0
for theta in np.linspace(0,math.pi/2,501):
    gamma = theta**2/(2*N*(N+1))
    r0 = math.exp(-gamma)*np.array([math.sin(2*theta),math.cos(2*theta)])
    rn = math.exp(-n*gamma)*np.array([math.sin(2*n*theta),math.cos(2*n*theta)])
    for phi0 in np.linspace(0,2*math.pi,9):
        e0 = radius*np.array([math.sin(phi0),math.cos(phi0)])
        coarse = coarse_read(r0+e0)
        max_coarse = max(max_coarse,abs(coarse-theta))
        assert abs(coarse-theta) <= coarse_error+1e-14
        for phin in np.linspace(0,2*math.pi,9):
            en = radius*np.array([math.sin(phin),math.cos(phin)])
            final = fine_read(rn+en,coarse)
            max_final = max(max_final,abs(final-theta))
            assert abs(final-theta) <= fine_error+1e-14
            checks += 1
print(json.dumps({
    'minimum_visibility_full_theta_domain': minimum_visibility,
    'joint_vector_radius': radius,
    'coarse_theta_bound': coarse_error,
    'fine_theta_bound': fine_error,
    'branch_uniqueness_margin': math.pi/(2*n)-coarse_error-fine_error,
    'boundary_error_checks': checks,
    'max_coarse_error_on_grid': max_coarse,
    'max_final_error_on_grid': max_final,
    'source_preparations': 4*M,
    'fresh_field_pulses': 2*M*(1+n),
    'read_ports_and_binary_records': 4*M,
    'scope': 'specified Gaussian coin and supplied .6-purity X/Z instruments, full theta domain; no unique continuum generator'
}, indent=2))
