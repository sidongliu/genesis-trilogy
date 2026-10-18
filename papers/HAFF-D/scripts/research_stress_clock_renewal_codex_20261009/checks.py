"""Distinct representations for source bounds, moving-boundary work and thermal reuse.

No imports of earlier check implementations. Deterministic convergence checks,
not directed-rounding certificates or independent cross-model review.
"""
from pathlib import Path
import json
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.special import erf, spherical_jn

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])

def entropy(rho):
    eig = np.linalg.eigvalsh(rho)
    eig = eig[eig > 1e-14]
    return float(-np.dot(eig, np.log(eig)))

def relative_entropy(rho, sigma):
    val, vec = np.linalg.eigh(sigma)
    log_sigma = (vec * np.log(val)) @ vec.conj().T
    return float(-entropy(rho) - np.trace(rho @ log_sigma).real)

def partial_trace(rho, dims, retained):
    arr = rho.reshape(tuple(dims) * 2)
    ds = list(dims)
    for j in reversed(range(len(dims))):
        if j not in retained:
            arr = np.trace(arr, axis1=j, axis2=j + len(ds))
            ds.pop(j)
    d = int(np.prod(ds))
    return arr.reshape(d, d)

def weighted_tests():
    rows = []
    for n in [4, 16, 64, 256, 1024]:
        amp = n ** (-.75)
        kn = amp**2 * (n * np.sqrt(np.pi) * erf(n) + 2 * np.exp(-n*n)) / 8
        en = amp**2 * np.sqrt(np.pi) * (n*n + .5 + .5*np.exp(-n*n)) / 8
        direct = None
        if n <= 64:
            fun = lambda u: amp*np.exp(-u*u/2)*(-u*np.cos(n*u)-n*np.sin(n*u))
            direct = quad(lambda u: fun(u)**2/4, -9, 9, epsabs=2e-10, limit=2000)[0]
            assert abs(direct-en) < 2e-9
        rows.append(dict(n=n, k=kn, flip_probability=float(-np.expm1(-2*kn)/2),
                         energy=en, direct_energy=direct))
    g = lambda u: np.exp(-(u-1.2)**2/2)
    gp = lambda u: -(u-1.2)*g(u)
    gpp = lambda u: ((u-1.2)**2-1)*g(u)
    eps = .003
    h = lambda u: eps*np.exp(-u*u/2)*np.cos(3*u)
    hp = lambda u: eps*np.exp(-u*u/2)*(-u*np.cos(3*u)-3*np.sin(3*u))
    integrate = lambda f: quad(f, -12, 12, epsabs=1e-12, limit=600)[0]
    ag = np.sqrt(integrate(lambda u: (1+u*u)*gp(u)**2))
    ah = np.sqrt(integrate(lambda u: (1+u*u)*hp(u)**2))
    bound = ag*ah/2 + ah*ah/4
    diff = lambda u: ((gp(u)+hp(u))**2-gp(u)**2)/4
    actual = integrate(lambda u: (1+u*u)*abs(diff(u)))
    moments = [integrate(lambda u, j=j: u**j*diff(u)) for j in range(3)]
    assert actual <= bound and all(abs(x) <= bound for x in moments)
    timing = []
    # Fourier Gaussian permits an independent, exact timing-error norm integral.
    kgprime = quad(lambda w: w**3 * 2*np.pi*np.exp(-w*w)/(4*np.pi), 0, 12)[0]
    agpp = np.sqrt(integrate(lambda u: (1+u*u)*gpp(u)**2))
    bgpp = np.sqrt(integrate(lambda u: gpp(u)**2))
    for delta in [.001, .02, .2]:
        kh = quad(lambda w: w*2*np.pi*np.exp(-w*w)*2*(1-np.cos(w*delta))/(4*np.pi), 0, 12)[0]
        dh = np.sqrt(integrate(lambda u: (1+u*u)*(gp(u-delta)-gp(u))**2))
        dh_bound = delta*agpp + delta**2*bgpp/2
        assert kh <= delta**2*kgprime + 1e-15 and dh <= dh_bound
        timing.append(dict(delta=delta, vacuum_error=np.sqrt(kh), vacuum_bound=delta*np.sqrt(kgprime),
                           stress_error=dh, stress_bound=dh_bound))
    return dict(high_frequency=rows, weighted=dict(actual=actual, bound=bound, signed_moments=moments),
                timing=timing)

def boundary_tests():
    kap, L, q = .03, 1.2, .02
    gap = 2.3
    def parts(y):
        u, a, b, gam, phi = y
        c = a*a+b*gam
        rb = np.sqrt(phi*phi-c)
        yy = rb/np.sqrt(1+2*kap*L*L*q/phi)
        phidot = kap*L*yy*q/phi
        speed = (b*u*u+2*a*u-gam)/(2*L*yy)
        v = (a+b*u-phi)/((a+phi)*u-gam)
        return c, rb, yy, phidot, speed, v
    def rhs(t, y):
        _, _, _, phidot, speed, _ = parts(y)
        u = y[0]
        coef = kap*q/speed
        return np.array([speed, coef*u, -coef, coef*u*u, phidot])
    y0 = np.array([1., 1., 0., 0., np.sqrt(1+gap*gap)])
    sol = solve_ivp(rhs, [0, 2], y0, rtol=3e-13, atol=3e-14,
                    dense_output=True, max_step=.01)
    assert sol.success
    h = 1e-24
    errors = dict(gap=0., normal_norm=0., phi_velocity=0., curvature=0., work_balance=0., energy=0.)
    rows = []
    def velocity(y):
        *_, ud, v = parts(y)
        return np.array([ud, (1+y[0]*v)**2/(4*L*L*ud)])
    def energy(y):
        _, rb, _, pd, _, _ = parts(y)
        ss = np.sqrt(rb*rb+L*L*pd*pd)
        return (y[4]-ss)/(kap*L)
    for t in np.linspace(0, 2, 101):
        y = sol.sol(t)
        u, a, b, gam, phi = y
        c, rb, yy, pd, ud, v = parts(y)
        dy = rhs(t, y)
        vel = velocity(y)
        acc = np.imag(velocity(y.astype(complex)+1j*h*dy))/h
        D = 1+u*v
        cov_acc = acc - np.array([2*v/D*vel[0]**2, 2*u/D*vel[1]**2])
        normal = np.array([vel[0], -vel[1]])
        direct_K = -2*L*L/D**2*(normal[0]*cov_acc[1]+normal[1]*cov_acc[0])
        pdd = np.imag(parts(y.astype(complex)+1j*h*dy)[3])/h
        ss = np.sqrt(rb*rb+L*L*pd*pd)
        expected_K = (phi+L*L*pdd+kap*L*L*q)/(L*ss)
        edot = np.imag(energy(y.astype(complex)+1j*h*dy))/h
        work = (1/L-expected_K)*pd/kap
        phiu = (b-2*a*v-gam*v*v)/D**2
        phiv = -(b*u*u+2*a*u-gam)/D**2
        errors['gap'] = max(errors['gap'], abs(rb-gap))
        errors['normal_norm'] = max(errors['normal_norm'], abs(4*L*L*ud*vel[1]/D**2-1))
        errors['phi_velocity'] = max(errors['phi_velocity'], abs(phiu*ud+phiv*vel[1]-pd))
        errors['curvature'] = max(errors['curvature'], abs(direct_K-expected_K))
        errors['work_balance'] = max(errors['work_balance'], abs(edot-q-work))
        errors['energy'] = max(errors['energy'], abs((phi-L*(phiu*normal[0]+phiv*normal[1]))/(kap*L)-energy(y)))
        if t in [0., 1., 2.]:
            rows.append(dict(t=float(t), phi_b=phi, C=c, gap=rb, u=u,
                             K=direct_K, energy=energy(y), matter_flux=q, boundary_work=work,
                             energy_rate=edot))
    assert max(errors.values()) < 1e-10, errors
    # Static Euclidean solution independently reads energy from I_E=-S+beta E.
    phi, R = 3., 1.1
    rb = np.sqrt(phi*phi-R*R)
    temp = R/(2*np.pi*L*rb)
    derivative_E = R/(kap*L*rb)
    assert abs(derivative_E-temp*2*np.pi/kap) < 1e-14
    return dict(parameters=dict(kappa=kap, L=L, proper_flux=q, fixed_gap=gap),
                residuals=errors, moving=rows, static_first_law_residual=abs(derivative_E-temp*2*np.pi/kap))

def swap_tests():
    beta, eps = 1.3, .01
    delta = np.log((1-eps)/eps)/beta
    thermal = np.diag([1-eps, eps])
    swap = np.zeros((8, 8))
    # Ordering sensor, retained reference, bath.
    for s in range(2):
        for r in range(2):
            for b in range(2):
                swap[4*b+2*r+s, 4*s+2*r+b] = 1
    gen = np.random.default_rng(271828)
    rows = []
    for j in range(12):
        m = gen.normal(size=(4, 4))+1j*gen.normal(size=(4, 4))
        rho = m@m.conj().T
        rho /= np.trace(rho)
        initial = np.kron(rho, thermal)
        out = swap@initial@swap.T
        sr = partial_trace(out, [2, 2, 2], [0, 1])
        ref = partial_trace(rho, [2, 2], [1])
        expected = np.kron(thermal, ref)
        pure_target = np.kron(np.diag([1., 0.]), ref)
        distance = np.sum(np.abs(np.linalg.eigvalsh(sr-pure_target)))/2
        sensor = partial_trace(rho, [2, 2], [0])
        bath = partial_trace(out, [2, 2, 2], [2])
        removed = entropy(rho)-entropy(sr)
        mutual = entropy(sr)+entropy(bath)-entropy(out)
        heat = delta*(sensor[1, 1].real-eps)
        residual = beta*heat-removed-mutual-relative_entropy(bath, thermal)
        assert np.linalg.norm(sr-expected) < 1e-14
        assert abs(distance-eps) < 1e-14 and abs(residual) < 3e-14
        rows.append(dict(index=j, replacement_residual=float(np.linalg.norm(sr-expected)),
                         reference_uniform_distance=distance, heat=heat,
                         entropy_removed=removed, retained_reference_mutual_information=mutual,
                         entropy_identity_residual=residual))
    return dict(beta=beta, error=eps, gap=delta, rows=rows)

def compact_field():
    # C2 compact bump; Fourier and spatial forms independently check its norm.
    nodes, weights = leggauss(280)
    f = (1-nodes*nodes)**3
    df = -6*nodes*(1-nodes*nodes)**2
    diff = nodes[:, None]-nodes[None, :]
    np.fill_diagonal(diff, 1.)
    kernel = ((f[:, None]-f[None, :])/diff)**2
    np.fill_diagonal(kernel, df*df)
    real = (np.sum(weights[:, None]*weights[None, :]*kernel)
            +2*np.sum(weights*f*f*(1/(nodes+1)+1/(1-nodes))))/(8*np.pi)
    def fh(w):
        return 32/35 if w < 1e-5 else 96*spherical_jn(3, w)/w**3
    fourier = quad(lambda w: w*fh(w)**2/(4*np.pi), 0, 300,
                   epsabs=2e-12, epsrel=2e-12, limit=1000)[0]
    assert abs(real-fourier) < 1e-10
    half_width, centres = .45, [1.5, 3.5]
    amps = np.sqrt(np.array([.2, .3])/real)
    u1, u2 = centres[0]+half_width*nodes, centres[1]+half_width*nodes
    covariance = -amps[0]*amps[1]*half_width**2*np.sum(
        weights[:, None]*weights[None, :]*f[:, None]*f[None, :]/(u1[:, None]-u2[None, :])**2)/(4*np.pi)
    energies = amps**2*np.dot(weights, df*df)/(4*half_width)
    return dict(unit_k=real, fourier_k=fourier, half_width=half_width, centres=centres,
                amplitudes=amps.tolist(), k=[.2, .3], covariance=float(covariance),
                sensor_source_energies=energies.tolist())

def ladder_tests():
    rows = []
    allowance = .01  # dimensionless upper bound on Gibbs-ladder quadrature excess
    for eps in [.01, .001, 1e-5, 1e-8]:
        xmax = np.log((1-eps)/eps)
        count = int(np.ceil(xmax/(2*allowance)))
        x = np.linspace(0., xmax, count+1)
        p = 1/(1+np.exp(x))
        beta_heat = np.sum(x[1:]*(p[:-1]-p[1:]))
        h = -(1-eps)*np.log(1-eps)-eps*np.log(eps)
        reversible = np.log(2)-h
        certificate = reversible+(xmax/count)*(.5-eps)
        gap_work = np.dot(p[:-1], np.diff(x))-xmax*p[-1]
        assert abs(beta_heat-gap_work) < 1e-14
        assert reversible <= beta_heat <= certificate <= reversible+allowance+1e-13
        # Matrix Gibbs swaps: old sensor correlations move to the first zero-gap port;
        # subsequent independent Gibbs replacements produce the certified final state.
        if eps == .01:
            old_p = .23
            beta_one_swap = xmax*(old_p-eps)
            output_D = np.log(2) + old_p*np.log(old_p)+(1-old_p)*np.log(1-old_p)
            for j in range(1, len(p)):
                out = np.array([1-p[j-1], p[j-1]])
                ref = np.array([1-p[j], p[j]])
                output_D += np.dot(out, np.log(out/ref))
            removed = -(1-old_p)*np.log(1-old_p)-old_p*np.log(old_p)-h
            assert abs(beta_heat-removed-output_D) < 2e-12
        else:
            beta_one_swap = None
        rows.append(dict(reset_error=eps, stages=count, maximum_beta_gap=xmax,
            beta_heat=beta_heat, beta_gap_work=gap_work, entropy_ladder=reversible,
            rigorous_upper_bound=certificate, excess=beta_heat-reversible,
            comparison_one_swap_at_p_023=beta_one_swap,
            auxiliary_count=count+1, pure_blank=False, sensor_reused=True))
    return dict(allowance=allowance, rows=rows,
        guarantee='Distribution-independent replacement with bounded heat and growing finite Gibbs-bank/control requirements.',
        not_claimed='Fixed channel capacity or cycle duration, full covariant stress, a sharp entropy-matched reset, or autonomous reuse.')

def two_cycle_tests(field, kc=.4):
    k1, k2 = field['k']
    cov = field['covariance']
    eps, beta = .01, 1.
    pol = 1-2*eps
    a1, a2 = np.exp(-2*k1), np.exp(-2*k2)
    mixed = np.exp(-2*(k1+k2))*np.cosh(4*cov)
    law = np.array([[1+pol*((-1)**r*a1+(-1)**s*a2)+pol*pol*(-1)**(r+s)*mixed
                    for s in range(2)] for r in range(2)])/4
    # Independent Gaussian-position integration of actual thermal spin matrices.
    gh, gw = hermgauss(42)
    covmat = np.array([[k1, cov], [cov, k2]])
    chol = np.linalg.cholesky(covmat)
    spin = np.diag([1-eps, eps])
    body0 = (I+.8*Z)/2
    zproj, xproj = (I+Z)/2, (I+X)/2
    def body_channel(rho, r):
        P = zproj if r == 0 else xproj
        Q = I-P
        return P@rho@P + Q@rho@Q + np.exp(-kc/2)*(P@rho@Q+Q@rho@P)
    check = np.zeros((2, 2))
    source_weights = np.zeros(2)
    for i, x in enumerate(gh):
        for j, y in enumerate(gh):
            q1, q2 = np.sqrt(2)*chol@np.array([x, y])
            U1 = np.cos(q1)*I-1j*np.sin(q1)*X
            U2 = np.cos(q2)*I-1j*np.sin(q2)*X
            p1 = np.diag(U1@spin@U1.conj().T).real
            p2 = np.diag(U2@spin@U2.conj().T).real
            weight = gw[i]*gw[j]/np.pi
            for r in range(2):
                source_weights[0] += weight*p1[r]*np.trace(body0@(zproj if r == 0 else xproj)).real
                body1 = body_channel(body0, r)
                for s in range(2):
                    check[r, s] += weight*p1[r]*p2[s]
                    source_weights[1] += weight*p1[r]*p2[s]*np.trace(body1@(zproj if s == 0 else xproj)).real
    first_p, second_p = law[1].sum(), law[:, 1].sum()
    exact_source = np.array([.9-.4*first_p, .5+.4*(law[0, 0]+np.exp(-kc/2)*law[1, 0])])
    assert abs(law.sum()-1) < 2e-15 and np.min(law) > 0
    assert np.max(np.abs(check-law)) < 3e-14
    assert np.max(np.abs(exact_source-source_weights)) < 3e-14
    heat = np.log((1-eps)/eps)/beta*(first_p+second_p-2*eps)
    joint_entropy = -np.sum(law*np.log(law))
    h_eps = -(1-eps)*np.log(1-eps)-eps*np.log(eps)
    initial_bath = np.outer([1-eps, eps], [1-eps, eps])
    rel = np.sum(law*np.log(law/initial_bath))
    assert abs(beta*heat-(joint_entropy-2*h_eps)-rel) < 2e-14
    product = np.outer(law.sum(axis=1), law.sum(axis=0))
    return dict(parameters=dict(epsilon=eps, beta=beta, control_variance=kc),
                probabilities=law.tolist(), field_instrument_residual=float(np.max(np.abs(check-law))),
                retained_body_source_populations=exact_source.tolist(), source_matrix_residual=float(np.max(np.abs(exact_source-source_weights))),
                fresh_product_total_variation=float(np.sum(np.abs(law-product))/2),
                reset_gap=np.log((1-eps)/eps)/beta, reset_heat=heat,
                output_joint_entropy=joint_entropy, initial_joint_entropy=2*h_eps,
                output_relative_entropy=rel, heat_entropy_residual=abs(beta*heat-joint_entropy+2*h_eps-rel),
                both_resets_performed=True, field_reset=False,
                source_rule='One initial body; first projection dephases it, second source uses that held body.',
                limit='Two independent Gibbs reset units; degenerate dephasing ports and prescribed clock/control are charged inputs; no thermal chiral-exhaust or conserved-support completion.')

def proper_run(initial_R=1.):
    """Two thermal-reused reads, two selected sources, one retained body/mean boundary.

    Bulk stress completion includes the three chiral current channels only;
    reset heat is an actual separate ledger entry, not silently identified with it.
    """
    L, phi, kap = 1., 3., .01
    y = np.array([1., initial_R, 0., 0.])
    pulses = []
    def advance(start, end, amplitude, population):
        nonlocal y
        old = y.copy()
        duration = end-start
        def sw(t):
            x = 2*(np.asarray(t)-start)/duration-1
            return amplitude*np.maximum(1-x*x, 0.)**3
        def ds(t):
            x = 2*(np.asarray(t)-start)/duration-1
            return -12*amplitude*x*np.maximum(1-x*x, 0.)**2/duration
        def flow(t, state):
            u, a, b, ga = state
            gap = np.sqrt(phi*phi-a*a-b*ga)
            speed = (b*u*u+2*a*u-ga)/(2*L*gap)
            strength = kap*population*ds(t)**2/(4*speed)
            return [speed, strength*u, -strength, strength*u*u]
        sol = solve_ivp(flow, [start, end], old, rtol=3e-13, atol=3e-14,
                        dense_output=True, max_step=.01)
        assert sol.success
        y = sol.y[:, -1]
        def values(n):
            nodes, weights = leggauss(n)
            times = start+(nodes+1)*duration/2
            wt = weights*duration/2
            state = sol.sol(times)
            u, a, b, ga = state
            gap = np.sqrt(phi*phi-a*a-b*ga)
            speed = (b*u*u+2*a*u-ga)/(2*L*gap)
            return u, wt*speed, sw(times), ds(times)/speed
        ks = []
        for n in [180, 360]:
            u, wu, z, dzdu = values(n)
            d = u[:, None]-u[None, :]
            np.fill_diagonal(d, 1.)
            kernel = ((z[:, None]-z[None, :])/d)**2
            np.fill_diagonal(kernel, dzdu*dzdu)
            k = (np.sum(wu[:, None]*wu[None, :]*kernel)
                 +2*np.sum(wu*z*z*(1/(u-old[0])+1/(y[0]-u))))/(8*np.pi)
            ks.append(float(k))
        assert abs(ks[0]-ks[1]) < 4e-11
        rb0 = np.sqrt(phi*phi-old[1]**2-old[2]*old[3])
        rb1 = np.sqrt(phi*phi-y[1]**2-y[2]*y[3])
        charge = population*512*amplitude**2/(385*duration)
        assert abs(rb1-rb0+kap*L*charge) < 3e-12
        # The actual null energy differs from the proper-time charge.
        un, wn, zz, zprime = values(360)
        enull = population*np.dot(wn, zprime*zprime)/4
        c = y[1]**2+y[2]*y[3]
        v = (y[1]+y[2]*y[0]-phi)/((y[1]+phi)*y[0]-y[3])
        assert c > 0 and phi*phi-c > 0 and 1+y[0]*v > 0
        pulses.append(dict(proper_window=[start, end], amplitude=amplitude, population=population,
            k_convergence=ks, null_end=float(y[0]), invariant_end=float(c),
            proper_source_charge=charge, null_source_energy=float(enull), gap=float(rb1)))
        return ks[-1], values
    def wait(start, end):
        nonlocal y
        def flow(t, st):
            u, a, b, ga = st
            speed = (b*u*u+2*a*u-ga)/(2*L*np.sqrt(phi*phi-a*a-b*ga))
            return [speed, 0., 0., 0.]
        sol = solve_ivp(flow, [start, end], y, rtol=3e-13, atol=3e-14, max_step=.01)
        assert sol.success
        y = sol.y[:, -1]
    k1, va = advance(0., 2., .5, 1.)
    eps, pol = .01, .98
    p1 = (1-pol*np.exp(-2*k1))/2
    r1 = .9-.4*p1
    wait(2., 2.5)
    kc1, _ = advance(2.5, 3.5, .3, r1)
    wait(3.5, 4.)
    k2, vb = advance(4., 6., .5, 1.)
    ua, wa, za, _ = va(360)
    ub, wb, zb, _ = vb(360)
    covariance = -np.sum(wa[:, None]*wb[None, :]*za[:, None]*zb[None, :]
                         /(ua[:, None]-ub[None, :])**2)/(4*np.pi)
    field = dict(k=[k1, k2], covariance=float(covariance))
    cycle = two_cycle_tests(field, kc=kc1)
    r2 = cycle['retained_body_source_populations'][1]
    wait(6., 6.5)
    advance(6.5, 7.5, .3, r2)
    return dict(parameters=dict(L=L, Phi_b=phi, kappa=kap, initial_coefficients=[initial_R, 0., 0.],
        initial_null=1., proper_temperature=1., sensor_thermal_error=eps),
        pulses=pulses, gaussian_two_read=cycle, actual_covariance=float(covariance),
        proper_bulk_source_total=sum(p['proper_source_charge'] for p in pulses),
        final_coefficients=y[1:].tolist(), null_end=float(y[0]),
        actual_reset_heat=cycle['reset_heat'],
        retained_body=True, sensor_reused=True, sensing_current_reused=True,
        control_current_inputs='Two independent vacuum channels, one per control interaction.',
        complete_source=False, reset_heat_routing='Separate Gibbs bank; not inserted as a chiral bulk source.',
        clock='Prescribed calibrated proper time; finite swap/ramp windows available, clock construction separate.')

if __name__ == '__main__':
    field = compact_field()
    result = dict(source=weighted_tests(), boundary=boundary_tests(), swap=swap_tests(),
                  ladder=ladder_tests(),
                  field=field, two_cycle=two_cycle_tests(field), proper_two_cycle=proper_run(),
                  proper_comparison=proper_run(initial_R=1.4),
                  review='Root informed self-check in distinct representations; independent audit pending.')
    (HERE/'RESULTS.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
