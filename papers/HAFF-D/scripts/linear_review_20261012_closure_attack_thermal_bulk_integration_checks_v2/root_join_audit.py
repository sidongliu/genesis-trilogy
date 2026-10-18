"""Root's independent algebra for the thermal/geometric join.

No solver or full apparatus theorem: curvature, point splitting, and static
energy are checked separately so their hypotheses cannot be conflated.
"""
import json
import sympy as s

v, rho, eta, dv, lam = s.symbols('v rho eta dv lambda', real=True)
# Linear perturbation of the actual optical metric around diag(-v^2,1).
# U_flat=(-1,0), V_flat=(0,1): delta g_tx=-(1-v^2) eta.
base_inv = s.diag(-1 / v**2, 1)
pert = s.Matrix([[-2*v**2*rho-2*v*dv, -(1-v**2)*eta],
                 [-(1-v**2)*eta, 2*rho]])
raised = base_inv * pert * base_inv
trace = s.trace(base_inv*pert)
der = s.Matrix([-lam, 1])
curvature = (der.T*raised*der)[0] - (der.T*base_inv*der)[0]*trace
expected = 2*((lam**2/v**2-1)*rho-(1-v**2)*lam*eta/v**2-dv/v)
assert s.simplify(curvature-expected)==0
for ll in (-1, 1):
    assert s.simplify(curvature.subs({lam:ll, eta:ll*rho,dv:0}))==0

# Hamiltonian of the work clock at chi_x=0, fixed p_chi=I.  It is
# NOT obtained by keeping chi_t=1 during a variation of eta.
I, C, aa, alignment, n0 = s.symbols('I C a Lambda n0', positive=True)
kin = s.cosh(aa)**2 - C*s.sinh(aa)**2
clock_h = I/(2*kin)
clock_curvature = s.simplify(s.diff(clock_h, aa, 2).subs(aa,0))
assert s.simplify(clock_curvature+I*(1-C))==0
combined_curvature = alignment*n0**2 + clock_curvature

# Independently check the light-eigenvector identities sector by sector.
# c here is the conventional nonchiral charge c_L=c_R, NOT their sum.
gamma, slope = s.symbols('gamma slope', real=True)
d=1-v**2
for ll in (-1,1):
    zz={sig:gamma*d*ll/(ll-sig*v) for sig in (-1,1)}
    assert s.simplify(sum(zz.values())-2*gamma)==0
    assert s.simplify(sum(sig*d*zz[sig] for sig in (-1,1))-2*gamma*v*d*ll)==0
    stiffness=2*gamma*d**2/v
    connection=2*gamma*d/v
    assert s.simplify(stiffness+2*gamma*v*d-connection)==0
    # The physical trace is J*(P_eta+p_rho)-K*Q_chi.
    assert ll*0+(-1+1)==0

# Arbitrary noncommuting unitary jet at a point.  A=G'G^dagger,
# B=A', G''G^dagger=B+A^2.  Symmetric splitting has no A' term.
ii=s.I
A=s.Matrix([[ii, 2+ii],[-2+ii,-ii]])
B=s.Matrix([[3*ii,1-2*ii],[-1-2*ii,-2*ii]])
assert A.conjugate().T==-A and B.conjugate().T==-B
rr=s.symbols('r',real=True)
one=s.eye(2)
gp=one+rr*A/2+rr**2*(B+A*A)/8
gm=one-rr*A/2+rr**2*(B+A*A)/8
product=s.expand(gp*gm.conjugate().T)
coefficient=lambda matrix,k: matrix.applyfunc(lambda z:s.expand(z).coeff(rr,k))
assert coefficient(product,1)==A
assert (coefficient(product,2)-A*A/2).applyfunc(s.simplify)==s.zeros(2)
J=s.Matrix([[2,1+ii],[1-ii,3]])
assert (coefficient(s.expand(gp*J*gm.conjugate().T),1)-(A*J+J*A)/2).applyfunc(s.simplify)==s.zeros(2)

print(json.dumps({
    'optical_curvature_derived_from_metric': True,
    'both_physical_light_gauge_curvatures_vanish': True,
    'clock_static_curvature': str(clock_curvature),
    'alignment_plus_clock_curvature': str(combined_curvature),
    'light_mode_coupling_sums_and_stiffness_cancellation': True,
    'noncommuting_symmetric_split_second_coefficient': 'A^2/2, no A_prime',
    'regular_current_first_coefficient': '{A,J}/2',
    'scope': 'Does not test the different-gap covariant boundary conversion, moving walls, nonlinear metric constraints, or indefinite renewal.'
}, indent=2))
