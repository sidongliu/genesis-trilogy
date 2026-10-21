"""Small-matrix checks of spatial alignment and work polarization; requires numpy."""
import json
def numerical():
    import numpy as np
    I = np.eye(2); X = np.array([[0,1],[1,0]], complex)
    Y = np.array([[0,-1j],[1j,0]]); Z = np.diag([1,-1])
    alphas = [np.kron(X,t) for t in [X,Y,Z]]
    beta = np.kron(Z,I); eye = np.eye(4)
    inner = lambda a,b: float(np.trace(a@b).real/4)
    def residual(a):
        return a - sum(inner(t,a)*t for t in alphas)
    control = -.7*alphas[0]+1.3*alphas[2]
    assert np.linalg.norm(residual(control)) < 1e-14
    assert abs(inner(residual(beta),residual(beta))-1) < 1e-14
    assert abs(inner(residual(eye),residual(eye))-1) < 1e-14
    rng = np.random.default_rng(21021)
    errors = []
    for _ in range(20):
        a = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); a=(a+a.conj().T)/2
        b = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); b=(b+b.conj().T)/2
        errors.append(abs((inner(a+b,a+b)-inner(a,a)-inner(b,b))/2-inner(a,b)))
    assert max(errors) < 1e-13
    # Unit momentum probes are required before adding alpha/E* to a dimensionless A.
    kappa=.31; u=2.7; astar=.4
    a=beta+.2*alphas[0]; b=astar*alphas[0]
    w=lambda c:kappa*inner(c,c)
    cross=(w(a+u*b)-w(a)-w(u*b))/(2*kappa*u)
    assert abs(cross-inner(a,b)) < 1e-14
    return {'dirac_spatial_residual':float(np.linalg.norm(residual(control))),
            'scalar_and_mass_residual_norm_squared':[inner(residual(t),residual(t)) for t in [eye,beta]],
            'polarization_max_error_20_matrices':max(errors),
            'dimensionful_basis_test_error':abs(cross-inner(a,b)),
            'scope':'Small matrices corroborate the algebra; not a formation theorem or experiment.'}

if __name__ == "__main__":
    print(json.dumps(numerical(),indent=2))
