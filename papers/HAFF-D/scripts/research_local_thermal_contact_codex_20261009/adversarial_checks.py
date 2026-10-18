"""Counterexamples to free inputs, thermal interpolation and uncharged switching."""
from pathlib import Path
import numpy as np,json,math
from scipy.linalg import expm
from scipy.special import expit,logit
HERE=Path(__file__).resolve().parent
theta=.6;S=np.array([[math.cos(theta),-1j*math.sin(theta)],[-1j*math.sin(theta),math.cos(theta)]])
Gamma=np.array([[.2,.1j],[-.1j,.4]])
assert np.linalg.eigvalsh(Gamma).min()>0 and np.linalg.eigvalsh(Gamma).max()<1
actual=float((S@Gamma@S.conj().T)[0,0].real)
independent=math.cos(theta)**2*.2+math.sin(theta)**2*.4
assert abs(actual-independent)>.05
TH=1/(2*math.pi);TO=math.sqrt(TH**2+.24/math.pi)
chi=.5
temperatures=[]
for w in [.1,1.,3.]:
    n=(1-chi)*expit(-w/TH)+chi*expit(-w/TO)
    temperatures.append(float(-w/logit(n)))
assert max(temperatures)-min(temperatures)>.02
# Uniformly small angular deviation does NOT certify a weighted source.
amplitude=.01
rapid=[dict(frequency=f,mean_total_pump=amplitude**2*f*f/(4*math.pi)) for f in [1,100,10000]]
assert rapid[-1]['mean_total_pump']>700
# Fermionic transfer is not a qubit product replacement against retained references.
a=np.array([[0,1],[0,0]],complex);I=np.eye(2);Z=np.diag([1,-1])
c0=np.kron(a,I);c1=np.kron(Z,a)
exchange=c0.conj().T@c1+c1.conj().T@c0
U=np.kron(expm(-1j*math.pi/2*exchange),I)
rho=np.zeros((8,8),complex)
for b,p in [(0,.9),(1,.1)]:
    v=np.zeros(8,complex);v[b*2]=1/math.sqrt(2);v[4+b*2+1]=1/math.sqrt(2)
    rho+=p*np.outer(v,v.conj())
out=U@rho@U.conj().T
tensor=out.reshape(2,4,2,4);redP=np.einsum('arbr->ab',tensor);redrest=np.einsum('aras->rs',tensor)
product=np.kron(redP,redrest)
dist=float(np.linalg.eigvalsh(out-product).__abs__().sum()/2)
assert dist>0.05 and abs(redP[1,1]-.1)<1e-13
result=dict(joint_input_correlation=dict(actual=actual,independent_prediction=independent),
    nonthermal_effective_temperatures=temperatures,small_angle_unbounded_source=rapid,
    fermionic_transfer=dict(thermal_port_population=float(redP[1,1].real),all_reference_product_distance=dist),
    caveats=['Finite mode exchange is not by itself spatial continuum convergence.',
        'A supplied reservoir clock is not automatically a proper-time hardware clock.',
        'Terminal clock resources must change total supported mass, not be added to M=10 for free.'])
(HERE/'ADVERSARIAL.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
