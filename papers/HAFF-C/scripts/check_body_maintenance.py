"""HAFF-C: finite reversible body/record/repair/tracking circuit.
Every reported one-round distribution comes from a single 12-bit permutation.
The inputs are diagonal states with independent fresh ports, not a quantum
source-certification test or a continuum/bath model.
"""
import itertools, json, math
from fractions import Fraction as F

q, nu, mu, damage, error = F(1,50), F(1,10), F(1,20), F(1,10), F(1,10)
names = ("D","W","C","B","R","Q","A","F","J","G","b","V")
def circuit(bits):
    D,W,C,B,R,Q,A,Fw,J,G,b,V = bits
    C ^= D
    if C: D,B = B,D                  # feedback uses actual record C
    R ^= W
    if D and Q: R ^= 1               # body-dependent loss of readout
    b,V = V,b                        # retain previous actuator state V
    b ^= R                           # copied reading drives actual actuator
    b ^= A
    W ^= Fw                          # world evolves after action
    G ^= D                           # retain pre-damage body
    if not G and J: D ^= 1           # reversible absorbing-damage dilation
    return D,W,C,B,R,Q,A,Fw,J,G,b,V

all_bits = list(itertools.product((0,1), repeat=12))
outputs = [circuit(b) for b in all_bits]
assert len(set(outputs)) == 4096      # exact unitary permutation on all inputs

def run(x):
    ps = (x,F(1,2),error,F(0),nu,F(1,2),mu,q,damage,F(0),F(0),F(0))
    joint = {}
    for bits in all_bits:
        weight=F(1)
        for b,p in zip(bits,ps): weight *= p if b else 1-p
        if not weight: continue
        out=circuit(bits)
        joint[out] = joint.get(out,F(0))+weight
    repair=sum(p for b,p in joint.items() if b[2])
    post=sum(p for b,p in joint.items() if b[9]) # G stores body during task
    nxt=sum(p for b,p in joint.items() if b[0])
    risk=sum(p for b,p in joint.items() if b[10] != b[1])
    return joint, dict(repair=repair,post_damage=post,next_damage=nxt,risk=risk)

healthy=F(1,2)*(1-(1-2*q)*(1-2*nu)*(1-2*mu))
xstar=damage/(1-(1-damage)*error)
zstar=error*xstar
rstar=error+(1-2*error)*xstar
rows=[]
for x in (F(0),F(1,5),xstar,F(1)):
    joint, got=run(x)
    expected=dict(repair=error+(1-2*error)*x,post_damage=error*x,
        next_damage=damage+(1-damage)*error*x,
        risk=healthy+(F(1,2)-healthy)*error*x)
    assert got == expected
    rows.append({"input_damage":str(x),**{k:float(v) for k,v in got.items()}})
    # Entropy of full diagonal state is invariant under the permutation.
    ps=(x,F(1,2),error,F(0),nu,F(1,2),mu,q,damage,F(0),F(0),F(0))
    def h(p): return 0. if p in (0,1) else -float(p)*math.log(float(p))-float(1-p)*math.log(float(1-p))
    ent_in=sum(h(p) for p in ps)
    ent_out=-sum(float(p)*math.log(float(p)) for p in joint.values())
    assert abs(ent_in-ent_out)<2e-14

# Blind calendars: intervals independent of damage and its diagnostic records.
# G(L) is total expected post-repair damaged occupancy in a length-L gap.
def occupancy(L):
    return sum((1-(1-damage)**j for j in range(L)),F(0))
for L in range(1,30):
    assert occupancy(L+2)-2*occupancy(L+1)+occupancy(L)>0
gapmean=1/rstar
L=gapmean.numerator//gapmean.denominator
omega=gapmean-L
blind=rstar*((1-omega)*occupancy(L)+omega*occupancy(L+1))
blindrisk=healthy+(F(1,2)-healthy)*blind
assert zstar < blind
# Mixtures, not just regular calendars, obey the discrete convex envelope.
for i in range(1,12):
    for j in range(i+1,16):
        for t in (F(1,4),F(1,2),F(3,4)):
            m=(1-t)*i+t*j
            lo=m.numerator//m.denominator
            w=m-lo
            env=(1-w)*occupancy(lo)+w*occupancy(lo+1)
            assert (1-t)*occupancy(i)+t*occupancy(j)>=env

# Original three-reading task, with exact independent coin enumeration.
majorityrisk=F(0)
for w0,f1,f2,f3,n0,n1,n2,a in itertools.product((0,1),repeat=8):
    bits=(w0,f1,f2,f3,n0,n1,n2,a)
    ps=(F(1,2),q,q,q,nu,nu,nu,mu)
    prob=F(1)
    for b,p in zip(bits,ps):prob*=p if b else 1-p
    w1=w0^f1; w2=w1^f2; w3=w2^f3
    ys=(w0^n0,w1^n1,w2^n2)
    action=int(sum(ys)>=2)^a
    if action!=w3: majorityrisk+=prob
olderdisagree=F(1,2)*(1-(1-2*q)*(1-2*nu)**2)
presentinfluence=(1-2*nu)*(1-2*mu)*olderdisagree
assert float(majorityrisk)<float(F(1,2)*(1-(1-2*q)*(1-2*nu)))

out={"model":"one actual diagonal-state twelve-bit unitary permutation",
 "permutation_dimension":4096,"rows":rows,
 "healthy_risk":float(healthy),"xstar":float(xstar),"zstar":float(zstar),
 "repair_rate":float(rstar),"guided_risk":float(healthy+(F(1,2)-healthy)*zstar),
 "blind_optimal_gap_lengths":[L,L+1],"fraction_of_long_gaps":float(omega),
 "blind_damaged_occupancy_lower_bound":float(blind),"blind_risk_lower_bound":float(blindrisk),
 "original_majority_risk":float(majorityrisk),"present_influence":float(presentinfluence),
 "older_disagree":float(olderdisagree),
 "finite_stock_max_per_round":{"calibration_ports":1,"blank_repair_ports":1,
 "world_sensor_ports":1,"fair_sensor_damage_ports":1,"actuator_error_ports":1,
 "world_flip_ports":1,"damage_coin_ports":1,"damage_dilation_blank_ports":1,
 "actuator_blank_ports":1},
 "scope":"exact rational arithmetic; diagonal inputs; independent fresh ports; no finite bath reset/no perpetual renewal claim"}
print(json.dumps(out,indent=2))

