"""Exact formulas for the closed null-source task; no historical scan replay.

This is an informed worker check, not an independent discovery of the
van Trees inequality. All output is stdout; the fixed transcript is separate.
"""
import mpmath as m

m.mp.dps = 80
L, sigma, q0 = m.mpf(20), m.mpf(1), m.mpf(1)/3
r = (1-q0)/(1+q0)
prior = 4*m.pi**2/L**2
phi = lambda a: m.exp(-a*a/2)/m.sqrt(2*m.pi)
tail = lambda a: m.erfc(a/m.sqrt(2))/2
B = lambda a: 2*(a*phi(a)+tail(a))
lower = lambda n: 1/(prior+n*r*r/sigma**2)
digit_error = lambda a: m.mpf('.25')+m.sqrt(B(a))
null_upper = lambda n: (sigma/m.sqrt(n)+digit_error(44))**2
nonnull_upper = (m.sqrt(m.mpf('.5'))+2*digit_error(14))**2

assert m.almosteq(r, m.mpf('.5'))
assert m.almosteq(m.quad(lambda x: 2/L*m.sin(m.pi*x/L)**2, [0,L]),1)
# pi'^2/pi extends continuously at both endpoints.
assert m.almosteq(m.quad(lambda x: 8*m.pi**2/L**3*m.cos(m.pi*x/L)**2,[0,L]),prior)
for theta in [m.mpf(0),m.mpf(10),L]:
    assert -30 <= -m.mpf('1.5')*theta <= 0
    assert -30 <= -30+m.mpf('1.5')*theta <= 0
    for alpha in [m.mpf(-30),m.mpf(0)]:
        for q in [-1,-q0,0,q0,1]:
            assert -30 <= theta+q*alpha <= 50
for q in [q0,1]:
    assert abs(1-m.mpf('1.5')*q) <= r
for q in [-1,-q0]:
    assert abs(1+m.mpf('1.5')*q) <= r
assert lower(2) > m.mpf('1.6') > null_upper(1)
assert lower(4) > null_upper(4)
assert nonnull_upper < m.mpf('1.6')
assert len(range(-128,129)) == 257
assert 2**8 < 257 <= 2**9
# Endpoint weights cancel the same trace nuisance in both typed menus.
assert m.almosteq(m.mpf('1.5')*q0-m.mpf('.5'),0)
for n in [4,8,12]:
    nlow, nhigh = 3*n//4,n//4
    assert m.almosteq(m.mpf('2.25')/nlow+m.mpf('.25')/nhigh,4/m.mpf(n))

for name,value in [
    ('prior_Fisher',prior),('lower_1',lower(1)),('lower_2',lower(2)),
    ('lower_4',lower(4)),('B14',B(14)),('B44',B(44)),
    ('null_1_upper',null_upper(1)),('null_4_upper',null_upper(4)),
    ('nonnull_8_upper',nonnull_upper),
    ('near_null_sufficient_q',(m.sqrt(m.mpf('1.6'))-m.mpf('1.25'))/30),
    ('boost_cap',m.acosh(3)/2)]:
    print(name, m.nstr(value,60))
print('PASS: finite-box source, prior, typed gains, ADC and resource separation')
