"""Check S: Taylor coefficients (high precision) for the 1D walk cos(omega) = cos(theta) cos(k).

omega(k)^2 = theta^2 + c2(theta) k^2 + b4(theta) k^4 + b6(theta) k^6 + ...
c2 = theta cot theta (exact, also in check_B via sympy); here: b4, b6 and the sharp read-out
mu_read(k)^2 / theta^2 = 1 + (b4/theta^2) k^4 + (b6/theta^2) k^6 + ...
Claims to verify: b4/theta^2 -> -1/45 as theta -> 0, so mu_read/theta = 1 - k^4/90 + ...
"""
import mpmath as mp
mp.mp.dps = 60
for th in ['0.4', '0.2', '0.1', '0.05', '0.01', '0.001']:
    t = mp.mpf(th)
    f = lambda k: mp.acos(mp.cos(t) * mp.cos(k)) ** 2
    co = mp.taylor(f, 0, 8)
    c2, b4, b6, b8 = co[2], co[4], co[6], co[8]
    print(f"theta={th}: c2 - theta cot theta = {mp.nstr(c2 - t*mp.cot(t), 5)}; b4/theta^2 = {mp.nstr(b4/t**2, 12)};"
          f" b6/theta^2 = {mp.nstr(b6/t**2, 12)}; b8/theta^2 = {mp.nstr(b8/t**2, 12)}")
print("-1/45 =", mp.nstr(mp.mpf(-1)/45, 12))
# exact massless limit: theta = 0 gives omega = |k| exactly
print("theta=0: omega(k)=|k| check at k=0.7:", mp.acos(mp.cos(mp.mpf('0.7'))))
# closed form at small theta: mu_read(k)^2/theta^2 -> k cot k + k^2/3  (k cot k = 1 - k^2/3 - k^4/45 - 2k^6/945 - k^8/4725 - ...)
print("-2/945 =", mp.nstr(mp.mpf(-2)/945, 12), " -1/4725 =", mp.nstr(mp.mpf(-1)/4725, 12))
for th in ['0.01', '0.001']:
    t = mp.mpf(th)
    for kk in ['0.3', '1.0', '2.0']:
        k = mp.mpf(kk)
        w = mp.acos(mp.cos(t) * mp.cos(k))
        exact = (w**2 - t*mp.cot(t)*k**2) / t**2
        closed = k*mp.cot(k) + k**2/3
        print(f"theta={th} k={kk}: exact mu_read^2/theta^2 = {mp.nstr(exact, 10)}, k cot k + k^2/3 = {mp.nstr(closed, 10)}")
