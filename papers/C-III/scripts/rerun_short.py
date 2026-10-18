"""This-round short checks, with outputs separate from retained evidence."""
import importlib.util
import json
import runpy
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'this_round'
out.mkdir(exist_ok=True)
for label,relative in [('diagnosis','diagnosis/check_causal.py'),
                       ('access','access/root_checks.py'),
                       ('causal','causal/checks.py')]:
    source=root/relative
    namespace={'__name__':'__main__','__file__':str(out/(label+'.py'))}
    exec(compile(source.read_text(),str(source),'exec'),namespace)

spec=importlib.util.spec_from_file_location('retained_exact',root/'recurrent/independent_checks.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows=module.exact_continuing()
assert all(abs(row['failure_float']-target)<1e-12 for row,target in
           zip(rows,[.02891,.056064106375,.076489639905]))
exact=dict(three_rounds=rows,routine_kernels=module.kernels(),
           scope='Original exact short routines rerun; no long continuing simulation or 65536-map enumeration rerun.')
(out/'recurrent_exact.json').write_text(json.dumps(exact,indent=2)+'\n')

# Old full estimation script includes long Monte Carlo. Run its deterministic
# Bloch-axis integral/sum only; the one-copy formula is checked separately.
namespace={'__name__':'retained_estimation','__file__':str(root/'estimation/c3_checks.py')}
source=root/'estimation/c3_checks.py'
exec(compile(source.read_text(),str(source),'exec'),namespace)
namespace['check1']()
import math
assert abs(namespace['OUT']['1']['R_inf']-.25)<1e-10
one_copy=namespace['h'](.6)-1/3
assert abs(one_copy-.3396783336759227)<1e-12
summary=dict(bloch_axis=namespace['OUT']['1'],one_copy=one_copy,
             scope='Deterministic original axis integral/sum and analytic one-copy value; old fresh-copy Monte Carlo and Kalman simulations not rerun.')
(out/'estimation.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Short diagnosis, access, finite same-body branches and axis checks passed.')
