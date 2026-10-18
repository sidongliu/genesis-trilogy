"""Finite scientific checks only; skip historical manuscript-packaging tail."""
from pathlib import Path
import subprocess
import sys
import json

here=Path(__file__).resolve().parent
raw=(here/'twojet/checks.py').read_text()
marker='base=Path(__file__).resolve().parent'
assert raw.count(marker)==1
scope={}
exec(compile(raw.split(marker)[0],'retained_twojet_science','exec'),scope)
out=dict(exact_polynomial_source_tests=scope['exact'],bent_slice_radial_test=scope['radial'],tensor_designs=scope['ranks'],scope='Unchanged retained science portion rerun; historical source-file comparison tail intentionally skipped. Not quantum renormalization, curved modular response or an Einstein-coupled apparatus.')
(here/'twojet_rerun.json').write_text(json.dumps(out,indent=2)+'\n')
for script,target in [('C_II_parallel_checks.py','rational_rerun.json'),('restricted_feedback/check_restricted_feedback.py','restricted_rerun.json')]:
    r=subprocess.run([sys.executable,str(here/script)],capture_output=True,text=True,check=True)
    (here/target).write_text(r.stdout)
print('Two-jet classical polynomial, bent-slice, exact Schur and restricted-feedback checks passed.')
