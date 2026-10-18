"""Record finite diagnostics; no operator-closure or experience certification."""
from pathlib import Path
import json
import subprocess
import sys
import importlib.util

here=Path(__file__).resolve().parent
p=subprocess.run([sys.executable,str(here/'check_single_orbit.py')],capture_output=True,text=True,check=True)
(here/'single_orbit_rerun.json').write_text(p.stdout)
spec=importlib.util.spec_from_file_location('inherited',here/'check_inherited_mechanisms.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
result=dict(fock_level4=m.fock_level4(),scope='Only exact level-4 check rerun; older spin and continuum quadratures retained, not replayed.')
(here/'fock_rerun.json').write_text(json.dumps(result,indent=2)+'\n')
print('Single-orbit finite diagnostics and exact level-4 Fock check passed.')
