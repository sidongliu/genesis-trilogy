"""Finite headlines only; all historical large apparatus scans remain retained."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'this_round';OUT.mkdir(exist_ok=True)
pulse=ROOT.parent/'supplemental/pulse_debit/check_pulse_and_debit.py'
result=subprocess.run([sys.executable,str(pulse)],check=True,capture_output=True,text=True)
(OUT/'pulse_and_debit_rerun.json').write_text(result.stdout)
data=json.loads(result.stdout)
path=ROOT/'research_autonomous_claude_20261004_agentA_qrb_haffd_checks/haffd_checks.py'
spec=importlib.util.spec_from_file_location('retained_haffd',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
checks=dict(JT=module.jt_symbolic(),matching=module.advanced_minus_retarded(),
            packet=module.packet_checks(),response=module.response_table(),
            command_carrier=module.carrier_checks(),
            scope='Original finite symbolic JT, exact matching and packet/command calculations rerun. Long coupled apparatus, continuum, thermal, spatial, full-mode and Monte Carlo scans are retained but not rerun.')
(OUT/'source_response_rerun.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
