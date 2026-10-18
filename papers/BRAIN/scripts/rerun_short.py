"""This-round finite headline checks, not the old long neural/quantum scans."""
from pathlib import Path
import importlib.util
import json
import math
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'this_round'
OUT.mkdir(exist_ok=True)
def module(path):
    spec=importlib.util.spec_from_file_location(path.stem+path.parent.name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

# The existing exact Fraction reroute/222-equation formation checks run in a
# separate copy so their historical output is not overwritten.
shutil.copy2(ROOT/'exact_review/check_results.py',OUT/'check_results.py')
subprocess.run([sys.executable,str(OUT/'check_results.py')],check=True,capture_output=True)
availability=module(ROOT/'brain/checks.py')
rows=[]
for q in (0.,.25,.5,.8,1.):
    value=availability.exact_task(q)
    rows.append(dict(q=q,physical_loss=value))
assert abs(rows[2]['physical_loss']-.33845)<1e-12
assert abs(rows[4]['physical_loss']-.0752)<1e-12

# Rerun the old exact finite policy, then verify with unnormalized hidden-path
# propagation. No 200000-trial Monte Carlo is called.
loop=module(ROOT/'finite_body_loop_codex_20261009/loop_model.py')
policies=[]
for reads,repairs in ((0,0),(0,1),(2,0),(2,1)):
    node=loop.policy(4,reads,repairs,loop.PRIOR,loop.PRIOR)
    account=loop.exact_paths(node,loop.PRIOR,loop.PRIOR)
    assert abs(node['value']-account[0])<1e-11
    policies.append(dict(reads=reads,repairs=repairs,account=float(account[0]),
                         infidelity=float(account[1]/2),first_action=node['action']))
assert abs(policies[-1]['account']-.297162)<1e-6
assert abs(policies[-1]['infidelity']-.017964)<1e-6

# Explicit hidden-damage contrast: same sum c=.6, opposite optimal command.
alphas=(.8,1.2)
commands=(1.25,5/6)
hidden=[]
for masses in ((.5,.1),(.1,.5)):
    values=[sum(c*math.exp(-2*.2*.1*(1-alpha*a)**2)
                for c,alpha in zip(masses,alphas)) for a in commands]
    hidden.append(values)
assert hidden[0][0]>hidden[0][1] and hidden[1][0]<hidden[1][1]
bridge=module(ROOT/'three_bearing_bridges_codex_20261009/bridge_checks.py')
program=bridge.formed()
report=dict(availability=rows,joint_finite_policies=policies,
            equal_posterior_equal_channel_opposite_commands=hidden,
            positive_program=program,
            scope='Old exact finite scripts plus explicit headline contrast. No long graph-history, Lindblad, Fock, drift or Monte Carlo scan rerun; their original outputs are retained.')
(OUT/'HEADLINES.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
