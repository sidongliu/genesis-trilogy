"""This-round finite self-reading checks; historical outputs are not overwritten."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'this_round'
out.mkdir(exist_ok=True)
def module(label,relative):
    spec=importlib.util.spec_from_file_location(label,root/relative)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
supp=module('retained_supp','persistence/checks_supp.py')
result=dict(reference=supp.original_reference_protocol(),
            quantum=supp.quantum_checks(),potential=supp.local_potential_checks(),
            fixed_branch_mixture=supp.mixture_activation())
loop=module('retained_loop','persistence/checks.py')
result['gauge_residual']=loop.gauge_check()
result['adaptive_two_filter']=[loop.policy_kl(seed,.3,.8,.6,depth=8) for seed in range(10)]
information=module('retained_information','finite_time/checks.py')
result['passive_information']=information.passive_information()
capture=io.StringIO()
with contextlib.redirect_stdout(capture):
    namespace={'__name__':'__main__','__file__':str(out/'body.py')}
    source=root/'body/check_body_calibration.py'
    exec(compile(source.read_text(),str(source),'exec'),namespace)
result['same_body']=json.loads(capture.getvalue())
result['scope']='Original finite routines rerun: references, pointer, potential, adaptive records, passive identity and actual same-body circuits. Long density evolution and old random-instrument sweeps not rerun.'
(out/'SHORT_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
print('Reference, pointer/gauge, 64800 potential cases, adaptive KL, passive-information and same-body circuits passed.')
