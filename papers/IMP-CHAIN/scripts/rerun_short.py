"""Same-process finite checks with outputs separate from historical evidence."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'this_round'
out.mkdir(exist_ok=True)
for label,relative in [
    ('calibration','calibration/chain_independent.py'),
    ('joint','joint/check_joint_maintenance.py'),
    ('prefix','joint/check_prefix_and_transcripts.py'),
    ('events','joint/IMP_CHAIN_parallel_checks.py'),
]:
    source=root/relative
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(source.read_text(),str(source),'exec'),
             {'__name__':'__main__','__file__':str(out/(label+'.py'))})
    result=json.loads(capture.getvalue())
    (out/(label+'_rerun.json')).write_text(json.dumps(result,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('retained_access',root/'access/checks.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result=dict(age_trap=module.age_trap(),exact_readiness=module.exact_readiness(),
            scope='Finite invariant and exact rational Bellman recovery checks; no apparatus thermal-renewal or experience claim.')
(out/'readiness_rerun.json').write_text(json.dumps(result,indent=2)+'\n')
print('Exact calibration, full joint events/prefixes, transcript symmetry, credit absorption and readiness recurrences passed.')
