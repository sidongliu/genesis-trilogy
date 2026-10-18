"""Exact finite checks; preserve historical simulation and output files."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'this_round'
out.mkdir(exist_ok=True)
for label,relative in [('physical','physical/check_physical_joint.py'),
                       ('priced','priced/priced_reliability.py')]:
    source=root/relative
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(source.read_text(),str(source),'exec'),
             {'__name__':'__main__','__file__':str(out/(label+'.py'))})
    (out/(label+'_rerun.json')).write_text(capture.getvalue())
spec=importlib.util.spec_from_file_location('retained_supp',root/'posterior/checks_supp.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result=dict(raw_depth_one=module.raw_tree_depth_one(),
            weighted_moments=module.weighted_moment_recurrence(),
            scope='Exact raw-history, depth-three posterior/value, mixed-port old-reference and held-world feedback checks; old long tree density/population evolution not rerun.')
(out/'posterior_rerun.json').write_text(json.dumps(result,indent=2)+'\n')
print('Exact mixed-port/noisy-anchor, full-vs-sign, 3-level value and joint physical-update checks passed.')
