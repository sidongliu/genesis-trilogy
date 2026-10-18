"""Finite this-round checks, preserving all historical output files."""
import contextlib
import io
import json
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'this_round'
out.mkdir(exist_ok=True)
for label,source in [
    ('history_price',root.parent/'supplemental/history_price/check_history_price.py'),
    ('finite_response',root/'active/IMP_RG_parallel_checks.py'),
    ('unknown_noise',root/'active/check_unknown_noise.py'),
    ('field',root/'field/checks.py'),
]:
    stream=io.StringIO()
    namespace={'__name__':'__main__','__file__':str(out/(label+'.py'))}
    with contextlib.redirect_stdout(stream):
        exec(compile(source.read_text(),str(source),'exec'),namespace)
    result=json.loads(stream.getvalue())
    (out/(label+'_rerun.json')).write_text(json.dumps(result,indent=2)+'\n')
assert result['net_risks']['history_selected']<result['net_risks']['best_fixed']
print('4001 allocations/64-state history chain, exact response and quantizer cases, and same-field reading/force risk/work passed.')
