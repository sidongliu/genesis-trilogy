"""Mechanical checks and computed source record; no prose or science certificate."""
from pathlib import Path
import re,json,hashlib,difflib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
PAPERS={'BRAIN':'Brain_Anchor_v2.tex','QR-C':'QRAIF_C_manuscript.tex','C-III':'CIII_Finite_Self_Models.tex'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'FREEZE.sha256').exists()
baseline=json.loads((HERE/'BASELINE_CORPUS.json').read_text());rows=[]
for r in baseline:
    if r['paper'] not in PAPERS:assert sha(ROOT/r['path'])==r['sha256'],r['paper']
for pid,name in PAPERS.items():
    src=ROOT/'papers'/pid/name;s=src.read_text();old=(HERE/'before'/pid/name).read_text()
    bib=re.findall(r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}',s)
    used=[k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',s) for k in group.split(',')]
    labels=re.findall(r'\\label\{([^}]+)\}',s)
    assert not(set(used)-set(bib)) and len(bib)==len(set(bib)) and len(labels)==len(set(labels)),pid
    invisible=[dict(line=s[:i].count('\n')+1,code=f'U+{ord(ch):04X}') for i,ch in enumerate(s)
        if ord(ch) in {0x200b,0x200c,0x200d,0x2060,0xfeff,0x202a,0x202b,0x202c,0x202d,0x202e,0x2066,0x2067,0x2068,0x2069}]
    assert not invisible,pid
    delta=list(difflib.ndiff(old.splitlines(),s.splitlines()))
    additions=[v[2:] for v in delta if v.startswith('+ ')]
    markers=[dict(added_line=i+1,text=v) for i,v in enumerate(additions)
        if re.search(r'Gate [0-9]|CORRECTED VERSION|anonymous reviewers|Codex|Claude|Post-Review',v)]
    assert not markers,(pid,markers)
    rows.append(dict(paper=pid,sha256=sha(src),lines=len(s.splitlines()),added_lines=len(additions),
        bibliography=len(bib),unresolved_citation_keys=[],duplicate_labels=[],invisible_chars=[],new_process_markers=[]))
out=dict(papers=rows,other_sources_unchanged=26,
    actual_read_scope='Complete three before-sources read; new/adjacent/entry/conclusion read back. Not all29 proofs or new/old prose finally accepted.',
    mechanical_scope='Citation keys, labels, selected character and process-marker checks only; no statistical watermark test or detector guarantee.')
(HERE/'SOURCE_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
