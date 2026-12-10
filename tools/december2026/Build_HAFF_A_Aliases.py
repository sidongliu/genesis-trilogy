"""Apply the frozen HAFF-A AUX-only alias manifest after compiling Main.
Run in the HAFF-A build directory, then compile Appendices (repeat as needed).
"""
from pathlib import Path
import json,re,sys
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=p/'HAFF_A_Main.aux'; m=json.loads((p/'CROSS_REFERENCE_ALIASES.json').read_text());s=a.read_text()
keys=set(m['theorem_aliases'])|set(m['equation_aliases'])|{'FirstPage','LastPage','LastBibItem'}
s='\n'.join(l for l in s.splitlines() if not any(l.startswith('\\newlabel{'+k+'}') for k in keys))+'\n'
for k,v in m['theorem_aliases'].items():
 line=next(l for l in s.splitlines() if l.startswith('\\newlabel{'+v+'}')); s+=line.replace('\\newlabel{'+v+'}','\\newlabel{'+k+'}',1)+'\n'
for k,(num,page,anchor) in m['equation_aliases'].items():
 # equation number fixed by the frozen manifest; page follows the actual parent anchor.
 line=next(l for l in s.splitlines() if l.startswith('\\newlabel{') and '{'+anchor+'}' in l)
 actual_page=re.match(r'\\newlabel\{[^}]+\}\{\{[^}]*\}\{([^}]*)\}',line).group(1)
 s+=f'\\newlabel{{{k}}}{{{{{num}}}{{{actual_page}}}{{}}{{{anchor}}}{{}}}}\n'
a.write_text(s)
