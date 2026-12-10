"""Production-only metadata and compatibility destinations; never alters page content."""
from pathlib import Path
import fitz, re, json, csv, collections
from pypdf import PdfWriter
from pypdf.generic import TextStringObject
from PDF_Destination_Tree import normalize_destination_tree
from urllib.parse import unquote
r=Path(__file__).resolve().parent; root=r/'Build'; out=r/'papers'; out.mkdir(exist_ok=True)
files={p.name:p for d in root.iterdir() if d.is_dir() for p in [*d.glob('*Main.pdf'),*d.glob('*Appendices.pdf')]}
assert len(files)==57
names={}; titles={}; aliases=collections.defaultdict(dict); requests=collections.Counter()
for k,p in files.items():
 with fitz.open(p) as d:
  names[k]=d.resolve_names()
  if k.endswith('Main.pdf'): titles[p.parent.name]=' '.join(d[0].get_text().split('Sidong Liu',1)[0].split())
for k,p in files.items():
 with fitz.open(p) as d:
  for pg in d:
   for l in pg.get_links():
    if 'file' in l:
     target,_,a=l['file'].partition('#nameddest='); target=Path(target).name
    elif 'raw.githubusercontent.com/sidongliu/genesis-trilogy/main/papers/' in l.get('uri',''):
     target,_,a=l['uri'].partition('#');target=Path(target).name;a=unquote(a)
    else: continue
    assert target in files,(k,target)
    if a and a not in names[target]:requests[(target,a)]+=1
# The inherited frontmatter also contains cross-paper raw links.
for q in (r/'Historical_Collection_Sources'/'collections').glob('*/frontmatter_*.tex'):
 for f,a in re.findall(r'https://raw\.githubusercontent\.com/sidongliu/genesis-trilogy/main/papers/[^/]+/([^\s{}#]+?\.pdf)\\#([^{}]+)',q.read_text()):
  assert f in files,(q,f)
  if a not in names[f]:requests[(f,a)]+=1
for (target,a),count in requests.items():
 # Map old logical section destinations to the numbered section/subsection in the actual AUX.
 aux=files[target].with_suffix('.aux').read_text()
 if target=='HAFF_Postscript_Appendices.pdf' and a=='equation.2':
  match=re.search(r'\\newlabel\{eq:number\}\{\{S2\}\{\d+\}\{[^}]*\}\{([^}]+)\}',aux); assert match
  v=match.group(1); evidence='eq:number, S2, Appendix SA'
 else:
  kind,num=a.split('.',1); assert kind in ('section','subsection','appendix'),(target,a)
  sec='section' if kind=='appendix' else kind
  display=('S' if 'Appendices' in target else '')+num
  matches=re.findall(r'\\contentsline \{'+sec+r'\}\{\\numberline \{'+re.escape(display)+r'\}([^\n]*?)\}\{(\d+)\}\{([^}]+)\}',aux)
  assert len(matches)==1,(target,a,matches)
  evidence,page,v=matches[0]; evidence=f'{display}: {evidence}, printed page {page}'
 assert v in names[target],(target,v)
 aliases[target][a]={'target':v,'evidence':evidence,'occurrences':count}
(r/'Compatibility_Destination_Aliases.json').write_text(json.dumps(aliases,ensure_ascii=False,indent=2))
report=[]
for k,p in sorted(files.items()):
 dest=out/p.parent.name/k;dest.parent.mkdir(exist_ok=True)
 title=titles[p.parent.name]; title=('Appendices to '+title) if 'Appendices' in k else title
 w=PdfWriter(clone_from=p)
 w.add_metadata({'/Title':title,'/Author':'Sidong Liu'})
 for a,v in aliases.get(k,{}).items(): w.add_named_destination_array(TextStringObject(a),w.named_destinations[v['target']].dest_array)
 if aliases.get(k): normalize_destination_tree(w)
 w.write(dest)
 with fitz.open(p) as o, fitz.open(dest) as n:
  assert len(o)==len(n)
  assert [pg.get_text() for pg in o]==[pg.get_text() for pg in n],k
  assert sum(len(pg.get_links()) for pg in o)==sum(len(pg.get_links()) for pg in n),k
  for a,v in aliases.get(k,{}).items(): assert all(n.resolve_names()[a].get(q)==n.resolve_names()[v['target']].get(q) for q in ['page','to','zoom']),(k,a)
  text=''.join(pg.get_text() for pg in n); assert '??' not in text and '[?]' not in text,k
  report.append({'id':p.parent.name,'pdf':str(dest.relative_to(r)),'title':title,'pages':len(n),'links':sum(len(pg.get_links()) for pg in n),'aliases':len(aliases.get(k,{})),'same_extracted_text':True})
(r/'Individual_PDF_Audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
# Update exact titles from actual printed title pages, without altering DOI identities.
reg=r/'Title_Concept_DOI_Register.tsv'
with reg.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
for row in rows:
 if row['Code'] in titles:row['Formal title']=titles[row['Code']]
with reg.open('w') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
print('Individual PDF count',len(report),'pages',sum(x['pages'] for x in report),'aliases',sum(len(x) for x in aliases.values()),'references repaired',sum(requests.values()))
