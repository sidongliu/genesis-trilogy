"""Assemble the seven inherited collections from December publication PDFs.
The historical frontmatter and assembly manifests remain immutable. No scientific scripts run.
"""
from pathlib import Path
import re,json,csv,hashlib,shutil,subprocess,collections,os,sys
from urllib.parse import unquote
import fitz
from pypdf import PdfWriter
from pypdf.generic import ArrayObject,TextStringObject,NameObject,FloatObject,NullObject
r=Path(__file__).resolve().parent; hist=r/'Historical_Collection_Sources'/'collections'; out=r/'collections'; out.mkdir(exist_ok=True)
rows={x['Code']:x for x in csv.DictReader((r/'Title_Concept_DOI_Register.tsv').open(),delimiter='\t')}
files={p.name:p for p in (r/'papers').glob('*/*.pdf')}; assert len(files)==57
name_map={k: ('HAFF Paper '+k[-1] if re.fullmatch('HAFF-[A-G]',k) else 'HAFF Postscript' if k=='HAFF-PS' else 'Overview' if k=='HAFF-ABS' else 'Q-RAIF '+k[3:] if re.fullmatch('QR-[ABC]',k) else 'T-DOME '+k[3:] if k.startswith('TD-') else 'Foundation '+k[2:] if k.startswith('F-') else 'Consciousness '+k[2:] if k.startswith('C-') else k) for k in rows}
abs_doi=rows['HAFF-ABS']['Concept DOI']; assert abs_doi=='10.5281/zenodo.18416482'
raw_prefix='https://raw.githubusercontent.com/sidongliu/genesis-trilogy/main/papers/'
def esc(s):return s.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mempath(code,vol):
 q=list((r/'papers'/code).glob('*'+vol+'.pdf')); assert len(q)==1,(code,vol,q);return q[0]
paper_docs={k:fitz.open(p) for k,p in files.items()}
paper_names={k:d.resolve_names() for k,d in paper_docs.items()}
length={k:len(d) for k,d in paper_docs.items()}
# Each collection retains its original entry order; ABS only in HAFF/GT Main.
allmeta={}; audit_path=r/'Collection_PDF_Audit.json'; ext_path=r/'Deployment_Raw_Links.json'
audit=json.loads(audit_path.read_text()) if audit_path.exists() else []
external=collections.Counter({(x['collection'],x['volume'],x['url']):x['count'] for x in json.loads(ext_path.read_text())}) if ext_path.exists() else collections.Counter()
selected=set(sys.argv[1:])

for h in sorted(hist.iterdir()):
 if not (h/'assembly.json').exists():continue
 if selected and h.name not in selected:continue
 audit=[x for x in audit if x['collection']!=h.name]
 external=collections.Counter({k:v for k,v in external.items() if k[0]!=h.name})
 m=json.loads((h/'assembly.json').read_text()); c=out/h.name;c.mkdir(exist_ok=True)
 meta={'title':m['title'],'edition':'December 2026','members':m['members'],'volumes':{},'historical_assembly_sha256':sha(h/'assembly.json')}
 for vol in ('Main','Appendices'):
  old=m['volumes'][vol]; codes=[x['id'] for x in old['members']]
  if vol=='Main' and h.name in ('HAFF_Complete_Collection','Genesis_Trilogy_Collection'):codes.insert(0,'HAFF-ABS')
  fp=c/('frontmatter_'+vol+'.tex'); src=(h/fp.name).read_text(); src=src.replace('October 2026','December 2026').replace('Sidong Liu, PhD','Sidong Liu')
  if h.name in ('Foundation_Trilogy_Complete_Collection','Consciousness_Series_Complete_Collection') and vol in ('Main','Appendices'):
   old_leader = r'#2\nobreak\dotfill\nobreak\mbox{#3}'
   if src.count(old_leader) != 1:
    raise ValueError(f'{h.name}/{vol}: expected exactly one historical TOC leader')
   src = src.replace(old_leader, r'#2\nobreak\leaders\hbox to .5em{\hss.\hss}\hskip 1em plus 1fill\nobreak\mbox{#3}')
  src=re.sub(r'^\\href\{mailto:[^\n]+\n','',src,flags=re.M)
  # Mechanical reader-visible name replacements; do not alter href destinations or file paths.
  def names_visible(s):
   for code,n in sorted(name_map.items(),key=lambda t:-len(t[0])):
    if code!=n and re.fullmatch(r'(HAFF-[A-G]|HAFF-PS|QR-[ABC]|TD-(I|II|III)|[FC]-(I|II|III))',code):
     s=re.sub(r'(?<![\w-])'+re.escape(code)+r'(?![\w-])',lambda _:n,s)
   return s
  # Replace codes outside first argument of \href; the latter is a machine path.
  parts=re.split(r'(\\href\{[^}]*\})',src);src=''.join(p if p.startswith(r'\href{') else names_visible(p) for p in parts)
  # Preserve historical prose with only author-approved A/B/C nomenclature alignment.
  src=src.replace("Foundation III's finite source--response--reading return", "Foundation III's finite source--response--reading return (A)") if "Foundation III's finite source--response--reading return" in src else src
  src=src.replace('Finite A is a separate material realization:', 'The finite return (A) of Foundation III is a separate material realization:')
  src=src.replace('retain stronger conjectural status','remain stronger open targets')
  src=src.replace('the separate finite A return','the separate finite return (A) of Foundation III')
  if h.name in ('Foundation_Trilogy_Complete_Collection','Genesis_Trilogy_Collection'):
   src=src.replace('thermal updating B','thermal updating (B)').replace('effective return C','effective return (C)')
   if h.name=='Foundation_Trilogy_Complete_Collection':src=src.replace('The finite A result','The finite (A) result')
  if h.name in ('HAFF_Complete_Collection','Genesis_Trilogy_Collection'):
   src=src.replace(r'\section*{Reading map}',r'\clearpage'+'\n'+r'\section*{Reading map}')
  # Add one overview reference only to the two approved Main volumes.
  if 'HAFF-ABS' in codes:
   pat=r'\section*{Reading map}'
   # In reading map, use actual DOI to identify the independent overview.
   marker=r'\begin{description}'
   assert marker in src
   src=src.replace(marker,marker+'\n'+r'\item[Overview] \emph{'+esc(rows['HAFF-ABS']['Formal title'])+r'}. The general account precedes the papers in this volume (concept DOI: \href{https://doi.org/'+abs_doi+'}{'+abs_doi+'}).',1)
  # Replace entire existing contents rows, retain exact historical frontmatter structure otherwise.
  pat=r'^\\volumeentry\{[^\n]*\n(?:\\volumeentry\{[^\n]*\n)*'
  match=re.search(pat,src,flags=re.M);assert match,(h.name,vol)
  start,end=match.span(); intro=3;front=old['front_pages'];
  for iteration in range(5):
   idx=front+1;entries=[r'\volumeentry{}{Introduction and reading map}{'+str(intro)+'}'];members=[]
   for code in codes:
    f=mempath(code,vol); pages=length[f.name]
    entries.append(r'\volumeentry{'+esc('' if code.startswith('F-') else name_map[code])+'}{'+esc(rows[code]['Formal title'])+'}{'+str(idx)+'}')
    members.append({'id':code,'pdf':os.path.relpath(f,c),'sha256':sha(f),'page_start':idx,'pages':pages});idx+=pages
   fp.write_text(src[:start]+'\n'.join(entries)+'\n'+src[end:])
   with (c/('frontmatter_'+vol+'_build.log')).open('wb') as log:
    subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error',fp.name],cwd=c,stdout=log,stderr=subprocess.STDOUT,check=True)
   with fitz.open(fp.with_suffix('.pdf')) as d:
    n=len(d); ii=[i+1 for i,p in enumerate(d) if re.search(r'^Introduction\s*$',p.get_text(),re.M)]
    # The heading is printed only in the introduction, not the contents entry.
    assert len(ii)==1,(h.name,vol,ii)
    j=ii[0]
   if (front,intro)==(n,j):break
   front,intro=n,j
  else: raise ValueError('frontmatter pagination not stable')
  meta['volumes'][vol]={'pdf':old['pdf'],'front':fp.with_suffix('.pdf').name,'front_pages':front,'intro_page':intro,'members':members,'pages':idx-1}
  # Inherited entrance TeX with new PDF paths, only insert overview where approved.
  entry=c/(Path(old['pdf']).stem+'.tex')
  et=(h/entry.name).read_text()
  if 'HAFF-ABS' in codes:
   haff_a=next(l for l in et.splitlines() if '/HAFF-A/' in l)
   et=et.replace(haff_a,r'\includepdf[pages=-,fitpaper=true]{'+members[0]['pdf']+'}\n'+haff_a,1)
  entry.write_text(et)
 meta['overview_in_main']=any(x['id']=='HAFF-ABS' for x in meta['volumes']['Main']['members'])
 (c/'assembly.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
 allmeta[h.name]=meta
 print('frontmatter',h.name,[(v,meta['volumes'][v]['front_pages'],meta['volumes'][v]['pages']) for v in ('Main','Appendices')],flush=True)
# Rebind all annotation targets to the actual compiled volumes; outside-pair raw URLs remain explicit deployment dependencies.
for name,m in allmeta.items():
 c=out/name; volmap={};
 for vol,z in m['volumes'].items():
  for member in z['members']:volmap[Path(member['pdf']).name]=(vol,member['page_start']-1)
 for vol,z in m['volumes'].items():
  final=c/z['pdf']; pair=m['volumes']['Appendices' if vol=='Main' else 'Main']['pdf']
  srcs=[(c/z['front'],0,'frontmatter')]+[(c/x['pdf'],x['page_start']-1,x['id']) for x in z['members']]
  merged=fitz.open(); bookmark=[[1,'Cover',1],[1,'Contents',2],[1,'Introduction and reading map',z['intro_page']]]; ann_count=0; rebound=collections.Counter(); added_names={}
  docs={p.name:fitz.open(p) for p,_,_ in srcs}
  for p,offset,code in srcs:
   d=docs[p.name]; assert len(merged)==offset
   merged.insert_pdf(d,links=False,annots=True)
   if code!='frontmatter':
    bookmark.append([1,rows[code]['Formal title'] if code.startswith('F-') else name_map[code]+' — '+rows[code]['Formal title'],offset+1])
    toc=d.get_toc(); has_title=bool(toc and toc[0][0]==1 and toc[0][2]==1)
    for entry in toc:
     level,t,page=entry
     if page>0 and t!=d.metadata.get('title') and not (level==1 and page==1): bookmark.append([min(max(2,level+(0 if has_title else 1)),bookmark[-1][0]+1),t,offset+page])
    # Names are namespaced, independent of scientific TeX labels.
    for a,dd in d.resolve_names().items():
     if dd.get('page',-1)>=0:added_names[code+':'+a]=(offset+dd['page'],dd.get('to',(0,0)),dd.get('zoom',0))
  assert len(merged)==z['pages']
  for p,offset,code in srcs:
   d=docs[p.name]; dn=d.resolve_names()
   for pg in d:
    links=pg.get_links(); op=merged[offset+pg.number]
    for l in links:
     rct=l['from'];kind=l['kind']; target=None;anchor='';rawuri=None; pn=0;point=None;zoom=0
     if kind==fitz.LINK_NAMED and l.get('page',-1)>=0:
      dest=dn[l['nameddest']];pn=offset+dest['page'];point=fitz.Point(dest['to'])*d[dest['page']].transformation_matrix
      new={'kind':fitz.LINK_GOTO,'from':rct,'page':pn,'to':point,'zoom':dest.get('zoom',0)};rebound['internal_member']+=1
     elif kind==fitz.LINK_GOTO:
      new={'kind':fitz.LINK_GOTO,'from':rct,'page':offset+l['page'],'to':l.get('to',fitz.Point(0,0)),'zoom':l.get('zoom',0)};rebound['internal_member']+=1
     else:
      if kind==fitz.LINK_URI:
       u=l['uri'];
       if u.startswith(raw_prefix):rawuri=u;target,_,anchor=u.partition('#');target=Path(target).name;anchor=unquote(anchor)
       elif code=='frontmatter' and '.pdf' in u and not u.startswith(('http:','https:','mailto:')):target,_,anchor=u.partition('#');target=Path(target).name
       else:new={'kind':fitz.LINK_URI,'from':rct,'uri':u};rebound['external_uri']+=1
      elif kind in (fitz.LINK_LAUNCH,fitz.LINK_GOTOR):
       target,_,anchor=l['file'].partition('#');target=Path(target).name;pn=l.get('page',0)
      else:raise ValueError(('unknown link',p,l))
      if target is not None:
       if anchor.startswith('nameddest='):anchor=anchor[10:]
       anchor=unquote(anchor)
       if target in [z['pdf'],pair]:
        tv=vol if target==z['pdf'] else ('Appendices' if vol=='Main' else 'Main')
        dp=int(anchor[5:])-1 if anchor.startswith('page=') else 0;pt=fitz.Point(0,fitz.open(c/m['volumes'][tv]['front'])[0].rect.height)
       elif target in volmap:
        tv,off=volmap[target]
        td=paper_docs[target]
        if anchor:
         nd=paper_names[target][anchor];dp=off+nd['page'];pt=fitz.Point(nd['to']);zoom=nd.get('zoom',0)
        else:dp=off+max(0,pn);pt=fitz.Point(0,td[max(0,pn)].rect.height)
       elif rawuri:
        # Separate publications are not part of this collection; retain the existing URI for release by RSI.
        new={'kind':fitz.LINK_URI,'from':rct,'uri':rawuri};external[(name,vol,rawuri)]+=1;rebound['deployment_raw']+=1;tv=None
       else:raise ValueError(('unmapped local PDF link',name,vol,p,l))
       if tv is not None:
        if tv==vol:
         assert 0<=dp<len(merged),(name,vol,dp)
         # Frontmatter page links use top of target page; named coordinates are PDF-space.
         top=fitz.Point(0,0) if target in [z['pdf'],pair] else pt*merged[dp].transformation_matrix
         new={'kind':fitz.LINK_GOTO,'from':rct,'page':dp,'to':top,'zoom':zoom};rebound['same_volume']+=1
        else:
         assert 0<=dp<m['volumes'][tv]['pages'],(name,vol,dp)
         new={'kind':fitz.LINK_GOTOR,'from':rct,'file':m['volumes'][tv]['pdf'],'page':dp,'to':pt,'zoom':zoom};rebound['paired_volume']+=1
     op.insert_link(new);ann_count+=1
  merged.set_toc(bookmark);merged.set_metadata({'title':m['title']+': '+vol,'author':'Sidong Liu','subject':'December 2026 Edition'})
  temp=final.with_suffix('.tmp.pdf');merged.save(temp,garbage=4,deflate=True);merged.close()
  # Explicit destinations are already rebound; also preserve namespaced destinations for external navigation.
  w=PdfWriter(clone_from=temp)
  for a,(page,pt,zm) in sorted(added_names.items()):
   v=ArrayObject([w.pages[page].indirect_reference,NameObject('/XYZ'),FloatObject(pt[0]),FloatObject(pt[1]),FloatObject(zm or 0)])
   w.add_named_destination_array(TextStringObject(a),v)
  w.write(final);temp.unlink()
  with fitz.open(final) as d:
   assert len(d)==z['pages']
   for p,offset,code in srcs:
    src=docs[p.name];assert [x.get_text() for x in src]==[d[offset+i].get_text() for i in range(len(src))],(name,vol,p)
   lc=sum(len(pg.get_links()) for pg in d);assert lc==ann_count,(name,vol,lc,ann_count)
   assert len(d.get_toc())==len(bookmark)
   content_targets={z['intro_page']-1}|{x['page_start']-1 for x in z['members']}
   actual_targets={l['page'] for l in d[1].get_links() if l['kind']==fitz.LINK_GOTO}
   assert content_targets<=actual_targets,(name,vol,content_targets-actual_targets)
   for pg in d:
    for l in pg.get_links():
     if l['kind']==fitz.LINK_GOTO:assert 0<=l['page']<len(d)
     if l['kind']==fitz.LINK_GOTOR:assert l['file']==pair and 0<=l['page']<m['volumes']['Appendices' if vol=='Main' else 'Main']['pages'],l
   z['sha256']=sha(final)
   audit.append({'collection':name,'volume':vol,'pdf':str(final.relative_to(r)),'pages':len(d),'links':lc,'bookmarks':len(bookmark),'namespaced_destinations':len(added_names),'link_types':dict(rebound),'member_page_text_exact':True})
  for d in docs.values():d.close()
  print('assembled',name,vol,z['pages'],ann_count,flush=True)
 (c/'assembly.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
 audit_path.write_text(json.dumps(audit,indent=2)); ext_path.write_text(json.dumps([{'collection':k[0],'volume':k[1],'url':k[2],'count':v} for k,v in external.items()],indent=2))
(r/'Collection_PDF_Audit.json').write_text(json.dumps(audit,indent=2));(r/'Deployment_Raw_Links.json').write_text(json.dumps([{'collection':k[0],'volume':k[1],'url':k[2],'count':v} for k,v in external.items()],indent=2))
print('collection PDFs',len(audit),'pages',sum(x['pages'] for x in audit))
