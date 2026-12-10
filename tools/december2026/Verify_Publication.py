from pathlib import Path
import fitz,json,collections,hashlib,zipfile,io,re,sys
from urllib.parse import unquote
r=Path(__file__).resolve().parent; files={p.name:p for p in (r/'papers').glob('*/*.pdf')};assert len(files)==57
D={k:fitz.open(p) for k,p in files.items()};N={k:d.resolve_names() for k,d in D.items()};C=collections.Counter();err=[]; rawlinks=collections.Counter();individual_pixel=0;member_pixel=0;stream_checks=0;coll_stream_checks=0; toc_checked=0; page_text_checks=0
selected=set(sys.argv[1:]); run_individual=not selected or 'individual' in selected
for k,d in (D.items() if run_individual else []):
 p=files[k]; o=fitz.open(r/'Build'/p.parent.name/p.name)
 assert d.metadata['author']=='Sidong Liu' and d.metadata['title'];assert len(d)==len(o)
 assert 'December 2026' in d[0].get_text() and 'Sidong Liu' in d[0].get_text()
 for i,(a,b) in enumerate(zip(d,o)):
  assert a.rect==b.rect,(k,i);assert a.get_text()==b.get_text();assert a.read_contents()==b.read_contents(),(k,i,'content');stream_checks+=1
  if i in {0,len(d)-1}:
   assert a.get_pixmap(matrix=fitz.Matrix(.7,.7)).samples==b.get_pixmap(matrix=fitz.Matrix(.7,.7)).samples,(k,i,'pixels');individual_pixel+=1
  for l in a.get_links():
   C['individual_annotations']+=1
   if l['kind']==4: assert 0<=l['page']<len(d);C['individual_internal']+=1
   if 'file' in l:
    t,_,dest=l['file'].partition('#nameddest=');t=Path(t).name;dest=unquote(dest);assert t in D and (not dest or dest in N[t]),(k,l);C['individual_local_pair']+=1
   if l.get('uri','').startswith('https://raw.githubusercontent.com/sidongliu/genesis-trilogy/main/papers/'):
    u=l['uri'];t,_,dest=u.partition('#');t=Path(t).name;assert t in D and (not dest or unquote(dest) in N[t]),(k,l);rawlinks[u]+=1;C['individual_raw_deployment']+=1
 assert all('??' not in pg.get_text() and '[?]' not in pg.get_text() for pg in d)
 o.close()
for path in sorted((r/'collections').glob('*/assembly.json')):
 if selected and path.parent.name not in selected:continue
 m=json.loads(path.read_text()); c=path.parent; assert len(m['volumes'])==2
 for vol,z in m['volumes'].items():
  with fitz.open(c/z['pdf']) as doc,fitz.open(c/z['front']) as front:
   assert len(doc)==z['pages']; assert hashlib.sha256((c/z['pdf']).read_bytes()).hexdigest()==z['sha256']
   tocs={l['page'] for l in doc[1].get_links() if l['kind']==fitz.LINK_GOTO}; expected={z['intro_page']-1}|{a['page_start']-1 for a in z['members']};assert expected<=tocs,(path,vol,expected-tocs);toc_checked+=len(expected)
   for i,p in enumerate(front):
    assert p.get_text()==doc[i].get_text();assert p.rect==doc[i].rect;assert p.get_pixmap(matrix=fitz.Matrix(.7,.7)).samples==doc[i].get_pixmap(matrix=fitz.Matrix(.7,.7)).samples;member_pixel+=1;page_text_checks+=1
   for a in z['members']:
    f=Path(a['pdf']).name; d=D[f];off=a['page_start']-1;assert len(d)==a['pages'];assert hashlib.sha256(files[f].read_bytes()).hexdigest()==a['sha256']
    for i,p in enumerate(d):
     q=doc[off+i];assert p.rect==q.rect;assert p.get_text()==q.get_text();page_text_checks+=1
     # Decoded page streams should be identical under page copying.
     assert p.read_contents()==q.read_contents(),(path,vol,f,i);coll_stream_checks+=1
     if i in {0,len(d)-1}:assert p.get_pixmap(matrix=fitz.Matrix(.6,.6)).samples==q.get_pixmap(matrix=fitz.Matrix(.6,.6)).samples;member_pixel+=1
   C['collection_pages']+=len(doc);C['collection_pdfs']+=1
   for pg in doc:
    for l in pg.get_links():
     C['collection_annotations']+=1
     if l['kind']==fitz.LINK_GOTO:assert 0<=l['page']<len(doc);C['collection_internal']+=1
     elif l['kind']==fitz.LINK_GOTOR:
      pair=m['volumes']['Appendices' if vol=='Main' else 'Main'];assert l['file']==pair['pdf'] and 0<=l['page']<pair['pages'];C['collection_paired']+=1
     elif l['kind']==fitz.LINK_URI:
      C['collection_uri']+=1
     else:raise ValueError(('unexpected collection link',path,l))
   assert all('??' not in p.get_text() and '[?]' not in p.get_text() for p in doc)
C['individual_pdfs']=len(D) if run_individual else 0;C['individual_pages']=sum(len(d) for d in D.values()) if run_individual else 0;C['individual_page_stream_checks']=stream_checks;C['collection_member_page_stream_checks']=coll_stream_checks;C['collection_page_text_checks']=page_text_checks;C['individual_pixel_checks']=individual_pixel;C['collection_pixel_checks']=member_pixel;C['toc_targets_checked']=toc_checked
name='individual' if selected=={'individual'} else '_'.join(sorted(selected)) if selected else 'all'
(r/('Verification_'+name+'.json')).write_text(json.dumps(dict(C),indent=2))
if run_individual:(r/'Individual_Deployment_Raw_Links.json').write_text(json.dumps([{'url':u,'count':v} for u,v in rawlinks.items()],indent=2))
print(dict(C))
