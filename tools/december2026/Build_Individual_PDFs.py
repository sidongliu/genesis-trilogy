from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess, json,shutil,sys
r=Path(__file__).resolve().parent; out=r/'Build'; out.mkdir(exist_ok=True); logs=r/'Build_Logs';logs.mkdir(exist_ok=True)
for d in (r/'Sources').iterdir():
 if d.is_dir() and not (out/d.name).exists(): shutil.copytree(d,out/d.name)
status=r/'Build_Status.json'; results=json.loads(status.read_text()) if status.exists() else []
done={x[0] for x in results if x[1]=='PASS'}
def build(d):
 fs=sorted(d.glob('*Main.tex'))+sorted(d.glob('*Appendices.tex')); ld=logs/d.name;ld.mkdir(exist_ok=True)
 for i in range(3):
  for p in fs:
   with (ld/f'{p.stem}_pass{i+1}.log').open('wb') as l:
    x=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',p.name],cwd=d,stdout=l,stderr=subprocess.STDOUT)
   if x.returncode: return [d.name,'FAIL',p.name,i+1]
 return [d.name,'PASS',len(fs)]
with ThreadPoolExecutor(max_workers=5) as ex:
 for f in as_completed([ex.submit(build,d) for d in [d for d in sorted(out.iterdir()) if d.is_dir() and d.name not in done][:int(sys.argv[1]) if len(sys.argv)>1 else 29]]):
  x=f.result();results=[y for y in results if y[0]!=x[0]]+[x];print(x,flush=True);status.write_text(json.dumps(sorted(results),indent=2))
