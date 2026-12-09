import json,subprocess
from datetime import datetime,timezone
from pathlib import Path
root=Path(__file__).resolve().parents[1]
reports=[]
for backend in ['cpu','metal']:
 p=subprocess.run([str(root/'native/bench'),'--backend',backend,'--repeats','11'],capture_output=True,text=True)
 if p.returncode:
  if backend=='cpu' or p.returncode==2: raise RuntimeError('native execution or numerical validation failed: '+p.stderr+' '+p.stdout)
  reports.append({'backend':'metal','status':'blocked','reason':p.stderr.strip()})
 else: reports.append({'status':'measured',**json.loads(p.stdout)})
(root/'public/benchmark.json').write_text(json.dumps({'generatedAt':datetime.now(timezone.utc).isoformat(),'reports':reports},indent=2)+'\n')
print(root/'public/benchmark.json')
