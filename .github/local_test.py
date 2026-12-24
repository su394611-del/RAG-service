import html,json,re,subprocess,sys,time,urllib.request
win=sys.platform=='win32'
s=open('docs/index.html',encoding='utf8').read()
code=html.unescape(re.search(r'<code id="%s">(.*?)</code>'%('local-win' if win else 'local-nix'),s,re.S)[1])
*setup,run=[l for l in code.split('\n') if l.strip() and not l.startswith('#')]
import os,tempfile
os.chdir(tempfile.mkdtemp());open('s.ps1' if win else 's.sh','w').write(('$ErrorActionPreference="Stop"\n' if win else 'set -e\n')+'\n'.join(setup)+'\n')
t=time.time();subprocess.run(['powershell','-File','s.ps1'] if win else ['bash','s.sh'],check=True);print('SETUP',round(time.time()-t),'s')
os.chdir('RAG-service/space')
p=subprocess.Popen(['powershell','-Command',run] if win else ['bash','-c','exec '+run])
for _ in range(60):
    time.sleep(3)
    try: print('HEALTH',urllib.request.urlopen('http://localhost:7860/health').read());break
    except Exception as e: x=e
else: raise x
r=urllib.request.Request('http://localhost:7860/ask',json.dumps({'question':'What are the API rate limits?','tenant':'tenant_a'}).encode(),{'Content-Type':'application/json'})
a=json.load(urllib.request.urlopen(r));print('ANSWER',a['answer']);assert '60 requests' in a['answer']
assert urllib.request.urlopen('http://localhost:7860/').status==200
v='.venv/Lib' if win else '.venv'
print('VENV MB',sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk('.venv') for f in fs if os.path.exists(os.path.join(d,f)))>>20,flush=True)
subprocess.run(['taskkill','/F','/T','/PID',str(p.pid)]) if win else p.terminate()
