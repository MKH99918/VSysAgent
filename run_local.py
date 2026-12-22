import sys,os,json,csv,time,tempfile
from pathlib import Path
# Local inference has no use for cloud credentials.
for name in ("VSYS_API_KEY", "VSYS_BASE_URL", "OPENAI_API_KEY"):
    os.environ.pop(name, None)
out=Path('runs/local').resolve()
out.mkdir(parents=True,exist_ok=True)
os.environ['PYTHONIOENCODING']='utf-8'

import generate_feedback as gf
from openai import OpenAI, DefaultHttpxClient
ds,mode=sys.argv[1:]
r=__import__({'classeval':'run_classeval','classevaltdd':'run_classeval_tdd','classevalpro':'run_classeval_pro'}[ds])
csv.field_size_limit(20000000)
prefix=ds+'_'+mode

r.CSV_DIR=str(out)
# Ollama accepts a non-secret SDK placeholder on loopback.
r.get_client=lambda cfg:OpenAI(http_client=DefaultHttpxClient(trust_env=False),base_url='http://127.0.0.1:11434/v1',api_key='ollama',timeout=300,max_retries=2)
save=r.save_csv
def atomic(problems,path):
    save(problems,path+'.tmp')
    os.replace(path+'.tmp',path)
r.save_csv=atomic
def log(**data):
    with open(out/(prefix+'.jsonl'),'a',encoding='utf8') as f:
        print(json.dumps(dict(time=time.time(),**data),ensure_ascii=False),file=f)
gen=r.generate_completion
tid=''
def call(client,p,*args,**kwargs):
    global tid
    tid=p['task_id']
    for i in range(4):
        n=len(p['token_usage'])
        start=time.time();res=gen(client,p,*args,**kwargs)
        if len(p['token_usage'])>n:
            log(seconds=time.time()-start,task=tid,response=str(res),usage=p['token_usage'][-1])
            return res
        log(task=tid,api_error="missing usage");time.sleep(3)
    raise RuntimeError(tid+' missing usage')
gf.generate_completion=r.generate_completion=call
test=r.run_unittest
def run(code,tests):
    cwd=os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            os.chdir(tmp)
            status,detail=test(code,tests)
        finally:os.chdir(cwd)
    log(task=tid,status=status,detail=detail)
    return status,detail
r.run_unittest=run
load=r.load_problems
original=load()
if ds=='classevaltdd':
 pub={x['task_id']:x['public_test_code'] for x in json.load(open(r.DATA_PATH,encoding='utf8'))}
 assert len(pub)==100 and all(pub.values())
 def dev():
  a=load()
  for k,p in a.items():p['test']=pub[k]
  return a
 r.load_problems=dev
path=out/(prefix+'.csv')
if path.exists(): raise FileExistsError(path)
sys.argv=['run','--model','qwen2.5-coder:7b','--ablation',mode]
start=time.time()
r.main()
rows=list(csv.DictReader(open(path,encoding='utf8')))
assert len(rows)==len(original)==(300 if ds=='classevalpro' else 100)
assert set(original)=={x['task_id'] for x in rows}
assert all(any(v['phase']=='generate_function_code' for v in json.loads(x['token_usage'])) for x in rows)
if ds=='classevaltdd':
 for x in rows:
  tid=x['task_id']
  x['dev_passed']=x['passed']
  x['passed']=str(bool(x['completion']) and run(x['completion'],original[tid]['test'])[0]=='passed')
 with (out/(prefix+'_scored.csv')).open('w',encoding='utf8',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(dataset=ds,mode=mode,model='qwen2.5-coder:7b',protocol='public repair/private score' if ds=='classevaltdd' else 'same suite',passed=sum(x['passed']=='True' for x in rows),total=len(rows),tokens=sum(v['total_tokens'] for x in rows for v in json.loads(x['token_usage'])),seconds=round(time.time()-start))
print(summary)
with (out/'summary.jsonl').open('a') as f:print(json.dumps(summary),file=f)


