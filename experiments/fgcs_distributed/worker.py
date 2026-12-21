import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,time,json,pathlib
import numpy as np,pandas as pd,redis
from models import load_dash_harness
from paths import *
p=argparse.ArgumentParser()
for k in ['run','path','host','workload','output']: p.add_argument('--'+k,required=True)
for k,d in [('w',30),('k',100),('c',1),('rank',0),('warm',200),('meas',5000)]: p.add_argument('--'+k,type=int,default=d)
a=p.parse_args(); assert a.path in ['A','B1','B2','B3','B4'] and 0<=a.rank<a.c<=a.k
r=redis.Redis(host=a.host,socket_timeout=10,socket_connect_timeout=10); r.ping()
h=load_dash_harness('XGBoost',lookback_w=a.w)
for m in [h.s1,h.s2]: m.set_params(n_jobs=1)
x=np.load(a.workload)['x']; stride=120+(a.warm+a.meas+a.k-1)//a.k
assert len(x)>=stride*a.k
streams={j:x[j*stride:j*stride+stride] for j in range(a.rank,a.k,a.c)}
if a.path=='A': e=ProposedStatefulEngine(h,r)
elif a.path=='B1': e=RedisFetchBaselineEngine(h,r)
elif a.path in ['B3','B4']: e=LatestEngine(h,r,a.path=='B4')
else: engines={j:InMemoryRecomputeEngine(h,s) for j,s in streams.items()}
def sym(j): return f'{a.run}:s{j:04d}'
def tick(j,t): return engines[j].process_tick(t) if a.path=='B2' else e.process_tick(sym(j),streams[j][t])
keys=['dash:state:'+sym(j) for j in streams] if a.path!='B2' else []
if keys: r.delete(*keys)
for j in streams:
    for t in range(120-a.w,120): tick(j,t)
for seq in range(a.warm):
    j=seq%a.k
    if j in streams: tick(j,120+seq//a.k)
bar='dash:bar:'+a.run; r.sadd(bar,a.rank); r.expire(bar,3600)
deadline=time.monotonic()+300
while r.scard(bar)<a.c:
    if time.monotonic()>deadline: raise TimeoutError('barrier')
    time.sleep(.01)
rows=[]; last={}; start=time.time_ns()
for seq in range(a.warm,a.warm+a.meas):
    j=seq%a.k
    if j not in streams: continue
    t=120+seq//a.k; t0=time.perf_counter_ns(); wall=time.time_ns()
    try: o=tick(j,t); ok=True; err=''; last[j]=t
    except Exception as ex: o={}; ok=False; err=repr(ex)
    rows.append(dict(run=a.run,path=a.path,rank=a.rank,sequence=seq-a.warm,stream=j,tick=t,success=ok,error=err,wall_start_ns=wall,wall_end_ns=time.time_ns(),latency_ms=(time.perf_counter_ns()-t0)/1e6,**o))
end=time.time_ns(); correct=True
if keys:
    for j,s in streams.items():
        t=last.get(j,119+(max(0,a.warm-1-j)//a.k+1 if j<a.warm else 0)); expected=[v.tobytes() for v in s[t-a.w+1:t+1][::-1]]
        correct &= r.lrange('dash:state:'+sym(j),0,-1)==expected
    r.delete(*keys)
out=pathlib.Path(a.output); out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_parquet(out/f'{a.run}-{a.rank}.parquet',index=False)
(out/f'{a.run}-{a.rank}.json').write_text(json.dumps(dict(start_ns=start,end_ns=end,state_correct=bool(correct),requests=len(rows),rank=a.rank)))
